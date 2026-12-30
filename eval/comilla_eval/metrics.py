"""Error rates computed from scratch (stdlib only).

No jiwer, no numpy: the harness must run anywhere with a Python interpreter.
The alignment is a standard Levenshtein DP over token sequences that also
reports substitutions, deletions and insertions, so a score can be explained
rather than just quoted.

Definitions:

* WER = (substitutions + deletions + insertions) / reference token count.
* CER = the same quantity over characters.
* PER = the same quantity over whitespace-separated phoneme tokens.
* label_quality = WER when the hypothesis is a teacher label and the reference is hand-checked.

Aggregation is corpus-level (total errors over total reference units), which
is the standard choice and cannot be inflated by short clips.
"""

from __future__ import annotations

from dataclasses import dataclass

from .normalization import normalize

CER_PRIMARY_LANGS = {"ja", "zh", "ko"}
ERROR_RATE_METRICS = ("wer", "cer", "per", "label_quality")
OBSERVATION_METRICS = (
    "crop_agreement",
    "data_yield",
    "memorisation_rate",
    "speaker_diversity",
    "silence_hallucination_rate",
)
METRICS = ERROR_RATE_METRICS + OBSERVATION_METRICS


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_units: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.reference_units == 0:
            return 0.0
        return self.errors / self.reference_units


def _align(ref: list[str], hyp: list[str]) -> ErrorCounts:
    """Levenshtein alignment with backtrace, counting S/D/I."""
    n, m = len(ref), len(hyp)
    # cost[i][j] = cheapest cost for ref[:i] -> hyp[:j]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j] + 1,  # deletion
                cost[i][j - 1] + 1,  # insertion
                cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),  # match/substitution
            )
    subs = dels = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = ref[i - 1] == hyp[j - 1]
            if cost[i][j] == cost[i - 1][j - 1] + (0 if same else 1):
                if not same:
                    subs += 1
                i -= 1
                j -= 1
                continue
        if i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            i -= 1
            continue
        ins += 1
        j -= 1
    return ErrorCounts(subs, dels, ins, n)


def word_counts(reference: str, hypothesis: str, lang: str, version: str | None = None) -> ErrorCounts:
    ref = normalize(reference, lang, version).split()
    hyp = normalize(hypothesis, lang, version).split()
    return _align(ref, hyp)


def char_counts(reference: str, hypothesis: str, lang: str, version: str | None = None) -> ErrorCounts:
    ref = normalize(reference, lang, version).replace(" ", "")
    hyp = normalize(hypothesis, lang, version).replace(" ", "")
    return _align(list(ref), list(hyp))


def phoneme_counts(reference: str, hypothesis: str, lang: str, version: str | None = None) -> ErrorCounts:
    """Levenshtein counts over whitespace-separated phoneme tokens."""
    ref = normalize(reference, lang, version).split()
    hyp = normalize(hypothesis, lang, version).split()
    return _align(ref, hyp)


def _units_for_language(text: str, lang: str, version: str | None = None) -> list[str]:
    normalized = normalize(text, lang, version)
    if lang in CER_PRIMARY_LANGS:
        return list(normalized.replace(" ", ""))
    return normalized.split()


def sequence_similarity(reference: str, hypothesis: str, lang: str, version: str | None = None) -> float:
    """Token similarity in [0, 1]: one minus edit distance over the longer sequence."""
    ref = _units_for_language(reference, lang, version)
    hyp = _units_for_language(hypothesis, lang, version)
    denominator = max(len(ref), len(hyp))
    if denominator == 0:
        return 1.0
    distance = _align(ref, hyp).errors
    return max(0.0, 1.0 - distance / denominator)


def longest_verbatim_units(reference: str, hypothesis: str, lang: str, version: str | None = None) -> int:
    """Longest contiguous run of reference units reproduced verbatim in the hypothesis."""
    ref = _units_for_language(reference, lang, version)
    hyp = _units_for_language(hypothesis, lang, version)
    if not ref or not hyp:
        return 0
    previous = [0] * (len(hyp) + 1)
    longest = 0
    for i, left in enumerate(ref, 1):
        current = [0] * (len(hyp) + 1)
        for j, right in enumerate(hyp, 1):
            if left == right:
                current[j] = previous[j - 1] + 1
                longest = max(longest, current[j])
        previous = current
    return longest


def error_rate_for_metric(
    metric: str, reference: str, hypothesis: str, lang: str, version: str | None = None
) -> tuple[str, float, ErrorCounts]:
    """Return ``(metric_name, value, counts)`` for an error-rate metric."""
    if metric in ("wer", "label_quality"):
        counts = word_counts(reference, hypothesis, lang, version)
    elif metric == "per":
        counts = phoneme_counts(reference, hypothesis, lang, version)
    elif metric == "cer":
        counts = char_counts(reference, hypothesis, lang, version)
    else:
        raise ValueError(f"not an error-rate metric: {metric!r}")
    return metric, counts.rate, counts


def error_rate(
    reference: str, hypothesis: str, lang: str, version: str | None = None
) -> tuple[str, float, ErrorCounts]:
    """Return ``(metric_name, value, counts)`` for one reference/hypothesis pair."""
    metric = "cer" if lang in CER_PRIMARY_LANGS else "wer"
    if metric == "cer":
        counts = char_counts(reference, hypothesis, lang, version)
    else:
        counts = word_counts(reference, hypothesis, lang, version)
    return metric, counts.rate, counts


def metric_name(lang: str) -> str:
    return "cer" if lang in CER_PRIMARY_LANGS else "wer"


def aggregate(counts: list[ErrorCounts]) -> ErrorCounts:
    """Corpus-level aggregation: sum errors over sum reference units."""
    return ErrorCounts(
        substitutions=sum(c.substitutions for c in counts),
        deletions=sum(c.deletions for c in counts),
        insertions=sum(c.insertions for c in counts),
        reference_units=sum(c.reference_units for c in counts),
    )
