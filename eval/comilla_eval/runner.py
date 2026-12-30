"""Running a suite: backend invocation, scoring, records and gate verdict.

The harness never loads a model itself. It runs a backend process per clip
and reads the hypothesis from its standard output. That keeps the harness
free of torch/onnx and means the thing being scored is the shipped binary,
not a Python re-implementation of it.

Backend contract (kind ``command``)
-----------------------------------
``command`` is the executable, ``args`` the argument list. The token
``{clip}`` in either is replaced by the clip path. The backend must print
one line of hypothesis text on stdout (extra lines are ignored, the last
non-empty line wins) and exit 0. Non-zero exit or empty output is a
backend failure for that clip and fails the run.

Backend contract (kind ``fixture``)
----------------------------------
Reads hypotheses from a JSONL file (``hypotheses`` in the manifest) instead
of running anything. This is what makes ``--dry-run`` possible with no model
download and no network.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .metrics import (
    ERROR_RATE_METRICS,
    ErrorCounts,
    aggregate,
    error_rate,
    error_rate_for_metric,
    longest_verbatim_units,
    metric_name,
    sequence_similarity,
)
from .normalization import NORMALIZATION_VERSION, normalize
from .records import append_record as append_record_impl
from .records import read_records as read_records_impl
from .suites import Suite, dataset_hash, load_reference_metadata, load_reference_rows, sha256_file

CLIP_SUFFIXES = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".gray")
EVAL_SIDECAR_PREFIX = "COMILLA_EVAL "
WINDOW_LENGTHS = ("37", "73", "151")
# Opt-in latency bounds in a suite's ``thresholds``: ``max_window_latency_ms_37``
# caps the candidate backend's mean window latency at T=37, and
# ``max_compare_window_latency_ms_73`` caps the compare backend's. Without a
# ``_<T>`` suffix the bound applies to every window length the backend
# reported. Latency is machine-dependent, so these are per-suite opt-ins.
WINDOW_LATENCY_THRESHOLD = re.compile(
    r"^max_(compare_)?window_latency_ms(?:_(37|73|151))?$"
)


class BackendError(RuntimeError):
    """The backend failed on a clip."""


@dataclass(frozen=True)
class Sidecar:
    """Optional extras a command backend may report on stderr.

    One line starting with ``COMILLA_EVAL `` then a JSON object. Used by the
    M1.4 parity gate for argmax agreement and per-window encode latency.
    """

    argmax: tuple[int, ...] | None = None
    encode_ms: float | None = None
    decode_ms: float | None = None
    window_latency_ms: dict[str, float] | None = None
    greedy_text: str | None = None


@dataclass(frozen=True)
class ClipResult:
    clip_id: str
    path: Path
    reference: str
    hypothesis: str
    metric: str
    value: float
    counts: ErrorCounts
    latency_ms: float
    sidecar: Sidecar = Sidecar()


@dataclass(frozen=True)
class RunResult:
    suite: Suite
    clips: list[ClipResult]
    metric: str
    value: float
    counts: ErrorCounts
    model_hash: str
    dataset_hash: str
    command: str
    normalization: str
    verdict: str
    threshold: float | None
    failures: list[str]
    record: dict | None = None


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clip_id(path: Path) -> str:
    return path.stem


def find_clips(clips_dir: Path) -> list[Path]:
    if not clips_dir.exists():
        raise BackendError(f"clips directory not found: {clips_dir}")
    clips = [
        p
        for p in sorted(clips_dir.iterdir())
        if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES
    ]
    if not clips:
        raise BackendError(f"no clips in {clips_dir}")
    return clips


def _load_fixture_hypotheses(suite: Suite, backend) -> dict[str, str]:
    path = suite.path.parent / (backend.hypotheses or "")
    if not path.exists():
        raise BackendError(f"fixture hypotheses file not found: {path}")
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        row = json.loads(line)
        rows[str(row["id"])] = str(row["text"])
    return rows


def parse_sidecar(stderr: str) -> Sidecar:
    """Read the last ``COMILLA_EVAL`` JSON line from a backend's stderr."""
    payload = None
    for line in stderr.splitlines():
        stripped = line.strip()
        if stripped.startswith(EVAL_SIDECAR_PREFIX):
            payload = stripped[len(EVAL_SIDECAR_PREFIX) :]
    if payload is None:
        return Sidecar()
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise BackendError(f"COMILLA_EVAL sidecar is not JSON: {exc}") from exc
    argmax = data.get("argmax")
    windows = data.get("window_latency_ms")
    return Sidecar(
        argmax=tuple(int(x) for x in argmax) if isinstance(argmax, list) else None,
        encode_ms=float(data["encode_ms"]) if "encode_ms" in data else None,
        decode_ms=float(data["decode_ms"]) if "decode_ms" in data else None,
        window_latency_ms=(
            {str(k): float(v) for k, v in windows.items()}
            if isinstance(windows, dict)
            else None
        ),
        greedy_text=str(data["greedy_text"]) if "greedy_text" in data else None,
    )


def argmax_agreement(candidate: tuple[int, ...] | None, reference: tuple[int, ...] | None) -> float | None:
    """Fraction of frames whose CTC argmax matches. None if either side is missing."""
    if candidate is None or reference is None:
        return None
    if not candidate or len(candidate) != len(reference):
        return None
    return sum(a == b for a, b in zip(candidate, reference)) / len(candidate)


def _check_window_latency_thresholds(
    suite: Suite, record: dict
) -> tuple[dict[str, dict], list[str]]:
    """Evaluate opt-in ``max_(compare_)?window_latency_ms[_<T>]`` thresholds.

    Returns ``(evaluated, failures)``. ``evaluated`` maps each checked bound to
    the observed mean so the record shows what the gate saw. A declared bound
    whose window length the backend never reported is a failure: the suite
    asked for a check the run could not perform.
    """
    evaluated: dict[str, dict] = {}
    failures: list[str] = []
    for key, bound in suite.thresholds.items():
        match = WINDOW_LATENCY_THRESHOLD.match(key)
        if not match:
            continue
        compare_side = match.group(1) is not None
        only_length = match.group(2)
        observed = record.get(
            "compare_window_latency_ms" if compare_side else "window_latency_ms"
        )
        side = "compare backend " if compare_side else "backend "
        if observed is None:
            failures.append(f"{side}window latency was not reported for {key}")
            continue
        lengths = [only_length] if only_length else list(observed)
        for length in lengths:
            got = observed.get(length)
            if got is None:
                failures.append(
                    f"{side}window latency T={length} was not reported for {key}"
                )
                continue
            evaluated[f"{key}@T{length}"] = {
                "bound_ms": bound,
                "observed_ms": got,
            }
            if got > bound:
                failures.append(
                    f"{side}mean window latency T={length} is {got:.1f} ms, "
                    f"above {key} {bound:.1f} ms"
                )
    return evaluated, failures


def run_backend(backend, suite: Suite, clip: Path) -> tuple[str, float, Sidecar]:
    """Return ``(hypothesis, latency_ms, sidecar)`` for one clip.

    ``backend`` is a :class:`comilla_eval.suites.Backend`; ``suite`` supplies
    the fixture hypothesis file for fixture backends. An empty stdout is a
    valid empty hypothesis (noise clips, failed recognition). A non-zero exit
    is still a failure.
    """
    if backend.kind == "fixture":
        rows = _load_fixture_hypotheses(suite, backend)
        clip_id = _clip_id(clip)
        if clip_id not in rows:
            raise BackendError(f"no fixture hypothesis for clip {clip_id!r}")
        return rows[clip_id], 0.0, Sidecar()

    command = [
        _resolve_executable(_expand_token(part, backend, suite, clip), suite)
        for part in backend.command
    ]
    args = [
        _resolve_executable(_expand_token(a, backend, suite, clip), suite)
        for a in backend.args
    ]
    argv = command + args
    env = dict(os.environ)
    env.update(backend.env)
    started = dt.datetime.now(dt.timezone.utc)
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    except OSError as exc:
        raise BackendError(f"could not start backend {argv[0]!r}: {exc}") from exc
    elapsed = (dt.datetime.now(dt.timezone.utc) - started).total_seconds() * 1000.0
    if completed.returncode != 0:
        raise BackendError(
            f"backend {argv[0]!r} exited {completed.returncode} on {clip.name}: "
            f"{completed.stderr.strip()[:400]}"
        )
    sidecar = parse_sidecar(completed.stderr)
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    hypothesis = lines[-1] if lines else ""
    return hypothesis, elapsed, sidecar


def _resolved_command(suite: Suite, backend) -> str:
    """The backend invocation with every placeholder resolved except {clip}.

    The clip path varies per clip, so it stays as the placeholder. The model
    path is fixed for the run and gets resolved here, so the recorded command
    is the one that was actually run.
    """
    if backend.kind == "fixture":
        return f"fixture:{backend.hypotheses}"
    parts = []
    for part in list(backend.command) + list(backend.args):
        try:
            part = _expand_token(part, backend, suite)
        except BackendError:
            pass
        parts.append(part)
    if parts:
        parts[0] = _resolve_executable(parts[0], suite)
    return " ".join(parts)


def _expand_token(token: str, backend, suite: Suite, clip: Path | None = None) -> str:
    """Replace {clip}, {model} and {tokens} in a command or argument."""
    if clip is not None:
        token = token.replace("{clip}", str(clip))
    if "{model}" in token:
        token = token.replace("{model}", _env_path(backend, suite, "COMILLA_EVAL_MODEL_PATH"))
    if "{tokens}" in token:
        token = token.replace("{tokens}", _env_path(backend, suite, "COMILLA_EVAL_TOKENS_PATH"))
    return os.path.expandvars(token)


def _resolve_executable(exe: str, suite: Suite) -> str:
    """Resolve a relative backend binary against the repository root."""
    path = Path(exe)
    if path.is_absolute():
        return exe
    repo = suite.path.resolve().parent.parent.parent
    for candidate in (repo / exe, Path.cwd() / exe):
        if candidate.exists():
            return str(candidate)
    return exe


def _env_path(backend, suite: Suite, key: str) -> str:
    declared = backend.env.get(key)
    if not declared:
        raise BackendError(
            f"backend arguments use a path placeholder but {key} is not set in the manifest"
        )
    path = Path(declared)
    if not path.is_absolute():
        path = suite.path.parent / path
    return str(path)


def _model_path(backend, suite: Suite) -> str:
    """Resolve the ``{model}`` placeholder for a backend argument.

    The path is resolved relative to the manifest directory, so a manifest
    can name its model next to itself.
    """
    declared = backend.env.get("COMILLA_EVAL_MODEL_PATH")
    if not declared:
        raise BackendError(
            "backend arguments use {model} but COMILLA_EVAL_MODEL_PATH is not set in the manifest"
        )
    path = Path(declared)
    if not path.is_absolute():
        path = suite.path.parent / path
    return str(path)


def _model_hash(backend, suite: Suite) -> str:
    """Fingerprint the thing being scored.

    For a command backend this is the sha256 of the model file the backend
    was pointed at, if the manifest names one. Otherwise the fingerprint is
    the backend command itself, so two different backends never share a hash.
    """
    declared = backend.env.get("COMILLA_EVAL_MODEL_PATH")
    if declared:
        path = Path(declared)
        if not path.is_absolute():
            path = suite.path.parent / path
        if path.is_file():
            token_table = path.with_suffix(".txt")
            if path.suffix == ".safetensors" and token_table.is_file():
                joined = "\n".join(sha256_file(part) for part in (path, token_table))
                return hashlib.sha256(joined.encode()).hexdigest()
            return sha256_file(path)
        # MLX model arguments are prefixes: <prefix>.safetensors plus the
        # <prefix>.txt token table. Hash both, because either one changes the model.
        packed = [path.with_suffix(".safetensors"), path.with_suffix(".txt")]
        if all(part.is_file() for part in packed):
            joined = "\n".join(sha256_file(part) for part in packed)
            return hashlib.sha256(joined.encode()).hexdigest()
        return f"missing:{declared}"
    return "backend:" + backend.describe()


def _pair_error_rate(
    metric: str, reference: str, hypothesis: str, lang: str, version: str
) -> tuple[str, float, ErrorCounts]:
    """Score one pair under an error-rate metric, or the language default for observation metrics."""
    if metric in ERROR_RATE_METRICS:
        return error_rate_for_metric(metric, reference, hypothesis, lang, version)
    return error_rate(reference, hypothesis, lang, version)


def _silence_hallucination(
    results: list[ClipResult], metadata: dict[str, dict], lang: str, version: str
) -> tuple[float, dict]:
    """Fraction of explicit no-speech probes whose normalized hypothesis is non-empty."""
    probes: list[tuple[ClipResult, bool]] = []
    for result in results:
        row = metadata.get(result.clip_id, {})
        if row.get("silence_probe") is not True:
            continue
        if normalize(result.reference, lang, version).strip():
            raise BackendError(f"silence probe {result.clip_id} must have an empty reference")
        hallucinated = bool(normalize(result.hypothesis, lang, version).strip())
        probes.append((result, hallucinated))
    if not probes:
        raise BackendError("silence_hallucination_rate needs rows with 'silence_probe': true")
    hallucinations = sum(1 for _result, hallucinated in probes if hallucinated)
    value = hallucinations / len(probes)
    return value, {
        "silence_probes": len(probes),
        "silence_hallucinations": hallucinations,
    }


def _speaker_diversity(results: list[ClipResult], metadata: dict[str, dict]) -> tuple[float, dict]:
    """Top-speaker share, with distinct-speaker count recorded alongside it."""
    rows: list[dict] = []
    for result in results:
        row = metadata.get(result.clip_id, {})
        speaker = str(row.get("speaker", "")).strip()
        if not speaker:
            raise BackendError(f"speaker_diversity needs reference metadata 'speaker' for {result.clip_id}")
        rows.append(row)
    durations = [float(row.get("clip_seconds", 0.0) or 0.0) for row in rows]
    use_seconds = all(duration > 0 for duration in durations)
    totals: dict[str, float] = {}
    for row, duration in zip(rows, durations):
        speaker = str(row["speaker"])
        totals[speaker] = totals.get(speaker, 0.0) + (duration if use_seconds else 1.0)
    total = sum(totals.values())
    if total <= 0:
        raise BackendError("speaker_diversity has no clips to measure")
    top_share = max(totals.values()) / total
    return top_share, {
        "speaker_count": len(totals),
        "top_speaker_share": round(top_share, 6),
        "speaker_diversity_basis": "clip_seconds" if use_seconds else "clips",
    }


def _data_yield(results: list[ClipResult], metadata: dict[str, dict]) -> tuple[float, dict]:
    """Accepted clip hours divided by the hours of the unique source videos.

    The corpus-level value is the metric. ``data_yield_by_source`` keeps the same
    ratio separable by dataset source, which is the number collection schedules need.
    """
    accepted_seconds = 0.0
    sources: dict[str, float] = {}
    video_source: dict[str, str] = {}
    accepted_by_source: dict[str, float] = {}
    for result in results:
        row = metadata.get(result.clip_id, {})
        missing = [
            key
            for key in ("accepted", "clip_seconds", "source_video_id", "source_video_hours")
            if key not in row
        ]
        if missing:
            raise BackendError(f"data_yield reference row {result.clip_id} misses {', '.join(missing)}")
        dataset_source = str(row.get("source") or "unknown")
        video = str(row["source_video_id"])
        hours = float(row["source_video_hours"])
        if hours <= 0:
            raise BackendError(f"data_yield source_video_hours must be positive for {result.clip_id}")
        if video in sources and abs(sources[video] - hours) > 1e-9:
            raise BackendError(f"data_yield rows disagree on source_video_hours for {video}")
        if video in video_source and video_source[video] != dataset_source:
            raise BackendError(f"data_yield rows disagree on source for {video}")
        sources[video] = hours
        video_source[video] = dataset_source
        if bool(row["accepted"]):
            seconds = float(row["clip_seconds"])
            if seconds < 0:
                raise BackendError(f"data_yield clip_seconds must not be negative for {result.clip_id}")
            accepted_seconds += seconds
            accepted_by_source[dataset_source] = accepted_by_source.get(dataset_source, 0.0) + seconds
    source_hours = sum(sources.values())
    if source_hours <= 0:
        raise BackendError("data_yield has no source video hours")
    accepted_hours = accepted_seconds / 3600.0
    value = accepted_hours / source_hours
    videos_by_source: dict[str, list[str]] = {}
    for video, dataset_source in video_source.items():
        videos_by_source.setdefault(dataset_source, []).append(video)
    by_source = {}
    for dataset_source, videos in sorted(videos_by_source.items()):
        hours = sum(sources[video] for video in videos)
        accepted = accepted_by_source.get(dataset_source, 0.0) / 3600.0
        by_source[dataset_source] = {
            "accepted_hours": round(accepted, 6),
            "source_video_hours": round(hours, 6),
            "data_yield": round(accepted / hours, 6),
        }
    return value, {
        "accepted_hours": round(accepted_hours, 6),
        "source_video_hours": round(source_hours, 6),
        "source_video_count": len(sources),
        "data_yield_by_source": by_source,
    }


def _crop_agreement(
    results: list[ClipResult], metadata: dict[str, dict], lang: str, version: str
) -> tuple[float, dict]:
    """Mean hypothesis similarity between crop variants of the same source clip.

    Rows opt in with ``pair_id`` and ``crop_variant``. The metric is text-output
    agreement under the same backend, not a pixel measurement.
    """
    pairs: dict[str, list[tuple[str, ClipResult]]] = {}
    for result in results:
        row = metadata.get(result.clip_id, {})
        pair_id = str(row.get("pair_id", "")).strip()
        variant = str(row.get("crop_variant", "")).strip()
        if not pair_id or not variant:
            raise BackendError(f"crop_agreement needs 'pair_id' and 'crop_variant' for {result.clip_id}")
        pairs.setdefault(pair_id, []).append((variant, result))
    if not pairs:
        raise BackendError("crop_agreement needs at least one crop pair")
    similarities: list[float] = []
    comparisons = 0
    incomplete: list[str] = []
    for pair_id, variants in sorted(pairs.items()):
        if len({variant for variant, _result in variants}) < 2:
            incomplete.append(pair_id)
            continue
        ordered = sorted(variants)
        for left in range(len(ordered)):
            for right in range(left + 1, len(ordered)):
                similarities.append(
                    sequence_similarity(
                        ordered[left][1].hypothesis,
                        ordered[right][1].hypothesis,
                        lang,
                        version,
                    )
                )
                comparisons += 1
    if incomplete:
        raise BackendError("crop_agreement pairs need two crop variants: " + ", ".join(incomplete[:5]))
    if not similarities:
        raise BackendError("crop_agreement produced no variant comparisons")
    value = sum(similarities) / len(similarities)
    return value, {
        "crop_pairs": len(pairs),
        "crop_variant_comparisons": comparisons,
    }


def _memorisation_rate(
    results: list[ClipResult], metadata: dict[str, dict], lang: str, version: str
) -> tuple[float, dict]:
    """Share of memorisation probes whose normalized output exactly matches training text."""
    probes: list[tuple[ClipResult, int, bool]] = []
    for result in results:
        row = metadata.get(result.clip_id, {})
        if row.get("memorisation_probe") is not True:
            continue
        target_text = str(row.get("memorisation_reference", result.reference))
        reference = normalize(target_text, lang, version).strip()
        hypothesis = normalize(result.hypothesis, lang, version).strip()
        if not reference:
            raise BackendError(f"memorisation probe {result.clip_id} needs a non-empty target reference")
        probes.append(
            (
                result,
                longest_verbatim_units(target_text, result.hypothesis, lang, version),
                reference == hypothesis,
            )
        )
    if not probes:
        raise BackendError("memorisation_rate needs rows with 'memorisation_probe': true")
    exact = sum(1 for _result, _run, matched in probes if matched)
    runs = [run for _result, run, _matched in probes]
    return exact / len(probes), {
        "memorisation_probes": len(probes),
        "memorisation_exact_matches": exact,
        "memorisation_longest_verbatim_max": max(runs),
        "memorisation_longest_verbatim_mean": round(sum(runs) / len(runs), 6),
    }


def _silent_vs_audible(results: list[ClipResult], metadata: dict[str, dict]) -> dict:
    """Corpus error-rate split by explicit speech-mode metadata.

    Missing metadata stays visible as ``unknown`` rather than being guessed.
    """
    groups: dict[str, list[ClipResult]] = {"audible": [], "silent": [], "unknown": []}
    for result in results:
        row = metadata.get(result.clip_id, {})
        mode = str(row.get("speech_mode", "unknown")).strip().lower()
        if mode not in groups:
            raise BackendError(
                f"speech_mode for {result.clip_id} must be 'audible', 'silent' or absent, got {mode!r}"
            )
        groups[mode].append(result)
    split: dict[str, dict] = {}
    for mode, rows in groups.items():
        if not rows:
            continue
        counts = aggregate([result.counts for result in rows if result.counts.reference_units > 0])
        split[mode] = {
            "clips": len(rows),
            "reference_units": counts.reference_units,
            "error_rate": round(counts.rate, 6) if counts.reference_units else None,
        }
    return split


def _article4_reservations(results: list[ClipResult], metadata: dict[str, dict]) -> tuple[dict, list[str]]:
    """Count machine-readable rights-reservation metadata by source.

    ``rights_basis: "tdm-exception"`` is the only basis that depends on the EU
    Article 4 exception. Those rows are blocked unless the reservation status is
    explicitly ``not-reserved``. Licensed and statutory rows are recorded but
    not blocked because they do not rely on Article 4.
    """
    sources: dict[str, dict[str, int]] = {}
    blocked: list[str] = []
    valid = {"reserved", "not-reserved", "unknown"}
    for result in results:
        row = metadata.get(result.clip_id, {})
        source = str(row.get("source") or row.get("provenance_id") or "unknown")
        status = str(row.get("tdm_reservation", "unknown")).strip().lower() or "unknown"
        if status not in valid:
            raise BackendError(
                f"tdm_reservation for {result.clip_id} must be one of {sorted(valid)}, got {status!r}"
            )
        basis = str(row.get("rights_basis", "unknown")).strip().lower() or "unknown"
        bucket = sources.setdefault(
            source, {"reserved": 0, "not-reserved": 0, "unknown": 0, "rights_basis": {}}
        )
        bucket[status] += 1
        basis_counts = bucket["rights_basis"]
        basis_counts[basis] = basis_counts.get(basis, 0) + 1
        if basis in {"tdm-exception", "eu-tdm-exception"} and status != "not-reserved":
            blocked.append(f"{result.clip_id}: {source} relies on Article 4 but is {status}")
    return sources, blocked


def _label_quality_groups(
    results: list[ClipResult], metadata: dict[str, dict], suite_lang: str
) -> tuple[dict[str, float], dict[str, float]]:
    """Corpus WER grouped by caption kind and language for a label-quality suite."""
    by_kind: dict[str, list[ErrorCounts]] = {}
    by_language: dict[str, list[ErrorCounts]] = {}
    for result in results:
        row = metadata.get(result.clip_id, {})
        kind = str(row.get("caption_kind", "")).strip()
        if not kind:
            raise BackendError(f"label_quality needs reference metadata 'caption_kind' for {result.clip_id}")
        language = str(row.get("language") or suite_lang).strip() or suite_lang
        by_kind.setdefault(kind, []).append(result.counts)
        by_language.setdefault(language, []).append(result.counts)
    return (
        {kind: round(aggregate(counts).rate, 6) for kind, counts in sorted(by_kind.items())},
        {language: round(aggregate(counts).rate, 6) for language, counts in sorted(by_language.items())},
    )


def _speaker_summary(results: list[ClipResult], metadata: dict[str, dict]) -> dict:
    """Best-effort speaker counts for every suite, without making metadata mandatory."""
    rows = []
    for result in results:
        row = metadata.get(result.clip_id, {})
        if str(row.get("speaker", "")).strip():
            rows.append(row)
    if not rows:
        return {}
    durations = [float(row.get("clip_seconds", 0.0) or 0.0) for row in rows]
    use_seconds = all(duration > 0 for duration in durations)
    totals: dict[str, float] = {}
    for row, duration in zip(rows, durations):
        speaker = str(row["speaker"])
        totals[speaker] = totals.get(speaker, 0.0) + (duration if use_seconds else 1.0)
    total = sum(totals.values())
    if total <= 0:
        return {}
    return {
        "speaker_count": len(totals),
        "speaker_metadata_clips": len(rows),
        "top_speaker_share": round(max(totals.values()) / total, 6),
        "speaker_diversity_basis": "clip_seconds" if use_seconds else "clips",
    }


def score_suite(
    suite: Suite,
    *,
    results_path: Path,
    dry_run: bool = False,
    limit: int | None = None,
) -> RunResult:
    """Run one suite and append a score record to ``results_path``."""
    references = load_reference_rows(suite.references)
    reference_metadata = load_reference_metadata(suite.references)
    clips = find_clips(suite.clips_dir)
    if limit:
        clips = clips[:limit]

    missing = [c.stem for c in clips if c.stem not in references]
    if missing:
        raise BackendError(
            f"suite {suite.id!r}: {len(missing)} clip(s) have no reference row: "
            f"{', '.join(missing[:5])}"
        )

    version = suite.normalization or NORMALIZATION_VERSION
    base_metric = suite.metric or metric_name(suite.lang)

    results: list[ClipResult] = []
    failures: list[str] = []
    for clip in clips:
        clip_id = _clip_id(clip)
        try:
            hypothesis, latency, sidecar = run_backend(suite.backend, suite, clip)
        except BackendError as exc:
            failures.append(str(exc))
            continue
        pair_metric, value, counts = _pair_error_rate(
            base_metric, references[clip_id], hypothesis, suite.lang, version
        )
        results.append(
            ClipResult(
                clip_id=clip_id,
                path=clip,
                reference=references[clip_id],
                hypothesis=hypothesis,
                metric=pair_metric,
                value=value,
                counts=counts,
                latency_ms=latency,
                sidecar=sidecar,
            )
        )

    if not results:
        raise BackendError(
            f"suite {suite.id!r}: no clip produced a hypothesis. " + "; ".join(failures[:3])
        )

    scored = [r for r in results if r.counts.reference_units > 0]
    counts = aggregate([r.counts for r in scored]) if scored else aggregate([r.counts for r in results])
    value = counts.rate
    observation: dict = {}
    if base_metric == "silence_hallucination_rate":
        value, observation = _silence_hallucination(results, reference_metadata, suite.lang, version)
    elif base_metric == "speaker_diversity":
        value, observation = _speaker_diversity(results, reference_metadata)
    elif base_metric == "data_yield":
        value, observation = _data_yield(results, reference_metadata)
    elif base_metric == "crop_agreement":
        value, observation = _crop_agreement(results, reference_metadata, suite.lang, version)
    elif base_metric == "memorisation_rate":
        value, observation = _memorisation_rate(results, reference_metadata, suite.lang, version)

    # Parity mode: the suite also names a reference backend. The metric is the
    # error-rate difference between the candidate backend and the reference
    # one, so the gate asks "is the candidate as good as the reference".
    compare_counts: ErrorCounts | None = None
    compare_value: float | None = None
    compare_results: list[ClipResult] = []
    if suite.compare is not None:
        for clip in clips:
            clip_id = _clip_id(clip)
            try:
                hypothesis, latency, sidecar = run_backend(suite.compare, suite, clip)
            except BackendError as exc:
                failures.append(str(exc))
                continue
            _m, _v, counts_one = _pair_error_rate(
                base_metric, references[clip_id], hypothesis, suite.lang, version
            )
            compare_results.append(
                ClipResult(
                    clip_id=clip_id,
                    path=clip,
                    reference=references[clip_id],
                    hypothesis=hypothesis,
                    metric=base_metric,
                    value=counts_one.rate,
                    counts=counts_one,
                    latency_ms=latency,
                    sidecar=sidecar,
                )
            )
        if not compare_results:
            raise BackendError(
                f"suite {suite.id!r}: the comparison backend produced no hypothesis. "
                + "; ".join(failures[:3])
            )
        compare_scored = [r for r in compare_results if r.counts.reference_units > 0]
        compare_counts = aggregate(
            [r.counts for r in compare_scored] if compare_scored else [r.counts for r in compare_results]
        )
        compare_value = compare_counts.rate
        value = value - compare_value

        by_id = {r.clip_id: r for r in compare_results}
        for candidate in results:
            reference_clip = by_id.get(candidate.clip_id)
            if reference_clip is None:
                continue
            if reference_clip.hypothesis.strip() and not candidate.hypothesis.strip():
                failures.append(
                    f"{candidate.clip_id}: candidate hypothesis is empty where the "
                    "reference runtime produced text"
                )

    metric = f"{base_metric}_delta" if suite.compare is not None else base_metric

    threshold = None
    verdict = "informational"
    if suite.thresholds:
        key = f"max_{metric}"
        if key in suite.thresholds:
            threshold = suite.thresholds[key]
            verdict = "pass" if value <= threshold else "fail"
        elif f"min_{metric}" in suite.thresholds:
            threshold = suite.thresholds[f"min_{metric}"]
            verdict = "pass" if value >= threshold else "fail"

    silent_split = _silent_vs_audible(results, reference_metadata)
    reservations, reservation_blocked = _article4_reservations(results, reference_metadata)

    dhash = dataset_hash([r.path for r in results], suite.references)
    mhash = _model_hash(suite.backend, suite)
    command = _resolved_command(suite, suite.backend)
    compare_command = _resolved_command(suite, suite.compare) if suite.compare else ""

    record = {
        "suite_id": suite.id,
        "model_hash": mhash,
        "dataset_hash": dhash,
        "metric": metric,
        "value": round(value, 6),
        "ts": _now(),
        "command": command,
        "normalization": version,
        "suite_kind": suite.kind,
        "provenance": suite.provenance_status,
        "clips_scored": len(results),
        "clips_failed": len(failures),
        "reference_units": counts.reference_units,
        "substitutions": counts.substitutions,
        "deletions": counts.deletions,
        "insertions": counts.insertions,
        "threshold": threshold,
        "verdict": verdict,
        "dry_run": bool(dry_run),
    }
    record.update(_speaker_summary(results, reference_metadata))
    record.update(observation)
    record["silent_vs_audible"] = silent_split
    record["article4_reservations"] = reservations
    if base_metric == "label_quality":
        by_kind, by_language = _label_quality_groups(results, reference_metadata, suite.lang)
        record["label_quality_by_caption_kind"] = by_kind
        record["label_quality_by_language"] = by_language
    if suite.kind == "shipping-gate":
        for item in reservation_blocked:
            failures.append("Article 4(3) reservation check failed: " + item)
    latencies = [r.latency_ms for r in results if r.latency_ms > 0.0]
    if latencies:
        record["latency_ms_mean"] = round(sum(latencies) / len(latencies), 3)
        record["latency_ms_max"] = round(max(latencies), 3)
    encode_times = [r.sidecar.encode_ms for r in results if r.sidecar.encode_ms is not None]
    if encode_times:
        record["encode_ms_mean"] = round(sum(encode_times) / len(encode_times), 3)
        record["encode_ms_max"] = round(max(encode_times), 3)
    decode_times = [r.sidecar.decode_ms for r in results if r.sidecar.decode_ms is not None]
    if decode_times:
        record["decode_ms_mean"] = round(sum(decode_times) / len(decode_times), 3)
        record["decode_ms_max"] = round(max(decode_times), 3)
    window_means: dict[str, float] = {}
    for length in WINDOW_LENGTHS:
        samples = [
            r.sidecar.window_latency_ms[length]
            for r in results
            if r.sidecar.window_latency_ms and length in r.sidecar.window_latency_ms
        ]
        if samples:
            window_means[length] = round(sum(samples) / len(samples), 3)
    if window_means:
        record["window_latency_ms"] = window_means
    if compare_counts is not None:
        record["compare_command"] = compare_command
        record["compare_model_hash"] = _model_hash(suite.compare, suite)
        record["compare_value"] = round(compare_value or 0.0, 6)
        record["compare_reference_units"] = compare_counts.reference_units
        compare_windows: dict[str, float] = {}
        for length in WINDOW_LENGTHS:
            samples = [
                r.sidecar.window_latency_ms[length]
                for r in compare_results
                if r.sidecar.window_latency_ms and length in r.sidecar.window_latency_ms
            ]
            if samples:
                compare_windows[length] = round(sum(samples) / len(samples), 3)
        if compare_windows:
            record["compare_window_latency_ms"] = compare_windows
        agreements = []
        length_mismatches = []
        by_id = {r.clip_id: r for r in compare_results}
        for candidate in results:
            reference_clip = by_id.get(candidate.clip_id)
            if reference_clip is None:
                continue
            left, right = candidate.sidecar.argmax, reference_clip.sidecar.argmax
            if left is None or right is None:
                continue
            if len(left) != len(right):
                length_mismatches.append(candidate.clip_id)
                continue
            match = argmax_agreement(left, right)
            if match is not None:
                agreements.append(match)
        if length_mismatches:
            failures.append(
                "argmax length mismatch on " + ", ".join(length_mismatches)
            )
        if agreements:
            record["argmax_agreement"] = round(sum(agreements) / len(agreements), 6)
            record["argmax_clips"] = len(agreements)
        greedy_pairs = []
        for candidate in results:
            reference_clip = by_id.get(candidate.clip_id)
            if (
                reference_clip is None
                or candidate.sidecar.greedy_text is None
                or reference_clip.sidecar.greedy_text is None
                or candidate.counts.reference_units == 0
            ):
                continue
            greedy_pairs.append((candidate, reference_clip))
        if greedy_pairs:
            cand_g = aggregate(
                [
                    error_rate(c.reference, c.sidecar.greedy_text or "", suite.lang, version)[2]
                    for c, _ in greedy_pairs
                ]
            )
            ref_g = aggregate(
                [
                    error_rate(c.reference, r.sidecar.greedy_text or "", suite.lang, version)[2]
                    for c, r in greedy_pairs
                ]
            )
            record["greedy_wer"] = round(cand_g.rate, 6)
            record["compare_greedy_wer"] = round(ref_g.rate, 6)
            record["greedy_wer_delta"] = round(cand_g.rate - ref_g.rate, 6)

    if suite.thresholds:
        extra_fail = []
        if "min_argmax_agreement" in suite.thresholds:
            got = record.get("argmax_agreement")
            need = suite.thresholds["min_argmax_agreement"]
            record["argmax_agreement_threshold"] = need
            if got is None:
                extra_fail.append("argmax agreement was not reported")
            elif got < need:
                extra_fail.append(
                    f"argmax agreement {got:.4f} is below min_argmax_agreement {need:.4f}"
                )
        for item in extra_fail:
            failures.append(item)
            if verdict != "fail":
                verdict = "fail"
        latency_evaluated, latency_failures = _check_window_latency_thresholds(
            suite, record
        )
        if latency_evaluated:
            record["window_latency_thresholds"] = latency_evaluated
            if verdict == "informational" and not latency_failures:
                verdict = "pass"
        for item in latency_failures:
            failures.append(item)
            if verdict != "fail":
                verdict = "fail"
    if failures:
        verdict = "fail"
    record["verdict"] = verdict
    record["clips_failed"] = len(failures)

    if not dry_run:
        append_record(results_path, record)

    return RunResult(
        suite=suite,
        clips=results,
        metric=metric,
        value=value,
        counts=counts,
        model_hash=mhash,
        dataset_hash=dhash,
        command=command,
        normalization=version,
        verdict=verdict,
        threshold=threshold,
        failures=failures,
        record=record,
    )


def append_record(results_path: Path, record: dict) -> None:
    """Append one score record. Delegates to :mod:`comilla_eval.records`."""
    append_record_impl(results_path, record)


def read_records(results_path: Path) -> list[dict]:
    return read_records_impl(results_path)
