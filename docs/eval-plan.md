# Evaluation plan: the contract for every quality number

2026-12-23. This document is the eval contract that AGENTS.md rule 1 points at ("recognition quality claims come only from the eval harness path"). It says what a suite is, what a score means, what a gate is, and who is allowed to write a score. The harness itself lives in `eval/` and its own README is `eval/README.md`.

This plan does not re-decide the roadmap. It implements `docs/roadmap.md` M1.4, M3.5 and M3.6, and it does not contradict `docs/evaluation.md`, which stays the record of the earlier recognition checks on those older local builds.

## The one rule

**Nothing grades itself.** A quality number exists only as a score record written by the harness in `eval/run.py`. An agent may propose an experiment, change a model, change a suite, run the harness, and read the result. An agent may not write a score record by hand, edit `eval/results.jsonl`, or report a number that no harness run produced.

Three consequences that matter in practice:

- A claim without a record is not evidence. If you cannot point at a row in `eval/results.jsonl` with a matching `dataset_hash`, you do not have a quality number, you have an opinion.
- The harness decides the verdict. An agent cannot argue with a failing gate in the same breath. If the gate is wrong, the fix is a change to the suite manifest or to the harness code, with a migration note in this document and a row in `docs/decisions.md`. Changing a gate to make a failing run pass is user-gated under `docs/autonomy-policy.md`.
- The harness scores the shipped artifact. Backends run as separate processes, so the thing being scored is the binary, not a Python re-implementation of it. That is the same discipline as AGENTS.md rule 4.

## Suite types

Four kinds of suite, distinguished by what a passing run is allowed to mean.

| Kind | Purpose | May gate a shipping artifact? | Provenance allowed |
| --- | --- | --- | --- |
| `app-smoke` | The app and the harness still work together. Plumbing, not quality. | No | anything, including synthetic |
| `research-reference` | Quality information from research-only material. | Never | `research-only` or `accepted` |
| `runtime-parity` | Two runtimes of the same model over the same clips, compared. | Gates a runtime switch (M1.4) | `research-only` or `accepted` |
| `shipping-gate` | Quality of a shipping artifact on accepted-provenance data. | Yes, and only this | `accepted` only |

The loader enforces the last column. A `shipping-gate` suite whose provenance is not `accepted` is refused before anything runs. That is AGENTS.md rule 2 applied mechanically rather than by memory: research-only data never reaches a gate that decides whether something ships.

`app-smoke` scores are never quality claims. The fixture suite uses a fixture backend and a `dry_run` flag precisely so nobody can quote a fixture score as a recognition result.

## Metrics

**WER** (word error rate) is the primary metric for English and other alphabetic languages: substitutions, deletions and insertions over reference words, aggregated corpus-level (total errors over total reference units, so short clips cannot inflate the number). **CER** (character error rate) is the primary metric for spaceless scripts, where words are not separable. The harness picks by language and a manifest may override it.

**Delta** metrics appear in parity suites: `wer_delta` is the candidate runtime's error rate minus the reference runtime's, over the same clips and the same references. This is the shape of the M1.4 gate.

Aggregation is corpus-level, not mean-of-clips. A mean over clips lets a two-word clip count as much as a forty-word clip and makes a suite's number depend on which clips were chosen.

The S8 observability metrics are diagnostics. A fixture run proves that the harness computes them; it is never a recognition-quality claim.

| Metric | Definition | Required reference metadata |
| --- | --- | --- |
| `per` | Corpus phoneme error rate over whitespace-separated phoneme units. The harness does not infer phonemes from orthographic text, so a suite using this metric must store phoneme sequences as its references. | none beyond the phoneme reference text |
| `label_quality` | Corpus word error rate between a trusted reference and the teacher or bootstrap text emitted by the backend. The record also carries `label_quality_by_caption_kind` and `label_quality_by_language`. | `caption_kind`; `language` is optional and defaults to the suite language |
| `data_yield` | Accepted clip hours divided by hours of the unique source videos. The record also carries `data_yield_by_source`. | `accepted`, `clip_seconds`, `source_video_id`, `source_video_hours`, `source` |
| `speaker_diversity` | Top-speaker share. Clip seconds are used when every row has positive `clip_seconds`; otherwise clips are counted. The record also carries the distinct `speaker_count`. Lower is better. | `speaker`; `clip_seconds` is optional |
| `silence_hallucination_rate` | Share of explicit no-speech probes whose normalized hypothesis is non-empty. Probe rows must have empty references. | `silence_probe: true` |
| `crop_agreement` | Mean token-level similarity between hypotheses for crop variants that share a `pair_id`. | `pair_id`, `crop_variant` |
| `memorisation_rate` | Share of memorisation probes whose normalized hypothesis exactly matches the target training text. The record also carries exact-match count and longest-verbatim statistics. | `memorisation_probe: true`; `memorisation_reference` is optional and defaults to the row reference |

Every run also records `silent_vs_audible` and `article4_reservations`. `silent_vs_audible` is the corpus error-rate split by explicit `speech_mode` metadata, with missing metadata kept as `unknown`. `article4_reservations` counts `tdm_reservation` and `rights_basis` values by source. Rows whose basis is `tdm-exception` or `eu-tdm-exception` fail a shipping-gate run unless the reservation is explicitly `not-reserved`. Licensed and statutory rows are recorded without being blocked because they do not rely on the EU Article 4 exception. This is metadata wiring for review, not a legal decision by the harness.

When speaker metadata exists, every record also carries a best-effort `speaker_count`, `speaker_metadata_clips`, `top_speaker_share` and `speaker_diversity_basis`. Rows written before 2026-12-30 do not have these optional fields.

### Normalization is versioned

Text normalization changes every historical number, so it is isolated in one module (`eval/comilla_eval/normalization.py`) behind an explicit version constant.

- The current version is `v1`: Unicode NFC, lowercase, typographic apostrophes folded to ASCII, punctuation removed except the apostrophe, whitespace collapsed.
- A new normalization version is a new function. Old versions are never edited, so a historical score stays reproducible forever.
- Every score record stores the `normalization` version that produced it.
- Changing the default version requires a migration note in this document and a row in `docs/decisions.md`. The note says whether records across the two versions may be compared.
- Without a migration note, records from different versions are not comparable and must not be plotted on the same curve.

`v1` matches the normalization used by the stormhacks reference bench, so numbers from that work line up with ours.

### What every score records

Each score record carries the identity of everything that could change the number:

| Field | Why |
| --- | --- |
| `suite_id` | which manifest ran |
| `model_hash` | SHA-256 of the model file the backend was pointed at |
| `dataset_hash` | fingerprint of every clip byte plus the references file |
| `metric` | the metric id, such as `wer`, `cer`, `per` or `wer_delta` |
| `value` | the number |
| `ts` | UTC timestamp |
| `command` | the exact backend invocation |
| `normalization` | the normalization version |
| `suite_kind`, `provenance` | what the number is allowed to mean |
| `threshold`, `verdict` | the gate and how it came out |

A number without a model hash and a dataset hash cannot be reproduced or invalidated later, so it is not a score.

## Gates

A gate is a threshold in a suite manifest plus a verdict the harness prints. Thresholds live in the manifest, not in the code, so changing one is a visible diff with a migration note.

Gate definitions that exist today:

### M1.4: ONNX vs MLX parity

The gate asks whether the portable runtime is as accurate as the reference runtime on the same clips. It is a `runtime-parity` suite (`eval/suites/onnx-mlx-parity.json`): the candidate backend is the ONNX-int8 path, the `compare` backend is the MLX reference, and the metric is `wer_delta`.

Gate bounds for M1.4, as recorded in the roadmap:

| Check | Bound | Where it is measured |
| --- | --- | --- |
| WER delta, ONNX-int8 vs MLX | not worse than the reference by more than 1.0 point | harness `wer_delta`, threshold `max_wer_delta` |
| Mean per-clip argmax-frame agreement vs MLX | at least 0.95 | backend reports frame-level agreement; the harness records it as an extra column when M1.2 lands |
| Latency per window at T=37/73/151 (macOS MLX encode) | 552 / 884 / 997 ms | `compare_window_latency_ms`; harness thresholds `max_compare_window_latency_ms_<T>` |
| No clip empty where the reference is not | hard failure | backend reports it |

Wired 2026-12-22: the candidate is `eval/backends/onnx.py` → compiled `decode --eval` (ONNX-int8 CTC beam); the compare backend is `eval/backends/mlx.py` → compiled `lipread --eval` (MLX hybrid). Both consume the same `.gray` mouth crops. Argmax agreement and window latency come from a `COMILLA_EVAL` JSON sidecar on stderr. The harness scores those compiled binaries, not a Python model (AGENTS.md rule 4).
Updated 2026-12-22: the ONNX candidate is `--mode hybrid` (`decoder_step.onnx` + CTC prefix, the `Engine/main.cpp` weights). CTC-only beam stays available via `COMILLA_EVAL_DECODE_MODE=beam`. The sidecar may include `decode_ms` for the hybrid loop; encoder window times at T=37/73/151 are unchanged.

Latency budget, closed 2026-12-22. This is a macOS MLX encode-window budget. The harness records mean `compare_window_latency_ms` per T (not a per-window maximum), so the bound is `ceil(recorded mean × 1.5)`. T=37/73 come from the GRID row `eval/results.jsonl` ts `2026-12-22T13:37:59Z` (`compare_window_latency_ms` 367.695 / 589.025 ms). T=151 comes from the two-clip hybrid row ts `2026-12-22T13:14:12Z` (`compare_window_latency_ms` 664.6 ms) because GRID clips never reached T=151. Ceilings: 552 / 884 / 997 ms.

Decode tiers (M1.1 mapping, macOS MLX path):

| Tier | Where it runs | Bound |
| --- | --- | --- |
| Draft greedy CTC | client, latency-critical | the encode-window bound above. The MLX sidecar times encode (`encodeMs` / `window_latency_ms`), not greedy decode. M1.1 records CTC decode as nearly free on top of the encoder session. |
| Hybrid final, beam≈8 | client | the same encode-window bound. The MLX sidecar does not report `decode_ms`. Recorded `decode_ms` (GRID mean 848.888 / max 2327.2; two-clip hybrid mean 3046.35 / max 4150.7) is the ONNX hybrid loop and is deferred with ORT bounds to M2.5. |
| Beam=40 | server-side only | no client bound. M1.1: upstream beam=40 needs int8 before it can be a client default; until then it stays off-device. |

ONNX/ORT has no macOS latency obligation. Portable-runtime bounds wait on Windows/Linux bring-up (M2.5). The ORT EP spike (decisions.md, 2026-12-22) measured best-correct ORT still ~2.7-3.6x slower than MLX on encode; that is why this budget is MLX-only.

These numbers are now wired into the manifests as opt-in latency thresholds (2026-12-22). `compare_window_latency_ms` is unambiguously the compare backend's sidecar field, and in both parity suites the compare backend is `eval/backends/mlx.py` (`lipread --eval`, MLX), so the bound lands on the MLX side it was derived from. `onnx-mlx-parity` carries all three bounds; `vsr-eval-grid` carries T=37/73 only because its clips never reach T=151 and a declared bound on an unreported window length fails the run. The bounds are machine-specific (measured on this Mac's MLX path); a run on different hardware can fail them, which is the intended signal, not noise to route around.

Thresholds in `eval/suites/onnx-mlx-parity.json`, kept from this table: `max_wer_delta` 0.01 (one WER point), `min_argmax_agreement` 0.95 (the INT8-vs-PyTorch speech-clip bound in `ops/onnx/regress.py`), and the three `max_compare_window_latency_ms_<T>` bounds above. Changing any of them needs a migration note. The candidate-side `max_window_latency_ms_<T>` keys exist for the same check on `window_latency_ms`; no manifest sets them yet (ORT bounds wait on M2.5).

### M3.5: permissive shipping gate

The gate asks whether a shipping artifact is good enough on held-out data that is itself clean enough to ship with. It is the one `shipping-gate` suite (`eval/suites/shipping-permissive-v1.json`).

- The clips come only from accepted-provenance material: the M3.1/M3.2 corpus outputs and user-captured pairs. The loader refuses the suite otherwise.
- Research-only reference suites stay isolated. They produce informational records. They never gate.
- `tools/vsr_data/dataset_manifest.py` generates its clips and references from the held-out split: manual-caption or manual-transcript references only, no bootstrap-only sources, and at least 50 clips from 10 speakers. Below that the suite has no clips and a run fails without a record.
- The threshold is a placeholder until M3.5 sets it from a measured baseline. It is not a number to trust yet, and changing it needs a migration note here.

The suite is populated as of 2026-12-30. Dataset manifest schema 2, dataset version `53aadb21f89ed437`, produced 50 held-out clips from 25 speakers. The eligible top-speaker share is 0.065464. Every row comes from YouTube-Commons, has uploader-provided subtitles (`caption_kind` `subs`) and is marked audible. Uploader subtitles are the manual-reference signal here; they are not independently corrected transcripts.

Schema 2 reserves the whole speaker group of every manual-reference clip for the test split before hash-based splitting. This keeps the shipping gate speaker-disjoint from training rows in the same manifest. The 50 rows in the current set are the only rows in those speaker groups, so the reservation did not remove additional training clips.

Each generated reference carries `source`, `rights_basis`, `tdm_reservation`, `clip_seconds` and `source_video_id`. The current rows have `rights_basis` `licence` and `tdm_reservation` `reserved`. The reservation records YouTube's machine-readable bulk-access restrictions. It does not block these rows because the use basis is the CC BY licence chain rather than the Article 4 exception. A row relying on `tdm-exception` with the same reservation would fail the shipping gate.

### M3.6: permissive checkpoint against the research baseline

M3.6 is a comparison, not a gate on its own: the permissive checkpoint scored on the M3.5 suite against the research-only baseline scored on the research-reference suite. The comparison is documented honestly, including the direction of the gap. The permissive stack will be worse for a long time, because the volume of accepted data is the constraint, and the number that shows that is the point of running it. A permissive model that looks close to the research baseline is a signal to check the data, not to relax the gate.

The research baseline is now a harness number. On 2026-12-30 `research-reference-en-heldout` scored the app's current English MLX checkpoint at 37.3607% corpus WER over the same 50 clips: 564 substitutions, 208 deletions and 66 insertions over 2,243 reference words. The row is informational because the checkpoint is research-only. Its dataset hash is `7cd682fa9330d89c3eb070e72d82af7808e27df8aec1ac46f5fa84c148f20a80`; its model pack hash is `b08bd28432d96f6967ae2c5566cb46a6e6367153abd0206b196c4f789f553a82`.

### Iteration cap

Per `docs/autonomy-policy.md`: at most 5 iterations per gate failure, every iteration scored by the harness and logged. The same gate failing after the cap, or two consecutive infrastructure failures of the same kind, is escalated rather than iterated further.

## The boundary between agents and the harness

The harness is runnable by agents, deliberately. The restriction is on writing scores, not on running them.

| Agents may | Agents may not |
| --- | --- |
| Propose an experiment or a model change | Write, edit or delete a row in `eval/results.jsonl` |
| Run the harness and read the verdict | Compute a score outside the harness and present it as a quality number |
| Add or change a suite manifest, with a migration note for a threshold change | Change a threshold or a suite to make a failing run pass without user sign-off |
| Add clips and references, with the provenance row written first | Add a clip whose provenance row does not exist |
| Report a failing gate as a failing gate | Downgrade a research-only suite to make a gate pass |

`eval/comilla_eval/records.py` is the only writer of score records in the repository. `eval/results.jsonl` is append-only: a run appends a row, it never rewrites one.

## Provenance and evaluation material

Every corpus, checkpoint or evaluation asset that enters an evaluation suite is registered in `docs/provenance-register.md` before it is used, with its license text and the retrieval date. A source without a row does not exist for this project.

The rule the harness enforces mechanically:

- a `shipping-gate` suite requires provenance `accepted`.

Two more rules hold by policy, not by code:

- `research-only` material belongs in `research-reference` and `runtime-parity` suites, never in a `shipping-gate` one;
- `candidate` material may be used in experiments, but a suite built on it is not a gate.

The fixtures under `eval/fixtures/` are generated locally from FFmpeg's built-in patterns, so they are `accepted` and need no external license. They carry no speech and no lip motion, and their reference transcripts are stand-in labels. A passing fixture run proves the harness computes a number, not that recognition works.

## Migration notes

A migration note is required whenever a change would make two numbers incomparable: a new normalization version, a changed threshold in a manifest, a changed metric definition, or a change to the clips or references of an existing suite.

The note goes here, in this section, with the date, what changed, which records are affected, and whether old and new numbers may be compared. It also goes to `docs/decisions.md`. Existing records are never edited to match a new definition.

- 2026-12-23: the harness and the normalization version `v1` landed together, before any quality number existed.
- 2026-12-22 (M1.4 wiring): command backends may emit a `COMILLA_EVAL` sidecar; `.gray` crops are accepted as clips; a reference row with empty `text` is kept out of corpus WER (latency/argmax probe) so insertions on unlabeled clips cannot inflate the number. Records from before this date have no `argmax_agreement` column and are not comparable on that check. `v1` text numbers are still comparable.
- 2026-12-22 (labeled GRID set): new suite `vsr-eval-grid` (kind `runtime-parity`, provenance `accepted`). Same backends and thresholds as `onnx-mlx-parity`. Different clips, so its `dataset_hash` is not comparable with the two-clip smoke rows. Thresholds unchanged.
- 2026-12-22 (M1.4 latency budget): the latency row of the M1.4 table now has concrete macOS MLX encode-window bounds (552 / 884 / 997 ms at T=37/73/151), derived as `ceil(recorded mean × 1.5)` from `compare_window_latency_ms`. Existing records remain comparable on that field. ONNX/ORT bounds are not set here.
- 2026-12-22 (latency thresholds wired): the budget above is now enforced. Suite manifests gained opt-in `max_(compare_)?window_latency_ms[_<T>]` threshold keys that fail the run when the recorded mean window latency exceeds the bound; `onnx-mlx-parity` sets all three MLX bounds and `vsr-eval-grid` sets T=37/73. Old records carry the same `compare_window_latency_ms` means, so they can be checked against the bounds after the fact, but no old row was pass/fail on latency and none is retroactively. Records also gain a `window_latency_thresholds` column with the observed means when a bound is declared.
- 2026-12-22 (M3.5 generator): `shipping-permissive-v1` now takes generated `.gray` centre crops, and its backend is `lipread --eval <model> <clip>` (the earlier `--model` form was not a flag the helper accepts). No record existed for this suite, so nothing becomes incomparable. Threshold unchanged.
- 2026-12-30 (S8 observability): `per`, `label_quality`, `data_yield`, `speaker_diversity`, `silence_hallucination_rate`, `crop_agreement` and `memorisation_rate` were added with fixture suites. Records may now carry `silent_vs_audible`, `article4_reservations`, per-source yield, caption-kind and language label-quality breakdowns, speaker summaries, crop-pair counts and memorisation statistics. Existing WER, CER and delta metric definitions are unchanged, and old rows remain comparable on those fields. Rows before this change lack the new optional columns.
- 2026-12-30 (dataset manifest schema 2): manual-reference speaker groups are force-reserved into the test split before hash-based splitting, and generated references carry rights-reservation metadata. Schema 1 and schema 2 manifests are not interchangeable as dataset versions. No shipping-gate score existed before the suite was populated, so no shipping result is affected. MLX model-pack hashes now include the `.txt` token table when it is resolvable; this makes future hashes more specific without changing recognition scoring.

## How this connects to the rest of the repository

- `docs/evaluation.md` keeps the record of the earlier recognition checks on older local builds. It is not a harness result and does not carry a model hash. New work reports through `eval/results.jsonl`.
- `docs/roadmap.md` M1.4, M3.5 and M3.6 name the gates this plan defines.
- `docs/provenance-register.md` decides what may be scored at all.
- `docs/autonomy-policy.md` governs who may change a gate.
- `eval/README.md` is the harness operator's guide: commands, manifest format, record format.

## Open items

1. The threshold in `shipping-permissive-v1` is a placeholder. M3.5 sets it from a measured baseline on accepted data.
2. The labeled GRID set landed 2026-12-22 (`eval/datasets/vsr-eval-grid/`, 40 clips, speakers 1/2/4/29, `dataset_hash` `a23c6632cdc94cbf80df9f20b44a15b4d019e00826160ff52bdd5d894fcfb6ae`). The original two-clip `onnx-mlx-parity` suite is unchanged. LRS3 is still not fetched (research-only, large).
3. The M3.5 held-out set is populated with 50 clips from 25 speakers. It still has no shipping verdict because there is no permissive candidate checkpoint to score.
4. The harness scores text. If a future suite needs audio scoring, that is a separate metric with its own version.
