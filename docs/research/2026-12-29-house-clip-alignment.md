# House floor clip-level CREC alignment

2026-12-29. Machine-readable aggregate: [2026-12-29-house-clip-gate.json](artifacts/2026-12-29-house-clip-gate.json). Implementation: `tools/vsr_data/house_clip_gate.py`, with fixtures in `Tests/test_house_clip_gate.py`.

## Question

S10 asked whether GovInfo Congressional Record text can be paired with the correct House floor video span at clip granularity. The gate is adversarial: if the error is large enough to mispair speech and video, the source is rejected regardless of hour count.

## Method

The measurement used the four already harvested five-minute windows from 2026-11-12, 2026-11-19, 2026-12-02 and 2026-12-03. For each window the gate grouped contiguous Clerk caption cues into candidate spans of 5 to 14 seconds, transcribed the window with Parakeet word timestamps, and then checked three alignments: caption words into CREC, caption words into the observed audio, and the matched CREC words directly against the matched ASR words.

A span passed only when the three text alignments were strong, the CREC match was compact rather than spread across inserted or repeated text, the direct CREC-to-ASR coverage was at least 0.70, and the local time residual was small. Live caption timestamps are display timing, so the gate first removed each window's median caption-display lag, measured at 0.380 to 0.906 seconds. It rejected a local midpoint residual above 1 second or a duration mismatch above 2.5 seconds. The measured residual is therefore the error left after a cutter calibrates the systematic caption lag, not the error of trusting the VTT blindly.

The audio and video elementary streams start on the same fMP4 session timestamp in three windows and differ by 0.016 seconds in the fourth. That is the container-level lip-sync check: the audio transcription and the frames being compared are on the same capture clock.

## Aggregate result

Across the four windows there were 94 candidate spans and 1,197.5 candidate seconds. Sixty spans passed, covering 764.6 seconds, or 63.8% of the sampled caption time. Median text coverage was 0.944 for caption-to-CREC, 0.947 for caption-to-ASR and 0.883 for direct CREC-to-ASR.

For accepted spans the midpoint residual after caption-lag calibration had median 0.135 seconds, p90 0.399 seconds and p99 0.489 seconds. The largest accepted residual was 0.784 seconds, but that case touched the edge of the harvested five-minute window and was truncated by the measurement boundary. Excluding edge-truncated spans, the largest accepted residual was 0.489 seconds. That is small relative to the 5 to 14 second clip length.

Raw caption boundaries tell a different story. Even for accepted spans, their worst start or end mismatch against word-level audio had median 0.772 seconds, p90 1.464 seconds and maximum 1.761 seconds. This is mostly systematic live-caption display lag plus within-cue timing error. Bare caption timestamps are therefore not a safe cutter. They can still locate the right neighbourhood, but production clipping has to use word-level alignment for the final boundary.

| Day | Accepted spans | Accepted seconds in sample | Second fraction | Interior max residual (s) | Raw boundary max (s) | One-face fraction | Aligned and one-face seconds in sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2026-11-12 | 13/23 | 170.1/300.0 | 0.567 | 0.383 | 0.769 | 0.618 | 105.1 |
| 2026-11-19 | 14/24 | 176.9/300.0 | 0.590 | 0.303 | 1.173 | 0.650 | 115.0 |
| 2026-12-02 | 20/24 | 250.2/300.0 | 0.834 | 0.489 | 1.761 | 0.686 | 171.6 |
| 2026-12-03 | 13/23 | 167.5/297.5 | 0.563 | 0.464 | 1.555 | 0.408 | 68.4 |

The last column multiplies accepted aligned seconds by the already measured one-face fraction in the same sample. It is a rough sample-level combination, not a session-hour extrapolation. The windows were chosen because they were dense in captions, so these fractions cannot be multiplied by whole session lengths without measuring caption density across the session.

## Hand check

Accepted and rejected spans were inspected manually across the four days, comparing the caption span, the matched CREC text and the ASR-heard words. Frame montages for accepted spans in 2026-11-12 and 2026-12-02 were also inspected. They show the speaking Member at the rostrum with changing mouth positions during the aligned audio, and the on-camera district or speaker context matched the speech content. No frame, clip or transcription example is committed.

The accepted rows were real pairs: the same speech appeared in CREC and in the audio at the caption-implied part of the video, with differences consistent with Record editing, caption spelling, names and ASR mistakes. Rejected rows were concentrated in speaker or section transitions, procedural text absent from CREC, repeated procedural wording, spans crossing an insertion in the Record, and a small number of large time misplacements. Those rows are exactly the rows a training cutter should discard.

The measured lower-bound yield is conservative. Some rejected rows fail because the fixed 14-second candidate boundary cuts through a sentence or a CREC section boundary, not because the source is globally misaligned. A turn-aware cutter could recover part of that loss, but it does not need to for the gate decision.

## Verdict

The technical alignment gate passes **conditionally**. House floor speech can be paired to CREC at clip granularity when the pipeline uses the measured day-specific caption offset, verifies the triangular caption/CREC/ASR match, rejects compactness and coverage failures, and cuts at word-level aligned boundaries. In the accepted subset, the largest interior midpoint error observed while keeping audio, video and text paired was 0.489 seconds.

The gate does not pass for a naive pipeline. Bare CREC interpolation can mispair text by minutes because of unspoken insertions and repeated procedural text, and bare caption timestamps have boundary errors up to about 1.8 seconds even on otherwise valid spans. Both are rejected as production methods.

This result does not accept the source legally or operationally. The register row remains a training-only candidate with written clarification required. Before any training use, the Clerk response or an explicit owner risk decision must be recorded, and the training manifest must apply the measured filters. The standing prohibitions also remain: no redistribution of House video, audio, frames, crops, aligned clips or reconstruction manifests; no House material as public examples or evaluation assets; no partisan campaign, advertising or commercially sponsored broadcast use.
