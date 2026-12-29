# GRID modality preprocessing and dataset rank

2026-12-28. Written after the owner withdrew the dataset-release goal, directed that GRID be used for model training, and asked what in GRID is audio-only, video-only or mixed. The House floor was first closed and then reclassified later the same day as a training-only candidate.

## Scope correction

The dataset-release goal is closed. The docs and paper will list which datasets were used, with provenance and attribution, but the project will not ship a redistributable media corpus, a licence-partitioned corpus, or a reconstruction package.

The House floor is a training-only candidate. The S10 measurement may finish its clip-level alignment check, but House media is never redistributed or used as a public example, and no House clip enters training unless the alignment gate passes.

Licence update, 2026-12-29: Casa Rosada no longer counts as accepted training data because its YouTube video licence scope is unproven. Palazzo Chigi, EU-owned EC Audiovisual files and exclusively VOA-produced material remain usable only under their per-item or per-file conditions. DVIDS is the next English statutory measurement because its commercial-use language is favorable, subject to per-asset screening, the non-endorsement disclaimer and caption confirmation. See [the licence-resolution note](2026-12-29-licence-resolution.md).

GRID is accepted training data under the CC BY 4.0 reading already recorded in [the provenance register](../provenance-register.md). Attribution must travel with weights trained on it. This does not make GRID sufficient for a shipping-quality open-vocabulary model. It makes GRID the controlled training bed for architecture, modality and performance work.

## What GRID actually contains

GRID has no naturally audio-only or video-only partition. Every usable clip is a synchronized audiovisual recording of a prompted sentence, with a fixed transcript and word alignments. Asking which original clips are audio-only, video-only or mixed therefore has a simple answer: all accepted clips are mixed at the source.

The useful distinction is not corpus provenance. It is training presentation:

| Presentation | What the trainer consumes | Role here |
|---|---|---|
| `video` | Mouth frames and transcript | The lip-reading recognizer input. This is the shipping-model training view. |
| `audio` | Waveform and transcript | Teacher generation, an ASR baseline, and a control arm. Never an inference input for the shipping VSR model. |
| `audiovisual` | Waveform, mouth frames and transcript | A research pair for cross-modal measurements and any future AVSR robustness spike. Not a shipping input while the deliverable is VSR. |

A second distinction is stream integrity. A source clip can be unusable for one presentation because preparation lost or corrupted that stream. The preprocessing records this as `source_modality`: `audiovisual` when both streams pass integrity checks, `video-only` when only video passes, `audio-only` when only audio passes, and `unusable` when neither does. This is a technical classification after preparation, not a claim that GRID contained different kinds of recordings.

## Implemented contract

`ops/vsr_train/grid_prepare.py` now writes a `modality` object into every new GRID index row. It records video frame count, blank-frame fraction, alignment bounds, audio RMS, active fraction, clipping and the number of real audio samples before zero padding.

`ops/vsr_train/grid_modality.py` scans a prepared tree and writes:

- `modality/index.jsonl`: one enriched row per source clip.
- `modality/report.json`: counts by split, source modality and view.
- `modality/views/video.jsonl`: recognizer-training rows.
- `modality/views/audio.jsonl`: teacher, baseline and control rows.
- `modality/views/audiovisual.jsonl`: paired research rows.

The manifests reference the existing `video.npy` and `audio.npy` rows. They do not copy media. Because there is no dataset release, these files are training infrastructure, not release artifacts.

The thresholds are integrity gates, not quality claims: at least 70 video frames, word alignment inside the clip, no more than 20% blank frames, audio RMS at or above -55 dBFS, at least 5% active samples at -45 dBFS, and no more than 1% clipped samples. They exist so a silent waveform or a broken crop cannot silently change the training mixture.

## First scan

The first scan ran on the existing prepared tree at `/Volumes/Sandisk/agents/tmp/comilla-grid/lowlabel/data` on 2026-12-28. It covered 3,400 clips: 3,000 train, 200 seen-speaker held-out and 200 unseen-speaker held-out. Every clip passed both stream-integrity gates, so the source-modality count is 3,400 `audiovisual` and each view manifest has 3,400 rows. No naturally unimodal source partition appeared, as expected from the corpus design. The tree predates the new `audio_samples` field, so the scanner measured the stored waveforms including zero padding. That makes the audio activity test conservative rather than optimistic: a clip that passes with padding would also pass with only its real samples counted. A refreshed preparation will record exact sample counts.

## How the views are used

The shipping VSR recipe trains on `video`. The audio teacher uses `audio` offline through `ops/vsr_train/grid_teacher.py`. The audio-only baseline is a control that tells us whether a score is measuring lips or the much easier acoustic signal. The no-video or shuffled-frame control remains mandatory for the opposite failure: scoring from the closed GRID template rather than either sensory stream.

The `audiovisual` view is not part of the default training recipe. It is kept because the current literature does not support a blanket rejection of mixed-modality training. It supports a narrower decision: do not use modality dropout as a small-data supervised quality lever, but do not close mixed-modal pretraining as a research direction.

## Evidence that changed the modality decision

Makino et al. 2019 remains the warning against naive supervised joint training. On YTDEV18, video-only from scratch is 48.5% WER, an audiovisual model evaluated video-only collapses to 98.8% without dropout, and audio dropout recovers to 50.3%, which is parity rather than an improvement.

u-HuBERT complicates the earlier conclusion. Hsu and Shi 2022 report that mixed-modal self-supervised pretraining with modality dropout can produce one model that handles audio-visual, audio and visual input. With LRS3, VoxCeleb2 English and additional TED-LIUM audio in pretraining, the audiovisual fine-tuned model reaches 27.2% visual WER on LRS3, better than the 28.6% reported for the modality-specific AV-HuBERT visual model in the same table. This is not clean evidence that dropout alone improves video-only quality, because extra unimodal audio data and pretraining scale are confounded. It is evidence that mixed-modal pretraining can help the video branch under some regimes.

Chang et al. 2023 is about the asymmetric AVSR deployment problem, where audio is indispensable and video may be missing. It shows that Conformer concatenation architectures can become robust to missing video with dropout, while concatenated-convolution fusion can fail badly. Cascades are robust across more settings. This matters only if an AVSR arm is attempted; it is not evidence that video-only recognition improves.

mWhisper-Flamingo 2025 is a multilingual late-fusion result. Training with 50% audiovisual and 50% visual-only decoder presentations improved noisy multilingual AVSR over training audiovisual-only. It does not measure whether the visual branch alone became better than a dedicated VSR model, and its setting is a Whisper decoder with gated cross-attention rather than our Conformer CTC recipe.

The working conclusion is unchanged for the next run but narrower than before: train the shipping recognizer video-only, use audio as a teacher and control, and treat mixed-modal pretraining as a later measured spike rather than a settled dead end.

## Where GRID ranks among the data we have

A single ranking would be false precision because the sources do different jobs. This ranking is for the current English base-model loop.

| Rank | Source | Best use | Why it ranks there | Main limit |
|---:|---|---|---|---|
| 1 | GRID | Controlled model training, modality arms, architecture A/B, performance measurement | Synchronized audio and video, manual fixed prompts, word alignments, clean licence reading, already prepared end to end | 51-word closed grammar, about 27.5 usable hours, no open-vocabulary evidence |
| 2 | US House floor, training-only candidate | Possible open-vocabulary English scale | Statutory public-domain recording, human CREC text, tight rostrum video, measured one-face yield 41-69% | Clip-level alignment unproven, narrow formal domain, no media redistribution, use-rights reading still being clarified |
| 3 | Existing English YouTube-Commons harvest | Open-vocabulary English training on real talking heads | Largest validated English open-vocabulary data currently on hand | YouTube acceptability unresolved, caption noise, measured ceiling below the roughly 400-hour need |
| 4 | Consented silent recording pilot | Product-domain training and evaluation | Only source that directly covers silent mouthing with clean consent | No scale yet |
| 5 | AMI Meeting Corpus | Natural English conversational video with manual transcripts | CC BY 4.0 and multi-party speech | Low-resolution faces, speaking-face filtering needed, effective hours unmeasured |
| 6 | DVIDS | Candidate English statutory source | Generally uncopyrightable US Government visual information, commercial use expressly authorised, timed captions exposed by the API | Per-asset third-party screening, non-endorsement disclaimer, caption licence ambiguity, talking-head hours unmeasured |
| 7 | VOA, Italian government, European Commission | Non-English or multilingual scale after filtering | Public-domain or CC BY source families with clear but conditional licence bases | Per-item or per-file filtering, pseudo-labels, speaking-face ambiguity, limited value for the English base model |
| 8 | Casa Rosada, Congreso, Senado, Alþingi, Câmara | Written-clarification parliamentary and government leads outside English | Large podium-video or press-conference archives with human or near-verbatim transcripts | Video licence scope or lawful bulk access unresolved, wrong languages for the English base model, yield and transcript pairing unmeasured |

GRID ranks first for the immediate training loop because it is the only source that is synchronized, aligned, legally usable, prepared and small enough to iterate on. It does not outrank open-vocabulary sources for shipping quality, because it cannot measure or teach open-vocabulary lip reading. The House floor ranks second as upside, not as accepted scale: it becomes real training data only after the alignment and use-rights gates are settled.

## Immediate consequence for the spike queue

Performance work comes first because every later GRID quality comparison depends on how much a run costs. The order is: steady-state performance baseline, fused AdamW measurement, activation-checkpointing measurement, then the GRID comparison and permissive-init matrix. The quality spikes inherit whatever training configuration survives those measurements.
