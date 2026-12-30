# English base model

Updated 2026-12-30.

## Goal

An English lip-reading model with MIT or Apache-2.0 weights that predicts phonemes, scores comparably to published base models from 2023 to 2026, and serves as the starting point for every other language.

## Scope settled on 2026-12-28

**VSR is the deliverable. Audio is a training-time teacher only.** This was raised as a question and answered against the primary literature; see [the decision log entry](../decisions.md). The reasoning in one paragraph: on LRS3 auto_avsr reports audio-only 1.0% WER against visual-only 19.1%, and AVSR's headline gains are a noise result (AV-HuBERT 5.8% AV against 15.7% audio-only at 0 dB babble). The app reads lips from often-silent video, where the audio branch contributes nothing, so shipping AVSR would buy an equal-or-slightly-worse VSR branch for roughly double the preprocessing and a second ONNX export and parity gate. Audio stays in the training loop as the RAVEn-style teacher (`ops/vsr_train/ssl_raven.py`) and disappears before export.

**Modality dropout is not a small-data supervised quality lever, but mixed-modal pretraining is not closed.** Makino et al. 2019 (arXiv 1911.04890, Table 3): a video-only model trained from scratch gives 48.5% WER on YTDEV18, an A+V model with no dropout evaluated video-only collapses to 98.8%, and 30% audio dropout recovers 50.3%, which is parity, not improvement. That rules out naive supervised joint training as the next quality lever. It does not settle large-scale self-supervised mixed-modal training. u-HuBERT (arXiv 2207.07036) reports a visual WER of 27.2% from an audiovisual fine-tuned model after mixed-modal pretraining with extra audio, against 28.6% for the modality-specific visual model in its comparison table. Extra audio data and pretraining scale confound the comparison, so it is evidence for a measured research arm, not a recipe change. Chang et al. 2023 (arXiv 2312.10088) also reports that robustness to missing video depends on architecture and fusion: dropout works for Conformer concatenation in its setting and fails badly for concatenated-convolution fusion. If mixed training is ever tried here it gets measured on our encoder and fusion shape, not assumed either way.

**No raw-frame arm for now.** The one strong face-input result (Zhang, Wan and Pan 2022, arXiv 2205.14295) is conditional on AV-HuBERT SSL pretraining: without it, face input is worse at 30h and about equal at 433h (57.1 against 57.8). Our own 2026-12-22 crop-gap ablation already ruled out temporal, photometric and geometric causes and attributed the ~6-7.5 WER point gap to residual landmark/warp noise, which raw frames would not remove. The cheaper fixes are unifying the training and device crop paths and adding fixed-per-clip cropping (LiteVSR2, arXiv 2409.07210 section 2.3).

**No permissive English initialisation exists.** Two HF repos that look like one are traps: `vumichien/AV-HuBERT` re-tags Meta's non-commercial weights over NC-ND data, and `espnet/msk_lrs3_train_avsr_avhubert_large_extracted_en_bpe1000` is tagged cc-by-4.0 while its own config points at Meta's `large_vox_iter5.pt`. `enactic/japanese-avhubert-base` and `-large` stay the only candidate init.


## What "comparable" means

Published visual-only WER on LRS3, from [the scaling study](../research/2026-12-24-vsr-scaling-plan.md) unless noted:

| System | Year | Labeled hours | Other data | WER |
|---|---|---|---|---|
| auto_avsr base | 2023 | 433 | none listed | 36.0% |
| BRAVEn | 2024 | 30 | 403 to 3,052 h self-supervised | 20 to 43% |
| auto_avsr large data | 2023 | 3,448 including auto-labelled | none | 19.1% |
| VALLR (phonemes) | 2025 | 30 | language model tuned on text | 18.7% |
| USR 2.0 | 2026 | 30 to 656 | 1,729 to 2,649 h self-supervised | 12.6 to 26.4% |

LRS3 is research-only for us, so the target is measured on our own English held-out set. The English model already in the app is the auto_avsr checkpoint whose published LRS3 figure is 19.1%. On 2026-12-30 the harness scored that compiled MLX checkpoint at 37.3607% corpus WER on our 50-clip accepted manual-caption held-out set. The two numbers are not comparable because the datasets differ. The 37.3607% figure is the target yardstick here. The checkpoint stays research-only and is never a teacher or starting weights.

Proposed gates, not yet confirmed: first, within 17 points of the app's model on that set, which is the published gap between the 433 h and 3,448 h auto_avsr models; then within 5 points.

## Distance to go

We have a few hours of labeled English against a goal of 400. The 400 h goal matches the data behind the 36.0% result, and that result used a curated broadcast corpus. Our captions are noisier. A RAVEn run on 433 h from scratch without curriculum learning stopped at 87.3% and reached 39.8% with it, so the training schedule matters as much as the hour count. Apart from VALLR, described below, the results between 13 and 26% used 1,500 h or more of video, labeled or not. Our unlabeled pool is 10.9 h.

The only estimate of collection speed is 25 to 40 validated labeled hours per week of continuous fetching, which puts 400 h at 10 to 16 weeks. No week has been measured at that rate.

## Why phonemes

A phoneme output is shared across languages far more than English word pieces are, so a fine-tune can keep most of the output layer. It also shrinks the output from about 5,000 subwords to a few dozen symbols. Our hypothesis, untested, is that this makes a small dataset harder to memorise.

VALLR is the closest published example: a CTC head over 39 English phonemes, then Llama 3.2-3B tuned to rebuild sentences, 18.7% WER with 30 h of labeled video. Treat that figure with care. Neither the paper nor its code shows what the vision encoder started from, and other models trained from scratch on 30 h score 87 to 95%. Its code is CC BY-NC, so we can use the idea and none of the code or weights. The Llama licence is neither MIT nor Apache.

Phonemes do not settle sounds that look alike on the lips, such as p, b and m. The stage that turns phonemes into words has to do that.

## Architecture

The current model (239M parameters, 170M of them in the encoder, 90% of the loss on an attention decoder) is a poor fit for little data. The proposal, from [the architecture study](../research/2026-12-27-architecture-low-label.md) and not yet tested: keep the frontend and Conformer blocks, shrink the encoder to 10 to 40M, replace the decoder with a phoneme CTC head, add a training-only audio-teacher head, and leave self-supervised pretraining parked. Test one change at a time on GRID with unseen speakers. GRID is now training data for this controlled loop rather than only a pipeline check. Its clips are audiovisual at the source; the training view is selected explicitly through the manifests described in [the modality note](../research/2026-12-28-grid-modalities-and-training-rank.md). The recognizer trains on `video`, the teacher and control arms use `audio`, and `audiovisual` is reserved for measured research arms.

## Choices to make before training

Inventory: define it in IPA, map the English ARPAbet symbols onto it, and include the Spanish, French, Italian and German sounds from the start. Otherwise each language replaces the output layer.

Spelling to phonemes: the CMU dictionary is the likely English source. Words it lacks need a permissive converter. espeak-ng is GPL and excluded. Wiktionary-derived lists carry a share-alike licence and are excluded. Epitran (MIT) is a candidate for other languages, with French needing its own quality check. None of these licences is registered yet.

Phonemes to words: either a pronunciation lexicon with an n-gram language model, which is small and predictable, or a small Apache-2.0 language model tuned on phoneme and text pairs.

Measurement: phoneme error rate now exists in the harness with a fixture suite. A real PER suite still needs the inventory decision and phoneme references; the harness does not infer phonemes from orthographic text.

App: a new token set changes the ONNX export and both decoders, and a language model adds to the download. The current int8 encoder is about 200 MB.
