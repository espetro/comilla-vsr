# Data and training

Updated 2026-12-27. This is how the Spanish, French and Italian checkpoints were made. The per-source licence decisions are in the [provenance register](provenance-register.md), which is binding.

## Licence rule

A source is used only if the weights trained on it can ship under MIT or Apache-2.0. CC0, public domain, CC BY, ODC and CDLA pass, with attribution recorded where required. NC, ND, ShareAlike and GPL do not. A source needs an accepted row in the register before any use; the converter in `tools/vsr_data/` refuses anything else.

## Sources

Used in the published checkpoints:

| Source | Licence | Used for |
|---|---|---|
| [YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) | CC BY 4.0 corpus; each video marked CC BY by its uploader | finding videos; their captions give the transcripts and timings |

The video itself is downloaded from YouTube, which has its own terms of service. Whether this route is acceptable is an open question ([issue 1](https://github.com/espetro/comilla-vsr/issues/1)). Each model ships an `ATTRIBUTION.csv` with every source video. A Creative Commons mark is the uploader's claim and nothing verifies it.

Used for controlled training and training-setup comparison, not in the published language checkpoints: [GRID](https://zenodo.org/records/3625687) (CC BY 4.0, Cooke et al. 2006). It may enter a future training mixture only with attribution; it cannot be the sole training set because its grammar is closed.

Accepted or conditional in the register and not yet used in a published model:

| Source | Licence |
|---|---|
| [Voice of America](https://www.voanews.com/p/5338.html) language services, VOA-produced shots only | public domain |
| Casa Rosada video (Argentina) | written clarification required; the CC BY 2.5 AR footer scope is unproven for YouTube videos |
| [Italian Government](https://www.governo.it/it/note-legali) video | CC BY 3.0 unless marked otherwise |
| [European Commission Audiovisual Service](https://audiovisual.ec.europa.eu/en/conditions-of-use) | CC BY 4.0 for EU-owned content |
| Internet Archive: CCTV17 "Nadando Contra la Corriente", EFF "Digital Rights Bytes" | CC BY 3.0 and 4.0 |
| AMI Meeting Corpus, Lombard GRID, DeepLips | CC BY 4.0 |

Models and tools in the pipeline:

| Component | Licence | Role |
|---|---|---|
| [auto_avsr](https://github.com/mpc001/auto_avsr) code, commit `182b628` | Apache-2.0 | architecture and training loop (no pretrained weights) |
| [Moondream Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra), post-trained from [NVIDIA Parakeet TDT 0.6b v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), run with a GGUF build | CC BY 4.0 | transcript check (v3 before 2026-12-30) |
| MediaPipe BlazeFace and Face Mesh V2 | Apache-2.0 | face and mouth landmarks |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT | inference |
| [wav2vec2-base](https://huggingface.co/facebook/wav2vec2-base) | Apache-2.0 | audio teacher in one GRID experiment |

## Mining and cleaning

1. Rank candidates. `corpus_shard.py` reads a YouTube-Commons shard and `candidate_filter.py` scores each row on title, channel, transcript and language. It cannot see faces.
2. Fetch. `youtube_fetch.py` downloads caption-timed windows of 5 to 14 s from videos marked Creative Commons. Keep request rates modest and stop on repeated HTTP 429 or bot checks. No cookies, accounts or workarounds.
3. Crop. `crop_video.py` finds the face, checks that one face is visible and writes mouth crops at 25 fps.
4. Check the transcript. `asr_validate.py` transcribes the clip's audio with Parakeet and compares it with the caption. A clip passes at a mismatch of 15% or less, is rejected above 30%, and is flagged in between. Only passing clips are trained on.
5. Split by speaker. Training and test never share one. `consolidate.py` and `dataset_manifest.py` build the manifest, and `to_auto_avsr.py` writes the tree the trainer reads.

In the second pass over videos that had already passed the face check, 570 of 1,581 Italian clips and 160 of 467 French clips passed the transcript check. The captions that passed are still automatic captions, not hand-checked text.

## Training

The encoder is a 3D convolution front end, ResNet-18 and a Conformer, with a Transformer decoder and CTC. It was first pretrained on 10.9 hours of unlabeled Creative Commons video (`ops/vsr_train/ssl_prepare.py` and `ssl_raven.py`) and then trained on the labeled clips of one language with `ops/mps/train_local.py` on Apple MPS, in bf16. Each language gets its own SentencePiece vocabulary. The pretraining showed no measurable gain over starting from random weights.

Export goes through `ops/onnx/` (convert, export, int8 quantise, decoder step), and `eval/run.py` scores the exported graphs. Every accuracy figure in this repository comes from a row in `eval/results.jsonl`.

The scripts that chain these steps are in [`ops/vsr_train/reference/`](../ops/vsr_train/reference/README.md).

## What we learned

[Training notes](memory/training.md) and [results](memory/results.md) are kept up to date. The short version: one or two hours of labeled video does not teach the encoder to read lips, and on the 51-word GRID grammar a 33M model trained on about 2.5 hours reached 43% WER on speakers it trained on and 60% on new ones, where guessing gives about 80%. [The architecture study](research/2026-12-27-architecture-low-label.md) covers what to change next.
