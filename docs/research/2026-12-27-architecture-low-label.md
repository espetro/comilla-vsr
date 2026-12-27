# Model architecture when labeled video is scarce

2026-12-27. Code reading and desk research. Nothing was trained, and every recommendation below is untested here. WER figures from papers are on LRS2 or LRS3, which are research-only for us.

## What we train today

auto_avsr at `182b6283`: a 3D convolution and ResNet-18 frontend, a 12-block Conformer at 768 dimensions, a 6-block Transformer decoder and a CTC head. The Spanish checkpoint has 239.3M parameters: 170.5M encoder, 56.7M decoder, 11.2M frontend. We have trained it on 36 to 119 minutes of video.

Settings that work against us at this scale, read from the clone and `ops/`:

| Setting | Current value | Why it matters |
|---|---|---|
| Loss | 0.1 CTC, 0.9 attention decoder | The decoder sees the previous tokens and can learn the training text without reading lips. The Spanish run did this |
| Batch | capped by frame count, which gives one or two clips | The frontend and the Conformer convolution use BatchNorm, whose statistics are noisy on so few clips |
| Video augmentation | random crop and time masking | No horizontal flip in supervised runs; only the self-supervised code flips |
| Clip order | all lengths from the first step | RAVEn's 433 h from-scratch run reached 39.8% with a curriculum and 87.3% without |

## What the literature offers

Audio as a frame-by-frame teacher. Most of our video has clear speech, so an audio model can say what was said at each moment, which a sentence transcript does not.

- [SyncVSR](https://arxiv.org/abs/2406.12233) predicts audio tokens for every video frame as an extra loss. On LRS2: 45.9% with neither CTC nor the extra loss, 43.2% with CTC, 38.1% with the audio tokens, 30.7% with both. The amount of training data for that comparison is not stated. Code is MIT.
- [Ma et al. 2022](https://arxiv.org/abs/2202.13084) add prediction of features from pretrained audio and visual recognisers. On LRS2 this took WER from 33.2% to 29.5%.
- [Afouras et al. 2020](https://arxiv.org/abs/1911.12747) trained from an ASR model's frame outputs on 334 h of unlabeled video and reached 54.2% on LRS2 with no human transcripts, against 58.5% for supervised training on LRS2 alone. Their frontend was pretrained on word-level lip reading.

A smaller model. In audio recognition on 970 h, the [Conformer paper](https://arxiv.org/abs/2005.08100) reports 2.7% WER with 10M parameters and 2.1% with its large model. We found no matching size study for lip reading, so this is an analogy.

Self-supervised pretraining. It is the published route to low WER with few transcripts, but at 433 h or more of unlabeled video. At our measured 528 frames per second on a T4, one epoch over 1,700 h takes about 80 hours. Our own stage 1 showed no gain. No released weights from RAVEn, BRAVEn, USR or AV-HuBERT are usable under our licence rule.

For English, self-supervision is also less necessary than it looks. An ASR model can transcribe any video with clear speech, so what is scarce is video, with transcripts close to free. auto_avsr went from 33.0% to 19.1% largely by adding automatically labeled video.

Pretrained image or video encoders. DINOv2 weights are Apache-2.0 (smallest 21M parameters). V-JEPA 2 code is MIT, its page does not state a separate licence for the weights, and the smallest model listed is 80M. VideoMAE is CC BY-NC and excluded. Both usable ones take larger colour frames than our 88x88 grey crops and would likely cost more on device. We found no published lip-reading result for either.

## Recommendation

Keep auto_avsr's frontend and Conformer blocks, and change the size, the heads and the training signal.

1. Fix the training settings first: CTC only, short clips first, horizontal flip, and either larger batches or a normalisation that does not depend on the batch.
2. Shrink the encoder to roughly 10 to 40M parameters and drop the attention decoder. The output becomes a CTC head over phonemes, which the English base needs anyway.
3. Add a training-only head that predicts frame-level phonemes from an audio teacher. It costs nothing at inference.
4. Spend collection effort on video hours and transcribe them with Parakeet. Leave self-supervised pretraining parked.

Do not switch to the RAVEn or BRAVEn Transformer: it needs the same pretraining and brings no usable weights. VALLR's low-data figure is unexplained and its code is non-commercial.

A smaller encoder and a phoneme output both change the ONNX export and the decoders, so do them together.

The audio teacher needs a register row. torchaudio's MMS aligner weights are CC BY-NC as far as we know and should be avoided. Candidates to check are a CTC aligner from `facebook/wav2vec2-base` weights (Apache-2.0, LibriSpeech) or a small phoneme recogniser we train on LibriSpeech.

## How to test it cheaply

Our open-vocabulary sets are too small to tell the variants apart, since all of them will fail. GRID is CC BY, has 34 speakers and a 51-word grammar, and a few hours of it should be enough for a working setup to learn something. Train on some speakers, test on others, and add one change at a time: current setup, then item 1, then item 2, then item 3, scored through `eval/run.py`. A GRID result shows whether a setup learns from lips. It says nothing about open-vocabulary accuracy.

None of this removes the need for hundreds of hours. It should make each hour count for more.
