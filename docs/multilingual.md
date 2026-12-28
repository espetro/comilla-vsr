# Lip reading beyond English

Updated 2026-12-27.

## Our checkpoints

These are reference points trained from random weights on between half an hour and two hours of Creative Commons video. None of them reads lips yet, and none can be used for dictation.

| Language | Model | Licence | WER | Held-out test set | Training video |
|---|---|---|---|---|---|
| Spanish | [espetro/comilla-vsr-es](https://huggingface.co/espetro/comilla-vsr-es) | Apache-2.0 | 99.9% | 56 clips, 7 speakers | 70.7 min, 66 speakers |
| French | [espetro/comilla-vsr-fr](https://huggingface.co/espetro/comilla-vsr-fr) | Apache-2.0 | 100% | 57 clips | 35.7 min, 27 speakers |
| Italian | [espetro/comilla-vsr-it](https://huggingface.co/espetro/comilla-vsr-it) | Apache-2.0 | 99.6% | 37 clips, 1 speaker | 118.9 min, 31 speakers |

WER is word error rate, lower is better. A model that outputs nothing scores 100%.

## Published visual-only models for the same languages

Numbers below are the authors' own. Test sets differ between rows and differ from ours, so only rows that name the same test set can be compared with each other. All are video only; audio-visual results are left out. Licences were read from each project's repository or model page on 2026-12-27.

### Spanish

| Model | WER | Test set | Licence |
|---|---|---|---|
| [ViSpeR](https://github.com/YasserdahouML/visper) | 39.4% | ViSpeR | CC BY-NC |
| [MultiVSR](https://github.com/Sindhu-Hegde/multivsr) (Prajwal et al. 2025) | 42.3% | mTEDx | not usable. Checked 2026-12-28: the HF dataset card is tagged MIT, but that covers the metadata (transcripts, CSVs, `ytids.txt`); the video is fetched separately from YouTube with no stated licence, so the tag cannot make the video commercial |
| [Yeo et al.](https://github.com/JeongHun0716/Visual-Speech-Recognition-for-Low-Resource-Languages) | 45.7% | mTEDx | CC BY-NC 4.0 |
| [Ma et al. 2022](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages) | 56.3% on mTEDx, 44.5% on CMU-MOSEAS | | non-commercial |
| [Gimeno-Gómez and Martínez-Hinarejos](https://github.com/david-gimeno/evaluating-end2end-spanish-lipreading) | 59.5% | LIP-RTVE, unseen speakers | repository says non-commercial research |

### French

| Model | WER | Test set | Licence |
|---|---|---|---|
| ViSpeR | 29.8% | ViSpeR | CC BY-NC |
| MultiVSR | 52.4% | mTEDx | not usable, see Spanish row |
| Yeo et al. | 58.3% | mTEDx | CC BY-NC 4.0 |
| Ma et al. 2022 | 66.2% on mTEDx, 58.6% on CMU-MOSEAS | | non-commercial |

### Italian

| Model | WER | Test set | Licence |
|---|---|---|---|
| MultiVSR | 44.6% | mTEDx | not usable, see Spanish row |
| Yeo et al. | 51.8% | mTEDx | CC BY-NC 4.0 |
| Ma et al. 2022 | 57.4% | mTEDx | non-commercial |

The mTEDx figures for MultiVSR, Yeo et al. and Ma et al. come from Table III of the [MultiVSR paper](https://www.robots.ox.ac.uk/~vgg/publications/2025/Prajwal25/prajwal25.pdf).

We found no Spanish, French or Italian lip-reading model released under a licence that allows commercial use. So there is no permissively licensed state of the art for any of the three, and the checkpoints above do not fill that gap yet. If you know of one, please open an issue.

We also checked every Apache-2.0 or MIT tagged lip-reading model we could find, and none has a clean weight chain. Three contradict their own tag in their own card: `reyazul/BanglaLRS-Base` says its encoder is "initialized from the English LRS3 VSR model"; `MahmoodAnaam/MSP-VSR` is built on AV-HuBERT with AVYT and AVCocktail; `aaahmet/silent-lip-reader-model` says "weights were trained on LRS3-derived data; treat as research use". `harvadeeplabs/Visema-1` is tagged Apache-2.0 but its NOTICE defers the training corpus to a future release and its card says it is not for commercial deployment. Details and the full table are in [the leads and spike plan](research/2026-12-28-leads-and-spike-plan.md).

There is one permissive init lead, and it is a lead rather than a plan. `enactic/japanese-avhubert-base` is Apache-2.0 and was pretrained from scratch on about 2,250 hours of Japanese audio-visual data, so it is the only self-supervised visual encoder we found with a clean licence. It is not a Spanish, French or Italian model, it was shaped by audio it will not hear at inference, and its corpus terms are inferred rather than read, so it is registered as a candidate and tested by spike S9 before anything is planned around it.

For scale, the best English model in this repository's lineage, [auto_avsr](https://github.com/mpc001/auto_avsr), reports 19.1% on LRS3. Its weights are limited to research use.

## Why ours are so far behind

The published systems train on hundreds to thousands of hours, or start from a model that did. We had under two hours per language and no pretrained weights we were allowed to use. In the Spanish run the decoder memorised the training text while validation loss went up. A check with 20 clips showed that the crops and labels can be learned, so we read this as a shortage of data. The details are in [the training guide](training-pipeline.md) and [the project memory](memory/README.md).
