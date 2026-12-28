# Status

Updated 2026-12-28.

## Paused

Model training and data work stopped on 2026-12-27. Nothing is running or queued. What exists is published: three first checkpoints, the data and training code, and the results in [results.md](results.md).

A licence and landscape review on 2026-12-28 added two documents and did not change the state of the work:

- [ARCHITECTURE.md](../../ARCHITECTURE.md) is the map of the whole system, with the two tracks, the licence gate, the pipeline and the metrics.
- [The leads and spike plan](../research/2026-12-28-leads-and-spike-plan.md) audits every published VSR model's licence chain, checks the ASR teachers, and proposes eight spikes.

The next effort is a retrospective and publishing, then the spikes in that plan.

**Work is tracked in GitHub issues.** See [docs/WORK.md](../WORK.md) for the map. Eleven open issues cover data (#9 House floor, #10 Casa Rosada, #3), model (#12 cross-domain matrix, #2), synthetic data (#11), evaluation (#13), the dataset release (#14), automation (#8), licensing (#1) and runtime portability (#4). All are labelled; six are in the `v0.2 — Permissive English model` milestone.

A second research pass produced [the open-weights licensing landscape](../research/2026-12-28-open-weights-licensing-landscape.md), which surveys how the field actually ships permissively licensed models across speech/audio, image/video and text/code. The finding: permissive weights over imperfect or undisclosed data is the dominant norm, but the clean-chain releases (Kokoro, ZONOS3, OLMo, Molmo) are the ones that survive an audit, and ZONOS3's licence-partitioned corpus is the template for our own dataset release.

## Reference checkpoints

| Language | Training data | WER on held-out clips | Published |
|---|---|---|---|
| Spanish | 346 clips, 70.7 min, 66 speakers | 99.9% | [espetro/comilla-vsr-es](https://huggingface.co/espetro/comilla-vsr-es) |
| French | 177 clips, 35.7 min, 27 speakers | 100% | [espetro/comilla-vsr-fr](https://huggingface.co/espetro/comilla-vsr-fr) |
| Italian | 574 clips, 118.9 min, 31 speakers | 99.6% | [espetro/comilla-vsr-it](https://huggingface.co/espetro/comilla-vsr-it) |

None of these reads lips. They record a starting point for each language under a clean licence.

No German model was trained.

## What the 2026-12-28 review settled

- **The ASR teachers are clean.** Parakeet TDT 0.6b v3 (CC BY 4.0) and Whisper (MIT at the canonical repo LICENSE) both permit commercial use and place no restriction on training a shipped model on their transcript outputs. The pipeline's central assumption holds. The teacher was never the bottleneck.
- **No published VSR recognizer has a clean weight chain.** Every Apache-2.0 or MIT tagged lip-reading model checked contradicts its own tag in its own card. Reading the data provenance, never the tag, stays the rule.
- **One permissive init lead exists.** `enactic/japanese-avhubert-base` is Apache-2.0, pretrained from scratch on about 2,250 hours of Japanese audio-visual data. It is a candidate for spike S9, not a plan: it is Japanese, it is audio-visual, and its corpus terms are inferred rather than read.
- **`alisharjeell/SilentWhisper3` is not permissively licensed.** Its card says the Auto-AVSR visual backbone is "research / non-commercial weights". The valuable part is its recipe and its named silent-speech data sources, not its weights.
- **MultiVSR is a trap.** Its HF card is tagged MIT, but that covers metadata only; the video is unlicensed YouTube fetched separately. Registered research-only. Do not fetch.
- **Public-domain video by statute is the new data lead.** The US House floor (Office of the Clerk, `live.house.gov`) is public domain under 17 U.S.C. 105 with human verbatim transcripts in GovInfo CREC, and DVIDS is public domain with commercial use authorised. The House floor is estimated at 5,000 to 10,000 hours, which is an estimate, not a measurement, and spike S10 measures the real yield and the CREC alignment error before anything is built on it.
- **The shipping gate has never run.** `shipping-permissive-v1` reports 0 eligible clips. It is the only suite whose verdict can gate a release, and it has no data.
- **The app's auto_avsr English model cannot ship commercially** (BBC terms require permission for AI training; LRS2 is non-commercial academic research). Owner decided 2026-12-28 to keep it as is and remove it in the next release, since its quality is low anyway. Tracked in `espetro/comilla` issue #120.

## If the work starts again

1. The direction was an MIT or Apache-2.0 English base model that predicts phonemes, with every other language as a fine-tune of it ([english-base.md](english-base.md)).
2. Reconcile the English hour count, which differs between the decision log and the dataset manifest ([data.md](data.md)).
3. Build the English held-out set and score the app's current English model on it, which fixes the target as a number.
4. Finish the GRID comparison, which stopped after one scored run ([training.md](training.md)).
5. Choose the phoneme inventory and the spelling-to-phoneme source, and register both.
6. Work the spikes in the [leads and spike plan](../research/2026-12-28-leads-and-spike-plan.md), in the order given there. S2, S1, S6, S9 and S10 first: they are the cheapest and they unblock the rest.

`roadmap.md` does not reflect this direction.
