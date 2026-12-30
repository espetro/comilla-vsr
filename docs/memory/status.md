# Status

Updated 2026-12-30.

## Current position

Model, data and measurement work resumed after the 2026-12-27 pause. Long jobs run through the coordinate queue. The performance spikes are done, the House technical alignment measurement is done, and the eval observability layer now has fixture-backed metrics plus a populated English held-out set. The GRID recipe comparison in issue #17 is running after the MPS pooling fix. The data constraint is still the binding one. What exists is published: three first checkpoints, the data and training code, and the results in [results.md](results.md).

A licence and landscape review on 2026-12-28 reshaped the plan:

- [ARCHITECTURE.md](../../ARCHITECTURE.md) is the map of the whole system, with the two tracks, the licence gate, the pipeline and the metrics.
- [The leads and spike plan](../research/2026-12-28-leads-and-spike-plan.md) audits every published VSR model's licence chain, checks the ASR teachers, and orders the spike queue with performance measurement first.

The performance spikes in issue #15 are measured. The House clip-level alignment measurement in issue #9 is also measured: the technical gate passes only for the filtered word-level alignment recipe, while the legal acceptance gate remains open. DVIDS has a measured conditional status in issue #10. The active quality spike is S1, the GRID recipe, size and output-unit comparison. GRID modality preparation is done: the first scan covered 3,400 clips and every clip passed both audio and video integrity gates.

**Work is tracked in GitHub issues.** See [docs/WORK.md](../WORK.md) for the map. Open issues cover data (#10 government and parliamentary yield, #9 House floor acceptance, #3), model (#17 GRID recipe comparison, #12 cross-domain matrix, #2), synthetic data (#11), automation (#8), licensing (#1) and runtime portability (#4). Issue #16 is closed as completed, issue #15 is measured, and issue #13's observability work is implemented on `feat/harness-metrics-s8`. The dataset-release issue (#14) is closed as not planned by owner direction. Issue #9 is open again as a training-only measurement and acceptance decision.

A second research pass produced [the open-weights licensing landscape](../research/2026-12-28-open-weights-licensing-landscape.md), which surveys how the field actually ships permissively licensed models across speech/audio, image/video and text/code. The finding stands as background, but the dataset-release recommendation is withdrawn: the owner closed that goal later on 2026-12-28. Docs and the paper will list the datasets used, with provenance and attribution, and no media corpus or reconstruction package will be released.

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
- **The House floor is a training-only candidate.** The owner first closed it, then reopened it after re-reading House Rule V. The rule text names campaign, advertising and sponsored-broadcast restrictions, not machine-learning training or trained weights. S10 measured four session-days and corrected the face-detection artifact. The clip-level technical gate now passes conditionally: 60 of 94 candidate spans passed, 63.8% of sampled caption seconds, with interior midpoint residual maximum 0.489 seconds after caption-lag calibration. Bare caption cutting and naive CREC interpolation remain rejected. No House clip enters training until written clarification or an explicit owner risk decision is recorded, and no House media or derived clips are redistributed or used as public examples.
- **The government-source licence pass changed S3, and DVIDS is now measured.** The 2026-12-30 bounded probe in [the DVIDS yield report](../research/2026-12-30-dvids-yield-probe.md) found a promising but conditional source: raw candidate caption-face yield 0.0654 across all sampled source hours, 0.434 within captioned candidate source hours, speaking-face yield 0.533 on candidate windows, and a rough strict-pass catalog extrapolation near 1,475 hours. Captions are mostly unreviewed, caption licence coverage is unresolved, clip-level validation is mandatory, and speaker hours are concentrated in long briefings. Casa Rosada is downgraded from accepted to written-clarification required because its sampled YouTube press-conference video has no CC marker. Palazzo Chigi, EU-owned EC Audiovisual files and exclusively VOA-produced material are conditional sources. Congreso video, Senado video, Alþingi video and Câmara video need written clarification or a lawful access path. Clarification drafts for those leads, Casa Rosada and the US House are prepared in the local Drafts mailbox but unsent. See [the licence-resolution note](../research/2026-12-29-licence-resolution.md) and [the contact-route note](../research/2026-12-29-clarification-contacts.md).
- **The dataset-release goal is closed.** The model card and paper will list the datasets used with attribution. There is no ZONOS3-style partition, redistributable corpus or reconstruction package.
- **GRID is training data.** It remains too small and closed-vocabulary to prove shipping quality, but it is now the controlled training bed for architecture, modality and performance work. Every GRID clip is audiovisual at the source; `ops/vsr_train/grid_modality.py` writes explicit video, audio and audiovisual training-view manifests.
- **The performance spikes are measured.** The sustained small-GRID baseline is about 3.1 s/step after thermal ramp-up. Fused AdamW is faster as an optimizer on both direct parameter sets and is now the default, although the small-model whole-step gain is below measurement noise. Activation checkpointing cuts forward live memory by 73.0% and peak driver memory by 19.9% at about 1.14x step cost, so it is an opt-in memory lever rather than a default. Details and artifacts are in [training.md](training.md).
- **The shipping gate is populated but still has no verdict.** `shipping-permissive-v1` now has 50 accepted clips from 25 speakers with uploader-subtitle references. There is no permissive candidate checkpoint to score, so the suite has not gated anything. The current app checkpoint has an informational 37.3607% WER baseline on the same clips through `research-reference-en-heldout`.
- **The app's auto_avsr English model cannot ship commercially** (BBC terms require permission for AI training; LRS2 is non-commercial academic research). Owner decided 2026-12-28 to keep it as is and remove it in the next release, since its quality is low anyway. Tracked in `espetro/comilla` issue #120.

## Next checks

1. The direction was an MIT or Apache-2.0 English base model that predicts phonemes, with every other language as a fine-tune of it ([english-base.md](english-base.md)).
2. Reconcile the English hour count, which differs between the decision log and the dataset manifest ([data.md](data.md)).
3. If the prepared GRID tree is refreshed, run `ops/vsr_train/grid_prepare.py` and then `ops/vsr_train/grid_modality.py`. The existing tree already has modality manifests from the first scan.
4. House S10 clip-level alignment is measured. Do not use House floor data for training unless written clarification or an explicit owner risk decision is recorded, and then only through the filtered word-level alignment recipe.
5. Finish the GRID comparison in issue #17, which is running in the coordinate queue. The first run is still the only scored one ([training.md](training.md)).
6. Continue issue #10 with the DVIDS recut-validation spike and measure Palazzo Chigi, the EC Audiovisual Service and VOA under their per-item filters.
7. Run the permissive-init comparison. The English held-out set exists now, and the app's current English model already has its harness baseline on it.
8. Choose the phoneme inventory and the spelling-to-phoneme source, and register both. PER exists in the harness, but real phoneme references do not.
9. Work the remaining spikes in the [leads and spike plan](../research/2026-12-28-leads-and-spike-plan.md), in the order given there.

`roadmap.md` does not reflect this direction.
