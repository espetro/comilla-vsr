# Status

Updated 2026-12-27.

## Paused

Model training and data work stopped on 2026-12-27. Nothing is running or queued. What exists is published: three first checkpoints, the data and training code, and the results in [results.md](results.md). The next effort is a retrospective and publishing.

## Reference checkpoints

| Language | Training data | WER on held-out clips | Published |
|---|---|---|---|
| Spanish | 346 clips, 70.7 min, 66 speakers | 99.9% | [espetro/comilla-vsr-es](https://huggingface.co/espetro/comilla-vsr-es) |
| French | 177 clips, 35.7 min, 27 speakers | 100% | [espetro/comilla-vsr-fr](https://huggingface.co/espetro/comilla-vsr-fr) |
| Italian | 574 clips, 118.9 min, 31 speakers | 99.6% | [espetro/comilla-vsr-it](https://huggingface.co/espetro/comilla-vsr-it) |

None of these reads lips. They record a starting point for each language under a clean licence.

No German model was trained.

## If the work starts again

1. The direction was an MIT or Apache-2.0 English base model that predicts phonemes, with every other language as a fine-tune of it ([english-base.md](english-base.md)).
2. Reconcile the English hour count, which differs between the decision log and the dataset manifest ([data.md](data.md)).
3. Build the English held-out set and score the app's current English model on it, which fixes the target as a number.
4. Finish the GRID comparison, which stopped after one scored run ([training.md](training.md)).
5. Choose the phoneme inventory and the spelling-to-phoneme source, and register both.

`roadmap.md` does not reflect this direction.
