# Status

Updated 2026-12-27.

## Direction

After one to three per-language reference checkpoints are out, the work moves to an MIT or Apache-2.0 English base model that predicts phonemes and reaches accuracy comparable to published 2023 to 2026 base models. Every other language is then a fine-tune of that base. Details are in [english-base.md](english-base.md).

## Reference checkpoints

| Language | Training data | WER on held-out clips | Published |
|---|---|---|---|
| Spanish | 346 clips, 70.7 min, 66 speakers | 99.9% | [espetro/comilla-vsr-es](https://huggingface.co/espetro/comilla-vsr-es) |
| French | 177 clips, 35.7 min, 27 speakers | 100% | [espetro/comilla-vsr-fr](https://huggingface.co/espetro/comilla-vsr-fr) |
| Italian | 574 clips, 118.9 min, 31 speakers | 99.6% | [espetro/comilla-vsr-it](https://huggingface.co/espetro/comilla-vsr-it) |

None of these reads lips. They record a starting point for each language under a clean licence.

German clips are being cropped as a spare. No German training is planned.

## Next

1. Reconcile the English hour count, which differs between the decision log and the dataset manifest (see [data.md](data.md)).
2. Build the English held-out set and score the app's current English model on it, which fixes the target as a number.
3. GRID comparison, running now: training fixes, smaller model, phonemes and an audio teacher, one step at a time (see [training.md](training.md)). Port what wins to the language data trees before the next language or English run.
4. Choose the phoneme inventory and the spelling-to-phoneme source, and register both.
5. Point the harvesting machines at English and measure hours gained per day.

`roadmap.md` does not yet reflect this direction.
