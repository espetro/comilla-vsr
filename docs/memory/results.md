# Measured results

Updated 2026-12-30. All word error rates come from `eval/run.py` and are recorded in `eval/results.jsonl`.

| Date | Model | Test clips | WER | Reading |
|---|---|---|---|---|
| 2026-12-24 | English from scratch, 40 clips, before and after 60 epochs | 5 | 98.2% then 97.2% | Training loss fell while validation loss rose |
| 2026-12-26 | Spanish after one epoch, a pipeline test | 56 | 99.2% | Checked that export and scoring work |
| 2026-12-26 | Spanish, published checkpoint | 56 | 99.9% | 1,921 of 1,927 words missing, output nearly empty |
| 2026-12-26 | French, published checkpoint | 57 | 100% | No reference word correct |
| 2026-12-27 | Italian, published checkpoint | 37, one speaker | 99.6% | 882 of 919 words missing, the same short word for nearly every clip |
| 2026-12-30 | English, current app checkpoint on the accepted manual-caption held-out set | 50 | 37.4% | 564 substitutions, 208 deletions and 66 insertions over 2,243 words; informational because the checkpoint is research-only |

## GRID comparison

GRID uses a 51-word grammar, so these numbers are not comparable with the tables above. Guessing within the grammar gives about 80% WER. Each run trains on 3,000 sentences from 8 speakers for 16 epochs and is scored on 200 held-out sentences from those speakers and 200 from 4 speakers it never saw. The setup is in [training.md](training.md).

| Date | Run | WER, training speakers | WER, unseen speakers |
|---|---|---|---|
| 2026-12-27 | `small-fixed-chars` | 43.3% | 60.1% |

The loss was still falling when the learning rate reached zero, so more epochs would probably lower both figures.

`full-current-chars`, the 239M model on the current recipe, was stopped on 2026-12-27 after 14 of 16 epochs and has no `eval/run.py` score. Its in-training check on 32 clips was still at 100% word error on training speakers and 98% on unseen speakers. The other three runs were not started.

Self-supervised pretraining, stage 1 (2026-12-25): the run passed its health gate, but a paired fine-tune showed a 0.33% loss reduction, under the 1% floor set in advance. The verdict was inconclusive and stage 2 was not started.

The differences between 97% and 100% say nothing about which model is better. All of these are failures.
