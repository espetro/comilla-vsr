# Training notes

Updated 2026-12-27.

## What has failed

About an hour of labeled video does not teach the encoder to read lips. In the Spanish run the attention decoder's training loss fell from 317 to 177 while validation rose from 309 to 348, CTC loss stayed near 410 to 450, and validation decoder accuracy sat near 0.11. The decoder learned the training text. A visual check of crops showed clean mouth regions, so we attribute the failure to data quantity.

Checked afterwards on 2026-12-27: the Spanish label ids decode back to their transcripts (346 of 346), and CTC loss and gradient on MPS match the CPU to within 0.02% at batch 1 with 170 to 340 frames (torch 2.16). Twenty of those clips (189 s) can be memorised from random weights by the 33M model with the fixed recipe (job 826, `eval/memo-check/memo.py` under the multilingual tmp directory, no augmentation, batches of 2): 7.9% symbol error on those same clips with word pieces and 9.0% with letters, both at epoch 130 (about 1,300 updates). So the crops and labels can be learned. This was not run with the current recipe or through `train_local.py`, and it says nothing about unseen speech. With word pieces the output stayed empty for the first 60 or so epochs, so an empty CTC output early in a from-scratch run is not by itself a reason to stop it.

Self-supervised pretraining on a few hours partly collapsed until the teacher targets were normalised per instance. With that fixed, stage 1 still showed no measurable gain (see [results.md](results.md)).

## Settings to fix before the next run

The runs so far put 90% of the loss on the attention decoder, trained on one or two clips per batch with BatchNorm, used no horizontal flip and no short-clips-first curriculum. See [the architecture study](../research/2026-12-27-architecture-low-label.md).

## GRID comparison

Started on 2026-12-27 and stopped the same day: `small-fixed-chars` finished, `full-current-chars` was stopped at epoch 14, and the other three never ran. It asks whether a training setup reads lips at all, which an hour of Spanish cannot show. GRID has a 51-word grammar, so its numbers say nothing about open speech. Guessing within the grammar gives about 80% WER.

Eight speakers give 375 training sentences and 25 held-out sentences each (3,000 training sentences, about 2.5 hours). Speakers 1, 2, 20 and 22 are never trained on and give 50 sentences each. Every run starts from random weights, uses the same learning rate, schedule and 16 epochs, and is scored by `eval/run.py`.

| Run | Model | Training recipe | Output units | What it tests |
|---|---|---|---|---|
| `small-fixed-chars` | 33M | fixed | letters | whether the pipeline learns at all |
| `full-current-chars` | 239M | current | letters | the baseline, as the language runs train today |
| `full-fixed-chars` | 182M | fixed | letters | the training fixes alone |
| `small-fixed-phones` | 33M | fixed | phonemes | phonemes on the small model |
| `small-fixed-phones-teacher` | 33M | fixed | phonemes | frame targets from wav2vec2-base during training |

The current recipe puts 90% of the loss on the attention decoder, normalises over batches of 2, and trains on full sentences with no flip. The fixed recipe is CTC only, normalises each frame on its own, uses batches of 8 and horizontal flip, and trains on one to three word segments for the first 5 epochs. The fixes go in together, so a gain cannot be split between them.

The plan was 24 epochs. The first epoch ran at 178 frames/s on the small model, and at the full model's speed (about 92 frames/s in the Italian run) 24 epochs would not fit the job cap, so all five use 16. Sixteen epochs is 6,000 updates for the fixed recipe and 24,000 for the current one. If the first run ends near chance, the schedule is too short to compare anything and needs to be longer.

The alignment archive on Zenodo files many speakers under another speaker's number (5 and 6 are swapped, and 10 is filed under 13), so `grid_prepare.py` picks each zip's folder by matching sentence names. Speaker 5 is not in this split. Clips under 70 of 75 frames are dropped; speaker 8 has videos that stop after a few frames.

Run it with `ops/vsr_train/grid_prepare.py`, then `grid_teacher.py` for the teacher run, then `grid_run.sh` under the `mps:gpu` slot. `test_lowlabel.py` checks the units, decoder and normalisation.

## Trainer pitfalls on Apple MPS

Use `ops/mps/train_local.py` under the `mps:gpu` lease. Keep bf16-mixed; MPS has no native fp8 or int8 training. Set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` and `num_workers=0`. torchvision 0.29 removed `io.read_video`, so video loading goes through torchcodec.

Pass `--save-top-k 1 --no-save-last`. With top-k 0 and save-last, Lightning writes only when training ends, and an interrupted run leaves nothing. Keep warmup epochs below max epochs. Checkpoints are about 2.9 GB each.

Give the dataset tree and manifest tools absolute output paths.

## Throughput

On an Apple silicon Mac, one epoch costs about 2.9 s per clip for the Spanish set and 3.9 s for the French set. Size the job's time cap from the clip count before queuing it.
