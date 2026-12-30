# Training notes

Updated 2026-12-29.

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

Run it with `ops/vsr_train/grid_prepare.py`, then `ops/vsr_train/grid_modality.py` to write the integrity report and video/audio/audiovisual view manifests, then `grid_teacher.py` for the teacher run, then `grid_run.sh` under the `mps:gpu` slot. `lowlabel.py` refuses a tree without `modality/views/video.jsonl`, uses that view for training rows and materializes the matching filtered eval clips and references before scoring. `ops/vsr_train/test_lowlabel.py` checks the units, decoder and normalisation; `Tests/test_grid_modality.py` checks the modality classification and view expansion; `Tests/test_lowlabel_data.py` checks view filtering. The first scan of the existing tree found 3,400 clips, all audiovisual after preparation: 3,000 train, 200 seen and 200 unseen. GRID is training data for the controlled model loop, not only a pipeline check. It can also be part of a shipping model's training mixture with attribution, but it cannot be the sole training set because its closed 51-word grammar cannot teach open-vocabulary lip reading.

**Required controls, added 2026-12-28.** Every GRID experiment must also report an **audio-only baseline** and a **no-video or shuffled-frame control** on the same splits, plus CER and PER alongside WER. The reason is a measurement trap, not a formality. GRID is a 51-word closed template with six fixed word positions, so a model can score well by learning the template and a small confusable set. The published comparison that makes this concrete is auto_avsr on LRS3 (arXiv 2303.14307): audio-only 1.0% WER, visual-only 19.1%, audio-visual 0.9%. Audio is roughly nineteen times easier than video there, so if the audio-only baseline on GRID comes out near the video model, the visual arm is carrying little of the result and the number must not be cited as lip-reading. A no-video control fed a constant or shuffled frame sequence is the cheapest way to see the template prior directly. Reported GRID scores in the literature run 1.1% WER seen-speaker (TCN, Apollon et al. 2021) against 19.1% visual-only on LRS3 for auto_avsr at 3,448 hours, and that order-of-magnitude gap is a task gap, not a difficulty gap. GRID's role here is controlled training, crop-geometry and landmark-parity measurement, modality separation and cheap architecture A/B. A GRID number is never a shipping number and never open-vocabulary evidence. GRID is roughly 27.5 usable hours against the ~400 hours the scaling plan needs, about one thirtieth of the 818-hour point on auto_avsr's own curve, so it cannot be the sole training set for a model we ship.

## Trainer pitfalls on Apple MPS

Use `ops/mps/train_local.py` under the `mps:gpu` lease. Keep bf16-mixed; MPS has no native fp8 or int8 training. Set `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` and `num_workers=0`. torchvision 0.29 removed `io.read_video`, so video loading goes through torchcodec.

Pass `--save-top-k 1 --no-save-last`. With top-k 0 and save-last, Lightning writes only when training ends, and an interrupted run leaves nothing. Keep warmup epochs below max epochs. Checkpoints are about 2.9 GB each.

Give the dataset tree and manifest tools absolute output paths.

## Throughput

On an Apple silicon Mac, one epoch costs about 2.9 s per clip for the Spanish set and 3.9 s for the French set. Size the job's time cap from the clip count before queuing it.

## GRID performance measurements (2026-12-29)

Artifacts: [GRID training measurement](../research/artifacts/2026-12-29-grid-lowlabel-perf.json) and [AdamW measurement](../research/artifacts/2026-12-29-adamw-perf.json), produced by `ops/vsr_train/perf_grid.py` and `ops/vsr_train/perf_optim.py`. The fixed GRID shape is `small/fixed/chars`, batch 8, 75 frames, 88 by 88 crops, bf16 autocast, MPS, torch 2.16.0. The training-step measurement used 3 warm-up cycles, 12 measured cycles with rotating variant order, and a separate 24-step continuous baseline after 3 warm-up steps. The optimizer measurement used 3 warm-up cycles and 15 measured cycles. A timed training step includes data loading, forward, backward, gradient clipping and the optimizer step.

The continuous baseline median over all measured steps was 2.799 s/step, or 214.4 frames/s. Thermal drift was still material: the second-half median was 1.166 times the first-half median. The late window, the final 8 of 24 measured steps, had median 3.139 s/step and 191.2 frames/s. Use about 3.1 s/step as the conservative sustained planning number on this fanless machine, while remembering that the first cool steps run near 2.5 s. Baseline peak driver memory rose by 5.41 GB over the constructed model in the fresh-process measurement; forward live memory rose by 3.13 GB. Data loading was about 5 ms median, so it is not the bottleneck. A 2% whole-step change is below this artifact's noise floor because thermal and system noise dominate whole-step comparisons. Optimizer and memory effects below are measured directly, not inferred from that noise.

Fused AdamW is faster on both real parameter sets:

| construction site | trainable parameters | tensors | unfused median | fused median | optimizer speedup | saving |
|---|---:|---:|---:|---:|---:|---:|
| `lowlabel.py` | 32,770,140 | 288 | 23.299 ms | 15.665 ms | 1.494x | 7.634 ms/step |
| `ssl_raven.py` | 379,584,064 | 1,151 | 309.762 ms | 238.226 ms | 1.288x | 71.536 ms/step |

The lowlabel whole-step comparison cannot resolve this gain: the paired fused ratio had median 0.983, mean 1.097 and standard error 0.090, while 7.6 ms is only about 0.25% of a 3 s step. The verified claim is optimizer cost, not a proven whole-step win for the small GRID model. Memory did not change materially, all measured gradients were finite, and a project unit test keeps fused and unfused parameters within 1e-5 after 10 matched MPS steps. Fused AdamW is now the default in `lowlabel.py`, `ssl_raven.py` and the supervised clone patch rendered by `ops/vsr_train/driver.py`. Use `--no-fused-optim` for `lowlabel.py` or `TrainConfig(fused_optim=False)` for the driver and SSL path if a future torch build regresses.

Per-submodule activation checkpointing wraps 33 regions per step in the small model: 24 Conformer submodule regions, one frontend convolution region and 8 residual blocks. Feed-forward dropout stays outside the checkpointed hidden half, attention dropout is zero in this configuration, and positive dropout inside a directly checkpointed region is rejected rather than silently recomputed with new randomness. BatchNorm regions are also rejected, so the flag belongs with the fixed frame-wise-normalisation recipe, not the current BatchNorm recipe.

| measurement | baseline | checkpointed | change |
|---|---:|---:|---:|
| forward live memory delta | 3.126 GB | 0.844 GB | 73.0% lower |
| peak driver memory delta | 5.408 GB | 4.329 GB | 19.9% lower |
| paired step cost | 1.000x | 1.144x median | about 14% slower |

The paired checkpoint cost had mean 1.136 and standard error 0.081; the short fresh-process measurements independently gave 2.702 s against 2.369 s, also about 1.14x. Checkpointing trades about 14% step time for that memory headroom. It is available as `lowlabel.py --activation-checkpointing` and is not the default. The artifact does not yet measure the maximum feasible batch or clip length.

Checkpoint parity passes within MPS repeat noise. The loss difference was exactly zero. A plain-against-plain repeated backward already differed by at most 0.003906 absolute on `frontend.frontend3D.0.weight`; checkpoint against plain differed by at most 0.000977 on the same tensor. In relative terms those were 0.001295 and 0.000324 of the reference gradient scale, so the checkpoint difference is smaller than the noise between two identical uncheckpointed backwards. Three of 288 gradient tensors were nonzero in both comparisons.

`clip_grad_norm_(foreach=True)` still raises on MPS with `foreach=True was passed, but can't use the foreach API on mps tensors`. The local path remains the default non-foreach clip. Treat foreach clipping as CUDA-only until a CUDA measurement says otherwise.

## MPS compute findings borrowed from tiny-tts (2026-12-28)

tiny-tts measured MPS speed and memory on this same M4 Air 24GB against its own model (`tiny-tts/docs/research/2026-12-28-device-speed-and-memory-plan.md` and `2026-12-28-quantization-mps-audit.md`). The findings are model-specific, so each one has to be re-checked against ours. What transfers, what does not, and what is still open for us:

**Does not transfer, because our architecture is different.** tiny-tts is convolution-dominated (Kitten Pico: a convolutional acoustic model). Its headline "bf16 on MPS is 0.84x, slower" result is a property of that architecture: MPS has no native bf16 convolution kernel at useful widths, so a blanket autocast is a net loss there. Our encoder is a Conformer, which is matmul and attention dominated, not convolution dominated. Our own `ops/mps/dtype_bench.py` already measures the difference. On the encoder's matmul and attention shapes, half precision is generally faster than fp32: `linear_attn_768_768` 1.09 ms bf16 and 1.14 ms fp16 against 1.35 ms fp32, `linear_ffn_768_3072` 3.58 ms bf16 and 3.61 ms fp16 against 4.00 ms fp32, and `sdpa_encoder_b4_h12_s400_d64` 1.15 ms fp16 against 1.63 ms fp32. It is not uniform: `linear_proj_encoder_512_768` measured 1.08 ms fp32 against 1.14 ms bf16 and 1.17 ms fp16, so half precision loses on that one small projection. So our "keep bf16-mixed" rule is not contradicted by tiny-tts, but it is also not a blanket win, and the honest statement is that our bf16 choice rests on per-shape measurements rather than on a general MPS rule. The measurement rule is the same, the conclusion is not.

**Does transfer, because it is about the measurement, not the model.**

- Never compare a fresh run against a warm one. MPS compiles a graph per input shape and the first steps carry that cost.
- Alternate the order and repeat. This machine has no fan, so thermal state drifts over a run.
- Do not trust a cumulative average over a short run. `s_per_step` style cumulative means include warmup and never leave it. Steady-state numbers need per-step deltas.

**Needs measuring for us, because the mechanism is general.**

- `AdamW(fused=True)` has now been measured here; see the 2026-12-29 GRID performance section above. tiny-tts's 2% whole-step win does not transfer as a claim, but the fused optimizer itself is faster on both comilla parameter sets and is now the default with an opt-out.
- `torch.nn.utils.clip_grad_norm_(..., foreach=True)` raises on MPS tensors here too. On CUDA it is, and it should be measured there.
- Activation checkpointing has to be applied per submodule. Wrapping a whole region is a peak-memory no-op, because backward rebuilds the full activation tape inside the region. tiny-tts measured 0% peak reduction for whole-decoder wrapping against 67% for per-submodule wrapping, with bit-identical gradients when the RNG draw sits outside the checkpointed region. Our measured per-submodule result is above: lower memory, about 1.14x step cost, and parity within MPS repeat noise.
- `save_on_cpu(device_type="cpu")` needs the explicit `device_type`, because the parameter's default is `"cuda"`. On unified memory it is a scheduling win, not a capacity win, and it costs about 10x wall clock, so it is an OOM fallback, not an optimisation.

**Already settled for us, no work needed.** Our `ops/mps/dtype_bench.py` measured that MPS has no int8 compute path: the same missing-kernel problem tiny-tts found (`aten::_int_mm` is not implemented for MPS, and there is no qint8 tensor on MPS at all). Our ONNX export path is ONNX Runtime *dynamic* int8, which is a different thing from int8 training and is unaffected. Our `ops/vsr_train/qat.py` is weight-only fake quant, matching what ORT does at inference, and tiny-tts's audit agrees that weight-only is the right scope.

**Quantization ROI, stated generally so we do not re-litigate it.** int8 weight training saves about 7 MB on a model of our size while the activation footprint is hundreds of MB, so it is not a memory fix. The levers that move the footprint are activation checkpointing, clip length and micro-batch. That reasoning holds for us too and says the memory work should go to checkpointing, not to int8 or int4.

**Open for us.** The int4-versus-int8 shipping-artifact question in tiny-tts (`2026-12-28-pico-int4-ptq-gate.md`) was answered by a paired PTQ measurement on shipped ONNX graphs, with the two sides differing only in quantization and nothing grading its own output. We have no such paired gate for the comilla encoder. Our `ops/onnx/quantize.py` already does dynamic int8; an int4 shipping variant has never been measured. If we want an int4 path, that gate is the way to decide it, and it belongs in `eval/run.py`, not in a script.
