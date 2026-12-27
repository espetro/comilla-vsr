# Running the models on other platforms

Updated 2026-12-27. The language checkpoints are not accurate enough to use (see [multilingual.md](multilingual.md)). This page is about how they plug in.

## What you can reuse

The models are plain ONNX graphs, so you do not need a custom inference engine.

| Route | State |
|---|---|
| `crates/decode` (Rust, ONNX Runtime) | Built and run on an Apple silicon Mac with the Italian checkpoint, greedy and beam |
| `app-rs` desktop app in [espetro/comilla](https://github.com/espetro/comilla) | Reads a model folder from `COMILLA_MODEL_DIR`. Not tried with these checkpoints |
| The Comilla Mac app, same repository | English only. It does not load these vocabularies |
| ONNX Runtime Web, Android, iOS | Should be possible from the graphs. We have no code for it and have not tried |
| Other lip-reading tools built on auto_avsr | `model.pth` uses the auto_avsr layout. Compatibility is not tested |

## Try it

```sh
crates/capture/scripts/fetch_models.sh
(cd crates/capture && cargo build --release --bin capture-fixture)
(cd crates/decode && cargo build --release)
hf download espetro/comilla-vsr-it --local-dir it

crates/capture/target/release/capture-fixture face.mp4 out
crates/decode/target/release/decode --model it/encoder_ctc.int8.onnx --tokens it/tokens.json \
    --input out/crops.gray --mode beam
```

`capture-fixture` needs `ffmpeg` and `ffprobe` on `PATH`. With the current checkpoints expect an empty or meaningless line. The `hybrid` mode also needs an encoder with a `memory` output, which `ops/onnx/expose_memory.py` adds.

## The contract

To support a new platform you need three things.

A mouth crop. Frames at 25 fps, 88x88, grayscale, upright and unmirrored, one byte per pixel, normalised as `(x / 255 - 0.421) / 0.165`. The crop geometry has to match what `crates/capture` produces, which takes a face landmark model. This is usually the harder half of a port.

The encoder. `encoder_ctc.int8.onnx` takes `video` as float32 `[1, 1, T, 88, 88]` and returns `log_probs` as `[T, V]`, where `V` is the vocabulary size (244 for Spanish; read `tokens.json`). Opset 17, default operator domain only. The file is about 200 MB. A greedy CTC decode on top of it is enough for a first port.

The decoder, optional. `decoder_step.onnx` runs one step of the attention decoder with `tokens`, `memory` `[B, T, 768]` and six cache tensors. It is about 230 MB and is only needed for hybrid decoding.

On an Apple silicon Mac the encoder took about 2 to 3 s per clip of about 12 s.

## Small devices and custom chips

Nothing has been tried on an IoT board or a custom SoC. What we know about the graph:

1. The time dimension is dynamic. Many NPU toolchains want a fixed shape, so export with a fixed `T` and pad.
2. The int8 encoder uses dynamic quantisation (`DynamicQuantizeLinear`, `MatMulInteger`). Accelerators that expect static int8 need their own quantisation from the fp32 export.
3. Weights alone are 200 MB, plus activations, so microcontrollers are out of reach at this size.
4. The 3D convolution at the front is the operator most often missing from vendor runtimes.

A smaller model (33M parameters against 239M) reached 43% WER on the GRID grammar and would be the better starting point for such a port.

## Which engine

Use ONNX Runtime. In one survey run on 2026-12-27, the unmodified encoder gave the expected text in ONNX Runtime for Python, Node and a headless browser (WASM). The browser took about 11 s of CPU inference for a 3 s clip, against about 3 s natively. These figures come from that single run and were not rechecked. The survey found no visual speech support in sherpa-onnx, ggml, llama.cpp, whisper.cpp, transformers or transformers.js.

## Getting the models

Weights are on Hugging Face, one repository per language, linked from [multilingual.md](multilingual.md).
