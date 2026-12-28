<h1 align="center">ComillaVSR</h1>

<p align="center"><strong>Lip reading for the languages the big releases leave behind.</strong></p>

<p align="center">
  <a href="docs/multilingual.md">Models and scores</a> ·
  <a href="docs/training-pipeline.md">Data and training</a> ·
  <a href="ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/platforms.md">Run them anywhere</a> ·
  <a href="docs/provenance-register.md">Where the data comes from</a> ·
  <a href="https://comilla.app/#demo">Demo</a>
</p>

Visual speech recognition reads words from video of a mouth, with no audio. We are building models for Spanish, French and Italian that anyone may use, commercially too, with the whole pipeline in the open.

**The models here do not read lips yet.** They are first checkpoints trained on a few hours of video at most, published so that there is a measured starting point under a clean licence. Work on the models is paused as of December 2026.

## Models

Weights live on Hugging Face.

| Language | Model | Trained on | Word error rate | Licence |
|---|---|---|---|---|
| Spanish | [comilla-vsr-es](https://huggingface.co/espetro/comilla-vsr-es) | 70.7 min, 66 speakers | 99.9% | Apache-2.0 |
| French | [comilla-vsr-fr](https://huggingface.co/espetro/comilla-vsr-fr) | 35.7 min, 27 speakers | 100% | Apache-2.0 |
| Italian | [comilla-vsr-it](https://huggingface.co/espetro/comilla-vsr-it) | 118.9 min, 31 speakers | 99.6% | Apache-2.0 |

Published research models reach roughly 30 to 60% on these languages, and we found none that allows commercial use. The [comparison](docs/multilingual.md) lists each one with its licence.

## What is in here

| Path | What it does |
|---|---|
| `tools/vsr_data` | finds openly licensed video, checks transcripts against the audio, crops mouths |
| `ops/vsr_train`, `training` | pretraining, fine-tuning and the low-label experiments |
| `ops/onnx` | exports checkpoints to ONNX and quantises them |
| `crates/capture`, `crates/decode` | Rust: mouth crop and decoding on ONNX Runtime |
| `eval` | the scorer behind every number in this repository |
| `ARCHITECTURE.md` | the map of the whole system, with diagrams |
| `docs/WORK.md` | what to do next, mapped to the GitHub issues |
| `docs/research/` | dated studies, including [the leads and spike plan](docs/research/2026-12-28-leads-and-spike-plan.md) and the [open-weights licensing landscape](docs/research/2026-12-28-open-weights-licensing-landscape.md) |

The licence review behind that plan is the current state of the art: every permissively tagged lip-reading model we checked turns out to carry a non-commercial weight chain, so the permissive route is training from scratch on accepted data. [The register](docs/provenance-register.md) records what that chain is allowed to contain.

## Try it

You need Rust, `ffmpeg` and the `hf` CLI.

```sh
crates/capture/scripts/fetch_models.sh
(cd crates/capture && cargo build --release --bin capture-fixture)
(cd crates/decode && cargo build --release)
hf download espetro/comilla-vsr-it --local-dir it

crates/capture/target/release/capture-fixture face.mp4 out
crates/decode/target/release/decode --model it/encoder_ctc.int8.onnx --tokens it/tokens.json --input out/crops.gray --mode beam
```

With today's checkpoints, expect an empty line.

## Contribute

Recordings are what these models lack most. If you speak a language well and can give video under an open licence, or know a source that allows training, [say so here](https://github.com/espetro/comilla-vsr/issues/3). The [roadmap](https://github.com/espetro/comilla-vsr/issues/2) says what comes next.

## Related

[Comilla](https://github.com/espetro/comilla) is the dictation app that runs lip reading on a Mac, started by [Ignacio Navarro](https://github.com/IgnacioNavarro/comilla). The mouth crop and the decoder here are ported from it.

## License

Code is [MIT](LICENSE). Each model states its own licence and lists its sources. The crate's face models are [Apache-2.0](https://huggingface.co/espetro/comilla-vsr-face). Do not use any of this to read the lips of people who have not agreed to it.
