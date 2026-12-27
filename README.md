<p align="center">
  <img src="docs/images/comilla.png" width="104" alt="Comilla’s smiling quotation marks">
</p>

<h1 align="center">ComillaVSR</h1>
<p align="center">
  <strong>Lip reading for the languages the big releases leave behind.</strong><br>
  Video only · runs on your machine · open data, open weights
</p>
<p align="center">
  <a href="https://huggingface.co/espetro/comilla-vsr-es">Spanish</a> · <a href="https://huggingface.co/espetro/comilla-vsr-fr">French</a> · <a href="https://huggingface.co/espetro/comilla-vsr-it">Italian</a> · <a href="docs/multilingual.md">Benchmarks</a> · <a href="docs/training-pipeline.md">Data and training</a> · <a href="docs/platforms.md">Platforms</a> · <a href="https://comilla.app/#demo">Demo</a>
</p>

ComillaVSR is an effort to build lip-reading models for Spanish, French, Italian and more, from video whose licence allows it, with weights under Apache-2.0 that anyone can use. It grew out of [Comilla](https://github.com/IgnacioNavarro/comilla), Ignacio Navarro's Mac app that types English from your lips.

**Where it stands:** the first three checkpoints do not read lips yet. They were trained on under two hours of video each and miss almost every word. The pipeline, the data sources and the numbers are all here so the next round can start from them.

## Models

| Language | Model | Word error rate | Training video | Licence |
|---|---|---|---|---|
| Spanish | [comilla-vsr-es](https://huggingface.co/espetro/comilla-vsr-es) | 99.9% | 70.7 min | Apache-2.0 |
| French | [comilla-vsr-fr](https://huggingface.co/espetro/comilla-vsr-fr) | 100% | 35.7 min | Apache-2.0 |
| Italian | [comilla-vsr-it](https://huggingface.co/espetro/comilla-vsr-it) | 99.6% | 118.9 min | Apache-2.0 |

The best published figures for these languages are far lower (roughly 30 to 45%), and none of those models is licensed for commercial use. See [the comparison](docs/multilingual.md).

## What is in here

- A data pipeline that only takes sources cleared in a [licence register](docs/provenance-register.md), checks every transcript against speech recognition and keeps test speakers out of training.
- Training on a single Apple silicon Mac, and export to [ONNX](docs/platforms.md) with int8 weights.
- Rust tools that turn a video into mouth crops and crops into text.
- An [evaluation harness](eval/README.md). Every accuracy figure here comes from it.
- Notes on [what worked and what did not](docs/memory/README.md).

## Quick start

```sh
(cd crates/capture && cargo build --release --bin capture-fixture)
(cd crates/decode && cargo build --release)
hf download espetro/comilla-vsr-it --local-dir it
crates/capture/target/release/capture-fixture face.mp4 out
crates/decode/target/release/decode --model it/encoder_ctc.int8.onnx --tokens it/tokens.json --input out/crops.gray --mode beam
```

You need Rust and `ffmpeg`. With today's checkpoints, expect an empty line.

## Contribute

Recordings are what these models lack most. If you speak a language well and can give video under an open licence, or know a source that allows training, [open an issue](https://github.com/espetro/comilla-vsr/issues).

---

## The Comilla app for Mac

**Type with your lips on a Mac.** English only · Apple silicon · macOS 26.2+ · [v0.4.0](CHANGELOG.md) · [Español](README.es.md) · [User guide](docs/guide.md) · [Test results](docs/evaluation.md) · [Contribute](CONTRIBUTING.md)

The app uses a third-party English model for research and private study, not the checkpoints above.

Click a text field. Press <kbd>Ctrl</kbd> + <kbd>P</kbd> and mouth an English sentence. Comilla reads your lips with the camera. It types words at your cursor as the model settles on them. Press the same keys to stop. No microphone, clipboard or account required.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/ready-dark.png">
    <img src="docs/images/ready.png" width="364" alt="Comilla with the camera off, English dictation and both shortcuts enabled">
  </picture>
</p>

**Experimental.** Different words can look the same on your lips. Silent speech is especially difficult. Comilla can miss words or get a whole sentence wrong. Start with [saved phrases](docs/guide.md#saved-phrases). Check the text before you send it or run a command. See the [measurements and limitations](docs/evaluation.md).

### Install

Use an Apple silicon Mac with macOS 26.2 or later and a camera. Allow 3 GB of free space. You need internet access once for the 1 GB English model. Read the [model terms](docs/models.md) before installation. This build is for research and private study.

**[Download Comilla 0.4.0 for Mac](https://github.com/IgnacioNavarro/comilla/releases/download/v0.4.0/Comilla-0.4.0.dmg)** · [Verify the download](SECURITY.md#verify-the-download) · [Build from source](#build-from-source)

The disk image and the app have Developer ID signatures and Apple notarization tickets.

1. Save any unsent text. Quit Comilla or Silent Prompt if it is open.
2. Open `Comilla-0.4.0.dmg`. Drag **Comilla** to **Applications**. Eject the disk image.
3. Open **Comilla** from **Applications**. If prompted, click **Download English · 1 GB**. Comilla checks the files and prepares the model on this Mac.

The Mac download recognizes English only. [Spanish is a separate source beta](docs/models.md#spanish-beta). The [Spanish guide](README.es.md) also explains how to dictate in English.

### First use

1. Click **Continue to camera access**. Allow **Camera** when prompted.
2. For direct typing, click **Open Accessibility Settings**. Turn on **Comilla** in **Privacy & Security → Accessibility**. You can also practice inside Comilla with just the camera.
3. Click **Done**. Click a field in another app or an Orca prompt. The first update can replace selected text.
4. Press **Ctrl P** or **⌘P** (or the shortcuts you set in **Settings…**). Wait for the lip preview. Face the camera in good light. Mouth a short sentence such as “See you tomorrow.”
5. Keep the cursor in place. Pause between sentences. Press the shortcut again and wait for the last words. Comilla never presses Return.

**From the menu bar.** Click a text field. Click the smiling quotes and choose **Start dictation**. Use the same menu to stop, edit saved phrases or open **Setup…** again.

To [use a compatible English model](docs/models.md#custom-english-model), open **Settings… → Advanced**. You can switch back to the default there.

| If this happens | Try this |
| --- | --- |
| No words appear in the field | Check Accessibility. If it is on, [reconnect this copy](docs/guide.md#the-switch-is-on-but-typing-is-off). |
| You switched fields | Stop dictation. Click the intended field. Click **Insert** in the floating bar for the remaining words. |
| A shortcut conflicts | Turn it off, pick another combination in **Settings…**, or use **Start dictation**. |
| A sentence comes out wrong | Use **Saved phrases**. Save one short sentence per line. Enable **Match only these phrases**. Pause after each phrase. |

### Privacy

Comilla works offline after model setup. Camera frames and the last result stay in memory on your Mac. The app saves no clips. It keeps no transcript history unless you turn on **Settings… → Record history**, which is off by default. History holds the recognized text, the destination app’s identifier, timing and local counts in `~/Library/Application Support/Comilla`. It never holds video. **Reset…** in the same place deletes it. Comilla stores settings and saved phrases in local preferences. Reset history and clear sensitive phrases before you remove the app.

Accessibility lets Comilla read the active field and its selection. Comilla checks focus before writing. It refuses secure fields and secure keyboard input. Some editors do not support direct typing. The destination app controls what happens to text after insertion.

### Build from source

Use [Xcode](https://developer.apple.com/xcode/) 26.4 or later with Swift 6.3+ and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open Xcode once to complete setup. Select Xcode in **Settings → Locations → Command Line Tools**. If you have Homebrew, install uv with `brew install uv`.

[Download the source from GitHub](https://github.com/IgnacioNavarro/comilla/archive/refs/heads/main.zip). Unzip it in Downloads. Quit any running copy of Comilla. In Terminal, run the commands below.

```sh
cd ~/Downloads/comilla-main
Scripts/install.sh
open ~/Applications/Comilla.app
```

If you cloned the repository, start in its root and skip the first command. For `Comilla-0.4.0-source.zip`, use `cd ~/Downloads/Comilla-0.4.0` as the first command.

The installer downloads and verifies English at build time. It signs the app locally. It backs up the old copy in your home Applications folder before replacing it. Keep only one active installation. [Update, restore or remove Comilla](docs/guide.md#update-or-remove-comilla).

## Project

Read the [contributor guide](CONTRIBUTING.md) to build and test the app. See [how it works](CONTRIBUTING.md#how-it-works), the [release checklist](docs/releasing.md) and [security reporting instructions](SECURITY.md).

## License

The code is under the [MIT License](LICENSE). The ComillaVSR checkpoints are Apache-2.0, and their source videos keep their CC BY licence. The app's English and Spanish models, MLX and other third-party material have [separate terms](docs/models.md).

Do not use any of this to read the lips of people who have not agreed to it.
