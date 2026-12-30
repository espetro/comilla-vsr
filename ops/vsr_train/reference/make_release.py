"""Package one language's reference checkpoint for Hugging Face.

usage: make_release.py LANG TREE_PREFIX

Reads eval/LANG/onnx, TREE_PREFIX-tree and -snapshot, and the last vsr-youtube-LANG
record in eval/results.jsonl. Writes release/comilla-vsr-LANG/. Refuses to package a
file that carries a local path.
"""

import csv
import json
import mmap
import os
import sys
from pathlib import Path

from sentencepiece import sentencepiece_model_pb2

B = Path(os.environ["COMILLA_WORK"])
W = Path(__file__).resolve().parents[3]
POOL = Path.home() / "comilla-datasets/comilla-ssl-pool/pool_manifest.jsonl"
NAMES = {"es": "Spanish", "fr": "French", "it": "Italian", "de": "German"}

lang, prefix = sys.argv[1], Path(sys.argv[2]).resolve()
name = NAMES[lang]
onnx, tree, snap = B / "eval" / lang / "onnx", Path(f"{prefix}-tree"), Path(f"{prefix}-snapshot")
out = B / "release" / f"comilla-vsr-{lang}"
if out.exists():
    raise SystemExit(f"refusing to overwrite {out}")


def rows_of(path):
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split(kind):
    paths = sorted((tree / "labels").glob(f"*_{kind}_transcript_lengths_*.csv"))
    if not paths:
        return []
    with paths[0].open() as fh:
        return [(Path(rel).stem, int(frames)) for _d, rel, frames, _t in csv.reader(fh)]


result = [r for r in rows_of(W / "eval/results.jsonl") if r["suite_id"] == f"vsr-youtube-{lang}"][-1]
train, test = split("train"), split("test")
if result["clips_scored"] != len(test) or result["clips_failed"]:
    raise SystemExit(f"eval record does not cover the test split: {result}")

manifest = [r for m in sorted(snap.glob("*/manifest.jsonl")) for r in rows_of(m)]
by_clip = {r["clip_id"]: r for r in manifest}
speakers = lambda clips: {by_clip[c]["speaker_id"] for c, _ in clips}
top_test = max(sum(by_clip[c]["speaker_id"] == s for c, _ in test) for s in speakers(test))
minutes = lambda clips: sum(f for _, f in clips) / 25 / 60

# Titles and channel names, where a candidate list on this machine has them.
titles = {}
for path in [*B.glob("harvest*/candidates/*.jsonl"), *B.glob("archive-es/candidates*.jsonl")]:
    for row in rows_of(path):
        if row.get("video_id"):
            titles[row["video_id"]] = (row.get("channel", ""), row.get("title", ""))

pool = rows_of(POOL)
used = {}
for rows, use in ((manifest, f"{name} fine-tuning and testing"), (pool, "encoder pretraining")):
    for r in rows:
        entry = used.setdefault(r["video_id"], {"channel_id": r["speaker_id"], "uses": set()})
        entry["uses"].add(use)

solo = len(speakers(test)) == 1
held_out = "one held-out speaker" if solo else "held-out speakers"
test_row = "1" if solo else f"{len(speakers(test))}, the largest with {top_test} clips"
absent = "The test speaker does not appear" if solo else "The test speakers do not appear"
caveat = ("All test clips come from that one speaker, so the number says little about other people."
          if solo else "With this few test speakers, treat the number as a rough indication.")

out.mkdir(parents=True)
for file in ("encoder_ctc.int8.onnx", "decoder_step.onnx", "tokens.json", "model.pth"):
    os.link(onnx / file, out / file)
# The tokenizer records the paths it was trained from; clear them.
spm = sentencepiece_model_pb2.ModelProto()  # pyrefly: ignore[missing-attribute]
spm.ParseFromString((tree / "labels/unigram5000.model").read_bytes())
spm.trainer_spec.ClearField("input")
spm.trainer_spec.ClearField("model_prefix")
(out / "spm.model").write_bytes(spm.SerializeToString())

with (out / "ATTRIBUTION.csv").open("w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["video_id", "url", "channel_id", "channel", "title", "license", "used_for"])
    for vid, entry in sorted(used.items()):
        channel, title = titles.get(vid, ("", ""))
        writer.writerow([vid, f"https://www.youtube.com/watch?v={vid}", entry["channel_id"], channel, title,
                         "Creative Commons Attribution (reuse allowed)", "; ".join(sorted(entry["uses"]))])

wer = result["value"]
(out / "README.md").write_text(f"""---
language: {lang}
license: apache-2.0
pipeline_tag: automatic-speech-recognition
tags: [lip-reading, visual-speech-recognition, research]
---

# Comilla VSR, {name} reference checkpoint

This model was trained to read {name} from mouth video, with no audio, and it did not learn to. On {held_out} it produces almost no text: word error rate is {wer:.1%}, and {result["deletions"]} of the {result["reference_units"]} reference words are simply missing from the output. It cannot be used for dictation or transcription. It is published as a record of where {name} stands with {minutes(train):.0f} minutes of training video.

## Result

| Metric | Value |
| --- | --- |
| Word error rate | {wer:.1%} |
| Test clips | {len(test)} ({minutes(test):.1f} min) |
| Test speakers | {test_row} |
| Training clips | {len(train)} ({minutes(train):.1f} min) |
| Training speakers | {len(speakers(train))} |

{absent} in the {name} training clips. The reference transcripts are YouTube captions that agreed with a local Parakeet model (NVIDIA TDT 0.6b v3 or Moondream Ultra), so they are not hand-checked. {caveat}

## Model

The architecture is the one in [auto_avsr](https://github.com/mpc001/auto_avsr): a 3D convolution front end, ResNet-18, a Conformer encoder and a Transformer decoder with CTC. The weights do not come from auto_avsr. The encoder was pretrained on 10.9 hours of unlabeled Creative Commons video and then fine-tuned on the {name} clips above. No research-only checkpoint or teacher was used.

Input is a 25 fps, 88x88 grayscale mouth crop of up to 16 seconds. Tokens are {"an" if name[0] in "AEIOU" else "a"} {name} SentencePiece unigram vocabulary.

## Files

- `model.pth`: PyTorch weights
- `encoder_ctc.int8.onnx`: encoder and CTC head, int8
- `decoder_step.onnx`: decoder, one step
- `tokens.json` and `spm.model`: vocabulary
- `ATTRIBUTION.csv`: every source video

The ONNX files are the ones the [Comilla](https://github.com/espetro/comilla) evaluation decoder runs.

## Data and credits

Video and captions were found through [YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons) and are marked Creative Commons Attribution by their uploaders. `ATTRIBUTION.csv` lists each video and its channel. Transcripts were checked with [Parakeet TDT 0.6b v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) by NVIDIA or [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra), Moondream's post-trained version of it (both CC BY 4.0). The training code builds on auto_avsr (Apache-2.0).

## License

The weights are released under Apache-2.0. The source videos keep their own Creative Commons Attribution license.

Do not use this model to read the lips of people who have not agreed to it.
""", encoding="utf-8")

leaks = []
for path in sorted(out.iterdir()):
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for needle in (b"/Users/", b"/Volumes/", Path.home().name.encode()):
            if data.find(needle) >= 0:
                leaks.append((path.name, needle.decode()))
if leaks:
    raise SystemExit(f"local paths found, do not upload: {leaks}")
print(f"{out}: WER {wer:.4f}, {len(train)} train, {len(test)} test, {len(used)} source videos")
