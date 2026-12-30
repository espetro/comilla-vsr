"""Held-out test split of a training tree -> an eval suite for eval/run.py.

usage: build_eval.py TREE OUT_DIR LANG

Writes OUT_DIR/{clips/<id>.gray, references.jsonl, models/, suite.json}. Clips are
the centre 88x88 of the 96x96 crops, one byte per pixel, which is what the
compiled decode CLI reads. References are the tree's own transcripts.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

tree, out, lang = Path(sys.argv[1]), Path(sys.argv[2]).resolve(), sys.argv[3]
(out / "clips").mkdir(parents=True, exist_ok=True)
(out / "models").mkdir(exist_ok=True)

labels = sorted((tree / "labels").glob("*_test_transcript_lengths_*.csv"))
assert len(labels) == 1, f"expected one test label file, found {labels}"
refs = []
for dataset, rel, frames, _tokens in csv.reader(labels[0].open()):
    video = tree / dataset / rel
    text = tree / dataset / rel.replace("_video_", "_text_")
    cid = video.stem
    gray = out / "clips" / f"{cid}.gray"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", "crop=88:88:4:4,format=gray",
         "-f", "rawvideo", str(gray)],
        check=True,
    )
    assert gray.stat().st_size == int(frames) * 7744, f"{cid}: {gray.stat().st_size} bytes, {frames} frames"
    refs.append({"id": cid, "text": text.with_suffix(".txt").read_text(encoding="utf-8").strip()})

(out / "references.jsonl").write_text(
    "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refs), encoding="utf-8"
)
suite = {
    "id": f"vsr-youtube-{lang}",
    "title": f"YouTube-Commons held-out speakers ({lang}) vs the from-scratch checkpoint",
    "kind": "research-reference",
    "provenance": {
        "status": "accepted",
        "register": "docs/provenance-register.md (YouTube-Commons crops, CC BY 4.0)",
    },
    "lang": lang,
    "metric": "wer",
    "clips_dir": "clips",
    "references": "references.jsonl",
    "backend": {
        "kind": "command",
        "command": ["python3", "eval/backends/onnx.py"],
        "args": ["{clip}"],
        "env": {
            "COMILLA_EVAL_MODEL_PATH": str(out / "models" / "encoder_ctc.int8.onnx"),
            "COMILLA_EVAL_TOKENS_PATH": str(out / "models" / "tokens.json"),
            "COMILLA_EVAL_DECODER": str(out / "models" / "decoder_step.onnx"),
            "COMILLA_EVAL_DECODE_MODE": "beam",
        },
    },
    "thresholds": {},
    "notes": "Informational. Test speakers never appear in training. References are platform "
             "captions that passed a Parakeet (TDT 0.6b v3 or Ultra) agreement check, not manual transcripts, "
             "so this is not a shipping-gate number.",
}
(out / "suite.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
print(f"{len(refs)} clips -> {out}")
