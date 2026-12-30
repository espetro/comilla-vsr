"""Low-label GRID data loading through modality views. Torch-dependent tests skip when absent."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VSR = ROOT / "ops" / "vsr_train"
if str(VSR) not in sys.path:
    sys.path.insert(0, str(VSR))

try:
    import numpy as np

    import lowlabel
    import lowlabel_decode

    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def source_row(row: int, split: str) -> dict:
    return {
        "id": f"s3_clip{row}",
        "speaker": 3,
        "split": split,
        "row": row,
        "frames": 75,
        "words": [["bin", 1, 5], ["blue", 5, 9], ["at", 9, 12], ["f", 12, 15], ["two", 15, 20], ["now", 20, 25]],
    }


def view_row(source: dict) -> dict:
    return {
        "id": source["id"],
        "speaker": source["speaker"],
        "split": source["split"],
        "source_row": source["row"],
        "source_modality": "audiovisual",
        "frames": source["frames"],
        "text": "bin blue at f two now",
        "input_modality": "video",
        "role": "recognizer_input",
    }


def write_tree(root: Path, views: list[dict] | None) -> list[dict]:
    speaker = root / "s3"
    speaker.mkdir(parents=True)
    np.save(speaker / "video.npy", np.zeros((2, 75, 96, 96), dtype=np.uint8))
    rows = [source_row(0, "train"), source_row(1, "seen")]
    write_jsonl(speaker / "index.jsonl", rows)
    if views is not None:
        write_jsonl(root / "modality" / "views" / "video.jsonl", views)
    return rows


@unittest.skipUnless(HAVE_DEPS, "numpy or torch is not installed")
class ModalityViewDataTests(unittest.TestCase):
    def test_training_rows_come_from_the_video_view_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = write_tree(root, [view_row(source_row(0, "train"))])
            data = lowlabel.Data(root, None)
            self.assertEqual([row["id"] for row in data.splits["train"]], [rows[0]["id"]])
            self.assertEqual(data.splits["seen"], [])
            self.assertEqual(data.splits["unseen"], [])

    def test_missing_view_manifest_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_tree(root, None)
            with self.assertRaises(SystemExit):
                lowlabel.Data(root, None)

    def test_mismatched_view_row_is_an_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            view = view_row(source_row(0, "train"))
            view["source_row"] = 1
            write_tree(root, [view])
            with self.assertRaises(SystemExit):
                lowlabel.Data(root, None)

    def test_eval_materialization_matches_the_view_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = write_tree(root, [view_row(source_row(0, "train")), view_row(source_row(1, "seen"))])
            clip = root / "eval" / "seen" / "clips" / f"{rows[1]['id']}.gray"
            clip.parent.mkdir(parents=True)
            clip.write_bytes(b"clip")
            run = root / "run"
            clips, references = lowlabel_decode.write_view_eval(run, root, "seen", "video")
            self.assertEqual([path.name for path in clips.iterdir()], [clip.name])
            self.assertEqual(json.loads(references.read_text().strip()), {"id": rows[1]["id"], "text": "bin blue at f two now"})


if __name__ == "__main__":
    unittest.main()
