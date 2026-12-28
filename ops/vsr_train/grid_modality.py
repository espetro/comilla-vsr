# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3"]
# ///
"""Audit GRID's usable modalities and write training-view manifests.

usage: grid_modality.py --data DIR

GRID has no naturally audio-only or video-only clips. Every accepted clip is an
audiovisual recording. The source modality reported here is therefore a technical
integrity classification: which streams survived preparation well enough to use.
The view manifests expose the three training presentations without copying media.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

try:
    import numpy as _np
except ImportError:  # the pure-Python measurement path is for unit tests
    _np = None

MIN_FRAMES = 70
AUDIO_ACTIVE_DBFS = -45.0
MIN_AUDIO_ACTIVE_FRACTION = 0.05
MIN_AUDIO_RMS_DBFS = -55.0
MAX_CLIPPING_FRACTION = 0.01
MAX_BLANK_FRAME_FRACTION = 0.20
FULL_SCALE = 32768.0

VIEW_ROLES = {
    "video": "recognizer_input",
    "audio": "teacher_or_control",
    "audiovisual": "research_pair",
}


def _flatten_pixels(frame) -> Iterable[int]:
    if isinstance(frame, (bytes, bytearray, memoryview)):
        yield from frame
        return
    try:
        iterator = iter(frame)
    except TypeError:
        yield int(frame)
        return
    for part in iterator:
        if isinstance(part, (bytes, bytearray, memoryview)):
            yield from part
        else:
            try:
                iter(part)
            except TypeError:
                yield int(part)
            else:
                yield from _flatten_pixels(part)


def measure_video(frames, valid_frames: int) -> dict:
    """Measure integrity only. Geometry and face quality belong to crop_video."""
    valid_frames = max(0, min(int(valid_frames), len(frames)))
    if valid_frames == 0:
        return {
            "frames": 0,
            "mean_intensity": 0.0,
            "zero_pixel_fraction": 1.0,
            "blank_frame_fraction": 1.0,
        }
    if _np is not None and isinstance(frames, _np.ndarray):
        active = frames[:valid_frames]
        pixels = int(active.size)
        zero_pixels = int((active == 0).sum())
        blank = _np.all(active == 0, axis=tuple(range(1, active.ndim)))
        return {
            "frames": valid_frames,
            "mean_intensity": round(float(active.mean()), 4),
            "zero_pixel_fraction": round(zero_pixels / max(1, pixels), 6),
            "blank_frame_fraction": round(float(blank.mean()), 6),
        }

    total = zero = blank_frames = 0
    intensity = 0.0
    for frame in frames[:valid_frames]:
        values = list(_flatten_pixels(frame))
        total += len(values)
        zero += sum(1 for value in values if value == 0)
        intensity += sum(values)
        blank_frames += int(bool(values) and all(value == 0 for value in values))
    return {
        "frames": valid_frames,
        "mean_intensity": round(intensity / max(1, total), 4),
        "zero_pixel_fraction": round(zero / max(1, total), 6),
        "blank_frame_fraction": round(blank_frames / valid_frames, 6),
    }


def measure_audio(samples, sample_count: int | None = None) -> dict:
    """Measure a mono int16 waveform. Silent padding is excluded when known."""
    count = len(samples) if sample_count is None else max(0, min(int(sample_count), len(samples)))
    if count == 0:
        return {
            "samples": 0,
            "rms_dbfs": -999.0,
            "peak_dbfs": -999.0,
            "active_fraction": 0.0,
            "clipping_fraction": 0.0,
        }
    active_threshold = FULL_SCALE * 10 ** (AUDIO_ACTIVE_DBFS / 20)
    if _np is not None and isinstance(samples, _np.ndarray):
        wave = samples[:count].astype(_np.float64)
        square_mean = float((wave * wave).mean())
        peak = float(_np.abs(wave).max())
        active = int((_np.abs(wave) >= active_threshold).sum())
        clipped = int((_np.abs(wave) >= 32767).sum())
    else:
        values = [int(samples[i]) for i in range(count)]
        square_mean = sum(value * value for value in values) / count
        peak = max(abs(value) for value in values)
        active = sum(1 for value in values if abs(value) >= active_threshold)
        clipped = sum(1 for value in values if abs(value) >= 32767)
    rms = math.sqrt(square_mean)
    return {
        "samples": count,
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-12) / FULL_SCALE), 3),
        "peak_dbfs": round(20 * math.log10(max(peak, 1e-12) / FULL_SCALE), 3),
        "active_fraction": round(active / count, 6),
        "clipping_fraction": round(clipped / count, 6),
    }


def alignment_metrics(words: Sequence[Sequence], frames: int) -> dict:
    if not words:
        return {"word_count": 0, "start_frame": None, "end_frame": None, "coverage": 0.0, "inside_clip": False}
    start = min(int(word[1]) for word in words)
    end = max(int(word[2]) for word in words)
    inside = 0 <= start < end <= int(frames)
    return {
        "word_count": len(words),
        "start_frame": start,
        "end_frame": end,
        "coverage": round((end - start) / max(1, int(frames)), 6),
        "inside_clip": inside,
    }


def measure_clip(video, wave, frames: int, words: Sequence[Sequence], sample_count: int | None = None) -> dict:
    video_metrics = measure_video(video, frames)
    audio_metrics = measure_audio(wave, sample_count)
    alignment = alignment_metrics(words, frames)
    video_ok = (
        int(frames) >= MIN_FRAMES
        and alignment["inside_clip"]
        and video_metrics["blank_frame_fraction"] <= MAX_BLANK_FRAME_FRACTION
    )
    audio_ok = (
        audio_metrics["rms_dbfs"] >= MIN_AUDIO_RMS_DBFS
        and audio_metrics["active_fraction"] >= MIN_AUDIO_ACTIVE_FRACTION
        and audio_metrics["clipping_fraction"] <= MAX_CLIPPING_FRACTION
    )
    if video_ok and audio_ok:
        source_modality = "audiovisual"
    elif video_ok:
        source_modality = "video-only"
    elif audio_ok:
        source_modality = "audio-only"
    else:
        source_modality = "unusable"
    views = []
    if video_ok:
        views.append("video")
    if audio_ok:
        views.append("audio")
    if video_ok and audio_ok:
        views.append("audiovisual")
    return {
        "source_modality": source_modality,
        "video_ok": video_ok,
        "audio_ok": audio_ok,
        "views": views,
        "video": video_metrics,
        "audio": audio_metrics,
        "alignment": alignment,
    }


def transcript(words: Sequence[Sequence]) -> str:
    return " ".join(str(word[0]) for word in words)


def view_rows(rows: Sequence[dict]) -> dict[str, list[dict]]:
    """Expand source rows into modality-specific training views without copying media."""
    views: dict[str, list[dict]] = {"video": [], "audio": [], "audiovisual": []}
    for row in rows:
        modality = row["modality"]
        base = {
            "id": row["id"],
            "speaker": row["speaker"],
            "split": row["split"],
            "source_row": row["row"],
            "source_modality": modality["source_modality"],
            "frames": row["frames"],
            "text": transcript(row["words"]),
        }
        for view in modality["views"]:
            views[view].append({**base, "input_modality": view, "role": VIEW_ROLES[view]})
    return views


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    partial.replace(path)


def scan_tree(data: Path) -> tuple[list[dict], dict]:
    if _np is None:
        raise SystemExit("grid_modality.py needs numpy to scan a prepared tree")
    rows = []
    for index in sorted(data.glob("s*/index.jsonl")):
        video = _np.load(index.parent / "video.npy")
        audio = _np.load(index.parent / "audio.npy")
        for line in index.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "modality" not in row:
                row["modality"] = measure_clip(
                    video[row["row"]],
                    audio[row["row"]],
                    row["frames"],
                    row["words"],
                    row.get("audio_samples"),
                )
            rows.append(row)
    source_counts = Counter(row["modality"]["source_modality"] for row in rows)
    split_counts = Counter(row["split"] for row in rows)
    views = view_rows(rows)
    report = {
        "clips": len(rows),
        "source_modality_counts": dict(sorted(source_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "view_counts": {name: len(items) for name, items in views.items()},
        "integrity_thresholds": {
            "min_frames": MIN_FRAMES,
            "audio_active_dbfs": AUDIO_ACTIVE_DBFS,
            "min_audio_active_fraction": MIN_AUDIO_ACTIVE_FRACTION,
            "min_audio_rms_dbfs": MIN_AUDIO_RMS_DBFS,
            "max_clipping_fraction": MAX_CLIPPING_FRACTION,
            "max_blank_frame_fraction": MAX_BLANK_FRAME_FRACTION,
        },
        "meaning": "source_modality is stream usability after preparation, not a property of the original corpus",
    }
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    rows, report = scan_tree(args.data)
    views = view_rows(rows)
    write_jsonl(args.data / "modality" / "index.jsonl", rows)
    for name, items in views.items():
        write_jsonl(args.data / "modality" / "views" / f"{name}.jsonl", items)
    report_path = args.data / "modality" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    partial = report_path.with_name(report_path.name + ".partial")
    partial.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(report_path)
    print(json.dumps(report, sort_keys=True), flush=True)
    print("GRID-MODALITY-DONE", flush=True)


if __name__ == "__main__":
    main()
