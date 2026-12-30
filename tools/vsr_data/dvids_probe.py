# /// script
# requires-python = ">=3.11"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "opencv-python-headless>=4.9,<5"]
# ///
"""Bounded public-page probe for DVIDS access, captions, face yield and speaker spread.

    uv run tools/vsr_data/dvids_probe.py collect WORK_DIR --sample-size 120
    uv run tools/vsr_data/dvids_probe.py measure WORK_DIR
    uv run tools/vsr_data/dvids_probe.py report WORK_DIR

The probe deliberately does not use the API keyless search endpoint or the robots-blocked
/download paths. It samples video page URLs from the public video sitemaps, parses each
asset page, fetches the player caption endpoint named by that page, and range-seeks the
public MP4 for a small number of caption-time frames. No media is stored.

Speaker-spread aggregates are clustered in memory, so a final report should run
`measure --refresh` after rights reclassification or probe-parameter changes; otherwise the
aggregate covers only rows measured in that invocation.

`candidate` in rights_status is not legal acceptance. It means only that the mechanical
per-asset screen found an ordinary "Video by" credit and no explicit third-party marker.
DVIDS requires a per-asset rights check before training use, and the licence note still
leaves timed-caption coverage unconfirmed.
"""

from __future__ import annotations

import argparse
import html
import json
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import youtube_fetch as yf  # noqa: E402
import asr_validate as av  # noqa: E402

USER_AGENT = "comilla-vsr-research/0.1 (+https://github.com/espetro/comilla-vsr)"
SITEMAP_INDEX = "https://www.dvidshub.net/sitemap.xml"
VIDEO_SITEMAP = re.compile(r"https://www\.dvidshub\.net/sitemap-videos-\d+\.xml")
LOC = re.compile(r"<loc>(https://www\.dvidshub\.net/video/[^<]+)</loc>")
TAG = re.compile(r"<[^>]+>")

# Explicit markers that make the per-asset screen fail. "Courtesy" is not one of them:
# DVIDS uses it as a credit form for material supplied by a unit. It means the provenance
# needs review, not automatically that a non-government rights holder made the asset.
THIRD_PARTY = re.compile(
    r"(getty images|associated press|\bap\b|reuters|agence france|\bafp\b|"
    r"all rights reserved|used with permission|copyright\s*[©(c]|authorized for do.w assistance)",
    re.IGNORECASE,
)
EXTERNAL_ENTITY = re.compile(r"(\bnato\b|natochannel|foreign ministry|ministry of defence)", re.IGNORECASE)

# Stable-ish FaceMesh points: eye corners, nose, forehead/chin and face oval sides.
# They are used only for anonymous same/different clustering inside this probe.
SHAPE_POINTS = [33, 263, 1, 2, 98, 327, 152, 10, 234, 454, 127, 356]


def clean_html(fragment: str) -> str:
    return " ".join(html.unescape(TAG.sub(" ", fragment)).split())


def first(pattern: str, text: str, flags: int = re.IGNORECASE | re.DOTALL) -> str | None:
    match = re.search(pattern, text, flags)
    return clean_html(match.group(1)) if match else None


def table_field(page: str, name: str) -> str | None:
    return first(r"<td>\s*" + re.escape(name) + r":\s*</td>\s*<td>(.*?)</td>", page)


def parse_length(value: str | None) -> float | None:
    if not value:
        return None
    parts = [int(part) for part in value.strip().split(":") if part.strip().isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return None


def tag_attrs(tag: str) -> dict[str, str]:
    return {name.lower(): html.unescape(value) for name, value in re.findall(r"([A-Za-z_:-]+)=\"([^\"]*)\"", tag)}


def parse_asset(page: str, url: str) -> dict[str, Any]:
    """Parse the public video asset page into the fields the probe needs."""
    asset_id = re.search(r"/video/(\d+)", url)
    h3s = [clean_html(match.group(1)) for match in re.finditer(r"<h3[^>]*>(.*?)</h3>", page, re.IGNORECASE | re.DOTALL)]
    credit = ""
    for text in h3s:
        lower = text.lower()
        if lower.startswith(("video by", "courtesy", "produced by")):
            credit = text
            break
    unit = first(r"<h3[^>]*class=\"[^\"]*the_unit[^\"]*\"[^>]*>(.*?)</h3>", page) or ""
    if not unit:
        for index, text in enumerate(h3s[:-1]):
            if text == credit:
                unit = h3s[index + 1]
                break
    mp4 = None
    for match in re.finditer(r"<source\b[^>]*>", page, re.IGNORECASE):
        attrs = tag_attrs(match.group(0))
        src = attrs.get("src", "")
        if ".mp4" in src.lower():
            mp4 = src
            break
    caption_url = None
    caption_lang = None
    for match in re.finditer(r"<track\b[^>]*>", page, re.IGNORECASE):
        attrs = tag_attrs(match.group(0))
        if attrs.get("kind", "").lower() == "captions" and attrs.get("src"):
            caption_url = attrs["src"]
            caption_lang = attrs.get("srclang")
            break
    if caption_url and caption_url.startswith("/"):
        caption_url = "https://www.dvidshub.net" + caption_url
    incomplete_download = bool(re.search(
        r"<li[^>]*class=\"[^\"]*closedcaptionIncomplete[^\"]*\"[^>]*>.*?/download/video_srt/",
        page,
        re.IGNORECASE | re.DOTALL,
    ))
    asset = {
        "asset_id": asset_id.group(1) if asset_id else url.rstrip("/").rsplit("/", 1)[-1],
        "url": url,
        "title": first(r"<h1[^>]*>(.*?)</h1>", page) or "",
        "category": table_field(page, "Category") or "",
        "date_taken": table_field(page, "Date Taken") or "",
        "length_text": table_field(page, "Length") or "",
        "length_seconds": parse_length(table_field(page, "Length")),
        "filename": table_field(page, "Filename") or "",
        "credit": credit,
        "unit": unit,
        "mp4_url": mp4,
        "caption_url": caption_url,
        "caption_lang": caption_lang,
        "caption_present": caption_url is not None,
        "caption_unreviewed": bool(caption_url and incomplete_download),
        "caption_reviewed": bool(caption_url and not incomplete_download),
    }
    asset.update(rights_screen(asset))
    return asset


def rights_screen(asset: dict[str, Any]) -> dict[str, Any]:
    """Mechanical first-pass rights screen, conservative but not proof of clearance."""
    evidence = " ".join(str(asset.get(key, "")) for key in ("credit", "unit", "title"))
    marker = THIRD_PARTY.search(evidence)
    if marker:
        return {"rights_status": "reject", "rights_reason": f"explicit third-party marker: {marker.group(0)}"}
    production_evidence = " ".join(str(asset.get(key, "")) for key in ("credit", "unit"))
    external = EXTERNAL_ENTITY.search(production_evidence)
    if external:
        return {"rights_status": "reject", "rights_reason": f"non-US or unclear external producer: {external.group(0)}"}
    credit = str(asset.get("credit", ""))
    if credit.lower().startswith("video by") and asset.get("unit"):
        return {"rights_status": "candidate", "rights_reason": "ordinary Video by credit, no explicit third-party marker"}
    if credit.lower().startswith("courtesy") and asset.get("unit"):
        return {"rights_status": "review", "rights_reason": "courtesy credit needs provenance review before training use"}
    if credit:
        return {"rights_status": "review", "rights_reason": "unusual credit form"}
    return {"rights_status": "review", "rights_reason": "missing production credit"}


_STAMP = re.compile(
    r"(?:(\d+):)?(\d+):(\d+)[.,](\d+)\s*-->\s*(?:(\d+):)?(\d+):(\d+)[.,](\d+)"
)


def stamp(hour: str | None, minute: str, second: str, fraction: str) -> float:
    return (int(hour or 0) * 3600 + int(minute) * 60 + int(second)
            + int(fraction.ljust(3, "0")[:3]) / 1000)


def parse_vtt(raw: str) -> list[yf.Cue]:
    """DVIDS WebVTT, whose cues usually use mm:ss.mmm rather than hh:mm:ss.mmm."""
    cues: list[yf.Cue] = []
    for block in re.split(r"\n\s*\n", raw):
        match = _STAMP.search(block)
        if not match:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = match.groups()
        text = yf.clean_text(TAG.sub("", block[match.end():]))
        if text:
            cues.append(yf.Cue(stamp(h1, m1, s1, ms1), stamp(h2, m2, s2, ms2), text))
    return cues


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    if high == low:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def caption_stats(cues: list[yf.Cue], duration: float | None) -> dict[str, Any]:
    ordered = sorted(cues, key=lambda cue: cue.start)
    union: list[list[float]] = []
    for cue in ordered:
        if not union or cue.start > union[-1][1]:
            union.append([cue.start, cue.end])
        else:
            union[-1][1] = max(union[-1][1], cue.end)
    captioned = sum(end - start for start, end in union)
    durations = [max(0.0, cue.end - cue.start) for cue in ordered]
    windows = yf.windows_from_cues(ordered) if ordered else []
    stats: dict[str, Any] = {
        "caption_cues": len(ordered),
        "caption_seconds": captioned,
        "caption_first_start": ordered[0].start if ordered else None,
        "caption_last_end": ordered[-1].end if ordered else None,
        "cue_duration_median": percentile(durations, 0.5),
        "cue_duration_p90": percentile(durations, 0.9),
        "cue_duration_max": max(durations) if durations else None,
        "window_count": len(windows),
        "window_seconds": sum(window.end - window.start for window in windows),
    }
    if duration:
        clipped = sum(max(0.0, min(window.end, duration) - max(0.0, window.start)) for window in windows)
        stats["window_seconds"] = clipped
        stats["caption_coverage"] = min(1.0, captioned / duration)
        stats["window_coverage"] = min(1.0, clipped / duration)
        stats["caption_end_delta"] = duration - (ordered[-1].end if ordered else 0.0)
    return stats


def caption_sample_times(cues: list[yf.Cue], duration: float, count: int) -> list[float]:
    """Evenly spread sample times over caption cue midpoints."""
    midpoints = sorted({
        min(max((cue.start + cue.end) / 2, 0.0), max(0.0, duration - 0.05))
        for cue in cues
        if cue.end > cue.start
    })
    if len(midpoints) <= count:
        return midpoints
    indexes = sorted({round(i * (len(midpoints) - 1) / (count - 1)) for i in range(count)}) if count > 1 else [len(midpoints) // 2]
    return [midpoints[i] for i in indexes]


def detect_faces(detector: Any, mp: Any, rgb: Any) -> list[Any]:
    """Tiled face detection copied from the House measurement to catch small wide-frame faces."""
    height, width = rgb.shape[:2]
    import numpy as np

    # Try the full frame first. Most DVIDS talking-head shots have one close face and do
    # not need the expensive tiled path; tiling remains the fallback for small wide-shot
    # faces and for confirming crowded frames.
    direct = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if direct.face_landmarks:
        return [np.array([[p.x * width, p.y * height] for p in landmarks])
                for landmarks in direct.face_landmarks]
    tile_w, tile_h = width // 2, height // 2
    step_x, step_y = tile_w // 2, tile_h // 2
    faces: list[Any] = []
    centres: list[Any] = []
    for top in range(0, max(1, height - tile_h + 1), step_y):
        for left in range(0, max(1, width - tile_w + 1), step_x):
            bottom = min(height, top + tile_h)
            right = min(width, left + tile_w)
            patch = rgb[top:bottom, left:right]
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=patch))
            for landmarks in result.face_landmarks:
                points = np.array([[p.x * (right - left) + left, p.y * (bottom - top) + top]
                                   for p in landmarks])
                low, high = points.min(axis=0), points.max(axis=0)
                extent = float(max(high - low))
                if extent <= 0:
                    continue
                centre = (low + high) / 2.0
                if any(np.linalg.norm(centre - other) < extent for other in centres):
                    continue
                faces.append(points)
                centres.append(centre)
    return faces


def face_descriptor(points: Any) -> Any | None:
    """Anonymous normalized face-shape vector used only to estimate speaker spread."""
    import numpy as np

    eye_a, eye_b = points[33], points[263]
    scale = float(np.linalg.norm(eye_b - eye_a))
    if scale <= 1e-6:
        return None
    centre = (eye_a + eye_b) / 2.0
    selected = points[SHAPE_POINTS]
    return ((selected - centre) / scale).reshape(-1)


def cluster_vectors(vectors: list[Any], threshold: float = 0.45) -> list[int]:
    """Greedy Euclidean clustering of normalized shape vectors.

    This is an approximate diversity measurement, not identification. The threshold is
    intentionally conservative enough to split visibly different face shapes in the probe.
    """
    import numpy as np

    centroids: list[Any] = []
    labels: list[int] = []
    counts: list[int] = []
    for vector in vectors:
        best_label, best_distance = -1, float("inf")
        for label, centroid in enumerate(centroids):
            distance = float(np.linalg.norm(vector - centroid))
            if distance < best_distance:
                best_label, best_distance = label, distance
        if best_label >= 0 and best_distance <= threshold:
            labels.append(best_label)
            counts[best_label] += 1
            centroids[best_label] += (vector - centroids[best_label]) / counts[best_label]
        else:
            labels.append(len(centroids))
            centroids.append(vector.copy())
            counts.append(1)
    return labels


def measure_faces(mp4_url: str, times: list[float], model: Path, max_width: int = 960) -> dict[str, Any]:
    """Measure exactly-one-face yield at caption-time frame samples without storing video."""
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)), num_faces=4)
    )
    capture = cv2.VideoCapture(mp4_url)
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not open the remote MP4")
    total = read_errors = any_face = one_face = frontal = 0
    sizes: list[float] = []
    descriptors: list[Any] = []
    for second in times:
        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = capture.read()
        total += 1
        if not ok:
            read_errors += 1
            continue
        height, width = frame.shape[:2]
        if width > max_width:
            scale = max_width / width
            frame = cv2.resize(frame, (max_width, max(1, round(height * scale))))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detect_faces(detector, mp, rgb)
        if faces:
            any_face += 1
        if len(faces) != 1:
            continue
        one_face += 1
        points = faces[0]
        low, high = points.min(axis=0), points.max(axis=0)
        extent = float(max(high - low))
        sizes.append(extent)
        centre_offset = abs(points[1][0] - (low[0] + high[0]) / 2) / extent if extent else 1.0
        if centre_offset < 0.22 and extent > 0.06 * max(rgb.shape[:2]):
            frontal += 1
        vector = face_descriptor(points)
        if vector is not None:
            descriptors.append(vector)
    capture.release()
    local_labels = cluster_vectors(descriptors) if descriptors else []
    representatives: list[Any] = []
    for label in sorted(set(local_labels)):
        group = [vector for vector, vector_label in zip(descriptors, local_labels) if vector_label == label]
        representatives.append(sum(group) / len(group))
    return {
        "face_frames": total,
        "face_read_errors": read_errors,
        "any_face_fraction": any_face / total if total else 0.0,
        "one_face_fraction": one_face / total if total else 0.0,
        "frontal_face_fraction": frontal / total if total else 0.0,
        "median_face_px": float(np.median(sizes)) if sizes else 0.0,
        "visual_speaker_clusters_in_asset": len(set(local_labels)),
        "_speaker_representatives": representatives,
    }


def request(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sitemap_urls(work: Path, refresh: bool = False) -> list[str]:
    cache = work / "sitemaps"
    cache.mkdir(parents=True, exist_ok=True)
    index_path = cache / "sitemap.xml"
    if refresh or not index_path.exists():
        index_path.write_bytes(request(SITEMAP_INDEX, timeout=60))
    index = index_path.read_text(encoding="utf-8", errors="replace")
    shards = sorted(set(VIDEO_SITEMAP.findall(index)), key=lambda url: int(url.rsplit("-", 1)[-1].split(".", 1)[0]))
    if not shards:
        raise RuntimeError("the sitemap index did not name any video shards")
    urls: list[str] = []
    for shard in shards:
        name = shard.rsplit("/", 1)[-1]
        path = cache / name
        if refresh or not path.exists():
            path.write_bytes(request(shard, timeout=90))
            time.sleep(0.5)
        urls.extend(LOC.findall(path.read_text(encoding="utf-8", errors="replace")))
    return urls


def collect(args: argparse.Namespace) -> int:
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    urls = sitemap_urls(work, refresh=args.refresh_sitemaps)
    rng = random.Random(args.seed)
    chosen = set(rng.sample(urls, min(args.sample_size, len(urls))))
    out_path = work / "assets.jsonl"
    existing = {row.get("url") for row in read_jsonl(out_path)}
    fetched = errors = 0
    for index, url in enumerate(sorted(chosen)):
        if url in existing and not args.refresh_assets:
            continue
        try:
            page = request(url).decode("utf-8", "replace")
            row = parse_asset(page, url)
            row["sample_index"] = index
            fetched += 1
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError) as error:
            row = {"url": url, "sample_index": index, "fetch_error": str(error)}
            errors += 1
        append_jsonl(out_path, row)
        time.sleep(args.sleep)
    rows = read_jsonl(out_path)
    write_json(work / "collect-summary.json", {
        "catalog_urls": len(urls),
        "sample_requested": len(chosen),
        "sample_rows": len(rows),
        "newly_fetched": fetched,
        "new_errors": errors,
        "caption_present": sum(1 for row in rows if row.get("caption_present")),
        "metadata_errors": sum(1 for row in rows if row.get("fetch_error")),
    })
    print(json.dumps({"catalog_urls": len(urls), "sample_rows": len(rows), "newly_fetched": fetched, "errors": errors}))
    return 0


def measure_one(asset: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    row = dict(asset)
    row.pop("_speaker_representatives", None)
    try:
        raw = request(asset["caption_url"]).decode("utf-8", "replace")
        cues = parse_vtt(raw)
        row.update(caption_stats(cues, asset.get("length_seconds")))
        row["caption_fetch"] = "ok"
        duration = float(asset.get("length_seconds") or 0.0)
        eligible = asset.get("rights_status") in {"candidate", "review"} and duration > 0 and asset.get("mp4_url")
        row["probe_eligible"] = bool(eligible)
        if eligible and not args.no_media:
            times = caption_sample_times(cues, duration, args.frames_per_asset)
            face = measure_faces(asset["mp4_url"], times, args.face_model)
            row.update(face)
            row["accepted_seconds"] = row.get("window_seconds", 0.0) * row.get("one_face_fraction", 0.0)
        else:
            row["accepted_seconds"] = 0.0
    except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError, OSError) as error:
        row["measure_error"] = str(error)
        row["accepted_seconds"] = 0.0
    return row


def summarize(work: Path) -> dict[str, Any]:
    assets = read_jsonl(work / "assets.jsonl")
    measured = {row.get("asset_id"): row for row in read_jsonl(work / "measured.jsonl")}
    source_seconds = sum(float(row.get("length_seconds") or 0.0) for row in assets if not row.get("fetch_error"))
    rights_counts: dict[str, int] = {}
    windows_by_status: dict[str, float] = {}
    measured_windows_by_status: dict[str, float] = {}
    face_weighted_by_status: dict[str, float] = {}
    accepted_by_status: dict[str, float] = {}
    cue_durations: list[float] = []
    caption_coverages: list[float] = []
    end_deltas: list[float] = []
    caption_ok = caption_errors = 0
    for asset in assets:
        status = asset.get("rights_status", "error")
        rights_counts[status] = rights_counts.get(status, 0) + 1
        row = measured.get(asset.get("asset_id"))
        if not row:
            continue
        if row.get("caption_fetch") == "ok":
            caption_ok += 1
            if row.get("caption_coverage") is not None:
                caption_coverages.append(row["caption_coverage"])
            if row.get("caption_end_delta") is not None:
                end_deltas.append(abs(row["caption_end_delta"]))
        else:
            caption_errors += 1
        windows = float(row.get("window_seconds") or 0.0)
        windows_by_status[status] = windows_by_status.get(status, 0.0) + windows
        if row.get("face_frames"):
            measured_windows_by_status[status] = measured_windows_by_status.get(status, 0.0) + windows
            face = windows * float(row.get("one_face_fraction") or 0.0)
            face_weighted_by_status[status] = face_weighted_by_status.get(status, 0.0) + face
            accepted_by_status[status] = accepted_by_status.get(status, 0.0) + float(row.get("accepted_seconds") or 0.0)
        if row.get("cue_duration_median") is not None:
            cue_durations.append(float(row["cue_duration_median"]))
    caption_count = sum(1 for row in assets if row.get("caption_present"))
    reviewed_count = sum(1 for row in assets if row.get("caption_reviewed"))
    media_measured = sum(1 for row in measured.values() if row.get("face_frames"))
    candidate_accepted = accepted_by_status.get("candidate", 0.0)
    review_accepted = accepted_by_status.get("review", 0.0)
    potential_accepted = candidate_accepted + review_accepted
    candidate_windows = windows_by_status.get("candidate", 0.0)
    review_windows = windows_by_status.get("review", 0.0)
    candidate_measured_windows = measured_windows_by_status.get("candidate", 0.0)
    all_measured_windows = sum(measured_windows_by_status.values())
    all_face_weighted = sum(face_weighted_by_status.values())
    result = {
        "sample_assets": len(assets),
        "metadata_errors": sum(1 for row in assets if row.get("fetch_error")),
        "source_hours": source_seconds / 3600,
        "caption_present_assets": caption_count,
        "caption_present_fraction": caption_count / len(assets) if assets else 0.0,
        "caption_reviewed_assets": reviewed_count,
        "caption_reviewed_fraction_among_captioned": reviewed_count / caption_count if caption_count else 0.0,
        "rights_counts": rights_counts,
        "caption_fetch_ok": caption_ok,
        "caption_fetch_errors": caption_errors,
        "media_measured_assets": media_measured,
        "caption_coverage_median": percentile(caption_coverages, 0.5),
        "caption_end_delta_abs_median": percentile(end_deltas, 0.5),
        "asset_cue_duration_median_median": percentile(cue_durations, 0.5),
        "candidate_window_hours_before_face": candidate_windows / 3600,
        "review_window_hours_before_face": review_windows / 3600,
        "accepted_hours": candidate_accepted / 3600,
        "accepted_minutes_per_source_hour": candidate_accepted / source_seconds * 60 if source_seconds else 0.0,
        "data_yield_fraction": candidate_accepted / source_seconds if source_seconds else 0.0,
        "review_accepted_hours": review_accepted / 3600,
        "potential_accepted_hours_if_review_cleared": potential_accepted / 3600,
        "potential_minutes_per_source_hour_if_review_cleared": potential_accepted / source_seconds * 60 if source_seconds else 0.0,
        "potential_data_yield_fraction_if_review_cleared": potential_accepted / source_seconds if source_seconds else 0.0,
        "speaking_face_yield_on_candidate_windows": (
            face_weighted_by_status.get("candidate", 0.0) / candidate_measured_windows
            if candidate_measured_windows else None
        ),
        "speaking_face_yield_on_measured_windows": all_face_weighted / all_measured_windows if all_measured_windows else None,
    }
    return result


def overlapping_cues(cues: list[yf.Cue], window: yf.Window) -> list[yf.Cue]:
    """Cues contributing speech to a caption window, in time order."""
    return [cue for cue in sorted(cues, key=lambda c: c.start)
            if cue.end > window.start + 0.01 and cue.start < window.end - 0.01]


def select_asr_cases(assets: list[dict[str, Any]], measured: list[dict[str, Any]],
                     sample_assets: int, seed: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Deterministic captioned candidate/review cases for the bounded ASR spot check."""
    measured_by_id = {row.get("asset_id"): row for row in measured}
    eligible = []
    for asset in assets:
        row = measured_by_id.get(asset.get("asset_id"))
        if not row or row.get("caption_fetch") != "ok" or not row.get("window_count"):
            continue
        if not media_eligible(asset):
            continue
        eligible.append((asset, row))
    eligible.sort(key=lambda pair: int(pair[0].get("asset_id") or 0))
    if len(eligible) <= sample_assets:
        return eligible
    indexes = sorted(random.Random(seed).sample(range(len(eligible)), sample_assets))
    return [eligible[index] for index in indexes]


def choose_asr_window(cues: list[yf.Cue], duration: float, rng: random.Random | None = None) -> yf.Window | None:
    """Choose one bounded continuous-speech window, preferring the asset middle over the title."""
    windows = yf.windows_from_cues(cues)
    if not windows:
        return None
    centre = duration / 2 if duration else sum(w.end for w in windows) / len(windows) / 2
    ranked = sorted(windows, key=lambda window: (abs((window.start + window.end) / 2 - centre),
                                                 -(window.end - window.start)))
    return ranked[0]


def extract_audio_window(mp4_url: str, window: yf.Window, wav: Path, timeout: int = 180) -> bool:
    """Range-seek the remote MP4 and write only mono 16 kHz audio for validation."""
    wav.parent.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y",
         "-ss", f"{max(0.0, window.start):.3f}", "-i", mp4_url,
         "-t", f"{max(0.1, window.end - window.start):.3f}",
         "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        capture_output=True, timeout=timeout,
    )
    return done.returncode == 0 and wav.exists() and wav.stat().st_size > 1000


def transcribe_wavs(items: list[tuple[str, Path]], asr_bin: Path, model: Path,
                    threads: int, scratch: Path, timeout: int = 3600) -> dict[str, dict[str, Any]]:
    """Batch local Parakeet transcription. ASR text is a validation signal, never a label."""
    listing = scratch / "asr-batch.list"
    listing.write_text("".join(f"{wav}\n" for _key, wav in items), encoding="utf-8")
    done = subprocess.run(
        [str(asr_bin), "-m", str(model), "--backend", "cpu", "--threads", str(threads),
         "--batch", str(listing), "--batch-jsonl", "--timestamps", "segment"],
        capture_output=True, text=True, timeout=timeout,
    )
    if done.returncode != 0:
        raise RuntimeError(f"ASR failed ({done.returncode}): {done.stderr[-1000:]}")
    rows = (json.loads(line) for line in done.stdout.splitlines() if line.startswith('{"file"'))
    by_wav = {Path(row["file"]): row for row in rows if "file" in row}
    return {key: by_wav[wav] for key, wav in items if wav in by_wav}


def asr_probe_inner(args: argparse.Namespace) -> int:
    """Spot-check caption text and rough timing against local ASR without storing media."""
    work = args.work_dir
    assets = read_jsonl(work / "assets.jsonl")
    measured = read_jsonl(work / "measured.jsonl")
    cases = select_asr_cases(assets, measured, args.sample_assets, args.seed)
    rng = random.Random(args.seed + 1)
    scratch = work / "asr-scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    items: list[tuple[str, Path]] = []
    pending: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for asset, _measured_row in cases:
        asset_id = str(asset.get("asset_id"))
        base = {
            "asset_id": asset_id,
            "category": asset.get("category"),
            "rights_status": asset.get("rights_status"),
            "caption_reviewed": bool(asset.get("caption_reviewed")),
        }
        try:
            cues = parse_vtt(request(asset["caption_url"]).decode("utf-8", "replace"))
            duration = float(asset.get("length_seconds") or 0.0)
            window = choose_asr_window(cues, duration, rng)
            if window is None:
                rows.append({**base, "verdict": "no_media", "reasons": ["no caption window"]})
                continue
            key = f"{len(items):02d}-{asset_id}"
            wav = scratch / f"{key}.wav"
            if not extract_audio_window(str(asset.get("mp4_url")), window, wav):
                rows.append({**base, "verdict": "no_media", "reasons": ["audio extraction failed"],
                             "window_start": round(window.start, 3), "window_end": round(window.end, 3)})
                continue
            first_cues = overlapping_cues(cues, window)
            first_caption_offset = (first_cues[0].start - window.start) if first_cues else None
            pending[key] = {**base, "window": window, "wav": wav,
                            "window_start": round(window.start, 3), "window_end": round(window.end, 3),
                            "window_seconds": round(window.end - window.start, 3),
                            "caption_words": len(av.normalize(window.text, "en")),
                            "first_caption_offset": first_caption_offset}
            items.append((key, wav))
        except (urllib.error.URLError, TimeoutError, RuntimeError, ValueError, OSError,
                subprocess.TimeoutExpired) as error:
            rows.append({**base, "verdict": "no_media", "reasons": [str(error)[:160]]})
    heard = transcribe_wavs(items, args.asr_bin, args.model, args.threads, scratch) if items else {}
    for key, case in pending.items():
        result = heard.get(key)
        if result is None or "text" not in result:
            rows.append({k: v for k, v in case.items() if k not in {"window", "wav"}})
            rows[-1].update(verdict="no_media", reasons=["asr missing"])
            continue
        scores = av.score(case["window"].text, result["text"], "en")
        label, reasons = av.verdict(case["window"].text, scores,
                                    pass_at=args.pass_at, reject_at=args.reject_at)
        segments = result.get("segments") or []
        first_asr_start = None
        if segments and segments[0].get("t0_ms") is not None:
            first_asr_start = float(segments[0]["t0_ms"]) / 1000
        start_delta = None
        if first_asr_start is not None and case.get("first_caption_offset") is not None:
            start_delta = first_asr_start - float(case["first_caption_offset"])
        row = {k: v for k, v in case.items() if k not in {"window", "wav"}}
        row.update(verdict=label, reasons=reasons, **scores,
                   first_asr_start=first_asr_start,
                   caption_asr_start_delta=start_delta,
                   asr_model=args.model.name)
        rows.append(row)
    write_jsonl(work / "asr.jsonl", rows)
    scored = [row for row in rows if row.get("core_mismatch") is not None]
    verdict_counts: dict[str, int] = {}
    for row in rows:
        verdict_counts[row.get("verdict", "unknown")] = verdict_counts.get(row.get("verdict", "unknown"), 0) + 1
    deltas = [abs(float(row["caption_asr_start_delta"])) for row in scored
              if row.get("caption_asr_start_delta") is not None]
    summary = {
        "sample_assets_requested": args.sample_assets,
        "cases_selected": len(cases),
        "rows": len(rows),
        "verdict_counts": verdict_counts,
        "core_mismatch_median": percentile([float(row["core_mismatch"]) for row in scored], 0.5),
        "core_mismatch_p90": percentile([float(row["core_mismatch"]) for row in scored], 0.9),
        "mismatch_median": percentile([float(row["mismatch"]) for row in scored], 0.5),
        "token_f1_median": percentile([float(row["token_f1"]) for row in scored], 0.5),
        "caption_asr_start_delta_abs_median": percentile(deltas, 0.5),
        "caption_asr_start_delta_abs_p90": percentile(deltas, 0.9),
        "asr_method": "local Parakeet TDT 0.6b v3 Q8_0 through transcribe-cli; validation signal only",
    }
    write_json(work / "asr-summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0


def asr_probe(args: argparse.Namespace) -> int:
    """Run the ASR spot check and remove transient validation audio afterward."""
    try:
        return asr_probe_inner(args)
    finally:
        shutil.rmtree(args.work_dir / "asr-scratch", ignore_errors=True)


def latest_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Rows keyed by asset id, with later duplicate measurements winning."""
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        asset_id = row.get("asset_id")
        if asset_id is not None:
            latest[str(asset_id)] = row
    return latest


def category_breakdown(assets: list[dict[str, Any]], measured: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Asset-count and source-hour weighted measurement breakdown by DVIDS category."""
    measured_by_id = latest_rows(measured)
    grouped: dict[str, dict[str, Any]] = {}
    for asset in assets:
        if asset.get("fetch_error"):
            continue
        category = str(asset.get("category") or "uncategorized")
        row = measured_by_id.get(str(asset.get("asset_id")), {})
        status = str(asset.get("rights_status") or "error")
        source = float(asset.get("length_seconds") or 0.0)
        windows = float(row.get("window_seconds") or 0.0)
        accepted = float(row.get("accepted_seconds") or 0.0)
        one_face = windows * float(row.get("one_face_fraction") or 0.0) if row.get("face_frames") else 0.0
        measured_windows = windows if row.get("face_frames") else 0.0
        item = grouped.setdefault(category, {
            "assets": 0, "source_seconds": 0.0, "captioned_assets": 0,
            "candidate_assets": 0, "review_assets": 0, "reject_assets": 0,
            "candidate_accepted_seconds": 0.0, "review_accepted_seconds": 0.0,
            "window_seconds": 0.0, "measured_window_seconds": 0.0, "one_face_seconds": 0.0,
        })
        item["assets"] += 1
        item["source_seconds"] += source
        item["captioned_assets"] += bool(asset.get("caption_present"))
        item[f"{status}_assets"] = item.get(f"{status}_assets", 0) + 1
        if status == "candidate":
            item["candidate_accepted_seconds"] += accepted
        elif status == "review":
            item["review_accepted_seconds"] += accepted
        item["window_seconds"] += windows
        item["measured_window_seconds"] += measured_windows
        item["one_face_seconds"] += one_face
    rows = []
    for category, item in grouped.items():
        source = item["source_seconds"]
        potential = item["candidate_accepted_seconds"] + item["review_accepted_seconds"]
        rows.append({
            "category": category,
            "assets": int(item["assets"]),
            "source_hours": source / 3600,
            "captioned_assets": int(item["captioned_assets"]),
            "candidate_assets": int(item.get("candidate_assets", 0)),
            "review_assets": int(item.get("review_assets", 0)),
            "reject_assets": int(item.get("reject_assets", 0)),
            "candidate_accepted_hours": item["candidate_accepted_seconds"] / 3600,
            "review_accepted_hours": item["review_accepted_seconds"] / 3600,
            "candidate_data_yield_fraction": item["candidate_accepted_seconds"] / source if source else None,
            "potential_data_yield_fraction_if_review_cleared": potential / source if source else None,
            "window_hours_before_face": item["window_seconds"] / 3600,
            "speaking_face_yield_on_measured_windows": (
                item["one_face_seconds"] / item["measured_window_seconds"]
                if item["measured_window_seconds"] else None
            ),
        })
    return sorted(rows, key=lambda row: float(row["source_hours"]), reverse=True)


def caption_filtered_yield(assets: list[dict[str, Any]], measured: list[dict[str, Any]]) -> dict[str, Any]:
    """Yield after the metadata filters a real harvester can apply before downloading media.

    The all-catalog ratio is conservative because half the random assets have no captions.
    These ratios instead answer the operational question: once caption presence and the
    mechanical rights screen are known, how much accepted face-time comes out of each
    captioned source hour in the kept legal bucket?
    """
    measured_by_id = latest_rows(measured)
    source = {"candidate": 0.0, "review": 0.0, "reject": 0.0, "all": 0.0}
    accepted = {"candidate": 0.0, "review": 0.0}
    for asset in assets:
        if asset.get("fetch_error") or not asset.get("caption_present"):
            continue
        status = str(asset.get("rights_status") or "error")
        seconds = float(asset.get("length_seconds") or 0.0)
        source["all"] += seconds
        if status in source:
            source[status] += seconds
        if status in accepted:
            row = measured_by_id.get(str(asset.get("asset_id")), {})
            accepted[status] += float(row.get("accepted_seconds") or 0.0)
    potential = accepted["candidate"] + accepted["review"]
    captioned_candidate_review = source["candidate"] + source["review"]
    return {
        "captioned_source_hours": source["all"] / 3600,
        "candidate_captioned_source_hours": source["candidate"] / 3600,
        "review_captioned_source_hours": source["review"] / 3600,
        "candidate_yield_among_captioned_candidate_assets": (
            accepted["candidate"] / source["candidate"] if source["candidate"] else None
        ),
        "candidate_minutes_per_captioned_candidate_source_hour": (
            accepted["candidate"] / source["candidate"] * 60 if source["candidate"] else None
        ),
        "candidate_yield_among_all_captioned_assets": (
            accepted["candidate"] / source["all"] if source["all"] else None
        ),
        "potential_yield_among_captioned_candidate_review_assets": (
            potential / captioned_candidate_review if captioned_candidate_review else None
        ),
        "potential_minutes_per_captioned_candidate_review_source_hour": (
            potential / captioned_candidate_review * 60 if captioned_candidate_review else None
        ),
    }


def asr_joined_breakdown(assets: list[dict[str, Any]], measured: list[dict[str, Any]],
                         asr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Join the one-window ASR census back to rights, category and measured hours.

    A verdict is asset-level evidence only: one caption window was checked in each asset.
    Weighting that verdict by the asset's measured accepted hours is a useful scale signal,
    but it is not the same as checking every caption window in the asset.
    """
    assets_by_id = {str(row.get("asset_id")): row for row in assets}
    measured_by_id = latest_rows(measured)
    verdict_counts: dict[str, int] = {}
    by_rights: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}
    source_hours: dict[str, float] = {}
    accepted_hours: dict[str, float] = {}
    source_hours_by_rights_verdict: dict[str, dict[str, float]] = {}
    accepted_hours_by_rights_verdict: dict[str, dict[str, float]] = {}
    deltas_by_verdict: dict[str, list[float]] = {}
    mismatch_by_verdict: dict[str, list[float]] = {}
    joined = 0
    for row in asr_rows:
        asset_id = str(row.get("asset_id") or "")
        asset = assets_by_id.get(asset_id)
        if asset is None:
            continue
        joined += 1
        verdict = str(row.get("verdict") or "unknown")
        status = str(asset.get("rights_status") or "error")
        category = str(asset.get("category") or "uncategorized")
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        by_rights.setdefault(status, {})[verdict] = by_rights.setdefault(status, {}).get(verdict, 0) + 1
        by_category.setdefault(category, {})[verdict] = by_category.setdefault(category, {}).get(verdict, 0) + 1
        source = float(asset.get("length_seconds") or 0.0) / 3600
        measured_row = measured_by_id.get(asset_id, {})
        accepted = float(measured_row.get("accepted_seconds") or 0.0) / 3600
        source_hours[verdict] = source_hours.get(verdict, 0.0) + source
        accepted_hours[verdict] = accepted_hours.get(verdict, 0.0) + accepted
        rights_source = source_hours_by_rights_verdict.setdefault(status, {})
        rights_accepted = accepted_hours_by_rights_verdict.setdefault(status, {})
        rights_source[verdict] = rights_source.get(verdict, 0.0) + source
        rights_accepted[verdict] = rights_accepted.get(verdict, 0.0) + accepted
        if row.get("caption_asr_start_delta") is not None:
            deltas_by_verdict.setdefault(verdict, []).append(abs(float(row["caption_asr_start_delta"])))
        if row.get("core_mismatch") is not None:
            mismatch_by_verdict.setdefault(verdict, []).append(float(row["core_mismatch"]))
    total_accepted = sum(accepted_hours.values())
    pass_accepted = accepted_hours.get("pass", 0.0)
    pass_flag_accepted = pass_accepted + accepted_hours.get("flag", 0.0)
    scored_accepted = sum(value for verdict, value in accepted_hours.items() if verdict != "no_media")
    return {
        "rows": len(asr_rows),
        "joined_rows": joined,
        "verdict_counts": verdict_counts,
        "verdict_counts_by_rights": by_rights,
        "verdict_counts_by_category": by_category,
        "asset_level_source_hours_by_verdict": source_hours,
        "asset_level_accepted_hours_by_verdict": accepted_hours,
        "asset_level_source_hours_by_rights_verdict": source_hours_by_rights_verdict,
        "asset_level_accepted_hours_by_rights_verdict": accepted_hours_by_rights_verdict,
        "accepted_hour_weighted_pass_fraction": pass_accepted / total_accepted if total_accepted else None,
        "accepted_hour_weighted_pass_or_flag_fraction": pass_flag_accepted / total_accepted if total_accepted else None,
        "scored_accepted_hour_weighted_pass_fraction": pass_accepted / scored_accepted if scored_accepted else None,
        "scored_accepted_hour_weighted_pass_or_flag_fraction": pass_flag_accepted / scored_accepted if scored_accepted else None,
        "caption_asr_start_delta_abs_median_by_verdict": {
            verdict: percentile(values, 0.5) for verdict, values in sorted(deltas_by_verdict.items())
        },
        "core_mismatch_median_by_verdict": {
            verdict: percentile(values, 0.5) for verdict, values in sorted(mismatch_by_verdict.items())
        },
        "breakdown_note": "one ASR-checked caption window per asset; verdict-hour weighting assumes that window represents its asset",
    }


def bootstrap_yield(assets: list[dict[str, Any]], measured: list[dict[str, Any]],
                    iterations: int = 2000, seed: int = 20261230) -> dict[str, Any]:
    """Percentile bootstrap intervals for ratio estimators over sampled assets.

    This captures asset sampling uncertainty only. It does not capture face-frame sampling,
    caption correctness, licence-review outcomes or catalog drift.
    """
    measured_by_id = latest_rows(measured)
    rows = []
    for asset in assets:
        if asset.get("fetch_error"):
            continue
        row = measured_by_id.get(str(asset.get("asset_id")), {})
        status = asset.get("rights_status")
        accepted = float(row.get("accepted_seconds") or 0.0)
        rows.append({
            "source": float(asset.get("length_seconds") or 0.0),
            "candidate_accepted": accepted if status == "candidate" else 0.0,
            "potential_accepted": accepted if status in {"candidate", "review"} else 0.0,
        })
    if not rows:
        return {}
    rng = random.Random(seed)
    candidate_values: list[float] = []
    potential_values: list[float] = []
    for _iteration in range(iterations):
        source = candidate = potential = 0.0
        for _ in range(len(rows)):
            row = rows[rng.randrange(len(rows))]
            source += row["source"]
            candidate += row["candidate_accepted"]
            potential += row["potential_accepted"]
        if source:
            candidate_values.append(candidate / source)
            potential_values.append(potential / source)
    return {
        "bootstrap_iterations": iterations,
        "candidate_data_yield_fraction_p2_5": percentile(candidate_values, 0.025),
        "candidate_data_yield_fraction_p97_5": percentile(candidate_values, 0.975),
        "potential_data_yield_fraction_p2_5": percentile(potential_values, 0.025),
        "potential_data_yield_fraction_p97_5": percentile(potential_values, 0.975),
        "bootstrap_note": "asset-resampling uncertainty only; not a licence or measurement-error interval",
    }


def catalog_extrapolation(assets: list[dict[str, Any]], measured: list[dict[str, Any]],
                          catalog_urls: int, iterations: int = 2000,
                          seed: int = 20261230) -> dict[str, Any]:
    """Scale random per-asset means to the video-sitemap catalog size.

    This is a rough inventory estimate, not a harvest promise. It assumes the sitemap
    sample is representative and ignores measurement error, future catalog changes and
    the legal review outcome. The percentile interval resamples assets jointly so the
    heavy correlation between long briefings and accepted hours is preserved.
    """
    measured_by_id = latest_rows(measured)
    rows = []
    for asset in assets:
        if asset.get("fetch_error"):
            continue
        row = measured_by_id.get(str(asset.get("asset_id")), {})
        accepted_seconds = float(row.get("accepted_seconds") or 0.0)
        status = asset.get("rights_status")
        rows.append({
            "source": float(asset.get("length_seconds") or 0.0),
            "candidate": accepted_seconds if status == "candidate" else 0.0,
            "potential": accepted_seconds if status in {"candidate", "review"} else 0.0,
        })
    if not rows or not catalog_urls:
        return {}
    rng = random.Random(seed)
    source_values: list[float] = []
    candidate_values: list[float] = []
    potential_values: list[float] = []
    scale = catalog_urls / len(rows) / 3600
    for _iteration in range(iterations):
        source = candidate = potential = 0.0
        for _ in range(len(rows)):
            row = rows[rng.randrange(len(rows))]
            source += row["source"]
            candidate += row["candidate"]
            potential += row["potential"]
        source_values.append(source * scale)
        candidate_values.append(candidate * scale)
        potential_values.append(potential * scale)
    point_scale = catalog_urls / len(rows) / 3600
    return {
        "catalog_video_urls": catalog_urls,
        "estimated_catalog_source_hours": sum(row["source"] for row in rows) * point_scale,
        "estimated_candidate_accepted_hours": sum(row["candidate"] for row in rows) * point_scale,
        "estimated_potential_accepted_hours_if_review_cleared": sum(row["potential"] for row in rows) * point_scale,
        "catalog_source_hours_p2_5": percentile(source_values, 0.025),
        "catalog_source_hours_p97_5": percentile(source_values, 0.975),
        "candidate_accepted_hours_p2_5": percentile(candidate_values, 0.025),
        "candidate_accepted_hours_p97_5": percentile(candidate_values, 0.975),
        "potential_accepted_hours_p2_5": percentile(potential_values, 0.025),
        "potential_accepted_hours_p97_5": percentile(potential_values, 0.975),
        "extrapolation_note": "random-sitemap scaling only; not a licence, caption-quality or face-measurement interval",
    }


def asr_adjusted_catalog_extrapolation(assets: list[dict[str, Any]], measured: list[dict[str, Any]],
                                       asr_rows: list[dict[str, Any]], catalog_urls: int,
                                       iterations: int = 2000, seed: int = 20261230) -> dict[str, Any]:
    """Scale accepted hours after applying the one-window ASR verdict as an asset filter.

    This is deliberately stricter than the raw catalog extrapolation. It counts only
    captioned candidate or review assets whose checked window passed, or passed/was flagged
    in the looser scenario. Because only one window per asset was checked, the result is a
    bounded scale estimate under an asset-level verdict assumption, not a validated harvest
    promise.
    """
    verdicts = {str(row.get("asset_id")): str(row.get("verdict") or "unknown") for row in asr_rows}
    reasons = {str(row.get("asset_id")): set(row.get("reasons") or []) for row in asr_rows}
    measured_by_id = latest_rows(measured)
    rows = []
    for asset in assets:
        if asset.get("fetch_error"):
            continue
        asset_id = str(asset.get("asset_id"))
        status = asset.get("rights_status")
        verdict = verdicts.get(asset_id)
        accepted = float(measured_by_id.get(asset_id, {}).get("accepted_seconds") or 0.0)
        repairable_boundary = verdict == "flag" and reasons.get(asset_id, set()) == {"boundary"}
        candidate_pass = accepted if status == "candidate" and verdict == "pass" else 0.0
        candidate_pass_boundary = accepted if status == "candidate" and (verdict == "pass" or repairable_boundary) else 0.0
        candidate_pass_flag = accepted if status == "candidate" and verdict in {"pass", "flag"} else 0.0
        potential_pass = accepted if status in {"candidate", "review"} and verdict == "pass" else 0.0
        potential_pass_boundary = accepted if status in {"candidate", "review"} and (verdict == "pass" or repairable_boundary) else 0.0
        potential_pass_flag = accepted if status in {"candidate", "review"} and verdict in {"pass", "flag"} else 0.0
        rows.append({
            "candidate_pass": candidate_pass,
            "candidate_pass_boundary": candidate_pass_boundary,
            "candidate_pass_flag": candidate_pass_flag,
            "potential_pass": potential_pass,
            "potential_pass_boundary": potential_pass_boundary,
            "potential_pass_flag": potential_pass_flag,
        })
    if not rows or not catalog_urls:
        return {}
    rng = random.Random(seed)
    keys = ("candidate_pass", "candidate_pass_boundary", "candidate_pass_flag",
            "potential_pass", "potential_pass_boundary", "potential_pass_flag")
    values: dict[str, list[float]] = {key: [] for key in keys}
    scale = catalog_urls / len(rows) / 3600
    for _iteration in range(iterations):
        totals = dict.fromkeys(keys, 0.0)
        for _ in range(len(rows)):
            row = rows[rng.randrange(len(rows))]
            for key in keys:
                totals[key] += row[key]
        for key in keys:
            values[key].append(totals[key] * scale)
    point_scale = catalog_urls / len(rows) / 3600
    result: dict[str, Any] = {
        "catalog_video_urls": catalog_urls,
        "extrapolation_note": "asset-level ASR verdict assumption over one checked window per asset; not a validated harvest promise",
    }
    for key in keys:
        result[f"estimated_{key}_accepted_hours"] = sum(row[key] for row in rows) * point_scale
        result[f"{key}_accepted_hours_p2_5"] = percentile(values[key], 0.025)
        result[f"{key}_accepted_hours_p97_5"] = percentile(values[key], 0.975)
    return result


def analysis(work: Path, bootstrap_iterations: int = 2000) -> dict[str, Any]:
    assets = read_jsonl(work / "assets.jsonl")
    measured = read_jsonl(work / "measured.jsonl")
    result: dict[str, Any] = {}
    for name in ("summary.json", "asr-summary.json", "collect-summary.json", "rescreen-summary.json"):
        path = work / name
        if path.exists():
            result[name.removesuffix(".json").replace("-", "_")] = json.loads(path.read_text(encoding="utf-8"))
    result["category_breakdown"] = category_breakdown(assets, measured)
    result["caption_filtered_yield"] = caption_filtered_yield(assets, measured)
    asr_path = work / "asr.jsonl"
    asr_rows = read_jsonl(asr_path) if asr_path.exists() else []
    if asr_rows:
        result["asr_joined_breakdown"] = asr_joined_breakdown(assets, measured, asr_rows)
    result["bootstrap"] = bootstrap_yield(assets, measured, iterations=bootstrap_iterations)
    catalog_urls = int(result.get("collect_summary", {}).get("catalog_urls") or 0)
    result["catalog_extrapolation"] = catalog_extrapolation(
        assets, measured, catalog_urls, iterations=bootstrap_iterations
    )
    if asr_rows:
        result["asr_adjusted_catalog_extrapolation"] = asr_adjusted_catalog_extrapolation(
            assets, measured, asr_rows, catalog_urls, iterations=bootstrap_iterations
        )
    return result


def analyze(args: argparse.Namespace) -> int:
    result = analysis(args.work_dir, bootstrap_iterations=args.bootstrap_iterations)
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def media_eligible(asset: dict[str, Any]) -> bool:
    return bool(
        asset.get("rights_status") in {"candidate", "review"}
        and asset.get("length_seconds")
        and asset.get("mp4_url")
    )


def rescreen(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.work_dir / "assets.jsonl")
    for row in rows:
        if not row.get("fetch_error"):
            row.update(rights_screen(row))
    write_jsonl(args.work_dir / "assets.jsonl", rows)
    counts: dict[str, int] = {}
    for row in rows:
        status = row.get("rights_status", "error")
        counts[status] = counts.get(status, 0) + 1
    write_json(args.work_dir / "rescreen-summary.json", {"assets": len(rows), "rights_counts": counts})
    print(json.dumps({"assets": len(rows), "rights_counts": counts}, sort_keys=True))
    return 0


def measure(args: argparse.Namespace) -> int:
    work = args.work_dir
    assets = [row for row in read_jsonl(work / "assets.jsonl") if row.get("caption_present") and not row.get("fetch_error")]
    existing_rows = read_jsonl(work / "measured.jsonl")
    existing = {row.get("asset_id"): row for row in existing_rows}
    representatives: list[tuple[Any, float]] = []
    todo = []
    for asset in assets:
        row = existing.get(asset.get("asset_id"))
        missing = row is None
        now_media_eligible = media_eligible(asset)
        media_missing = now_media_eligible and row is not None and not row.get("face_frames")
        transient_error = row is not None and row.get("measure_error")
        if args.refresh or missing or media_missing or transient_error:
            todo.append(asset)
    if args.max_assets:
        todo = todo[:args.max_assets]

    def keep(row: dict[str, Any]) -> None:
        for vector in row.pop("_speaker_representatives", []):
            representatives.append((vector, float(row.get("accepted_seconds") or 0.0)))
        append_jsonl(work / "measured.jsonl", row)

    measured_count = 0
    if args.workers <= 1 or len(todo) <= 1:
        for asset in todo:
            keep(measure_one(asset, args))
            measured_count += 1
            time.sleep(args.sleep)
    else:
        # Caption endpoints and range-seeked MP4 reads are mostly network-bound, while
        # MediaPipe runs in native code. Three workers stay modest and still bound the probe.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(measure_one, asset, args) for asset in todo]
            for future in as_completed(futures):
                keep(future.result())
                measured_count += 1
    summary = summarize(work)
    if representatives:
        vectors = [vector for vector, _weight in representatives]
        labels = cluster_vectors(vectors)
        weights: dict[int, float] = {}
        for label, (_vector, weight) in zip(labels, representatives):
            weights[label] = weights.get(label, 0.0) + weight
        total_weight = sum(weights.values())
        summary["visual_speaker_clusters"] = len(weights)
        summary["top_visual_speaker_accepted_share"] = max(weights.values()) / total_weight if total_weight else None
        summary["visual_speaker_method"] = "anonymous normalized FaceMesh shape clustering; approximate and not identification"
    write_json(work / "summary.json", summary)
    print(json.dumps({"measured_now": measured_count, **summary}, sort_keys=True))
    return 0


def report(args: argparse.Namespace) -> int:
    summary_path = args.work_dir / "summary.json"
    if not summary_path.exists():
        write_json(summary_path, summarize(args.work_dir))
    print(summary_path.read_text(encoding="utf-8"), end="")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p_collect = commands.add_parser("collect")
    p_collect.add_argument("work_dir", type=Path)
    p_collect.add_argument("--sample-size", type=int, default=120)
    p_collect.add_argument("--seed", type=int, default=20261230)
    p_collect.add_argument("--sleep", type=float, default=1.0)
    p_collect.add_argument("--refresh-sitemaps", action="store_true")
    p_collect.add_argument("--refresh-assets", action="store_true")
    p_collect.set_defaults(func=collect)

    p_rescreen = commands.add_parser("rescreen")
    p_rescreen.add_argument("work_dir", type=Path)
    p_rescreen.set_defaults(func=rescreen)

    p_measure = commands.add_parser("measure")
    p_measure.add_argument("work_dir", type=Path)
    p_measure.add_argument("--face-model", type=Path, default=Path.home() / ".cache/comilla/face_landmarker.task")
    p_measure.add_argument("--frames-per-asset", type=int, default=10)
    p_measure.add_argument("--max-assets", type=int, default=0)
    p_measure.add_argument("--sleep", type=float, default=0.5)
    p_measure.add_argument("--workers", type=int, default=3)
    p_measure.add_argument("--no-media", action="store_true")
    p_measure.add_argument("--refresh", action="store_true")
    p_measure.set_defaults(func=measure)

    p_asr = commands.add_parser("asr")
    p_asr.add_argument("work_dir", type=Path)
    p_asr.add_argument("--asr-bin", type=Path, default=Path("/Volumes/Sandisk/agents/cache/comilla-asr/transcribe-cli"))
    p_asr.add_argument("--model", type=Path, default=Path("/Volumes/Sandisk/agents/cache/comilla-asr/parakeet-tdt-0.6b-v3-Q8_0.gguf"))
    p_asr.add_argument("--sample-assets", type=int, default=12)
    p_asr.add_argument("--seed", type=int, default=20261230)
    p_asr.add_argument("--threads", type=int, default=4)
    p_asr.add_argument("--pass-at", type=float, default=av.DEFAULT_PASS)
    p_asr.add_argument("--reject-at", type=float, default=av.DEFAULT_REJECT)
    p_asr.set_defaults(func=asr_probe)

    p_analyze = commands.add_parser("analyze")
    p_analyze.add_argument("work_dir", type=Path)
    p_analyze.add_argument("--out", type=Path)
    p_analyze.add_argument("--bootstrap-iterations", type=int, default=2000)
    p_analyze.set_defaults(func=analyze)

    p_report = commands.add_parser("report")
    p_report.add_argument("work_dir", type=Path)
    p_report.set_defaults(func=report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
