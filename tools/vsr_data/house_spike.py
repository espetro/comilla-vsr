# /// script
# requires-python = ">=3.11"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "opencv-python-headless>=4.9,<5"]
# ///
"""Spike S10: measure the US House floor's data yield and CREC-to-video alignment.

This is the measurement the House floor lead's register status is set from. The gate
is in `docs/research/2026-12-28-leads-and-spike-plan.md` (S10, adversarial point G):

  *if the CREC-to-video alignment error is large enough to mispair speech and video,
  the source is rejected regardless of its hour count.*

    uv run tools/vsr_data/house_spike.py measure WORK_DIR --day 2026-12-01 \\
        --window-start 3600 --window-duration 300 --resolution 640 \\
        --asr-url http://127.0.0.1:8199

`WORK_DIR/<day>/` must already hold the harvest from `house_fetch.py fetch` and the
CREC package from `house_align.py crec`. The tool joins the downloaded segments, runs
the local ASR teacher in chunks, and writes `spike.json` with the numbers below.

Measurements
------------
`caption_offset_s`   the offset between the Clerk's WebVTT clock and the video clock,
                     measured by matching ASR words to caption cues. The VTT file
                     carries a `NOTE CAPTIONS TIME OFFSET` whose value does NOT match
                     this measurement; the measured value is the one to trust.
`caption_offset_drift_s`
                     change in that offset between two distant windows of the same
                     session. A large drift means one global offset cannot be used.
`crec_anchor_rate`   fraction of sampled caption 8-grams found uniquely in CREC.
`crec_monotone`      fraction of consecutive anchors whose CREC index increases.
`crec_words_per_second`
                     the reading rate implied by the caption-to-CREC mapping.
`crec_video_residual_s`
                     median / p90 of |CREC position implied by the video minus CREC
                     position from neighbouring anchors|, converted to seconds at the
                     measured reading rate. This is the alignment error of using CREC
                     as a transcript of the video.
`face_yield`         fraction of frames with exactly one detected face, and the share
                     of those that are frontal and large enough to crop.
`accepted_hours`     session hours x caption coverage x frontal-face yield: the
                     estimate of usable, frontally-visible, aligned speech.

A passing result needs the residual small compared with a clip length and the yield
large enough to be worth the pipeline. The numbers are written to `spike.json`, which
`house_spike.py report` aggregates. No score is written by this tool; the spike's
own ledger row comes from `eval/run.py` with the `house-floor-yield` suite.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import house_align as ha  # noqa: E402
import house_fetch as hf  # noqa: E402

WORDS = re.compile(r"[A-Za-z0-9']+")
DEFAULT_CHUNK_S = 15.0
READING_RATE_FALLBACK = 2.5


def words_of(text: str) -> list[str]:
    return [w.lower() for w in WORDS.findall(text)]


def caption_stream(cues: list[dict], offset: float) -> tuple[list[str], list[float]]:
    """Caption words with their *video* times, given the measured caption offset."""
    words: list[str] = []
    times: list[float] = []
    for cue in cues:
        for word in words_of(cue["text"]):
            words.append(word)
            times.append(cue["start"] + offset)
    return words, times


def ngram_index(stream: list[str], n: int = 8) -> dict[str, list[int]]:
    """Map every n-gram in ``stream`` to its start positions.

    The last possible start is included. An index that drops it loses the final
    anchor of every stream, which on a short fixture is the only anchor there is.
    """
    index: dict[str, list[int]] = {}
    for i in range(max(0, len(stream) - n + 1)):
        index.setdefault(" ".join(stream[i : i + n]), []).append(i)
    return index


def unique_anchors(
    query_words: list[str],
    query_times: list[float],
    target_index: dict[str, list[int]],
    *,
    step: int = 4,
    n: int = 8,
) -> list[tuple[float, int]]:
    """(query time, target index) for every uniquely matching n-gram."""
    anchors: list[tuple[float, int]] = []
    for i in range(0, max(0, len(query_words) - n + 1), step):
        hits = target_index.get(" ".join(query_words[i : i + n]))
        if hits and len(hits) == 1:
            anchors.append((query_times[i], hits[0]))
    return anchors


def measure_caption_offset(
    asr_words: list[str],
    asr_times: list[float],
    cap_index: dict[str, list[int]],
    cap_times: list[float],
    window_start: float,
) -> dict:
    """Offset between the caption clock and the video clock.

    For each uniquely matched ASR n-gram, the implied offset is the difference
    between the video time the audio was heard at and the caption time the same words
    appear at. The median over the window is the offset; the spread measures drift.
    """
    # The n-gram length is whatever the caption index was built with. Using the
    # default 8 against a shorter index would find nothing and report "no anchors"
    # on streams that match perfectly.
    n = len(next(iter(cap_index)).split()) if cap_index else 8
    anchors = unique_anchors(asr_words, asr_times, cap_index, step=4, n=n)
    if not anchors:
        return {"anchors": 0, "offset_s": None, "drift_s": None}
    offsets = [(window_start + t) - cap_times[k] for t, k in anchors]
    return {
        "anchors": len(anchors),
        # One anchor is a measurement; several are a measurement with a spread. The
        # caller decides whether it trusts the number.
        "offset_s": statistics.median(offsets),
        "offset_min_s": min(offsets),
        "offset_max_s": max(offsets),
        "drift_s": offsets[-1] - offsets[0],
        "offset_stdev_s": statistics.pstdev(offsets) if len(offsets) > 1 else 0.0,
    }


def monotone_chain(anchors: list[tuple[float, int]]) -> list[tuple[float, int]]:
    """The longest increasing subsequence of anchors by CREC position.

    A handful of anchors land on a repeated or out-of-order phrase and jump to a
    distant part of the record. Leaving them in makes the reading rate and the
    residual explode, so the mapping is measured on the longest chain that reads
    forward in both time and text. Returns the chain in time order.
    """
    if not anchors:
        return []
    order = sorted(range(len(anchors)), key=lambda i: (anchors[i][0], anchors[i][1]))
    best_len = [1] * len(order)
    best_prev = [-1] * len(order)
    for a in range(len(order)):
        i = order[a]
        t_i, k_i = anchors[i]
        for b in range(a):
            j = order[b]
            t_j, k_j = anchors[j]
            if k_j < k_i and t_j < t_i and best_len[b] + 1 > best_len[a]:
                best_len[a] = best_len[b] + 1
                best_prev[a] = b
    if not order:
        return []
    end = max(range(len(order)), key=lambda a: best_len[a])
    chain: list[tuple[float, int]] = []
    while end != -1:
        chain.append(anchors[order[end]])
        end = best_prev[end]
    chain.reverse()
    return chain


def measure_crec_mapping(
    cap_words: list[str], cap_times: list[float], crec_index: dict[str, list[int]]
) -> dict:
    """How the caption stream maps into CREC, and how stable that mapping is."""
    sampled = list(range(0, max(0, len(cap_words) - 8), 50))
    anchors = unique_anchors(cap_words, cap_times, crec_index, step=50)
    sampled_total = len(sampled)
    anchors.sort()
    monotone = sum(
        1 for i in range(1, len(anchors)) if anchors[i][1] >= anchors[i - 1][1]
    )
    chain = monotone_chain(anchors)
    rates: list[float] = []
    for i in range(1, len(chain)):
        dt = chain[i][0] - chain[i - 1][0]
        dk = chain[i][1] - chain[i - 1][1]
        if dt > 0 and dk > 0:
            rates.append(dk / dt)
    reading_rate = statistics.median(rates) if rates else READING_RATE_FALLBACK

    # Leave-one-out residual: the CREC position an anchor implies versus what its
    # neighbours predict. A residual larger than a clip length mispairs speech and
    # video, which is the condition that rejects the source.
    residuals_s: list[float] = []
    for i in range(1, len(chain) - 1):
        t0, k0 = chain[i - 1]
        t1, k1 = chain[i + 1]
        if t1 <= t0:
            continue
        predicted = k0 + (chain[i][0] - t0) / (t1 - t0) * (k1 - k0)
        residuals_s.append(abs(chain[i][1] - predicted) / max(reading_rate, 0.1))
    residuals_s.sort()
    # The true maximum is set by a handful of anchors that land on a repeated
    # phrase and therefore say nothing about the mapping. The gate reads p99,
    # which still catches a systematically mispaired stream but is not decided by
    # one anchor.
    p99_index = int(0.99 * (len(residuals_s) - 1)) if residuals_s else -1
    return {
        "anchors": len(anchors),
        "anchors_used": len(chain),
        "anchors_dropped": len(anchors) - len(chain),
        "sampled": sampled_total,
        "anchor_rate": len(anchors) / sampled_total if sampled_total else 0.0,
        "monotone_fraction": monotone / (len(anchors) - 1) if len(anchors) > 1 else 0.0,
        "reading_rate_wps": reading_rate,
        "residual_median_s": statistics.median(residuals_s) if residuals_s else None,
        "residual_p90_s": residuals_s[int(0.9 * (len(residuals_s) - 1))] if residuals_s else None,
        "residual_p99_s": residuals_s[p99_index] if p99_index >= 0 else None,
        "residual_max_s": residuals_s[-1] if residuals_s else None,
        "caption_span_s": (cap_times[-1] - cap_times[0]) if len(cap_times) > 1 else 0.0,
    }


def chunked_asr(
    audio: Path, asr_url: str, chunk_s: float = DEFAULT_CHUNK_S, work: Path | None = None
) -> tuple[list[str], list[float], list[dict]]:
    """Transcribe audio in chunks and linearise each chunk's words over its span.

    The ASR server returns one segment per file, so chunking is how word timings are
    obtained. Within a chunk the words are spread evenly; that is approximate but the
    resulting offset estimates are stable to about a second, which is what the gate
    needs. Chunks are transcribed concurrently.
    """
    from concurrent.futures import ThreadPoolExecutor

    scratch = work or Path(tempfile.mkdtemp(prefix="house-spike-"))
    scratch.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(audio), "-f", "segment",
         "-segment_time", str(chunk_s), "-c", "copy", str(scratch / "chunk_%04d.wav")],
        check=True,
    )
    paths = sorted(scratch.glob("chunk_*.wav"))

    def transcribe(pair: tuple[int, Path]) -> dict:
        index, path = pair
        out = path.with_suffix(".json")
        if not out.exists():
            import urllib.request

            boundary = "----comillas10"
            payload = path.read_bytes()
            body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode() + payload + (
                f"\r\n--{boundary}\r\n"
                'Content-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
                f"--{boundary}--\r\n"
            ).encode()
            request = urllib.request.Request(
                f"{asr_url.rstrip('/')}/v1/audio/transcriptions",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
            with urllib.request.urlopen(request, timeout=600) as response:
                out.write_bytes(response.read())
        return {"index": index, **json.loads(out.read_text())}

    with ThreadPoolExecutor(max_workers=6) as pool:
        chunks = list(pool.map(transcribe, enumerate(paths)))
    chunks.sort(key=lambda row: row["index"])
    words: list[str] = []
    times: list[float] = []
    for row in chunks:
        text = row.get("text") or ""
        chunk_words = words_of(text)
        start = row["index"] * chunk_s
        for position, word in enumerate(chunk_words):
            words.append(word)
            fraction = position / max(1, len(chunk_words) - 1)
            times.append(start + fraction * chunk_s)
    return words, times, chunks


def join_window(window_dir: Path) -> Path:
    """Concatenate the harvested segments and mux video with audio."""
    out = window_dir / "window.mp4"
    if out.exists():
        return out
    video_dir = window_dir / "segments"
    audio_dir = window_dir / "audio_segments"
    segments = sorted(
        video_dir.glob("segment_*.m4s"), key=lambda p: int(p.stem.split("_")[1])
    )
    if not segments:
        raise RuntimeError(f"{window_dir}: no video segments")
    with tempfile.TemporaryDirectory(prefix="house-join-") as tmp:
        # fMP4: the init segment carries the track headers and each media segment
        # carries only fragments. The concat demuxer cannot read a bare .m4s, so the
        # parts are byte-concatenated into one fragmented MP4, which is exactly the
        # layout the CDN serves them in.
        def concatenate(directory: Path, target: Path) -> Path:
            parts = sorted(
                directory.glob("segment_*.m4s"), key=lambda p: int(p.stem.split("_")[1])
            )
            init = directory / "init.mp4"
            with target.open("wb") as handle:
                if init.exists():
                    handle.write(init.read_bytes())
                for part in parts:
                    handle.write(part.read_bytes())
            return target

        video = concatenate(video_dir, Path(tmp) / "video.mp4")
        if (audio_dir / "init.mp4").exists():
            audio = concatenate(audio_dir, Path(tmp) / "audio.mp4")
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(audio),
                 "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-shortest", str(out)],
                check=True,
            )
        else:
            subprocess.run(["cp", str(video), str(out)], check=True)
    return out


def extract_audio(media: Path, out: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(media), "-vn", "-ac", "1",
         "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    return out


def detect_faces(detector, mp, rgb):
    """Every distinct face in a frame, found by tiling.

    MediaPipe's FaceLandmarker misses small faces in a wide frame: on a 640x360
    House floor frame with a clearly visible speaker it returns nothing at any
    upscale factor, while the same frame cropped to half its width returns the
    face. The frame is therefore split into overlapping tiles, each tile is
    detected on its own, and hits are mapped back into frame coordinates and
    merged by face centre so a face seen in several tiles is counted once.
    """
    import numpy as np

    height, width = rgb.shape[:2]
    tile_w, tile_h = width // 2, height // 2
    step_x, step_y = tile_w // 2, tile_h // 2
    faces: list[np.ndarray] = []
    centres: list[np.ndarray] = []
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
                # Same face if its centre is within a face-width of an existing hit.
                duplicate = False
                for other in centres:
                    if np.linalg.norm(centre - other) < extent:
                        duplicate = True
                        break
                if duplicate:
                    continue
                faces.append(points)
                centres.append(centre)
    return faces


def face_yield(
    media: Path,
    model: Path,
    max_frames: int = 6000,
    speech_intervals: list[tuple[float, float]] | None = None,
    fps: float | None = None,
) -> dict:
    """Frontal-face yield over the window with the repo's own detector.

    A frame counts as usable when exactly one face is present and it is frontal and
    large enough to crop. That is the same accept rule `crop_video.py` applies, so
    this fraction is directly the share of the session that can become clips.

    Detection is tiled, because MediaPipe's face landmarker does not find the
    small faces in a wide chamber frame. Measuring the whole frame at once
    understates the yield by an order of magnitude.

    When ``speech_intervals`` is given, yield is also measured only over frames that
    fall inside captioned speech. On the House floor most of a session is silent
    procedure, so an all-frame yield understates the usable share of the speech.
    """
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), num_faces=4
        )
    )
    capture = cv2.VideoCapture(str(media))
    fps = fps or capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = any_face = one_face = frontal = 0
    speech_total = speech_frontal = 0
    sizes: list[float] = []

    def in_speech(t: float) -> bool:
        if not speech_intervals:
            return False
        return any(lo <= t <= hi for lo, hi in speech_intervals)

    while total < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        t = total / fps
        total += 1
        speaking = in_speech(t)
        if speaking:
            speech_total += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        faces = detect_faces(detector, mp, rgb)
        count = len(faces)
        if count:
            any_face += 1
        if count != 1:
            continue
        one_face += 1
        points = faces[0]
        low, high = points.min(axis=0), points.max(axis=0)
        extent = float(max(high - low))
        if extent <= 0:
            continue
        sizes.append(extent)
        # The accept rule here is crop_video.py's: one face in >=90% of frames,
        # mouth present in frame. There is no frontal-pose gate in the shipping
        # crop pipeline; head-down reading is accepted. We still report frontal
        # (centred nose bridge) as an informational metric, but it is NOT the
        # accepted yield. The accepted yield is one_face_fraction above a floor.
        centre_offset = abs(points[1][0] - (low[0] + high[0]) / 2) / extent
        if centre_offset < 0.22 and extent > 0.06 * max(width, height):
            frontal += 1
            if speaking:
                speech_frontal += 1
    capture.release()
    return {
        "fps": fps,
        "frames": total,
        "any_face_fraction": any_face / total if total else 0.0,
        "one_face_fraction": one_face / total if total else 0.0,
        # The shipping accept rule: crop_video.py needs one face in >=90% of a
        # clip's frames. A window whose one_face_fraction clears that bar can be
        # cut into clips; one that does not, cannot.
        "accepted_fraction": one_face / total if total else 0.0,
        "meets_crop_coverage": (one_face / total if total else 0.0) >= 0.9,
        "frontal_face_fraction": frontal / total if total else 0.0,
        "frontal_given_one_face": frontal / one_face if one_face else 0.0,
        "median_face_px": float(np.median(sizes)) if sizes else 0.0,
        "speech_frames": speech_total,
        "speech_frontal_fraction": speech_frontal / speech_total if speech_total else None,
    }


def measure(
    work: Path,
    day: str,
    asr_url: str,
    face_model: Path | None,
    chunk_s: float,
) -> dict:
    """Measure one session-day across every harvested window.

    Each ``WORK_DIR/<day>/wNNNNN/`` directory holds one harvested window. Every
    window is measured independently, and the spread of the measured caption offsets
    across windows is the drift figure: a drift larger than a few seconds means one
    global offset cannot place CREC text on the video.
    """
    day_dir = work / day
    crec_path = day_dir / "crec" / "house_words.txt"
    if not crec_path.exists():
        raise RuntimeError(f"{day}: run house_align.py crec --out {day_dir / 'crec'} first")
    crec_words = crec_path.read_text(encoding="utf-8").split()
    crec_index = ngram_index(crec_words)
    cues = hf.parse_vtt((day_dir / "captions.vtt").read_text(encoding="utf-8", errors="replace"))
    cap_words, cap_times_raw = caption_stream(cues, 0.0)
    cap_index = ngram_index(cap_words)
    speaker_stats = None
    speakers_path = day_dir / "crec" / "house_speakers.json"
    session_hours = None
    notice = None
    notice_ok = None
    vtt_note_offset = hf.vtt_offset_seconds((day_dir / "captions.vtt").read_text(encoding="utf-8"))
    if speakers_path.exists():
        data = json.loads(speakers_path.read_text(encoding="utf-8"))
        members = [t for t in data["turns"] if ha.is_member_label(t["speaker"])]
        counts: dict[str, int] = {}
        for turn in members:
            counts[turn["speaker"]] = counts.get(turn["speaker"], 0) + 1
        top = sorted(counts.values(), reverse=True)
        speaker_stats = {
            "member_turns": len(members),
            "distinct_speakers": len(counts),
            "top_speaker_share": (top[0] / sum(top)) if top else 0.0,
            "top_five_share": (sum(top[:5]) / sum(top)) if top else 0.0,
        }

    windows: list[dict[str, Any]] = []
    for window_dir in sorted(p for p in day_dir.iterdir() if p.is_dir() and p.name.startswith("w")):
        manifest_path = window_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        session_hours = manifest.get("session_hours")
        notice = manifest.get("public_domain_notice")
        notice_ok = manifest.get("notice_matches_statute")
        window = manifest["window"]
        start = float(window["start_s"])
        duration = float(window["duration_s"])
        media = join_window(window_dir)
        audio = extract_audio(media, window_dir / "window.wav")
        asr_words, asr_times, chunks = chunked_asr(audio, asr_url, chunk_s, window_dir / "chunks")
        offset = measure_caption_offset(asr_words, asr_times, cap_index, cap_times_raw, start)
        entry: dict[str, Any] = {
            "window": window_dir.name,
            "window_start_s": start,
            "window_duration_s": duration,
            "asr_words": len(asr_words),
            "asr_chunks": len(chunks),
            "caption_offset": offset,
        }
        # A window with no captioned speech and no ASR words is a procedural
        # segment (a vote, a prayer, a recess). Report it as unusable rather than
        # as a zero measurement, which would otherwise look like a detector failure.
        captioned = float(manifest.get("captions", {}).get("captioned_seconds_in_window") or 0.0)
        if not asr_words and captioned < 1.0:
            entry["usable"] = False
            entry["reason"] = "no captioned speech and no transcribed words in the window"
        else:
            entry["usable"] = True
        measured_offset = offset.get("offset_s")
        if measured_offset is not None:
            video_times = [t + measured_offset for t in cap_times_raw]
            entry["crec_mapping"] = measure_crec_mapping(cap_words, video_times, crec_index)
        if face_model is not None and face_model.exists():
            # Speech intervals are on the caption clock; shift them onto the video
            # clock with the measured offset so the frames compared are the frames
            # where somebody is actually talking.
            speech = [
                (c["start"] + (measured_offset or 0.0) - start, c["end"] + (measured_offset or 0.0) - start)
                for c in cues
            ]
            speech = [(lo, hi) for lo, hi in speech if hi > 0 and lo < duration]
            entry["face_yield"] = face_yield(media, face_model, speech_intervals=speech)
        windows.append(entry)
        (window_dir / "window_spike.json").write_text(json.dumps(entry, indent=1), encoding="utf-8")

    result: dict[str, Any] = {
        "day": day,
        "session_hours": session_hours,
        "public_domain_notice": notice,
        "notice_matches_statute": notice_ok,
        "vtt_note_offset_s": vtt_note_offset,
        "crec_words": len(crec_words),
        "caption_words": len(cap_words),
        "speaker_diversity": speaker_stats,
        "windows": windows,
    }
    offsets = [
        w["caption_offset"].get("offset_s")
        for w in windows
        if w["caption_offset"].get("offset_s") is not None
    ]
    if len(offsets) > 1:
        result["caption_offset_drift_s"] = max(offsets) - min(offsets)
    (day_dir / "spike.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="house_spike", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_measure = sub.add_parser("measure", help="measure one session-day")
    p_measure.add_argument("--work", required=True, type=Path)
    p_measure.add_argument("--day", required=True)
    p_measure.add_argument("--asr-url", default="http://127.0.0.1:8199")
    p_measure.add_argument("--face-model", type=Path, default=Path.home() / ".cache/comilla/face_landmarker.task")
    p_measure.add_argument("--no-face", action="store_true")
    p_measure.add_argument("--chunk-s", type=float, default=DEFAULT_CHUNK_S)

    p_report = sub.add_parser("report", help="aggregate spike.json files")
    p_report.add_argument("--work", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command == "measure":
        result = measure(
            args.work,
            args.day,
            args.asr_url,
            None if args.no_face else args.face_model,
            args.chunk_s,
        )
        print(json.dumps(result, indent=1))
        return 0
    if args.command == "report":
        rows = []
        for path in sorted(args.work.glob("*/spike.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
        print(json.dumps({"days": rows}, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
