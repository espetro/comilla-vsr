# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Clip-level CREC alignment gate for the US House floor.

The earlier S10 pass established that the caption stream maps into CREC. That is not
enough for training data: a clip can still be cut at the wrong time even when the
day-level mapping is broadly right. This tool cuts candidate speech spans, transcribes
each measured window with word-level ASR timestamps, aligns caption text into both
CREC and the observed audio, and reports the span-level error distribution.

The check is deliberately triangular:

* caption text must align to CREC, so the caption span really is the CREC words;
* caption text must align to ASR, so the same words are heard in the video audio;
* the matched CREC words must align directly to the matched ASR words;
* the ASR word times must place the match at the caption-implied part of the video
  after the window's systematic caption-display lag is removed.

A span is accepted only when all four hold. Raw caption boundaries are still reported:
they are display timing, not forced-alignment timing, so the production cutter would
use the verified ASR/CREC alignment rather than trust a bare cue timestamp. This is a
measurement tool, not a data release tool: it writes no clips and no media-derived
artifacts.

Usage:

    uv run tools/vsr_data/house_clip_gate.py measure /tmp/s10 \
        --transcribe-bin /path/to/transcribe-cli --model /path/to/parakeet.gguf
    uv run tools/vsr_data/house_clip_gate.py report /tmp/s10
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import house_fetch as hf  # noqa: E402
import house_spike as spike  # noqa: E402

WORD_TIME_RE = re.compile(r"^\s*\[\s*([0-9]+(?:\.[0-9]+)?)\s*->\s*([0-9]+(?:\.[0-9]+)?)\]\s+(\S+)\s*$")
DEFAULT_MIN_SPAN_S = 5.0
DEFAULT_MAX_SPAN_S = 14.0
DEFAULT_GAP_S = 1.2
DEFAULT_PAD_S = 0.75
DEFAULT_MAX_MIDPOINT_RESIDUAL_S = 1.0
DEFAULT_MAX_DURATION_ERROR_S = 2.5


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[int(fraction * (len(ordered) - 1))]


def distribution(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "median": statistics.median(values) if values else None,
        "p90": percentile(values, 0.90),
        "p99": percentile(values, 0.99),
        "max": max(values) if values else None,
    }


def parse_word_timestamps(output: str) -> list[dict[str, Any]]:
    """Parse transcribe-cli's human word-timestamp output.

    Segment lines match the same bracket shape, so only single-token bracket lines
    count as words. The normalized form is the same tokenization used for captions
    and CREC, which folds punctuation and case out of the alignment problem.
    """
    rows: list[dict[str, Any]] = []
    for line in output.splitlines():
        match = WORD_TIME_RE.match(line)
        if not match:
            continue
        token = match.group(3)
        normalized = spike.words_of(token)
        if len(normalized) != 1:
            continue
        rows.append(
            {
                "word": normalized[0],
                "raw": token,
                "start": float(match.group(1)),
                "end": float(match.group(2)),
            }
        )
    return rows


def transcribe_words(
    audio: Path,
    transcribe_bin: Path,
    model: Path,
    cache: Path,
    *,
    threads: int | None = None,
) -> list[dict[str, Any]]:
    """Transcribe one window once and cache both raw output and parsed words."""
    cache.mkdir(parents=True, exist_ok=True)
    raw_path = cache / "transcribe_words.out"
    json_path = cache / "transcribe_words.json"
    if json_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    if not raw_path.exists():
        command = [
            str(transcribe_bin),
            "-q",
            "-m",
            str(model),
            "--timestamps",
            "word",
        ]
        if threads:
            command.extend(["--threads", str(threads)])
        command.append(str(audio))
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        raw_path.write_text(result.stdout, encoding="utf-8")
    rows = parse_word_timestamps(raw_path.read_text(encoding="utf-8", errors="replace"))
    json_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def candidate_spans(
    cues: list[dict],
    offset_s: float,
    window_start_s: float,
    window_duration_s: float,
    *,
    min_s: float = DEFAULT_MIN_SPAN_S,
    max_s: float = DEFAULT_MAX_SPAN_S,
    gap_s: float = DEFAULT_GAP_S,
    pad_s: float = DEFAULT_PAD_S,
) -> list[dict[str, Any]]:
    """Group contiguous caption cues into candidate speech spans.

    The input cue clock is the Clerk caption clock. ``offset_s`` is the measured
    caption-clock-to-video-clock offset, and the returned times are local to the
    harvested window. The unpadded bounds are the caption-implied speech bounds;
    padded bounds are what a conservative cutter would use.
    """
    shifted: list[dict[str, Any]] = []
    for index, cue in enumerate(cues):
        start = cue["start"] + offset_s - window_start_s
        end = cue["end"] + offset_s - window_start_s
        if end <= 0 or start >= window_duration_s:
            continue
        shifted.append({"index": index, "start": start, "end": end, "text": cue["text"]})

    spans: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        if not current:
            return
        start = max(0.0, current[0]["start"])
        end = min(window_duration_s, current[-1]["end"])
        if end - start >= min_s:
            text = " ".join(row["text"] for row in current)
            spans.append(
                {
                    "span_index": len(spans),
                    "cue_start_index": current[0]["index"],
                    "cue_end_index": current[-1]["index"],
                    "cue_count": len(current),
                    "start": start,
                    "end": end,
                    "duration": end - start,
                    "padded_start": max(0.0, start - pad_s),
                    "padded_end": min(window_duration_s, end + pad_s),
                    "text": text,
                    "words": spike.words_of(text),
                }
            )

    for cue in shifted:
        if current:
            gap = cue["start"] - current[-1]["end"]
            would_end = cue["end"] - max(0.0, current[0]["start"])
            if gap > gap_s or would_end > max_s:
                flush()
                current = []
        current.append(cue)
    flush()
    return spans


def ngram_positions(stream: list[str], n: int = 6) -> dict[tuple[str, ...], list[int]]:
    index: dict[tuple[str, ...], list[int]] = {}
    for position in range(max(0, len(stream) - n + 1)):
        index.setdefault(tuple(stream[position : position + n]), []).append(position)
    return index


def sequence_matches(query: list[str], target: list[str]) -> tuple[list[int], list[int], list[difflib.Match]]:
    matcher = difflib.SequenceMatcher(None, query, target, autojunk=False)
    query_positions: list[int] = []
    target_positions: list[int] = []
    blocks = [block for block in matcher.get_matching_blocks() if block.size]
    for block in blocks:
        query_positions.extend(range(block.a, block.a + block.size))
        target_positions.extend(range(block.b, block.b + block.size))
    return query_positions, target_positions, blocks


def locate_query(
    query: list[str],
    target: list[str],
    target_index: dict[tuple[str, ...], list[int]],
    *,
    n: int = 6,
    context_words: int = 100,
) -> dict[str, Any]:
    """Locate a short query in a longer word stream, then align locally.

    Unique n-grams vote for a target offset. The strongest vote picks a bounded
    local window, and a sequence alignment inside that window supplies coverage
    and boundary positions. The vote runner-up is retained because a contested
    location is not a safe training pair even when the best local score is high.
    """
    result: dict[str, Any] = {
        "found": False,
        "votes": 0,
        "best_votes": 0,
        "runner_up_votes": 0,
        "vote_ratio": None,
        "query_coverage": 0.0,
    }
    if len(query) < n or not target:
        result["reason"] = "query too short or empty target"
        return result

    query_counts = Counter(
        tuple(query[position : position + n])
        for position in range(len(query) - n + 1)
    )
    votes: list[tuple[int, int, int]] = []
    hit_positions: list[int] = []
    for position in range(len(query) - n + 1):
        gram = tuple(query[position : position + n])
        if query_counts[gram] != 1:
            continue
        hits = target_index.get(gram, [])
        if len(hits) == 1:
            votes.append((position, hits[0], hits[0] - position))
            hit_positions.append(hits[0])
    if not votes:
        result["reason"] = "no unique n-gram anchor"
        return result

    counts = Counter(delta for _, _, delta in votes)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    best_delta, best_count = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    low = max(0, best_delta - context_words)
    high = min(len(target), best_delta + len(query) + context_words)
    local = target[low:high]
    query_positions, target_positions, blocks = sequence_matches(query, local)
    if not query_positions or not target_positions:
        result.update(
            {
                "reason": "no local sequence match",
                "votes": len(votes),
                "best_votes": best_count,
                "runner_up_votes": runner_up,
                "vote_ratio": runner_up / best_count if best_count else None,
                "best_delta": best_delta,
                "hit_spread": (max(hit_positions) - min(hit_positions)) if hit_positions else None,
                "location_compact": ((max(hit_positions) - min(hit_positions)) <= len(query) + 30) if hit_positions else False,
            }
        )
        return result

    target_positions_absolute = [low + position for position in target_positions]
    first_target = min(target_positions_absolute)
    last_target = max(target_positions_absolute) + 1
    result.update(
        {
            "found": True,
            "reason": None,
            "votes": len(votes),
            "best_votes": best_count,
            "runner_up_votes": runner_up,
            "vote_ratio": runner_up / best_count if best_count else None,
            "best_delta": best_delta,
            "hit_spread": (max(hit_positions) - min(hit_positions)) if hit_positions else None,
            "location_compact": ((max(hit_positions) - min(hit_positions)) <= len(query) + 30) if hit_positions else False,
            "query_positions": sorted(query_positions),
            "target_positions": sorted(target_positions_absolute),
            "target_start": first_target,
            "target_end": last_target,
            "query_coverage": len(set(query_positions)) / len(query),
            "target_coverage": len(set(target_positions)) / max(1, last_target - first_target),
            "matching_blocks": len(blocks),
        }
    )
    return result


def direct_coverage(left: list[str], right: list[str]) -> dict[str, float | int]:
    """Symmetric exact-word alignment coverage for two matched spans."""
    if not left or not right:
        return {"left": 0.0, "right": 0.0, "mean": 0.0, "matches": 0}
    left_positions, right_positions, _ = sequence_matches(left, right)
    left_score = len(set(left_positions)) / len(left)
    right_score = len(set(right_positions)) / len(right)
    return {
        "left": left_score,
        "right": right_score,
        "mean": (left_score + right_score) / 2.0,
        "matches": len(set(left_positions)),
    }


def evaluate_span(
    span: dict[str, Any],
    crec_words: list[str],
    crec_index: dict[tuple[str, ...], list[int]],
    asr_rows: list[dict[str, Any]],
    asr_index: dict[tuple[str, ...], list[int]],
    *,
    min_caption_crec: float,
    min_caption_asr: float,
    min_crec_asr: float,
    max_crec_span_ratio: float,
) -> dict[str, Any]:
    """Evaluate one candidate span with the triangular caption/CREC/ASR check."""
    query = span["words"]
    asr_words = [row["word"] for row in asr_rows]
    crec_match = locate_query(query, crec_words, crec_index)
    asr_match = locate_query(query, asr_words, asr_index)
    row: dict[str, Any] = {
        "span_index": span["span_index"],
        "start": span["start"],
        "end": span["end"],
        "duration": span["duration"],
        "padded_start": span["padded_start"],
        "padded_end": span["padded_end"],
        "cue_count": span["cue_count"],
        "word_count": len(query),
        "crec": {key: value for key, value in crec_match.items() if key not in {"query_positions", "target_positions"}},
        "asr_location": {key: value for key, value in asr_match.items() if key not in {"query_positions", "target_positions"}},
    }

    reasons: list[str] = []
    if not crec_match["found"]:
        reasons.append("crec-not-found")
    if not asr_match["found"]:
        reasons.append("asr-not-found")

    if crec_match["found"] and asr_match["found"]:
        asr_positions = asr_match["target_positions"]
        first_asr = min(asr_positions)
        last_asr = max(asr_positions)
        asr_start = asr_rows[first_asr]["start"]
        asr_end = asr_rows[last_asr]["end"]
        start_error = asr_start - span["start"]
        end_error = asr_end - span["end"]
        abs_boundary = max(abs(start_error), abs(end_error))
        caption_midpoint = (span["start"] + span["end"]) / 2.0
        asr_midpoint = (asr_start + asr_end) / 2.0
        midpoint_error = asr_midpoint - caption_midpoint
        duration_error = (asr_end - asr_start) - (span["end"] - span["start"])
        crec_span_words = crec_words[crec_match["target_start"] : crec_match["target_end"]]
        asr_span_words = asr_words[first_asr : last_asr + 1]
        direct = direct_coverage(crec_span_words, asr_span_words)
        crec_span_ratio = len(crec_span_words) / max(1, len(query))
        row.update(
            {
                "asr_start": asr_start,
                "asr_end": asr_end,
                "start_error_s": start_error,
                "end_error_s": end_error,
                "abs_boundary_error_s": abs_boundary,
                "midpoint_error_s": midpoint_error,
                "abs_midpoint_error_s": abs(midpoint_error),
                "duration_error_s": duration_error,
                "abs_duration_error_s": abs(duration_error),
                "inside_padded_clip": asr_start >= span["padded_start"] and asr_end <= span["padded_end"],
                "crec_span_word_count": len(crec_span_words),
                "crec_span_ratio": crec_span_ratio,
                "asr_span_word_count": len(asr_span_words),
                "crec_asr_direct_coverage": direct,
            }
        )
        if crec_match["query_coverage"] < min_caption_crec:
            reasons.append("caption-crec-coverage-low")
        if asr_match["query_coverage"] < min_caption_asr:
            reasons.append("caption-asr-coverage-low")
        if direct["mean"] < min_crec_asr:
            reasons.append("crec-asr-coverage-low")
        if crec_span_ratio > max_crec_span_ratio:
            reasons.append("crec-span-expanded")
        if not crec_match.get("location_compact"):
            reasons.append("crec-location-ambiguous")
        if not asr_match.get("location_compact"):
            reasons.append("asr-location-ambiguous")
    row["accepted"] = not reasons
    row["reasons"] = reasons
    return row


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the span measurements without carrying transcript text."""
    errors = [row["abs_boundary_error_s"] for row in rows if "abs_boundary_error_s" in row]
    midpoint_errors = [row["abs_midpoint_residual_s"] for row in rows if "abs_midpoint_residual_s" in row]
    duration_errors = [row["abs_duration_error_s"] for row in rows if "abs_duration_error_s" in row]
    accepted_errors = [row["abs_boundary_error_s"] for row in rows if row["accepted"]]
    accepted_midpoints = [row["abs_midpoint_residual_s"] for row in rows if row["accepted"] and "abs_midpoint_residual_s" in row]
    interior_accepted_midpoints = [
        row["abs_midpoint_residual_s"]
        for row in rows
        if row["accepted"] and not row.get("touches_window_edge") and "abs_midpoint_residual_s" in row
    ]
    reason_counts: dict[str, int] = {}
    for row in rows:
        for reason in row["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    candidate_seconds = sum(row["duration"] for row in rows)
    accepted_seconds = sum(row["duration"] for row in rows if row["accepted"])
    caption_crec_scores = [row["crec"]["query_coverage"] for row in rows if row["crec"].get("found")]
    caption_asr_scores = [row["asr_location"]["query_coverage"] for row in rows if row["asr_location"].get("found")]
    direct_scores = [
        row["crec_asr_direct_coverage"]["mean"]
        for row in rows
        if "crec_asr_direct_coverage" in row
    ]
    return {
        "candidate_spans": len(rows),
        "accepted_spans": sum(1 for row in rows if row["accepted"]),
        "acceptance_fraction": (sum(1 for row in rows if row["accepted"]) / len(rows)) if rows else 0.0,
        "candidate_seconds": candidate_seconds,
        "accepted_seconds": accepted_seconds,
        "accepted_second_fraction": (accepted_seconds / candidate_seconds) if candidate_seconds else 0.0,
        "caption_crec_coverage": distribution(caption_crec_scores),
        "caption_asr_coverage": distribution(caption_asr_scores),
        "crec_asr_direct_coverage": distribution(direct_scores),
        "reason_counts": reason_counts,
        "boundary_error_all_matched": distribution(errors),
        "midpoint_residual_all_matched": distribution(midpoint_errors),
        "duration_error_all_matched": distribution(duration_errors),
        "boundary_error_accepted": distribution(accepted_errors),
        "midpoint_residual_accepted": distribution(accepted_midpoints),
        "midpoint_residual_interior_accepted": distribution(interior_accepted_midpoints),
        "largest_accepted_error_s": max(accepted_midpoints) if accepted_midpoints else None,
        "largest_interior_accepted_error_s": max(interior_accepted_midpoints) if interior_accepted_midpoints else None,
        "largest_accepted_raw_boundary_error_s": max(accepted_errors) if accepted_errors else None,
    }


def apply_temporal_gate(
    rows: list[dict[str, Any]],
    *,
    max_midpoint_residual_s: float,
    max_duration_error_s: float,
) -> float | None:
    """Remove systematic caption-display lag, then reject local misplacements.

    Live captions are display timing. Across a window they lag speech by a nearly
    constant fraction of a second or more. That bias is a cutter calibration problem,
    not a wrong-text problem. The gate therefore measures each span's midpoint against
    the window median and rejects only local residuals large enough to put the words
    in the wrong clip.
    """
    matched = [row for row in rows if "midpoint_error_s" in row and not any(
        reason in row["reasons"] for reason in (
            "caption-crec-coverage-low",
            "caption-asr-coverage-low",
            "crec-asr-coverage-low",
            "crec-location-ambiguous",
            "asr-location-ambiguous",
        )
    )]
    if not matched:
        return None
    bias = statistics.median(row["midpoint_error_s"] for row in matched)
    for row in rows:
        if "midpoint_error_s" not in row:
            continue
        residual = row["midpoint_error_s"] - bias
        row["midpoint_residual_s"] = residual
        row["abs_midpoint_residual_s"] = abs(residual)
        if abs(residual) > max_midpoint_residual_s:
            row["reasons"].append("midpoint-error-high")
        if row.get("abs_duration_error_s", 0.0) > max_duration_error_s:
            row["reasons"].append("duration-error-high")
        row["accepted"] = not row["reasons"]
    return bias


def media_start_delta_s(window_dir: Path) -> float | None:
    """Start-time difference between the harvested video and audio fragment streams.

    The House CDN carries video and audio as separate fMP4 fragment streams. Their
    timestamps are the evidence that the joined window has the same capture clock on
    both sides; this is the container-level lip-sync check. Only the first two
    fragments are needed to read the timeline.
    """
    starts: list[float] = []
    for directory_name in ("segments", "audio_segments"):
        directory = window_dir / directory_name
        init = directory / "init.mp4"
        parts = sorted(
            directory.glob("segment_*.m4s"), key=lambda path: int(path.stem.split("_")[1])
        )[:2]
        if not init.exists() or not parts:
            return None
        with tempfile.NamedTemporaryFile(suffix=".mp4") as handle:
            handle.write(init.read_bytes())
            for part in parts:
                handle.write(part.read_bytes())
            handle.flush()
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,start_time",
                    "-of",
                    "json",
                    handle.name,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        streams = json.loads(result.stdout).get("streams", [])
        if not streams or streams[0].get("start_time") is None:
            return None
        starts.append(float(streams[0]["start_time"]))
    return abs(starts[0] - starts[1])


def measure_window(
    day_dir: Path,
    window_dir: Path,
    crec_words: list[str],
    transcribe_bin: Path,
    model: Path,
    *,
    min_span_s: float,
    max_span_s: float,
    gap_s: float,
    pad_s: float,
    max_midpoint_residual_s: float,
    max_duration_error_s: float,
    min_caption_crec: float,
    min_caption_asr: float,
    min_crec_asr: float,
    max_crec_span_ratio: float,
) -> dict[str, Any]:
    """Measure clip-level alignment for one harvested five-minute window."""
    spike_path = window_dir / "window_spike.json"
    manifest_path = window_dir / "manifest.json"
    if not spike_path.exists():
        raise RuntimeError(f"{window_dir}: missing window_spike.json; run house_spike.py measure first")
    window_spike = json.loads(spike_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    offset = window_spike.get("caption_offset", {}).get("offset_s")
    if offset is None:
        raise RuntimeError(f"{window_dir}: no measured caption offset")
    window = manifest["window"]
    window_start = float(window["start_s"])
    duration = float(window["duration_s"])
    audio = window_dir / "window.wav"
    if not audio.exists():
        spike.extract_audio(spike.join_window(window_dir), audio)

    cues = hf.parse_vtt((day_dir / "captions.vtt").read_text(encoding="utf-8", errors="replace"))
    spans = candidate_spans(
        cues,
        float(offset),
        window_start,
        duration,
        min_s=min_span_s,
        max_s=max_span_s,
        gap_s=gap_s,
        pad_s=pad_s,
    )
    asr_rows = transcribe_words(audio, transcribe_bin, model, window_dir / "word_asr")
    asr_words = [row["word"] for row in asr_rows]
    crec_index = ngram_positions(crec_words)
    asr_index = ngram_positions(asr_words)
    rows = [
        evaluate_span(
            span,
            crec_words,
            crec_index,
            asr_rows,
            asr_index,
            min_caption_crec=min_caption_crec,
            min_caption_asr=min_caption_asr,
            min_crec_asr=min_crec_asr,
            max_crec_span_ratio=max_crec_span_ratio,
        )
        for span in spans
    ]
    caption_midpoint_bias = apply_temporal_gate(
        rows,
        max_midpoint_residual_s=max_midpoint_residual_s,
        max_duration_error_s=max_duration_error_s,
    )
    for row in rows:
        row["touches_window_edge"] = row["start"] <= 0.01 or row["end"] >= duration - 0.01
    result = {
        "day": day_dir.name,
        "window": window_dir.name,
        "window_start_s": window_start,
        "window_duration_s": duration,
        "caption_offset_s": offset,
        "caption_midpoint_bias_s": caption_midpoint_bias,
        "media_start_delta_s": media_start_delta_s(window_dir),
        "asr_word_count": len(asr_words),
        **summarize_rows(rows),
        "spans": rows,
    }
    (window_dir / "clip_gate.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def measure_day(
    work: Path,
    day: str,
    transcribe_bin: Path,
    model: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    day_dir = work / day
    crec_path = day_dir / "crec" / "house_words.txt"
    if not crec_path.exists():
        raise RuntimeError(f"{day}: missing {crec_path}")
    crec_words = crec_path.read_text(encoding="utf-8").split()
    windows = []
    for window_dir in sorted(path for path in day_dir.iterdir() if path.is_dir() and path.name.startswith("w")):
        if not (window_dir / "window_spike.json").exists():
            continue
        windows.append(measure_window(day_dir, window_dir, crec_words, transcribe_bin, model, **kwargs))
    all_rows = [row for window in windows for row in window["spans"]]
    spike_path = day_dir / "spike.json"
    day_spike = json.loads(spike_path.read_text(encoding="utf-8")) if spike_path.exists() else {}
    face_yields = [
        window.get("face_yield", {}).get("one_face_fraction")
        for window in day_spike.get("windows", [])
        if window.get("face_yield", {}).get("one_face_fraction") is not None
    ]
    summary = summarize_rows(all_rows)
    face_yield = face_yields[0] if len(face_yields) == 1 else None
    if face_yield is not None:
        summary["accepted_face_adjusted_seconds_in_sample"] = summary["accepted_seconds"] * face_yield
    result = {
        "day": day,
        "session_hours": day_spike.get("session_hours"),
        "speaker_diversity": day_spike.get("speaker_diversity"),
        "window_one_face_fraction": face_yield,
        "windows": windows,
        **summary,
    }
    (day_dir / "clip_gate_day.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def aggregate(work: Path) -> dict[str, Any]:
    days = []
    for path in sorted(work.glob("*/clip_gate_day.json")):
        days.append(json.loads(path.read_text(encoding="utf-8")))
    rows = [row for day in days for window in day["windows"] for row in window["spans"]]
    return {
        "days": [
            {
                **{key: value for key, value in day.items() if key != "windows"},
                "caption_midpoint_bias_s": [window.get("caption_midpoint_bias_s") for window in day["windows"]],
                "media_start_delta_s": [window.get("media_start_delta_s") for window in day["windows"]],
            }
            for day in days
        ],
        "windows_measured": sum(len(day["windows"]) for day in days),
        **summarize_rows(rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="house_clip_gate", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_measure = sub.add_parser("measure", help="measure harvested session-days")
    p_measure.add_argument("work", type=Path)
    p_measure.add_argument("--day", action="append", help="measure one day; default is every measured day")
    p_measure.add_argument("--transcribe-bin", type=Path, required=True)
    p_measure.add_argument("--model", type=Path, required=True)
    p_measure.add_argument("--min-span-s", type=float, default=DEFAULT_MIN_SPAN_S)
    p_measure.add_argument("--max-span-s", type=float, default=DEFAULT_MAX_SPAN_S)
    p_measure.add_argument("--gap-s", type=float, default=DEFAULT_GAP_S)
    p_measure.add_argument("--pad-s", type=float, default=DEFAULT_PAD_S)
    p_measure.add_argument("--max-midpoint-residual-s", type=float, default=DEFAULT_MAX_MIDPOINT_RESIDUAL_S)
    p_measure.add_argument("--max-duration-error-s", type=float, default=DEFAULT_MAX_DURATION_ERROR_S)
    p_measure.add_argument("--min-caption-crec", type=float, default=0.70)
    p_measure.add_argument("--min-caption-asr", type=float, default=0.60)
    p_measure.add_argument("--min-crec-asr", type=float, default=0.70)
    p_measure.add_argument("--max-crec-span-ratio", type=float, default=1.50)

    p_report = sub.add_parser("report", help="aggregate measured clip-gate results")
    p_report.add_argument("work", type=Path)

    args = parser.parse_args(argv)
    if args.command == "measure":
        days = args.day or sorted(
            path.name for path in args.work.iterdir() if path.is_dir() and (path / "spike.json").exists()
        )
        results = []
        for day in days:
            results.append(
                measure_day(
                    args.work,
                    day,
                    args.transcribe_bin,
                    args.model,
                    min_span_s=args.min_span_s,
                    max_span_s=args.max_span_s,
                    gap_s=args.gap_s,
                    pad_s=args.pad_s,
                    max_midpoint_residual_s=args.max_midpoint_residual_s,
                    max_duration_error_s=args.max_duration_error_s,
                    min_caption_crec=args.min_caption_crec,
                    min_caption_asr=args.min_caption_asr,
                    min_crec_asr=args.min_crec_asr,
                    max_crec_span_ratio=args.max_crec_span_ratio,
                )
            )
        print(json.dumps(aggregate(args.work) if len(results) != 1 else results[0], indent=1))
        return 0
    if args.command == "report":
        print(json.dumps(aggregate(args.work), indent=1))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
