# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""US House floor (live.house.gov) session metadata + bounded HLS harvest.

Spike S10 measures whether this public-domain-by-statute source is usable. This
module is the *metadata and download* half: it reads the Clerk's JSON APIs, parses
the HLS playlist, downloads a bounded window of segments, and emits a manifest the
alignment tool (`house_align.py`) consumes. No model, no torch, no numpy.

    uv run tools/vsr_data/house_fetch.py list --year 2026
    uv run tools/vsr_data/house_fetch.py event --day 2026-12-01
    uv run tools/vsr_data/house_fetch.py fetch --day 2026-12-01 WORK_DIR \
        --start 3600 --duration 600 --resolution 640

The Clerk's broadcast-event record carries an explicit public-domain notice:
"Pursuant to Title 17 Section 105 of the United States Code, this file is not
subject to copyright protection and is in the public domain." That is the licence
evidence the register cites, and this tool copies the verbatim string into every
manifest row so the provenance chain is auditable from the data itself.

Outputs (per day, under WORK_DIR/<day>/):

* event.json        the Clerk's raw BroadcastEvent JSON (the licence evidence)
* captions.vtt      the raw WebVTT (machine captions; see the caveat below)
* manifest.json     session metadata, segment index, download plan, yield stats
* segments/*.m4s    the downloaded media (init.mp4 + numbered segments)
* report.jsonl      one row per downloaded segment, the resumability ledger

Caption caveat: the WebVTT labels every speaker "UNIDENTIFIED SPEAKER" and its
text matches GovInfo CREC verbatim, so it is NOT an independent transcript of the
audio. It is a *timed* rendering of the human record. Speaker identity and the
CREC-to-audio alignment error must come from `house_align.py`, which aligns CREC
speaker turns to the audio itself. Do not treat captions.vtt as a manual caption
for the shipping gate's held-out set.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

BASE = "https://liveproxy-azapp-prod-eastus2-003.azurewebsites.net"
GOVINFO_SUMMARY = "https://api.govinfo.gov/packages/{pkg}/summary?api_key=DEMO_KEY"
GOVINFO_ZIP = "https://api.govinfo.gov/packages/{pkg}/zip?api_key=DEMO_KEY"
PUBLIC_DOMAIN_NOTICE = (
    "Pursuant to Title 17 Section 105 of the United States Code, this file is not "
    "subject to copyright protection and is in the public domain."
)
USER_AGENT = "comilla-vsr-s10/1.0 (https://github.com/espetro/comilla-vsr)"
MIN_FREE_GIB = 2.0


def http_get(url: str, *, timeout: int = 60, retries: int = 3) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


def http_json(url: str) -> Any:
    return json.loads(http_get(url).decode("utf-8"))


def session_days(year: int) -> list[dict]:
    """Session-day records for one calendar year, oldest first."""
    return http_json(f"{BASE}/sessiondays/{year}")


def broadcast_events(day: str) -> list[dict]:
    """The Clerk's BroadcastEvent records for ``day`` (YYYYMMDD)."""
    return http_json(f"{BASE}/broadcastevents/{day.replace('-', '')}")


def floor_events(day: str) -> dict:
    """Timed floor-proceedings events; carries the adjourn/recess structure."""
    return http_json(f"{BASE}/floor/?day={day.replace('-', '')}")


def iso_to_seconds(value: str) -> float:
    """``2026-12-01T11:00:00.000`` -> seconds since midnight (naive, same clock)."""
    stamp = dt.datetime.fromisoformat(value)
    return stamp.hour * 3600 + stamp.minute * 60 + stamp.second + stamp.microsecond / 1e6


def pick_assets(event: dict, region: str = "east") -> dict:
    """Choose one CDN region's HLS, DASH and WebVTT files from an event."""
    files = (event.get("asset") or {}).get("files") or []
    chosen: dict[str, str] = {}
    for entry in files:
        url = str(entry.get("url") or "")
        if f"/{region}/" not in url:
            continue
        kind = str(entry.get("type") or "")
        chosen.setdefault(kind, url)
    return chosen


class HlsPlaylist:
    """A VOD media playlist: init segment, ordered media segments, durations."""

    def __init__(self, text: str) -> None:
        self.is_vod = "#EXT-X-PLAYLIST-TYPE:VOD" in text
        self.target_duration = 0.0
        self.init_uri: str | None = None
        self.segments: list[str] = []
        self.durations: list[float] = []
        self.offsets: list[float] = []
        init = re.search(r"#EXT-X-MAP:URI=\"([^\"]+)\"", text)
        if init:
            self.init_uri = init.group(1)
        target = re.search(r"#EXT-X-TARGETDURATION:([0-9.]+)", text)
        if target:
            self.target_duration = float(target.group(1))
        cursor = 0.0
        pending: float | None = None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("#EXTINF:"):
                pending = float(line.split(":", 1)[1].split(",", 1)[0])
            elif line and not line.startswith("#"):
                if line.endswith((".m4s", ".ts")):
                    self.segments.append(line)
                    self.durations.append(pending if pending is not None else self.target_duration)
                    self.offsets.append(cursor)
                    cursor += self.durations[-1]
                pending = None
        self.total_duration = cursor

    def window(self, start: float, duration: float) -> list[int]:
        """Indices of the segments covering ``[start, start+duration)`` in seconds."""
        stop = start + duration
        return [
            i
            for i, offset in enumerate(self.offsets)
            if offset < stop and offset + self.durations[i] > start
        ]


def master_variants(text: str) -> list[dict]:
    """Parse the master playlist's variants: uri, bandwidth, resolution, frame rate."""
    variants: list[dict] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if not line.startswith("#EXT-X-STREAM-INF:"):
            continue
        attrs = dict(re.findall(r'([A-Z-]+)=("[^"]*"|[^,]*)', line))
        uri = ""
        for following in lines[index + 1 :]:
            if following.strip() and not following.startswith("#"):
                uri = following.strip()
                break
        resolution = attrs.get("RESOLUTION", "")
        width, _, height = resolution.partition("x")
        variants.append(
            {
                "uri": uri,
                "bandwidth": int(attrs.get("BANDWIDTH", "0")),
                "width": int(width) if width.isdigit() else 0,
                "height": int(height) if height.isdigit() else 0,
                "frame_rate": float(attrs.get("FRAME-RATE", "0").strip('"') or 0),
            }
        )
    return variants


def pick_variant(variants: list[dict], max_width: int) -> dict:
    """Highest-resolution variant at or under ``max_width``, else the smallest."""
    if not variants:
        raise ValueError("no HLS variants")
    within = [v for v in variants if v["width"] <= max_width]
    return max(within or variants, key=lambda v: v["width"] if within else -v["width"])


def free_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1 << 30)


def download_many(
    base: str,
    names: list[str],
    out_dir: Path,
    ledger: Path,
    *,
    workers: int = 8,
    label: str = "video",
) -> list[dict]:
    """Download a list of segment URIs in parallel and append to a ledger.

    The Clerk's CDN serves thousands of two-second segments per session-day, one
    request each. Serially that is minutes per window; a small thread pool over the
    same CDN is the difference between a spike and a coffee break. The ledger keeps
    the run resumable, so a killed run does not re-download.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if ledger.exists():
        for line in ledger.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("status") == "ok":
                    done.add(row["name"])
    pending = [
        n for n in names if n and not (n in done and (out_dir / Path(n).name).exists())
    ]

    def fetch(name: str) -> dict:
        target = out_dir / Path(name).name
        try:
            data = http_get(base + name)
        except Exception as exc:  # noqa: BLE001 - one bad segment must not kill the run
            return {"name": name, "status": f"error: {exc}", "bytes": 0}
        target.write_bytes(data)
        return {"name": name, "status": "ok", "bytes": len(data)}

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for position, row in enumerate(pool.map(fetch, pending), start=1):
            rows.append(row)
            with ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
            print(
                f"  [{label} {position}/{len(pending)}] {row['status'][:6]:6} "
                f"{Path(row['name']).name} {row['bytes'] / 1024:.0f} KiB",
                file=sys.stderr,
            )
    for name in names:
        if name in done:
            target = out_dir / Path(name).name
            rows.append(
                {
                    "name": name,
                    "status": "cached",
                    "bytes": target.stat().st_size if target.exists() else 0,
                }
            )
    return rows


def vtt_offset_seconds(text: str) -> float:
    """``NOTE CAPTIONS TIME OFFSET: 00:04:35.601`` -> 275.601 seconds."""
    match = re.search(r"CAPTIONS TIME OFFSET:\s*([0-9:.]+)", text)
    if not match:
        return 0.0
    parts = match.group(1).split(":")
    hours, minutes, seconds = (parts + ["0", "0"])[:3]
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_vtt(text: str) -> list[dict]:
    """Cues as ``{start, end, text}`` in seconds, without the ``NOTE`` block."""
    text = text.lstrip("﻿")
    cues: list[dict] = []
    stamp = re.compile(
        r"(\d+):(\d\d):(\d\d)[.,](\d+)\s*-->\s*(\d+):(\d\d):(\d\d)[.,](\d+)"
    )
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or block.startswith("WEBVTT") or block.startswith("NOTE"):
            continue
        lines = block.splitlines()
        match = None
        for line in lines:
            match = stamp.search(line)
            if match:
                break
        if not match:
            continue
        numbers = [int(x) for x in match.groups()]
        start = numbers[0] * 3600 + numbers[1] * 60 + numbers[2] + numbers[3] / 1000.0
        end = numbers[4] * 3600 + numbers[5] * 60 + numbers[6] + numbers[7] / 1000.0
        body = " ".join(line for line in lines if "-->" not in line)
        body = re.sub(r"<[^>]+>", "", body).strip()
        if body:
            cues.append({"start": start, "end": end, "text": body})
    return cues


def window_name(start: float) -> str:
    """A stable directory name for a window position, e.g. ``w03600``."""
    return f"w{int(round(start)):05d}"


def fetch_day(day: str, work: Path, start: float, duration: float, max_width: int) -> dict:
    """Download one bounded window of one session-day. Returns the manifest.

    Each window gets its own directory under ``WORK_DIR/<day>/<window>/`` so several
    windows of the same session can be measured side by side. The day-level files
    (the broadcast event, the WebVTT, the CREC package) live in ``WORK_DIR/<day>/``
    and are shared.
    """
    events = broadcast_events(day)
    if not events:
        raise RuntimeError(f"no broadcast events for {day}")
    event = events[0]
    assets = pick_assets(event)
    if "HLS" not in assets:
        raise RuntimeError(f"{day}: no HLS rendition on the east CDN")
    master_url = assets["HLS"].split("#", 1)[0]
    asset_base = master_url.rsplit("/", 1)[0] + "/"

    day_dir = work / day
    day_dir.mkdir(parents=True, exist_ok=True)
    (day_dir / "event.json").write_text(json.dumps(event, indent=1), encoding="utf-8")

    out = day_dir / window_name(start)
    segments_dir = out / "segments"
    segments_dir.mkdir(parents=True, exist_ok=True)

    master_text = http_get(master_url).decode("utf-8")
    variants = master_variants(master_text)
    variant = pick_variant(variants, max_width)
    playlist = HlsPlaylist(http_get(asset_base + variant["uri"]).decode("utf-8"))
    if not playlist.is_vod:
        raise RuntimeError(f"{day}: media playlist is not VOD; is the session still live?")

    indices = playlist.window(start, duration)
    if not indices:
        raise RuntimeError(f"{day}: no segments in window {start}..{start + duration}")
    if free_gib(segments_dir) < MIN_FREE_GIB:
        raise RuntimeError(f"{day}: under {MIN_FREE_GIB} GiB free; refusing to download")

    captions_text = ""
    if "WebVTT" in assets:
        captions_text = http_get(assets["WebVTT"]).decode("utf-8", errors="replace")
        (day_dir / "captions.vtt").write_text(captions_text, encoding="utf-8")

    ledger = out / "report.jsonl"

    video_names = ([playlist.init_uri] if playlist.init_uri else []) + [playlist.segments[i] for i in indices]
    download_many(asset_base, video_names, segments_dir, ledger, label="video")

    # The video renditions are video-only; audio is a separate HLS media playlist
    # referenced by EXT-X-MEDIA. Download the same segment range so the joined media
    # file carries a sound track, otherwise ASR and every audio check have no input.
    audio_playlist = None
    audio_indices: list[int] = []
    audio_dir = out / "audio_segments"
    audio_init = None
    audio_media = re.search(
        r'#EXT-X-MEDIA:TYPE=AUDIO[^\n]*URI="([^"]+)"', master_text
    )
    if audio_media:
        audio_uri = audio_media.group(1)
        audio_playlist = HlsPlaylist(http_get(asset_base + audio_uri).decode("utf-8"))
        audio_indices = audio_playlist.window(start, duration)
        audio_dir.mkdir(parents=True, exist_ok=True)
        names = ([audio_playlist.init_uri] if audio_playlist.init_uri else []) + [
            audio_playlist.segments[i] for i in audio_indices
        ]
        audio_rows = download_many(
            asset_base, names, audio_dir, out / "audio_report.jsonl", label="audio"
        )
        audio_init = audio_playlist.init_uri
        for row in audio_rows:
            if row["status"] != "ok":
                print(f"  warning: audio segment {row['name']} {row['status']}", file=sys.stderr)
    else:
        print(f"  warning: no audio media playlist for {day}; ASR will have no input", file=sys.stderr)

    cues = parse_vtt(captions_text) if captions_text else []
    window_end = start + duration
    # Cue timestamps are on the caption clock; the window is on the video clock.
    # The VTT NOTE gives the caption-to-video offset, so a cue is in the window
    # when cue time + offset overlaps [start, window_end]. The measured offset can
    # differ by a few seconds, but this is a coverage hint, not the alignment gate.
    note_offset = vtt_offset_seconds(captions_text) if captions_text else 0.0
    in_window = [
        c for c in cues
        if c["end"] + note_offset > start and c["start"] + note_offset < window_end
    ]
    captioned = sum(
        min(c["end"] + note_offset, window_end) - max(c["start"] + note_offset, start)
        for c in in_window
    )

    manifest = {
        "day": day,
        "window_name": out.name,
        "session_id": event.get("_id"),
        "public_domain_notice": event.get("rights"),
        "notice_matches_statute": event.get("rights") == PUBLIC_DOMAIN_NOTICE,
        "session_start": event.get("startDate"),
        "session_end": event.get("endDate"),
        "session_hours": (
            (iso_to_seconds(event["endDate"]) - iso_to_seconds(event["startDate"])) / 3600
            if event.get("endDate") and event.get("startDate")
            else None
        ),
        "asset_base": asset_base,
        "variant": variant,
        "variants": variants,
        "hls": {
            "is_vod": playlist.is_vod,
            "target_duration": playlist.target_duration,
            "segments": len(playlist.segments),
            "total_duration_s": playlist.total_duration,
            "init_uri": playlist.init_uri,
        },
        "window": {"start_s": start, "duration_s": duration, "segments": indices},
        "audio": {
            "present": audio_playlist is not None,
            "segments": len(audio_indices),
            "init_uri": audio_init,
            "total_duration_s": audio_playlist.total_duration if audio_playlist else None,
        },
        "captions": {
            "present": bool(captions_text),
            "time_offset_s": vtt_offset_seconds(captions_text) if captions_text else None,
            "cues_total": len(cues),
            "cues_in_window": len(in_window),
            "captioned_seconds_in_window": captioned,
            "speaker_label_unique": sorted(
                {m.group(0) for c in cues for m in [re.match(r"[A-Z ']+SPEAKER:", c["text"])] if m}
            ),
        },
        "provenance_id": "US House of Representatives floor video (live.house.gov, Office of the Clerk) + GovInfo Congressional Record",
        "license": "public domain (17 U.S.C. 105)",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="house_fetch", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="session-days in a year")
    p_list.add_argument("--year", type=int, default=2026)

    p_event = sub.add_parser("event", help="print one day's broadcast event")
    p_event.add_argument("--day", required=True)

    p_fetch = sub.add_parser("fetch", help="download a bounded window")
    p_fetch.add_argument("--day", required=True, help="YYYY-MM-DD")
    p_fetch.add_argument("work", type=Path)
    p_fetch.add_argument("--start", type=float, default=3600.0, help="seconds into the session")
    p_fetch.add_argument("--duration", type=float, default=600.0)
    p_fetch.add_argument("--resolution", type=int, default=640, help="max video width")

    args = parser.parse_args(argv)
    if args.command == "list":
        days = session_days(args.year)
        print(f"{len(days)} session-days in {args.year}")
        for entry in days[:5]:
            print(" ", entry["_id"], entry["startDate"])
        if len(days) > 5:
            print(f"  ... last: {days[-1]['_id']} {days[-1]['startDate']}")
        return 0
    if args.command == "event":
        events = broadcast_events(args.day)
        print(json.dumps(events, indent=1))
        return 0
    if args.command == "fetch":
        args.work.mkdir(parents=True, exist_ok=True)
        manifest = fetch_day(args.day, args.work, args.start, args.duration, args.resolution)
        print(json.dumps(manifest, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
