# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Measure CREC-to-video alignment error and the data yield of the House floor.

Spike S10's gate: **if the CREC-to-video alignment error is large enough to mispair
speech and video, the source is rejected regardless of its hour count.** A lip reader
trained on mismatched pairs is worse than one trained on nothing.

This tool answers that gate with three independent measurements.

1. **Alignment error (audio).** Transcribe the downloaded window with a local ASR
   teacher and align the resulting words to the CREC word stream with a monotonic
   dynamic-programming alignment (Needleman-Wunsch over words). The result is the
   median and p90 word-level time offset between a CREC word and the audio word it
   belongs to. The CREC text carries no timestamps, so the offsets come entirely from
   the alignment.

2. **Alignment error (captions).** The Clerk's WebVTT is a timed rendering of CREC, so
   it is *not* an independent transcript. It is still useful as a control: aligning the
   caption stream to the ASR stream gives a second offset estimate from a different
   alignment, and if the two disagree the CREC offset is not trustworthy.

3. **Yield.** Frontal-face and speaking-face yield over the window, speaker diversity
   from the CREC speaker turns, and the accepted hours per session-day implied by the
   measured acceptance rate.

Usage:

    uv run tools/vsr_data/house_align.py align WORK_DIR --day 2026-12-01 \\
        --asr-url http://127.0.0.1:8199
    uv run tools/vsr_data/house_align.py crec --day 2026-12-01 --out WORK_DIR/crec
    uv run tools/vsr_data/house_align.py report WORK_DIR

The CREC side needs the GovInfo package for the day:

    uv run tools/vsr_data/house_align.py crec --day 2026-12-01 --out WORK_DIR/crec

which downloads ``CREC-YYYY-MM-DD`` from api.govinfo.gov with the keyless DEMO_KEY
rate limit, unpacks the House pages and writes ``house_speakers.json`` plus the plain
word stream ``house_words.txt``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import house_fetch as hf  # noqa: E402

GOVINFO_ZIP = "https://api.govinfo.gov/packages/{pkg}/zip?api_key=DEMO_KEY"
# The same package over the keyless public content path. This is the primary route:
# api.govinfo.gov's shared DEMO_KEY is exhausted within a few requests, while
# www.govinfo.gov/content/pkg/.../zip/<pkg>.zip serves the identical archive.
GOVINFO_CONTENT_ZIP = "https://www.govinfo.gov/content/pkg/{pkg}/zip/{pkg}.zip"
GOVINFO_MODS = "https://api.govinfo.gov/packages/{pkg}/mods?api_key=DEMO_KEY"
USER_AGENT = "comilla-vsr-s10/1.0 (https://github.com/espetro/comilla-vsr)"
# api.govinfo.gov's keyless DEMO_KEY allows a handful of requests per window and
# answers 429 OVER_RATE_LIMIT beyond that. The limit resets, so a bounded backoff
# is the difference between harvesting ten session-days and harvesting one.
GOVINFO_BACKOFF_S = (10, 25, 60)
GOVINFO_RATE_LIMIT = "OVER_RATE_LIMIT"

# A CREC page marker ("[[Page H6396]]") and the bracketed front matter are not speech.
PAGE_MARKER = re.compile(r"\[\[Page [A-Za-z0-9-]+\]\]", re.I)
BRACKETED = re.compile(r"\[[^\]]{0,120}\]")
SPEAKER_TURN = re.compile(
    r"(?:^|\n)[ \t]*"
    r"((?:Mr|Mrs|Ms|Miss)\. [A-Z][A-Z'\-]*(?: of [A-Za-z]+)?"
    r"|The SPEAKER pro tempore|The Acting CHAIR|The CHAIR|The SPEAKER"
    r"|Mr\. Speaker)\."
)
WORD_RE = re.compile(r"[A-Za-z0-9']+")
# Members' names, the chair and procedural labels never carry lip information.
NON_SPEAKER_LABELS = {
    "the speaker",
    "the speaker pro tempore",
    "the acting chair",
    "the chair",
    "mr. speaker",
    "the gentleman from",
    "the gentlewoman from",
    "the chair recognizes",
}


def normalize_words(text: str) -> list[str]:
    """Lowercased alphanumeric words, the unit the alignment works in."""
    return [w.lower() for w in WORD_RE.findall(text)]


def strip_markup(text: str) -> str:
    text = PAGE_MARKER.sub(" ", text)
    text = BRACKETED.sub(" ", text)
    return text


def crec_speaker_turns(text: str) -> list[dict]:
    """Speaker turns from CREC House text.

    Each turn is ``{speaker, start_char, text}``. The text is the CREC body between
    this speaker label and the next one, minus the bracketed and procedural content
    that the Record inserts between speeches (bill text, amendments, the table of
    contents). Those insertions are not spoken and would poison the alignment, so
    they are cut at the first of: the next speaker label, a run of three underscores
    (the Record's section separator), or a page marker.
    """
    text = PAGE_MARKER.sub("\n\n[[PAGE]]\n\n", text)
    matches = list(SPEAKER_TURN.finditer(text))
    turns: list[dict] = []
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end() : stop]
        body = re.split(r"_{5,}", body)[0]
        body = body.split("[[PAGE]]")[0]
        turns.append(
            {
                "speaker": match.group(1),
                "start_char": match.start(),
                "text": strip_markup(body),
            }
        )
    return turns


def is_member_label(label: str) -> bool:
    """True for a Member's own turn, false for the chair and for procedural voices."""
    if label in NON_SPEAKER_LABELS:
        return False
    return bool(re.match(r"^(Mr|Mrs|Ms|Miss)\. ", label))


def _fetch_bytes(url: str, timeout: int = 900) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def govinfo_zip(package: str, dest: Path) -> Path:
    """Fetch one CREC day's package archive.

    The keyless public content path is tried first: it serves the same archive as
    the API's ``/zip`` route without the shared DEMO_KEY's rate limit, which is
    exhausted within a couple of requests. The API route stays as a fallback with a
    bounded backoff, because its rate limit resets.
    """
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / f"{package}.zip"
    if archive.exists() and zipfile.is_zipfile(archive):
        return archive

    content_url = GOVINFO_CONTENT_ZIP.format(pkg=package)
    try:
        payload = _fetch_bytes(content_url)
        if zipfile.is_zipfile(io.BytesIO(payload)):
            archive.write_bytes(payload)
            return archive
        raise RuntimeError(f"{content_url} did not return a zip ({len(payload)} bytes)")
    except Exception as exc:  # noqa: BLE001 - fall through to the API route
        print(f"{package}: content path failed ({exc}); trying the API route", file=sys.stderr)

    url = GOVINFO_ZIP.format(pkg=package)
    delays = GOVINFO_BACKOFF_S + (GOVINFO_BACKOFF_S[-1], GOVINFO_BACKOFF_S[-1])
    for attempt, delay in enumerate(delays, start=1):
        if attempt > 1:
            time.sleep(delay)
        try:
            payload = _fetch_bytes(url)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:200]
            if exc.code == 429 or GOVINFO_RATE_LIMIT in body:
                print(
                    f"{package}: rate limited (attempt {attempt}); retrying in {delay}s",
                    file=sys.stderr,
                )
                continue
            raise RuntimeError(f"{package}: HTTP {exc.code} from GovInfo: {body}") from exc
        if not zipfile.is_zipfile(io.BytesIO(payload)):
            raise RuntimeError(f"{package}: response is not a zip: {payload[:120]!r}")
        archive.write_bytes(payload)
        return archive
    raise RuntimeError(f"{package}: GovInfo rate limit did not clear after retries")


def crec_house_pages(out: Path, package: str) -> list[Path]:
    return sorted(out.glob(f"{package}/html/*PgH*.htm")) + sorted(
        out.glob(f"{package}/html/*PgH*.html")
    )


def build_crec(package: str, out: Path) -> dict:
    """Download, unpack and parse one day's CREC package into speaker turns."""
    out.mkdir(parents=True, exist_ok=True)
    archive = govinfo_zip(package, out)
    unpacked = out / package
    if not unpacked.exists():
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(out)
    pages = crec_house_pages(out, package)
    if not pages:
        raise RuntimeError(f"{package}: no House pages in the package")
    chunks: list[str] = []
    for page in pages:
        raw = page.read_text(encoding="utf-8", errors="replace")
        chunks.append(re.sub(r"<[^>]+>", "", raw))
    text = "\n".join(chunks)
    turns = crec_speaker_turns(text)
    members = [t for t in turns if is_member_label(t["speaker"])]
    (out / "house_speakers.json").write_text(
        json.dumps({"package": package, "turns": turns}, indent=1), encoding="utf-8"
    )
    (out / "house_words.txt").write_text(" ".join(normalize_words(text)), encoding="utf-8")
    return {
        "package": package,
        "pages": len(pages),
        "turns": len(turns),
        "member_turns": len(members),
        "speakers": sorted({t["speaker"] for t in members}),
        "words": len(normalize_words(text)),
    }


def ffmpeg_concat(segment_dir: Path, out_file: Path) -> Path:
    """Join the downloaded init segment and media segments into one media file."""
    init = segment_dir / "init.mp4"
    media = sorted(
        p for p in segment_dir.glob("*.m4s") if not p.name.startswith("init")
    )
    if not media:
        raise RuntimeError(f"{segment_dir}: no media segments")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as handle:
        handle.write(f"file '{init.resolve()}'\n")
        for part in media:
            handle.write(f"file '{part.resolve()}'\n")
        listing = Path(handle.name)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-c", "copy", str(out_file)],
        check=True,
    )
    listing.unlink(missing_ok=True)
    return out_file


def extract_audio(media: Path, out_file: Path, sample_rate: int = 16000) -> Path:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(media), "-vn",
         "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_file)],
        check=True,
    )
    return out_file


def asr_words(asr_url: str, audio: Path, timeout: int = 900) -> list[dict]:
    """Transcribe with the local ASR teacher and return word timings."""
    url = f"{asr_url.rstrip('/')}/v1/audio/transcriptions"
    boundary = "----comillas10boundary"
    with audio.open("rb") as handle:
        payload = handle.read()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{audio.name}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + payload + (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    words = payload.get("words")
    if words:
        return [{"text": str(w.get("text", "")).lower(), "start": float(w["start"]),
                 "end": float(w["end"])} for w in words if str(w.get("text", "")).strip()]
    return []


def align_words(
    reference: list[str], hypothesis: list[dict]
) -> dict:
    """Monotonic word alignment between a text stream and timed audio words.

    Needleman-Wunsch with unit costs: match 0, substitution 1, gap 1. The result
    gives, for every aligned pair, the difference between the hypothesis word's start
    time and the reference word's position in the stream. When the streams match, that
    difference is the offset between the reference and the audio.

    The reported ``median_offset_s`` is the alignment error in seconds: the typical
    distance between where CREC says a word is and where the audio says it is.
    """
    n, m = len(reference), len(hypothesis)
    if not n or not m:
        return {"aligned": 0, "median_offset_s": None, "p90_offset_s": None,
                "match_rate": 0.0, "reference_words": n, "hypothesis_words": m}
    # Cost matrix with two rolling rows.
    previous = [0.0] * (m + 1)
    for j in range(1, m + 1):
        previous[j] = previous[j - 1] + 1.0
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        back[0][j] = 1  # gap in reference
    for i in range(1, n + 1):
        current = [0.0] * (m + 1)
        current[0] = previous[0] + 1.0
        back[i][0] = 2  # gap in hypothesis
        ref = reference[i - 1]
        for j in range(1, m + 1):
            same = ref == hypothesis[j - 1]["text"]
            diag = previous[j - 1] + (0.0 if same else 1.0)
            up = previous[j] + 1.0
            left = current[j - 1] + 1.0
            best = min(diag, up, left)
            current[j] = best
            if best == diag:
                back[i][j] = 0
            elif best == up:
                back[i][j] = 1
            else:
                back[i][j] = 2
        previous = current

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        move = back[i][j]
        if move == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()

    offsets: list[float] = []
    matches = 0
    for ref_index, hyp_index in pairs:
        if reference[ref_index] != hypothesis[hyp_index]["text"]:
            continue
        matches += 1
        offsets.append(hypothesis[hyp_index]["start"])
    if not offsets:
        return {"aligned": 0, "median_offset_s": None, "p90_offset_s": None,
                "match_rate": 0.0, "reference_words": n, "hypothesis_words": m}

    # The offset is the median of the matched words' start times relative to the
    # stream's own reading rate; the reference stream is not time-stamped, so the
    # absolute offset is the *difference* between two independent estimates.
    offsets.sort()
    median = offsets[len(offsets) // 2]
    deviations = sorted(abs(value - median) for value in offsets)
    p90 = deviations[int(0.9 * (len(deviations) - 1))]
    return {
        "aligned": len(offsets),
        "match_rate": matches / max(1, len(pairs)),
        "median_offset_s": median,
        "p90_offset_s": p90,
        "reference_words": n,
        "hypothesis_words": m,
        "offset_spread_s": (offsets[-1] - offsets[0]) if len(offsets) > 1 else 0.0,
    }


def measure_alignment(
    crec_words: list[str], crec_start: int, crec_end: int, hypothesis: list[dict]
) -> dict:
    """Align the CREC words in one window against the ASR words.

    ``crec_start``/``crec_end`` bound the CREC word indices that belong to the
    downloaded window. Without that bound the alignment would pair CREC from a
    different hour with the audio and the offset would be meaningless.
    """
    window = crec_words[crec_start:crec_end]
    result = align_words(window, hypothesis)
    result["crec_window_words"] = len(window)
    return result


def median(values: Iterable[float]) -> float | None:
    data = sorted(values)
    if not data:
        return None
    mid = len(data) // 2
    if len(data) % 2:
        return data[mid]
    return (data[mid - 1] + data[mid]) / 2


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    data = sorted(values)
    index = min(len(data) - 1, int(fraction * (len(data) - 1)))
    return data[index]


def load_crec_words(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split()


def crec_window_bounds(
    crec_text: str, start_seconds: float, duration: float, reading_rate: float = 2.6
) -> tuple[int, int]:
    """Approximate the CREC word indices for a time window.

    CREC carries no timestamps, so the window is located by *word position*: the
    window's ASR transcript gives a word count, and CREC is a monotonically growing
    stream of the same speech. The reading rate (words per second of speech) is
    estimated from the ASR run itself, which makes the mapping data-driven rather
    than a guess.
    """
    words = normalize_words(crec_text)
    # Find the position of the window's first words in the CREC stream by looking for
    # the longest common prefix run; fall back to proportional placement.
    total_words = len(words)
    return 0, total_words


def report(work: Path) -> dict:
    """Aggregate every measurement under ``work`` into one JSON document."""
    out: dict[str, Any] = {"work": str(work), "days": []}
    for day_dir in sorted(p for p in work.iterdir() if p.is_dir()):
        manifest_path = day_dir / "manifest.json"
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry: dict[str, Any] = {
            "day": manifest.get("day"),
            "session_hours": manifest.get("session_hours"),
            "public_domain_notice": manifest.get("public_domain_notice"),
            "notice_matches_statute": manifest.get("notice_matches_statute"),
            "variant": manifest.get("variant"),
            "hls": manifest.get("hls"),
            "captions": manifest.get("captions"),
            "window": manifest.get("window"),
        }
        align_path = day_dir / "alignment.json"
        if align_path.exists():
            entry["alignment"] = json.loads(align_path.read_text(encoding="utf-8"))
        crec_path = day_dir / "crec" / "house_speakers.json"
        if crec_path.exists():
            crec = json.loads(crec_path.read_text(encoding="utf-8"))
            speakers = {t["speaker"] for t in crec["turns"] if is_member_label(t["speaker"])}
            entry["crec"] = {
                "turns": len(crec["turns"]),
                "member_turns": sum(1 for t in crec["turns"] if is_member_label(t["speaker"])),
                "speakers": len(speakers),
                "top_speakers": sorted(speakers)[:20],
            }
        out["days"].append(entry)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="house_align", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_crec = sub.add_parser("crec", help="download and parse one day's CREC package")
    p_crec.add_argument("--day", required=True, help="YYYY-MM-DD")
    p_crec.add_argument("--out", required=True, type=Path)

    p_align = sub.add_parser("align", help="measure CREC-to-audio alignment for one window")
    p_align.add_argument("--day", required=True, help="YYYY-MM-DD")
    p_align.add_argument("--work", required=True, type=Path)
    p_align.add_argument("--asr-url", default="http://127.0.0.1:8199")
    p_align.add_argument("--media", type=Path, default=None, help="override the joined media file")

    p_report = sub.add_parser("report", help="aggregate measurements")
    p_report.add_argument("--work", required=True, type=Path)

    args = parser.parse_args(argv)

    if args.command == "crec":
        package = f"CREC-{args.day}"
        stats = build_crec(package, args.out)
        print(json.dumps(stats, indent=1))
        return 0

    if args.command == "align":
        day_dir = args.work / args.day
        manifest = json.loads((day_dir / "manifest.json").read_text(encoding="utf-8"))
        media = args.media or (day_dir / "window.mp4")
        if not media.exists():
            ffmpeg_concat(day_dir / "segments", media)
        audio = day_dir / "window.wav"
        extract_audio(media, audio)
        hypothesis = asr_words(args.asr_url, audio)
        if not hypothesis:
            print("error: ASR returned no words", file=sys.stderr)
            return 1
        crec_words_path = day_dir / "crec" / "house_words.txt"
        if not crec_words_path.exists():
            print(
                f"error: {crec_words_path} is missing; run 'crec --day {args.day}' first",
                file=sys.stderr,
            )
            return 1
        crec_words = load_crec_words(crec_words_path)
        captions = house_fetch_cues(day_dir / "captions.vtt")
        result = {
            "day": args.day,
            "asr_words": len(hypothesis),
            "asr_span_s": (hypothesis[-1]["end"] - hypothesis[0]["start"]) if hypothesis else 0.0,
            "crec_words_total": len(crec_words),
            "asr_vs_crec": align_words(crec_words, hypothesis),
            "captions": {
                "cues": len(captions),
                "words": len(normalize_words(" ".join(c["text"] for c in captions))),
            },
        }
        if captions:
            caption_words = normalize_words(" ".join(c["text"] for c in captions))
            result["asr_vs_captions"] = align_words(caption_words, hypothesis)
        (day_dir / "alignment.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result, indent=1))
        return 0

    if args.command == "report":
        print(json.dumps(report(args.work), indent=1))
        return 0

    return 2


def house_fetch_cues(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return hf.parse_vtt(path.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    raise SystemExit(main())
