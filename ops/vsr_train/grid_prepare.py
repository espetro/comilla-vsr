# /// script
# requires-python = "==3.12.*"
# dependencies = ["mediapipe==1.5.0", "numpy>=2,<3", "sentencepiece>=0.2,<0.3"]
# ///
"""GRID (CC BY 4.0, Zenodo 3625687) -> mouth crops, audio and word timings for lowlabel.py.

usage: python -I grid_prepare.py --out DIR --face-cache DIR [--have DIR] [--workers N]

Train speakers give 375 training sentences and 25 held-out sentences each. Unseen speakers give
50 held-out sentences each and never appear in training. Crops come from tools/vsr_data/crop_video.py,
the same geometry as the app. Downloads are untrusted: each goes to a new empty directory and only
members with a GRID file name are read, under names this script chooses.

Writes DIR/s<N>/{video.npy, audio.npy, index.jsonl} and DIR/eval/{seen,unseen}/{clips,references.jsonl}.
Each index row carries stream-integrity measurements and the modality views it can produce.
A speaker that already has index.jsonl is skipped. Run grid_modality.py after all speakers finish.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/vsr_data"))
sys.path.insert(0, str(REPO / "ops/vsr_train"))
import crop_video  # noqa: E402
import grid_modality  # noqa: E402

RECORD = "https://zenodo.org/api/records/3625687"
TRAIN_SPEAKERS = (3, 4, 6, 7, 8, 10, 11, 29)
UNSEEN_SPEAKERS = (1, 2, 20, 22)  # the usual GRID unseen-speaker split
TRAIN_PER_SPEAKER, SEEN_PER_SPEAKER, UNSEEN_PER_SPEAKER = 375, 25, 50
FRAMES, SAMPLES = 75, 48000
MIN_FRAMES = 70  # some of s8's videos stop after a few frames
CLIP_NAME = re.compile(r"(?:^|/)([a-z0-9]{6})\.(mpg|align)$")


def digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def download(url: str, md5: str, parent: Path) -> Path:
    directory = Path(tempfile.mkdtemp(dir=parent))
    target = directory / "download.zip"
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "5",
                    "--retry-all-errors", "--continue-at", "-", "--output", str(target), url], check=True)
    if digest(target, "md5") != md5:
        raise SystemExit(f"md5 mismatch for {url}")
    return target


def speaker_zip(speaker: int, files: dict, have: Path | None, parent: Path) -> tuple[Path, bool]:
    """Returns (zip, delete_after). A zip already on disk must match the hash the eval set recorded."""
    subset = REPO / "eval/datasets/vsr-eval-grid/subset.json"
    if have is not None and subset.is_file():
        local = have / f"s{speaker}.mpg_vcd.zip"
        if local.is_file() and digest(local, "sha256") in subset.read_text(encoding="utf-8"):
            return local, False
    entry = files[f"s{speaker}.zip"]
    return download(entry["links"]["self"], entry["checksum"].removeprefix("md5:"), parent), True


def alignments(archive: zipfile.ZipFile) -> dict[tuple[int, str], list[tuple[str, int, int]]]:
    out = {}
    for name in archive.namelist():
        speaker, clip = re.search(r"(?:^|/)s(\d+)/", name), CLIP_NAME.search(name)
        if not speaker or not clip or clip.group(2) != "align" or "__MACOSX" in name:
            continue
        words = []
        for line in archive.read(name).decode("ascii").split("\n"):
            parts = line.split()
            if len(parts) == 3 and parts[2] not in ("sil", "sp"):
                # times are 25 kHz samples, so 1000 of them make one 25 fps frame
                words.append((parts[2], round(int(parts[0]) / 1000), round(int(parts[1]) / 1000)))
        if len(words) == 6:
            out[int(speaker.group(1)), clip.group(1)] = words
    return out


def alignment_folder(videos: set[str], words: dict) -> int:
    """The alignments.zip folder whose sentences these videos are.

    Some folders carry another speaker's number (s5 and s6 are swapped). A clip name spells
    its sentence and speakers were given different sentences, so the names identify the folder.
    """
    named: dict[int, set[str]] = {}
    for folder, clip in words:
        named.setdefault(folder, set()).add(clip)
    best = max(named, key=lambda folder: len(videos & named[folder]))
    if len(videos & named[best]) < 0.9 * len(videos):
        raise SystemExit(f"no alignment folder matches: s{best} has {len(videos & named[best])} of {len(videos)} names")
    return best


_landmarks = None


def _start_worker(model: str) -> None:
    global _landmarks
    _landmarks = crop_video.Landmarks(Path(model))


def process(path: str) -> tuple[str, np.ndarray, np.ndarray, int, int] | None:
    try:
        crops, _coverage, start = crop_video.crop_clip(Path(path), _landmarks, 0.95, 80)
    except crop_video.Skip:
        return None
    if len(crops) < MIN_FRAMES:
        return None
    audio = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", path, "-vn", "-ac", "1",
                            "-ar", "16000", "-f", "s16le", "-"], capture_output=True, check=True).stdout
    frames = min(len(crops), FRAMES)
    video = np.zeros((FRAMES, 96, 96), np.uint8)
    video[:frames] = crops[:frames]
    wave = np.zeros(SAMPLES, np.int16)
    samples = np.frombuffer(audio, np.int16)[:SAMPLES]
    wave[: len(samples)] = samples
    return Path(path).stem, video, wave, frames, len(samples)


def prepare_speaker(speaker: int, zip_path: Path, words: dict, out: Path, model: Path, workers: int) -> None:
    train = speaker in TRAIN_SPEAKERS
    wanted = TRAIN_PER_SPEAKER + SEEN_PER_SPEAKER if train else UNSEEN_PER_SPEAKER
    with zipfile.ZipFile(zip_path) as archive, tempfile.TemporaryDirectory(dir=out / "tmp") as scratch:
        videos = {}
        for name in archive.namelist():
            clip = CLIP_NAME.search(name)
            if clip and clip.group(2) == "mpg" and "__MACOSX" not in name:
                videos[clip.group(1)] = name
        folder = alignment_folder(set(videos), words)
        print(f"s{speaker}: alignments filed under s{folder}", flush=True)
        members = {clip: name for clip, name in videos.items() if (folder, clip) in words}
        names = sorted(members)
        random.Random(speaker).shuffle(names)
        names = names[: wanted + 100]  # spares for short clips and clips the face tracker rejects
        paths = []
        for clip in names:
            path = Path(scratch) / f"{clip}.mpg"
            path.write_bytes(archive.read(members[clip]))
            paths.append(str(path))
        with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(str(model),)) as pool:
            done = [result for result in pool.map(process, paths, chunksize=4) if result][:wanted]
    if len(done) < wanted:
        raise SystemExit(f"s{speaker}: only {len(done)} of {wanted} clips usable")

    target = out / f"s{speaker}"
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "video.npy", np.stack([video for _, video, _, _, _ in done]))
    np.save(target / "audio.npy", np.stack([wave for _, _, wave, _, _ in done]))
    rows = []
    for row, (clip, video, wave, frames, sample_count) in enumerate(done):
        split = "unseen" if not train else "seen" if row < SEEN_PER_SPEAKER else "train"
        entry = {"id": f"s{speaker}_{clip}", "speaker": speaker, "split": split, "row": row,
                 "frames": frames, "audio_samples": sample_count, "words": words[folder, clip]}
        entry["modality"] = grid_modality.measure_clip(video, wave, frames, entry["words"], sample_count)
        rows.append(entry)
    for split in ("seen", "unseen"):
        directory = out / "eval" / split / "clips"
        directory.mkdir(parents=True, exist_ok=True)
        for entry, (_, video, _, frames, _samples) in zip(rows, done):
            if entry["split"] == split:
                (directory / f"{entry['id']}.gray").write_bytes(video[:frames, 4:92, 4:92].tobytes())
    crop_video.atomic_jsonl(target / "index.jsonl", rows)  # written last: marks the speaker done
    print(f"s{speaker}: {len(rows)} clips", flush=True)


def write_references(out: Path) -> None:
    rows = [json.loads(line) for index in sorted(out.glob("s*/index.jsonl"))
            for line in index.read_text(encoding="utf-8").splitlines()]
    said: dict[int, set[str]] = {}
    for row in rows:
        said.setdefault(row["speaker"], set()).add(row["id"].split("_", 1)[1])
    for a, b in itertools.combinations(sorted(said), 2):
        if len(said[a] & said[b]) > 0.1 * min(len(said[a]), len(said[b])):
            raise SystemExit(f"s{a} and s{b} share too many sentences; one is probably a copy of the other")
    for split in ("seen", "unseen"):
        references = [{"id": r["id"], "text": " ".join(w for w, _, _ in r["words"])} for r in rows if r["split"] == split]
        (out / "eval" / split / "references.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in references), encoding="utf-8")
        print(f"{split}: {len(references)} held-out clips", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--face-cache", type=Path, required=True)
    parser.add_argument("--have", type=Path, help="directory with speaker zips already downloaded")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    out = args.out.resolve()
    for name in ("dl", "tmp"):
        (out / name).mkdir(parents=True, exist_ok=True)
    todo = [s for s in TRAIN_SPEAKERS + UNSEEN_SPEAKERS if not (out / f"s{s}/index.jsonl").is_file()]
    if todo:
        with urllib.request.urlopen(RECORD, timeout=60) as response:
            files = {f["key"]: f for f in json.load(response)["files"]}
        model = crop_video.model_path(args.face_cache)
        entry = files["alignments.zip"]
        align_zip = download(entry["links"]["self"], entry["checksum"].removeprefix("md5:"), out / "dl")
        with zipfile.ZipFile(align_zip) as archive:
            words = alignments(archive)
        shutil.rmtree(align_zip.parent)
        for speaker in todo:
            zip_path, temporary = speaker_zip(speaker, files, args.have, out / "dl")
            prepare_speaker(speaker, zip_path, words, out, model, args.workers)
            if temporary:
                shutil.rmtree(zip_path.parent)
    write_references(out)
    print("GRID-PREPARE-DONE", flush=True)


if __name__ == "__main__":
    main()
