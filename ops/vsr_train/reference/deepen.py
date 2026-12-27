"""Take every speech window from videos that already passed the face check.

usage: deepen.py HARVEST OUT DEADLINE_EPOCH LANG [--plan]

The first harvest cut only 3 windows per video. This reuses its cached captions, downloads each
good video once, cuts the remaining windows locally, then runs the same crop and STT checks.
"""
import collections, json, os, subprocess, sys, time
from pathlib import Path

# $COMILLA_ASR_DIR holds transcribe-cli and the Parakeet GGUF. Parakeet runs on Metal.
REPO = Path(__file__).resolve().parents[3]
ASR = Path(os.environ['COMILLA_ASR_DIR'])
sys.path.insert(0, str(REPO / 'tools/vsr_data'))
import archive_fetch as af
import bulk_wave as bw
import youtube_fetch as yf

harvest, out, deadline = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
lang = sys.argv[4]
assert lang in ('es', 'fr', 'it', 'de')
old_work = harvest / f'work-{lang}'
previous = bw.jsonl(old_work / 'manifest.jsonl')
passed = collections.Counter(r['video_id'] for r in bw.jsonl(harvest / f'data/{lang}-pilot/manifest.jsonl'))


def new_windows(vid):
    """Speech windows of this video that the first harvest did not cut."""
    captions = sorted((old_work / 'captions').glob(f'{vid}.{lang}.*'))
    if not captions:
        return []
    cues = yf.parse_cues(captions[-1].read_text(encoding='utf-8', errors='replace'), captions[-1].suffix[1:])
    used = [r['section'] for r in previous if r['video_id'] == vid]
    fresh = []
    for index, w in enumerate(yf.windows_from_cues(cues, min_s=yf.DEFAULT_MIN_S, max_s=yf.DEFAULT_MAX_S), 1):
        if not any(min(w.end, e) - max(w.start, s) > 0.5 * (w.end - w.start) for s, e in used):
            fresh.append((index, w))
    return fresh


# Videos where more of the first windows showed one face come first.
todo = [(vid, n, new_windows(vid)) for vid, n in passed.most_common()]
if '--plan' in sys.argv:
    for n in (3, 2, 1):
        rows = [w for _, count, windows in todo if count == n for _, w in windows]
        print(f'{n}/3 passed: {sum(c == n for _, c, _ in todo)} videos, {len(rows)} new windows, '
              f'{sum(w.end - w.start for w in rows) / 60:.0f} min before face and STT checks')
    raise SystemExit(0)

work, data, stt = out / f'work-{lang}', out / 'data', out / 'stt' / f'{lang}.jsonl'
(work / 'videos').mkdir(parents=True, exist_ok=True)
stt.parent.mkdir(parents=True, exist_ok=True)
report = work / 'deep_report.jsonl'
done = {r['video_id'] for r in bw.jsonl(report) if r['clips']}
failures, since_check = 0, 0


def check():
    bw.require_space(data, 5.0)
    bw.crop_pending(work, data, f'{lang}-pilot', 5.0)
    if (data / f'{lang}-pilot' / 'manifest.jsonl').exists():
        if subprocess.run(['uv', 'run', 'tools/vsr_data/asr_validate.py', str(data / f'{lang}-pilot'), '--out', str(stt),
                           '--resume', '--backend', 'metal', '--asr-bin', str(ASR / 'transcribe-cli'),
                           '--model', str(ASR / 'parakeet-tdt-0.6b-v3-Q8_0.gguf')], cwd=REPO).returncode:
            print('deep: STT check failed', flush=True)


for vid, _, windows in todo:
    if time.time() > deadline or failures >= 3:
        break
    if vid in done or not windows or not yf.SAFE_ID.fullmatch(vid):
        continue
    source = out / 'sources' / f'{vid}.mp4'
    source.parent.mkdir(parents=True, exist_ok=True)
    try:
        got = yf.run_ytdlp(['-f', 'b[height<=480]/b', '--merge-output-format', 'mp4', '-o', str(source),
                            f'https://www.youtube.com/watch?v={vid}'], timeout=1800)
        error = got.stderr.strip()[-200:] if got.returncode or not source.is_file() else ''
    except subprocess.TimeoutExpired:
        error = 'timed out'
    if error:
        failures += 1
        print(f'deep: download failed {vid}: {error}', flush=True)
        time.sleep(60)
        continue
    failures = 0
    template = next(r for r in previous if r['video_id'] == vid)
    rows = []
    for index, w in windows:
        clip_id = f"{template['speaker_id']}-{vid}-d{index}"
        clip = work / 'videos' / f'{clip_id}.mp4'
        if af.cut_section(str(source), w.start, w.end, clip):
            rows.append({**template, 'video_path': f'videos/{clip.name}', 'clip_id': clip_id,
                         'transcript': w.text, 'section': [round(w.start, 2), round(w.end, 2)]})
    source.unlink()
    with (work / 'manifest.jsonl').open('a', encoding='utf-8') as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    with report.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps({'video_id': vid, 'clips': len(rows)}) + '\n')
    print(f'deep: {vid} cut {len(rows)} windows', flush=True)
    since_check += 1
    if since_check >= 4:
        check()
        since_check = 0
    time.sleep(8)
check()
