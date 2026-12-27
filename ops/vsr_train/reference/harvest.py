"""Per-language harvest with the unchanged repo tools: fetch -> crop -> STT check, resumable.

harvest.py LANE ROOT DEADLINE_EPOCH CHUNK MAX_CHUNKS LANG [LANG...]
"""
import json, os, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
# Candidate lists live in $COMILLA_WORK; $COMILLA_ASR_DIR holds transcribe-cli and the Parakeet GGUF.
BASE = Path(os.environ['COMILLA_WORK'])
ASR = Path(os.environ['COMILLA_ASR_DIR'])
sys.path.insert(0, str(REPO / 'tools/vsr_data'))
import bulk_wave as bw

lane, root, deadline, chunk, max_chunks, langs = (sys.argv[1], Path(sys.argv[2]),
    int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:])
env = dict(os.environ)
queue = {l: [BASE / f'ranked-{l}-0.0.jsonl'] for l in langs}
shard = 2


def run(cmd):
    print('harvest:', ' '.join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), cwd=REPO, env=env).returncode


def more_candidates():
    """Score the next corpus shard for this lane's languages."""
    global shard
    if shard > 11:
        return
    out = root / 'candidates'
    out.mkdir(parents=True, exist_ok=True)
    rows = out / f'rows-{lane}-{shard}.jsonl'
    if not run(['uv', 'run', 'tools/vsr_data/corpus_shard.py', shard, rows]):
        for l in langs:
            ranked = out / f'ranked-{l}-s{shard}.jsonl'
            if not run(['uv', 'run', 'tools/vsr_data/candidate_filter.py', rows, ranked, '--lang', l]):
                queue[l].append(ranked)
    rows.unlink(missing_ok=True)
    shard += 1


crop_failures = 0
done_chunks, blocked, why = 0, 0, 'candidates drained'
active = list(langs)
while active:
    for lang in list(active):
        if time.time() > deadline or done_chunks >= max_chunks:
            why, active = 'deadline or chunk limit', []
            break
        while not queue[lang] and shard <= 11:
            more_candidates()
        if not queue[lang]:
            active.remove(lang)
            continue
        work, data = root / f'work-{lang}', root / 'data'
        batch = f'{lang}-pilot'
        bw.require_space(data, 5.0)
        report = work / 'fetch_report.jsonl'
        before = len(bw.jsonl(report))
        run(['uv', 'run', 'tools/vsr_data/youtube_fetch.py', queue[lang][0], work, '--resume',
             '--lang', lang, '--max-videos', chunk, '--windows-per-video', 3, '--sleep', 4, 8])
        new = bw.jsonl(report)[before:]
        if not new:
            queue[lang].pop(0)
            continue
        done_chunks += 1
        # crop_video exits 1 when no section passes the face gate, which a small chunk often does.
        crop_failures = crop_failures + 1 if bw.crop_pending(work, data, batch, 5.0) else 0
        if crop_failures >= 8:
            why, active = f'crop failed eight times in a row ({lang})', []
            break
        if (data / batch / 'manifest.jsonl').exists():
            stt = root / 'stt' / f'{lang}.jsonl'
            if run(['uv', 'run', 'tools/vsr_data/asr_validate.py', data / batch, '--out', stt, '--resume',
                    '--asr-bin', ASR / 'transcribe-cli', '--model', ASR / 'parakeet-tdt-0.6b-v3-Q8_0.gguf']):
                print(f'harvest: STT check failed for {lang}', flush=True)
        refused = all('yt-dlp -J failed' in str(r.get('reason', '')) for r in new)
        blocked = blocked + 1 if refused else 0
        if blocked >= 3:
            why, active = 'stopped: YouTube refused three chunks in a row', []
            break

summary = [f'comilla {"/".join(langs)} harvest lane {lane} settled: {why}. Output under {root}.']
for l in langs:
    rows = bw.jsonl(root / 'data' / f'{l}-pilot' / 'manifest.jsonl')
    checked = bw.jsonl(root / 'stt' / f'{l}.jsonl')
    verdicts = {v: sum(r['verdict'] == v for r in checked) for v in ('pass', 'flag', 'reject')}
    hours = sum(r.get('frames', 0) for r in rows) / 25 / 3600
    summary.append(f'{l}: {len(rows)} clips, {hours:.2f} h cropped, STT {verdicts}')
body = root / f'lane-{lane}-result.md'
body.write_text('\n'.join(summary) + '\n')
print(body.read_text(), flush=True)
