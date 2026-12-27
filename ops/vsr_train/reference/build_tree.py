# /// script
# requires-python = "==3.12.*"
# dependencies = ["sentencepiece", "numpy>=2,<3"]
# ///
"""Build one language's auto_avsr tree from transcript-checked clips.

usage: build_tree.py OUT_PREFIX LANG CLIP_DIR=VERDICTS.jsonl [CLIP_DIR=VERDICTS.jsonl ...]

Only clips whose transcript check says `pass` go in. Writes OUT_PREFIX-snapshot (hardlinks),
-export, -spm and -tree. The tree's labels/ holds its own 500 piece tokenizer.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'tools/vsr_data'))
from crop_video import dataset_name  # noqa: E402


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def tool(name, *args):
    subprocess.run([sys.executable, str(REPO / 'tools/vsr_data' / name), *args], cwd=REPO, check=True)


prefix, lang, pairs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
snap, export, spm, tree = (Path(f'{prefix}-{name}') for name in ('snapshot', 'export', 'spm', 'tree'))
for path in (snap, export, spm, tree):
    if path.exists():
        raise SystemExit(f'refusing to overwrite {path}')

for number, pair in enumerate(pairs):
    clip_dir, verdicts = (Path(p) for p in pair.split('=', 1))
    passed = {r['clip_id'] for r in rows_of(verdicts) if r['verdict'] == 'pass'}
    batch = snap / f'batch{number}'
    batch.mkdir(parents=True)
    kept = []
    for row in rows_of(clip_dir / 'manifest.jsonl'):
        if row['clip_id'] not in passed or row['language'] != lang or not row.get('crop_path'):
            continue
        name, crop = dataset_name(row['provenance_id']), clip_dir / row['crop_path']
        text = clip_dir / name / f'{name}_text' / f"{row['clip_id']}.txt"
        if not crop.is_file() or not text.is_file():
            continue
        for source in (crop, crop.with_suffix('.wav'), text):
            if source.is_file():
                target = batch / source.relative_to(clip_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, target)
        kept.append(row)
    (batch / 'manifest.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in kept),
                                          encoding='utf-8')
    print(f'{clip_dir}: {len(kept)} passed clips', flush=True)

splits = snap / 'dataset-manifest.json'
tool('dataset_manifest.py', str(snap), '--out', str(splits))
batches = [arg for m in sorted(snap.glob('*/manifest.jsonl')) if m.stat().st_size for arg in ('--batch', str(m.parent))]
tool('kaggle_export.py', *batches, '--splits', str(splits), '--export-dir', str(export), '--spm-dir', str(spm))
tool('to_auto_avsr.py', 'convert', str(export), str(tree))
for name in ('unigram5000.model', 'unigram5000_units.txt'):
    shutil.copy2(spm / name, tree / 'labels' / name)
tool('to_auto_avsr.py', 'verify', str(tree))
