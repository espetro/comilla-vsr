# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy>=2,<3", "torch", "transformers>=4.48,<5"]
# ///
"""Audio targets for the teacher run: facebook/wav2vec2-base (Apache-2.0), used in training only.

usage: grid_teacher.py --data DIR --out DIR

For each training speaker, writes s<N>.npy [clips,75,768] float16: layer 8 of the audio
model, resampled from 50 Hz to the video's 25 Hz and normalised per feature over the clip.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2Model

REVISION = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"
LAYER, FRAMES = 8, 75


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(6)
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base", revision=REVISION).eval()
    for index in sorted(args.data.glob("s*/index.jsonl")):
        target = args.out / f"{index.parent.name}.npy"
        if target.is_file() or '"train"' not in index.read_text(encoding="utf-8"):
            continue
        audio = np.load(index.parent / "audio.npy")
        out = np.zeros((len(audio), FRAMES, 768), np.float16)
        with torch.no_grad():
            for start in range(0, len(audio), 16):
                wave = torch.from_numpy(audio[start : start + 16].astype(np.float32) / 32768)
                # the model's own preprocessing: zero mean, unit variance per utterance
                wave = (wave - wave.mean(1, keepdim=True)) / (wave.std(1, keepdim=True) + 1e-7)
                hidden = model(wave, output_hidden_states=True).hidden_states[LAYER]
                pooled = torch.nn.functional.adaptive_avg_pool1d(hidden.transpose(1, 2), FRAMES).transpose(1, 2)
                pooled = (pooled - pooled.mean(1, keepdim=True)) / (pooled.std(1, keepdim=True) + 1e-5)
                out[start : start + 16] = pooled.numpy().astype(np.float16)
        partial = target.with_suffix(".partial.npy")
        np.save(partial, out)
        partial.replace(target)
        print(f"{index.parent.name}: {out.shape}", flush=True)
    print("GRID-TEACHER-DONE", flush=True)


if __name__ == "__main__":
    main()
