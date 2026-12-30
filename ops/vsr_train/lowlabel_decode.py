"""Command backend for eval/run.py: one .gray mouth clip in, one line of words out.

usage: lowlabel_decode.py CLIP
       lowlabel_decode.py --suites RUN_DIR DATA_DIR AUTO_AVSR_DIR

Environment: COMILLA_EVAL_MODEL_PATH (weights.pt from lowlabel.py), LOWLABEL_AUTO_AVSR,
COMILLA_EVAL_DECODE_MODE (lexicon, the default, or attention).

lexicon: CTC prefix beam search that can only spell GRID words, with no language model.
attention: greedy output of the attention decoder, for runs that have one.

--suites writes the suite manifests for a finished run.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lowlabel  # noqa: E402


def trie(units: str, vocab: list[str]) -> tuple[list[dict[int, int]], dict[int, str]]:
    """children[node][token] -> node, and the word that ends at a node."""
    children: list[dict[int, int]] = [{}]
    words: dict[int, str] = {}
    for word in lowlabel.LEXICON:
        node = 0
        for token in lowlabel.encode([word], units, vocab):
            if token not in children[node]:
                children[node][token] = len(children)
                children.append({})
            node = children[node][token]
        words[node] = word
    return children, words


def beam_search(log_probs: np.ndarray, units: str, vocab: list[str], beam: int = 24) -> list[str]:
    """CTC prefix beam search over [T,V] log probabilities, restricted to lexicon words."""
    children, words = trie(units, vocab)
    boundary = vocab.index("|")
    never = -np.inf
    # prefix -> [log p ending in blank, log p ending in a symbol, trie node, finished words]
    beams: dict[tuple, list] = {(): [0.0, never, 0, ()]}
    for frame in log_probs:
        frame = frame.tolist()
        following: dict[tuple, list] = {}

        def entry(prefix, node, done):
            if prefix not in following:
                following[prefix] = [never, never, node, done]
            return following[prefix]

        for prefix, (blank, symbol, node, done) in beams.items():
            total = np.logaddexp(blank, symbol)
            same = entry(prefix, node, done)
            same[0] = np.logaddexp(same[0], total + frame[0])
            if prefix:
                same[1] = np.logaddexp(same[1], symbol + frame[prefix[-1]])
            extensions = [(token, child, done) for token, child in children[node].items()]
            if node in words:
                extensions.append((boundary, 0, done + (words[node],)))
            for token, child, finished in extensions:
                # a repeated symbol only counts as new after a blank
                source = blank if prefix and token == prefix[-1] else total
                grown = entry(prefix + (token,), child, finished)
                grown[1] = np.logaddexp(grown[1], source + frame[token])
        beams = dict(sorted(following.items(), key=lambda item: -np.logaddexp(item[1][0], item[1][1]))[:beam])

    ranked = sorted(beams.values(), key=lambda value: -np.logaddexp(value[0], value[1]))
    for _, _, node, done in ranked:
        if node == 0:
            return list(done)
        if node in words:
            return list(done) + [words[node]]
    return list(ranked[0][3])


def attention_greedy(model, config: dict, encoded, mask) -> list[str]:
    eos = len(config["vocab"]) - 1
    tokens = [eos]
    for _ in range(lowlabel.LABELS):
        inputs = torch.tensor([tokens])
        causal = torch.ones(len(tokens), len(tokens), dtype=torch.bool).tril()[None]
        predicted, _ = model.decoder(inputs, causal, encoded, mask)
        best = int(predicted[0, -1].argmax())
        if best == eos:
            break
        tokens.append(best)
    return lowlabel.words_from_tokens([t for t in tokens[1:] if t], config["units"], config["vocab"])


@torch.no_grad()
def transcribe(clip: Path) -> str:
    saved = torch.load(os.environ["COMILLA_EVAL_MODEL_PATH"], map_location="cpu", weights_only=True)
    config = saved["config"]
    model = lowlabel.Model(os.environ["LOWLABEL_AUTO_AVSR"], config)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    crops = np.frombuffer(clip.read_bytes(), np.uint8).reshape(-1, 88, 88)
    encoded, mask = model.encode(lowlabel.centre_video(crops), torch.tensor([len(crops)]))
    if os.environ.get("COMILLA_EVAL_DECODE_MODE", "lexicon") == "attention":
        return " ".join(attention_greedy(model, config, encoded, mask))
    log_probs = model.ctc(encoded)[0].log_softmax(-1).numpy()
    return " ".join(beam_search(log_probs, config["units"], config["vocab"]))


def write_view_eval(run: Path, data: Path, split: str, input_view: str) -> tuple[Path, Path]:
    """Materialize the eval subset selected by a modality view.

    The harness scans every file in clips_dir, so the filtered view needs its own
    directory. Symlinks keep the clip bytes in one place while dataset_hash still
    reads the exact material being scored.
    """
    rows = [row for row in lowlabel.load_view_rows(data, input_view) if row["split"] == split]
    if not rows:
        raise SystemExit(f"{input_view} view has no {split} rows under {data}")
    clips_dir = run / f"eval-{input_view}-{split}" / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    references_path = run / f"eval-{input_view}-{split}" / "references.jsonl"
    for row in rows:
        source = data / "eval" / split / "clips" / f"{row['id']}.gray"
        if not source.is_file():
            raise SystemExit(f"missing eval clip for {row['id']}: {source}")
        target = clips_dir / source.name
        if target.exists() or target.is_symlink():
            continue
        target.symlink_to(source)
    references_path.write_text(
        "".join(json.dumps({"id": row["id"], "text": row["text"]}) + "\n" for row in rows),
        encoding="utf-8",
    )
    return clips_dir, references_path


def write_suites(run: Path, data: Path, auto_avsr: str) -> None:
    saved = torch.load(run / "weights.pt", map_location="cpu", weights_only=True)
    config = saved["config"]
    input_view = config.get("input_view", "video")
    modes = ["lexicon", "attention"] if config["decoder"] else ["lexicon"]
    for mode in modes:
        for split in ("seen", "unseen"):
            clips_dir, references = write_view_eval(run, data, split, input_view)
            name = f"{run.name}-{split}" + ("-attention" if mode == "attention" else "")
            suite = {
                "id": f"vsr-grid-{name}",
                "title": f"GRID {split} speakers, {run.name}, {mode} decoding",
                "kind": "research-reference",
                "provenance": {"status": "accepted", "register": "docs/provenance-register.md (GRID, CC BY 4.0)"},
                "lang": "en",
                "metric": "wer",
                "clips_dir": str(clips_dir),
                "references": str(references),
                "backend": {
                    "kind": "command",
                    "command": ["python3", "ops/vsr_train/lowlabel_decode.py"],
                    "args": ["{clip}"],
                    "env": {"COMILLA_EVAL_MODEL_PATH": str(run / "weights.pt"),
                            "LOWLABEL_AUTO_AVSR": auto_avsr, "COMILLA_EVAL_DECODE_MODE": mode,
                            "OMP_NUM_THREADS": "4"},
                },
                "thresholds": {},
                "notes": f"{saved['epochs_done']} epochs, from scratch, {config['size']} model, "
                         f"{config['recipe']} recipe, {config['units']}, teacher={config['teacher']}, "
                         f"input_view={input_view}. A 51-word grammar: not open-vocabulary accuracy.",
            }
            path = run / f"suite-{name}.json"
            path.write_text(json.dumps(suite, indent=1) + "\n", encoding="utf-8")
            print(path)


def main() -> None:
    if sys.argv[1:2] == ["--suites"]:
        write_suites(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[4])
    else:
        print(transcribe(Path(sys.argv[1])))


if __name__ == "__main__":
    main()
