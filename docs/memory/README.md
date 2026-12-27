# Project memory: lip-reading models

These are living notes on what we currently believe about training Comilla's lip-reading models and why. Read them before planning or running any data, training or release work. When a result changes what we believe, rewrite the affected line in the same change and update the date at the top of that file.

| File | What it holds |
|---|---|
| [status.md](status.md) | Where the work stands and what comes next |
| [english-base.md](english-base.md) | The English phoneme base model: target, design choices, distance to go |
| [results.md](results.md) | Every accuracy figure we have measured, with what it means |
| [data.md](data.md) | Sources, yields, transcripts and crops |
| [training.md](training.md) | What failed, trainer pitfalls and throughput |

The notes summarise. The record stays where it was: [decisions.md](../decisions.md) is the append-only log, [provenance-register.md](../provenance-register.md) is the licence gate, [research/](../research/) holds the dated studies, and `eval/results.jsonl` holds the scores. If a note here disagrees with one of those, the record wins and the note needs fixing.

This repository is public. Keep machine names, personal paths, account names, storage links and credentials out of these files.
