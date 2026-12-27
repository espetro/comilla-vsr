# ComillaVSR

Lip-reading models, their data pipeline and the tools to run them. The Comilla app lives in `espetro/comilla`.

- Read `docs/memory/README.md` before model work and update it in the same change when a result alters what it says.
- Register every dataset, checkpoint and teacher in `docs/provenance-register.md` before using it.
- Released code and weights are MIT or Apache-2.0. Research-only checkpoints are labelled as such.
- Only `eval/run.py` writes scores. Nothing grades itself.
- Weights go to Hugging Face, never into git.
- Python runs through `uv`. Run `python -m unittest discover -s Tests` and `ops/typecheck.sh` before a pull request.
