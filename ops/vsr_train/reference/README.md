# Language checkpoint scripts

The scripts that chained `tools/vsr_data/`, `ops/mps/`, `ops/onnx/` and `eval/` into the Spanish, French and Italian checkpoints. They are kept as a record and a starting point. Paths were replaced with environment variables after the runs, and these copies have only been syntax checked.

| Script | Step |
|---|---|
| `harvest.py` | fetch, crop and transcript check, per language |
| `deepen.py` | cut the remaining speech windows from videos that passed |
| `build_tree.py` | passing clips to an auto_avsr tree |
| `train_lang.sh` | queue one training run on the MPS slot |
| `build_eval.py` | held-out split to an `eval/run.py` suite |
| `export_eval.sh` | checkpoint to ONNX, then score |
| `make_release.py` | Hugging Face folder with model card and attribution |

Environment: `COMILLA_WORK` (working directory holding `train/auto_avsr`, eval folders and releases), `COMILLA_ASR_DIR` (`transcribe-cli` and the Parakeet GGUF), `COMILLA_PYTHON` (Python with torch), `COMILLA_SSL_ENCODER` (pretrained encoder), `COMILLA_EVAL_DECODE` (the `decode` binary from `crates/decode`).

See [the training guide](../../../docs/training-pipeline.md).
