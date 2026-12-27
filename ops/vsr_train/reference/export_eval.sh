#!/bin/bash
# Lightning checkpoint -> ONNX through ops/onnx -> WER on the language's held-out suite.
# usage: export_eval.sh CKPT LANG    (needs build_eval.py output in eval/LANG and the tree in train/LANG-v1-tree or $TREE)
set -euo pipefail
# env: COMILLA_WORK, COMILLA_EVAL_DECODE (the binary built from crates/decode)
B=${COMILLA_WORK:?}
W=$(cd "$(dirname "$0")/../../.." && pwd)
ckpt=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
l=$2
E=$B/eval/$l
TREE=${TREE:-$B/train/$l-v1-tree}
export COMILLA_ONNX_DIR=$E/onnx
: "${COMILLA_EVAL_DECODE:?}"
export COMILLA_EVAL_DECODE

[ -d "$E/onnx/auto_avsr" ] || git clone -q "$B/train/auto_avsr" "$E/onnx/auto_avsr"
cd "$W/ops/onnx"
uv run python convert.py --ckpt "$ckpt" --units "$TREE/labels/unigram5000_units.txt"
uv run python export.py
uv run python quantize.py
uv run python export_decoder.py
for f in tokens.json encoder_ctc.int8.onnx decoder_step.onnx; do ln -sfn "$E/onnx/$f" "$E/models/$f"; done
cd "$W"
python3 eval/run.py run --suite "$E/suite.json" --per-clip
