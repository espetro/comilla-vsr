#!/bin/bash
# Queue one language on the MPS lease, with the Spanish run's settings.
# usage: train_lang.sh LANG TREE EPOCHS MAX_HOURS
set -eu
# env: COMILLA_WORK (holds train/auto_avsr), COMILLA_PYTHON (venv with torch), COMILLA_SSL_ENCODER
# `coordinate` is the job queue that hands out the single MPS slot; drop that line to run directly.
B=${COMILLA_WORK:?}
W=$(cd "$(dirname "$0")/../../.." && pwd)
l=$1 tree=$2 epochs=$3 hours=$4
clone=$B/train/auto_avsr-$l
# A fresh clone per language: the trainer patches it, and leftovers from another run have bitten before.
[ -d "$clone" ] || git clone -q "$B/train/auto_avsr" "$clone" 2>/dev/null
mkdir -p "$B/job-$l"
cd "$B/job-$l"
coordinate enqueue --cwd "$B/job-$l" --slot mps:gpu --max-runtime "$((hours + 1))h" --max-attempts 1 -- \
  env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 caffeinate -i uv run --no-project python "$W/ops/mps/train_local.py" \
  --auto-avsr "$clone" --data-root "$tree" --exp-dir "$B/train/exp-$l" --work-dir "$B/train/work-$l" --exp-name "$l-v1" \
  --python "${COMILLA_PYTHON:?}" \
  --pretrained-encoder "${COMILLA_SSL_ENCODER:?}" \
  --max-epochs "$epochs" --warmup-epochs 2 --save-top-k 1 --no-save-last --max-time-minutes "$((hours * 60))"
