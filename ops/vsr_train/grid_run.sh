#!/bin/sh
# One GRID comparison run: train, write the suites, score them with eval/run.py.
# Run from the repository root.
# usage: grid_run.sh ROOT AUTO_AVSR VENV_BIN NAME [lowlabel.py arguments]
set -eu
root=$1 auto=$2 bin=$3 name=$4
shift 4
export PATH="$bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0
run="$root/runs/$name"

python3 ops/vsr_train/lowlabel.py --data "$root/data" --auto-avsr "$auto" --run "$run" "$@"
python3 ops/vsr_train/lowlabel_decode.py --suites "$run" "$root/data" "$auto"
for suite in "$run"/suite-*.json; do
  python3 eval/run.py run --suite "$suite" --per-clip > "${suite%.json}.txt"
  echo "SCORED $suite"
done
echo "GRID-RUN-DONE $name"
