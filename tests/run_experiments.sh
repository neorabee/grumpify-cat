#!/usr/bin/env bash
# Run the six short Step 5.5 hyperparameter experiments sequentially.
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p outputs/experiments/logs

run() {
  local name=$1
  shift
  echo "=== $name: $* ==="
  .venv/bin/python -u src/train.py --run_name "$name" \
    --img_size 128 --epochs_const 20 --epochs_decay 20 "$@" \
    > "outputs/experiments/logs/${name}.log" 2>&1
  local last
  last=$(ls "checkpoints/${name}"/epoch_*.pt | sort | tail -1)
  for f in "checkpoints/${name}"/epoch_*.pt; do
    [ "$f" = "$last" ] || rm -f "$f"
  done
  echo "=== $name finished (kept $last) ==="
}

run no_identity --lambda_id 0
run cyc5 --lambda_cyc 5 --lambda_id 2.5
run cyc15 --lambda_cyc 15 --lambda_id 7.5
run no_pool --pool_size 0
run blocks6 --n_blocks 6
run ref_short
echo "=== all experiments finished ==="
