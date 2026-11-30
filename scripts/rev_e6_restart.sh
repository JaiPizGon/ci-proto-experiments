#!/usr/bin/env bash
# E6 restart with a GPU memory cap (no host-RAM spill) and corrected forecast file names; then E7 controls;
# then release queue 2. Superseded long-checkpoint ratio checkpoints are moved aside (forecast files overwritten).
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false CIEXP_CUDA_MEMORY_FRACTION=0.85 CIEXP_MAX_POINTS=32768
L=results_revision_20261129/logs
C=results_revision_20261129/E6_data_scarcity/full/_ckpt
mkdir -p $C/_superseded
for r in 0_2 0_4 0_6 0_8; do
  for f in $C/matched_ci-proto-long_matched${r}.parquet $C/matched_ci-proto-long_matched${r}.meta.json; do
    [ -f "$f" ] && mv "$f" $C/_superseded/
  done
done
rm -f results_revision_20261129/E6_data_scarcity/full/matched_forecasts/ci-proto-long_matched0.parquet
CFG="--config configs/revision_v1.yaml --profile full"
uv run --no-sync python experiments/e06_scarcity.py $CFG --only M >> $L/e06_matched.log 2>&1
echo "e06 exit $? (restart: memory cap, forecast-name fix)" >> $L/queue.log
uv run --no-sync python scripts/rev_e7_controls.py $CFG > $L/e07_controls.log 2>&1
echo "e07c exit $?" >> $L/queue.log
touch $L/QUEUE1_DONE
