#!/usr/bin/env bash
# After the running E6 long/full condition is checkpointed: stop queue 1, drop the four long-checkpoint
# ratio conditions whose origin-level forecast files were overwritten (dotted labels), rerun E6 part M
# (resumes everything else from fingerprinted checkpoints), then the E7 controls, then release queue 2.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
L=results_revision_20261129/logs
C=results_revision_20261129/E6_data_scarcity/full/_ckpt
until [ -f $C/matched_ci-proto-long_full.meta.json ]; do sleep 20; done; sleep 10
pkill -f "scripts/rev_gpu_queue\.sh"
pkill -f "experiments/e06_scarcity.py"
sleep 5
mkdir -p $C/_superseded
for r in 0_2 0_4 0_6 0_8; do
  for f in $C/matched_ci-proto-long_matched${r}.parquet $C/matched_ci-proto-long_matched${r}.meta.json; do
    [ -f "$f" ] && mv "$f" $C/_superseded/
  done
done
rm -f results_revision_20261129/E6_data_scarcity/full/matched_forecasts/ci-proto-long_matched0.parquet
CFG="--config configs/revision_v1.yaml --profile full"
uv run --no-sync python experiments/e06_scarcity.py $CFG --only M >> $L/e06_matched.log 2>&1
echo "e06 exit $? (rerun after forecast-name fix)" >> $L/queue.log
uv run --no-sync python scripts/rev_e7_controls.py $CFG > $L/e07_controls.log 2>&1
echo "e07c exit $?" >> $L/queue.log
touch $L/QUEUE1_DONE
