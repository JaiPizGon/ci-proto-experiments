#!/usr/bin/env bash
# Revision 2026-11-29 GPU queue: matched E10 TiRex-2 -> E6 matched-input -> E7 reference controls.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
L=results_revision_20261129/logs; mkdir -p $L
CFG="--config configs/revision_v1.yaml --profile full"
envs/tirex2gift/.venv/bin/python -I envs/tirex2gift/run_matched.py --store data/gift_eval \
  --out results_revision_20261129/E10_gift_eval/full/tirex2_matched --memory-fraction 0.8 >> $L/e10_tirex2_matched.log 2>&1
echo "e10 exit $?" >> $L/queue.log
uv run --no-sync python experiments/e06_scarcity.py $CFG --only M > $L/e06_matched.log 2>&1
echo "e06 exit $?" >> $L/queue.log
uv run --no-sync python scripts/rev_e7_controls.py $CFG > $L/e07_controls.log 2>&1
echo "e07c exit $?" >> $L/queue.log
touch $L/QUEUE1_DONE
