#!/usr/bin/env bash
# Resume the optional revision reruns after the 2026-11-30 stop. Every step resumes from its
# fingerprinted checkpoints: finished cells are reused, only missing ones are computed.
#   setsid nohup scripts/rev_resume_optional.sh >/dev/null 2>&1 &
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false CIEXP_CUDA_MEMORY_FRACTION=0.85
L=results_revision_20261129/logs
CFG="--config configs/revision_v1.yaml --profile full"
run() {
  local name=$1; shift
  for t in 1 2 3 4; do "$@" >> $L/$name.log 2>&1; c=$?; echo "$(date '+%F %T') $name try $t exit $c" >> $L/queue2.log
    [ $c -ne 75 ] && break; done
}
echo "$(date '+%F %T') RESUMED" >> $L/queue2.log
run e04_preorigin uv run --no-sync python scripts/rev_e4_preorigin.py $CFG
run e07_controls uv run --no-sync python scripts/rev_e7_controls.py $CFG
run e07_categorical uv run --no-sync python scripts/rev_e7_categorical.py $CFG
run e05_ext uv run --no-sync python experiments/e05_context.py $CFG --only G
run e10_matched_rest envs/tirex2gift/.venv/bin/python -I envs/tirex2gift/run_matched.py --store data/gift_eval \
  --out results_revision_20261129/E10_gift_eval/full/tirex2_matched --memory-fraction 0.8
for m in seasonal-naive ci-proto timesfm-3 chronos-2 tirex-2; do
  run e02_seeds_$m uv run --no-sync python scripts/rev_e2_seeds.py $CFG --models $m
done
run e02_seeds_aggregate uv run --no-sync python scripts/rev_e2_seeds.py $CFG
touch $L/QUEUE2_DONE
