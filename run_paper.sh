#!/usr/bin/env bash
# Publication protocol runner (Linux + CUDA): E1-E10, their control runs and the analysis. Failures propagate.
#
#   ./run_paper.sh <profile> <stage> [experiments...]
#     profile: smoke | full
#     stage:   data | test | infer | analyze   (required; analyze and the control runs: full profile only)
#
# Environment (once):  uv sync --extra chronos --extra stats --extra fm --extra bench --extra neural
#                      (cd envs/moirai && uv sync); (cd envs/tirex2gift && uv sync)
# E10 also needs envs/gifteval and data/gift_eval: scripts/prepare_gifteval.sh (called below) sets up both.
# Exit 75 = the CUDA context was lost; the experiment is restarted in a fresh process and resumes.
set -uo pipefail
case "${1:-}/${2:-}" in
  smoke/data|smoke/test|smoke/infer|full/data|full/test|full/infer|full/analyze) ;;
  *) echo "usage: ./run_paper.sh smoke|full data|test|infer|analyze [experiments...]" >&2; exit 2 ;;
esac
PROFILE="$1"; STAGE="$2"; shift 2
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RESULTS="${RESULTS:-results}"
CONFIG="${CONFIG:-configs/experiments.yaml}"
LOGS="$RESULTS/logs"; mkdir -p "$LOGS"
RUN="uv run --no-sync python"
EXPS=("$@")
[ ${#EXPS[@]} -eq 0 ] && EXPS=(e02_leakage e03_epf e04_covariates e05_context e06_scarcity e07_ablations e08_efficiency e09_volatility e01_benchmarks e10_gifteval)
CONTROLS=(e02_extra_seeds e04_preorigin e05_checkpoint_controls e06_matched e07_controls e07_categorical e10_tirex2_matched)
if [ "$PROFILE" = full ] && [ $# -eq 0 ]; then EXPS+=("${CONTROLS[@]}"); fi
FAILED=()

step() {  # step <name> <command...>: run, log, record failure, never print success on failure
  local name="$1"; shift
  local start=$(date +%s)
  local code=0 attempt
  : > "$LOGS/${PROFILE}_${name}.log"
  for attempt in $(seq 1 60); do
    "$@" >> "$LOGS/${PROFILE}_${name}.log" 2>&1
    code=$?
    [ $code -ne 75 ] && break
    sleep "${RETRY_SLEEP:-30}"
  done
  echo "$(date '+%F %T') $name ($PROFILE): exit $code, $(( ($(date +%s) - start) / 60 )) min"
  [ $code -ne 0 ] && FAILED+=("$name")
  return $code
}

if [[ "$STAGE" == data ]]; then
  step 01_data $RUN scripts/get_data.py ember ember_hourly household beijing ett ltsf_large bike fred
fi
if [[ "$STAGE" == test || "$STAGE" == infer ]]; then
  step 02_tests $RUN -m pytest -q || { echo "tests failed: not launching model jobs"; exit 1; }
fi
if [[ "$STAGE" == infer ]]; then
  for e in "${EXPS[@]}"; do
    if [ "$e" = e10_gifteval ]; then step 03_gifteval_setup scripts/prepare_gifteval.sh || continue; fi
    ARGS=(--profile "$PROFILE" --config "$CONFIG" --out "$RESULTS")
    case "$e" in  # control runs: GPU memory is capped so that WSL does not spill into host memory
      e02_extra_seeds|e04_preorigin|e07_controls|e07_categorical)
        step "$e" env CIEXP_CUDA_MEMORY_FRACTION=0.85 $RUN "experiments/$e.py" "${ARGS[@]}" ;;
      e05_checkpoint_controls)
        step "$e" env CIEXP_CUDA_MEMORY_FRACTION=0.85 $RUN experiments/e05_context.py "${ARGS[@]}" --only F G ;;
      e06_matched)
        step "$e" env CIEXP_CUDA_MEMORY_FRACTION=0.85 CIEXP_MAX_POINTS=32768 \
          $RUN experiments/e06_scarcity.py "${ARGS[@]}" --only M ;;
      e10_tirex2_matched)
        step "$e" envs/tirex2gift/.venv/bin/python -I envs/tirex2gift/run_matched.py --store data/gift_eval \
          --out "$RESULTS/E10_gift_eval/$PROFILE/tirex2_matched" --memory-fraction 0.8 ;;
      *) step "$e" $RUN "experiments/$e.py" "${ARGS[@]}" ;;
    esac
  done
fi
if [[ "$STAGE" == analyze ]]; then
  step 90_analysis $RUN analysis/run_analysis.py --profile "$PROFILE" --results "$RESULTS" --config "$CONFIG"
fi
if [ ${#FAILED[@]} -ne 0 ]; then
  echo "FAILED stages: ${FAILED[*]} (logs in $LOGS)"; exit 1
fi
echo "Done: all requested stages succeeded ($RESULTS)."
