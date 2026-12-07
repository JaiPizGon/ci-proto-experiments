#!/usr/bin/env bash
# Runs the reduced laptop protocol with uv on Linux/macOS/WSL (E1-E8, CPU-sized; no E9 or E10).
#   ./run_experiments.sh
# Full study: ./run_paper.sh full infer (see README.md). "uv sync --extra chronos" below removes the other optional
# packages from the environment, so do not run this in a checkout set up for the full study.
set -u
PROFILE="${1:-laptop}"
if [ "$PROFILE" != laptop ]; then
  echo "refused: this script runs the laptop profile only. For the full study use './run_paper.sh full infer' (README.md)." >&2
  exit 2
fi
cd "$(dirname "$0")"
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
command -v uv >/dev/null || { echo "uv not installed: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
mkdir -p results/logs
FAILED=()

step() {  # step <log name> <command...>: run, log, record failure
  local name="$1"; shift
  "$@" 2>&1 | tee "results/logs/$name.log"
  local code=${PIPESTATUS[0]}
  [ "$code" -eq 0 ] || FAILED+=("$name")
  return "$code"
}

echo "=== uv sync ==="
step 00_sync uv sync --extra chronos || { echo "uv sync failed"; exit 1; }
step 01_data uv run --no-sync python scripts/get_data.py
step 02_tests uv run --no-sync pytest -q

for e in e02_leakage e04_covariates e03_epf e06_scarcity e05_context e07_ablations e08_efficiency e01_benchmarks; do
  echo "=== $e ($PROFILE) ==="
  start=$(date +%s)
  step "$e" uv run --no-sync python "experiments/$e.py" --profile "$PROFILE"
  code=$?
  echo "    $e finished in $(( ($(date +%s) - start) / 60 )) min (exit $code)"
done

step 90_report_epf uv run --no-sync python analysis/report.py epf --results "results/E3_electricity_prices/$PROFILE" --reference "ci-proto"
step 91_report_bench uv run --no-sync python analysis/report.py bench --results "results/E2_leakage_control/$PROFILE" --metric SQL --baseline SeasonalNaive
step 92_summary uv run --no-sync python analysis/summarize.py --profile "$PROFILE"

if [ ${#FAILED[@]} -ne 0 ]; then
  echo "FAILED steps: ${FAILED[*]} (logs in results/logs)"; exit 1
fi
echo "Done. Open results/SUMMARY_$PROFILE.md"
