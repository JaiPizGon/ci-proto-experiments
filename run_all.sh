#!/usr/bin/env bash
# Runs the whole study on a fresh Linux/WSL2 machine with an NVIDIA GPU. Resumable: run the same command again.
#
#   bash run_all.sh all        setup + data + run + analyze + pack (days of GPU time)
#   bash run_all.sh check      requirements only
#   bash run_all.sh setup      environments and tests
#   bash run_all.sh data       datasets and official benchmark tables (one download, never refreshed)
#   bash run_all.sh smoke      short real-model check of every experiment (1-2 h), separate from the full results
#   bash run_all.sh run        E1-E10 and the control runs; finished stages are skipped
#   bash run_all.sh analyze    statistics, tables and figures
#   bash run_all.sh pack       results_summary.tar.gz (records, tables and figures; no forecasts or checkpoints)
#   bash run_all.sh status     finished and pending stages
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PATH="$HOME/.local/bin:$PATH"
RES=results
STATE=$RES/.state
REC=$RES/RUN_RECORD.md
TRIES="${TRIES:-3}"                                        # attempts per stage before moving on
FEV_COMMIT=da887512f1f80777b5f557a34abe73142b15fbaa        # autogluon/fev: official fev-bench tables
STAGES=(e02_leakage e03_epf e04_covariates e05_context e06_scarcity e07_ablations e08_efficiency e09_volatility
        e01_benchmarks e10_gifteval e02_extra_seeds e04_preorigin e05_checkpoint_controls e06_matched e07_controls
        e07_categorical e10_tirex2_matched)
mkdir -p "$STATE" "$RES/logs" "$RES/report" data
chmod +x run_paper.sh scripts/*.sh

say() { echo "$(date '+%F %T') $*" | tee -a "$RES/logs/run_all.log"; }
die() { say "ERROR: $*"; exit 1; }

check() {
  local c
  for c in git curl tar sha256sum uv nvidia-smi; do
    command -v "$c" >/dev/null || die "'$c' not found$([ "$c" = uv ] && echo ' (curl -LsSf https://astral.sh/uv/install.sh | sh)')"
  done
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || die "nvidia-smi failed"
  local free; free=$(df -Pk . | awk 'NR==2 {print int($4/1048576)}')
  say "free disk: ${free} GB"
  [ "$free" -ge 100 ] || say "WARNING: less than 100 GB free (environments, weights, data and results)"
}

snapshot() {  # run manifests store the git commit, so an unpacked zip needs a repository of its own
  if [ "$(git rev-parse --show-toplevel 2>/dev/null)" != "$(pwd -P)" ]; then
    git init -q . || die "git init failed"
    git -c core.autocrlf=false add -A || die "git add failed"
    git -c user.name=runner -c user.email=runner@localhost -c commit.gpgsign=false commit -q -m "Code snapshot of this run" \
      || die "could not commit the code snapshot"
  fi
  if [ ! -f "$STATE/started" ]; then
    date '+%F %T %z' > "$STATE/started"
    git rev-parse HEAD > "$STATE/commit"
    git rev-parse 'HEAD^{tree}' > "$STATE/tree"
  fi
  [ "$(git rev-parse HEAD)" = "$(cat "$STATE/commit")" ] || say "WARNING: the commit changed since the run started"
  [ -z "$(git status --porcelain)" ] || say "WARNING: modified or untracked code files: $(git status --porcelain | head -5 | tr '\n' ' ')"
}

setup() {
  check; snapshot
  uv sync --frozen --extra chronos --extra stats --extra fm --extra bench --extra neural || die "main environment"
  local e
  for e in moirai gifteval tirex2gift; do (cd "envs/$e" && uv sync --frozen) || die "environment envs/$e"; done
  uv run --no-sync python - <<'EOF' || die "PyTorch does not see the GPU"
import torch
assert torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
EOF
  uv run --no-sync python -m pytest -q || die "tests failed"
  touch "$STATE/setup"
}

data() {
  [ -f "$STATE/setup" ] || die "run 'bash run_all.sh setup' first"
  if [ ! -f "$STATE/data" ]; then
    uv run --no-sync python scripts/get_data.py ember ember_hourly household beijing ett ltsf_large bike fred \
      || die "a dataset could not be downloaded; run the command again"
    scripts/prepare_gifteval.sh || die "GIFT-Eval data"
    if [ ! -d data/fev_results ]; then
      local t; t=$(mktemp -d)
      git -C "$t" init -q && git -C "$t" fetch -q --depth 1 https://github.com/autogluon/fev.git "$FEV_COMMIT" \
        && git -C "$t" checkout -q FETCH_HEAD -- benchmarks/fev_bench/results || { rm -rf "$t"; die "fev-bench tables"; }
      cp -r "$t/benchmarks/fev_bench/results" data/fev_results
      rm -rf "$t"
    fi
    find data -type f -not -path 'data/gift_eval/.cache/*' -not -path 'data/gift_eval_cache/*' -not -path 'data/gift_results/*' \
      -print0 | sort -z | xargs -0 sha256sum > "$RES/report/data_sha256.txt"
    compare_inputs
    touch "$STATE/data"
  fi
  say "data ready"
}

compare_inputs() {  # which downloaded inputs differ from those of the reported run (reference_results/data_sha256.txt)
  local ref=reference_results/data_sha256.txt out=$RES/report/data_vs_reference.txt
  [ -f "$ref" ] || return 0
  awk 'NR == FNR { ref[$2] = $1; next }
       { seen[$2] = 1; if (!($2 in ref)) new++; else if (ref[$2] == $1) same++; else { diff++; print "differs: " $2 } }
       END { for (f in ref) if (!(f in seen)) { miss++; print "missing: " f }
             printf "summary: %d identical, %d different, %d missing, %d not in the reported run\n", same, diff, miss, new }' \
    "$ref" "$RES/report/data_sha256.txt" > "$out"
  say "inputs vs reported run: $(tail -1 "$out" | sed 's/^summary: //') (details: $out)"
}

record() {
  local s
  {
    echo "# Run record"; echo
    echo "| Field | Value |"; echo "|---|---|"
    echo "| Start | $(cat "$STATE/started") |"
    echo "| Last update | $(date '+%F %T %z') |"
    echo "| Code snapshot | commit $(cat "$STATE/commit"), tree $(cat "$STATE/tree") |"
    echo "| Working tree now | $([ -z "$(git status --porcelain)" ] && echo clean || echo modified) |"
    echo "| Configuration | configs/experiments.yaml, sha256 $(sha256sum configs/experiments.yaml | cut -c1-64), profile full |"
    echo "| GPU, driver, memory | $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1) |"
    echo "| System | $(uname -srm) |"
    echo "| PYTORCH_CUDA_ALLOC_CONF | $PYTORCH_CUDA_ALLOC_CONF |"
    echo "| Results | $RES/<experiment>/full/, tables in $RES/report/ |"
    echo "| Input hashes | $RES/report/data_sha256.txt |"
    [ -f "$RES/report/data_vs_reference.txt" ] && echo "| Inputs vs reported run | $(tail -1 "$RES/report/data_vs_reference.txt" | sed 's/^summary: //') |"
    echo "| fev-bench tables | autogluon/fev@$FEV_COMMIT |"
    echo; echo "| Stage | Status | Attempts |"; echo "|---|---|---|"
    for s in "${STAGES[@]}"; do
      echo "| $s | $([ -f "$STATE/done_$s" ] && cat "$STATE/done_$s" || echo 'not finished') | $(cat "$STATE/tries_$s" 2>/dev/null || echo 0) |"
    done
  } > "$REC"
}

stage() {  # stage <name>: one run_paper stage; its log is kept per attempt
  local s=$1 n code
  n=$(( $(cat "$STATE/tries_$s" 2>/dev/null || echo 0) + 1 )); echo "$n" > "$STATE/tries_$s"
  say "start $s (attempt $n)"
  ./run_paper.sh full infer "$s" 2>&1 | tee -a "$RES/logs/run_all.log"; code=${PIPESTATUS[0]}
  [ -f "$RES/logs/full_$s.log" ] && cp "$RES/logs/full_$s.log" "$RES/logs/full_${s}_attempt$n.log"
  say "end $s: exit $code"
  return "$code"
}

run() {
  [ -f "$STATE/data" ] || die "run 'bash run_all.sh data' first"
  snapshot; record
  local s t
  for s in "${STAGES[@]}"; do
    [ -f "$STATE/done_$s" ] && continue
    for t in $(seq 1 "$TRIES"); do
      if stage "$s"; then echo "finished $(date '+%F %T')" > "$STATE/done_$s"; break; fi
      sleep 30
    done
    record
  done
  # fev-bench and GIFT-Eval skip a task that fails without stopping: one more pass retries only those tasks
  local d
  for s in e01_benchmarks e10_gifteval; do
    if [ ! -f "$STATE/done_$s" ] || [ -f "$STATE/retried_$s" ]; then continue; fi
    d=$RES/E1_general_benchmarks/full; [ "$s" = e10_gifteval ] && d=$RES/E10_gift_eval/full
    cp "$d/manifest.json" "$d/manifest_pass1.json"
    stage "$s" && touch "$STATE/retried_$s"
    record
  done
  local pending=()
  for s in "${STAGES[@]}"; do [ -f "$STATE/done_$s" ] || pending+=("$s"); done
  [ ${#pending[@]} -eq 0 ] || die "unfinished stages: ${pending[*]} (logs in $RES/logs; run the command again to retry)"
  say "all stages finished"
}

analyze() {
  ./run_paper.sh full analyze || die "analysis failed (log: $RES/logs/full_90_analysis.log)"
  record
}

pack() {
  record
  find "$RES" -type f \( -path "*/report/*" -o -path "*/analysis/*.csv" -o -path "*/figures/*" -o -path "*/logs/*" \
    -o -name 'manifest*.json' -o -name 'identity.json' -o -name 'RUN_RECORD.md' \) -print0 \
    | tar --null -czf results_summary.tar.gz -T - || die "pack failed"
  say "wrote results_summary.tar.gz ($(du -h results_summary.tar.gz | cut -f1)); keep $RES/ for forecasts and checkpoints"
}

case "${1:-}" in
  check) check ;;
  setup) setup ;;
  data) data ;;
  smoke) [ -f "$STATE/data" ] || die "run 'bash run_all.sh data' first"; RESULTS=results_smoke ./run_paper.sh smoke infer ;;
  run) run ;;
  analyze) analyze ;;
  pack) pack ;;
  status) [ -f "$STATE/started" ] || die "nothing started yet"; record; cat "$REC" ;;
  all) if [ ! -f "$STATE/setup" ]; then setup; fi; data; run; analyze; pack ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
