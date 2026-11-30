#!/usr/bin/env bash
# Stop the matched E10 run right after its current configuration is saved (it resumes per configuration).
cd "$(dirname "$0")/.."
D=results_revision_20261129/E10_gift_eval/full/tirex2_matched/rows_f2632ad3ee082734
n0=$(ls $D | wc -l)
until [ "$(ls $D | wc -l)" -gt "$n0" ]; do sleep 20; done
P=$(pgrep -f "tirex2gift/.venv/bin/python -I" | head -1)
[ -n "$P" ] && kill "$P"
echo "paused E10 at $(ls $D | wc -l) rows $(date)" >> results_revision_20261129/logs/e10_pause.log
