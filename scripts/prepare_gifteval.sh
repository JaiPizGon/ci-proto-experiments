#!/usr/bin/env bash
# E10 prerequisites: the isolated GIFT-Eval environment (envs/gifteval: numpy 1.26 / gluonts, locked) and
# the GIFT-Eval data (~1.5 GB, pinned to the revision of the reported runs). Existing copies are kept.
set -eu
cd "$(dirname "$0")/.."
REV=30841734ac5cfddbd0c3bad6d09d2b6b32becbb0
if [ ! -x envs/gifteval/.venv/bin/python ]; then
  (cd envs/gifteval && uv sync --frozen)
fi
if [ ! -d data/gift_eval ]; then  # download next to the target, so an interrupted download is never used
  mkdir -p data
  uv run --no-sync hf download Salesforce/GiftEval --repo-type dataset --revision "$REV" --local-dir data/gift_eval.partial
  mv data/gift_eval.partial data/gift_eval
fi
