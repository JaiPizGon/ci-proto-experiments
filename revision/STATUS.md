# Revision 2026-11-29: execution status

Plan: `CI_PROTO_REVISION_AND_RERUN_PLAN.md` (audited commit c01c770). Branch: `revision-20261129`.
Historical release: `results/` (unchanged). Corrected release: `results_revision_20261129/`.
Compact report: `revision_report/`.

## Facts established during the audit (before any corrected outcome was looked at)
- E2 metrics keep a `seed` column: 1,480 (family, series, seed, horizon) cells x 20 origins x 10 models;
  the publication key (family, series, horizon) collapses canonical seeds to 1,416 rows. No rerun needed.
- E7 `tests_vs_default.csv` holds 560 rows, all from the missing-data study; tta/mode produced none.
- E3 hourly forecast files have no validation rows; selection lives in `selected_context_{DE,GB,ES}.csv`
  (keyed by `model_key`); the daily file is already reduced to the selected context.
- ci-proto bundle ee30313: `model.ckpt` (context_len 16,384: internal truncation to the last 16,384)
  and `model-long.ckpt` (context_len None). All 589 tensors differ. Auto policy: history > 16,384 -> long.
  The original E5 curve therefore confounds history length with a checkpoint switch at 16,384.

## Work items
| ID | Item | Status |
|---|---|---|
| P0-1 | Provenance module (`ciexp/provenance.py`): git/locks/env/data/model identity, cell ledger | done |
| P0-2 | Fingerprinted `checkpointed()` (+ `.meta.json`, quarantine of legacy/mismatched caches, one format) | done |
| P0-3 | Actual loaded identity per adapter (`identity()`), effective neural history per call (`effective_input`) | done |
| P0-4 | Fail-loud: strict publication mode (`require`), E9 real data required, paper.py fails on section errors, `--only` rejected where unsupported | done |
| P0-5 | Orchestrator `run_paper.sh` rewritten: stages, propagated failures, result root, E10 stage, no E2 key override | done |
| P0-6 | Analysis amendments written before corrected outputs (`revision_report/ANALYSIS_AMENDMENTS.md`, post hoc) | done |
| P1-E2 | Identity audit (740/1,480 reproduced; Lorenz only shared trajectory), finite-bank weights, seed-bundle bootstrap, LOSO/LOFO, 9 Holm contrasts | done |
| P1-E7 | Canonical pairing, 590/590 contrasts, panel block tests, achieved mask rates | done |
| P1-E3 | Selected-context join (159 selections, none absent), phases separate, compact loss/lead records | done |
| P1-CAL | Lead-1 / terminal panels, valid-interval support, tested/rejected/untestable, gap-aware Christoffersen, matched cohort comparison | done |
| P1-DEP | DM lags in origin units + sensitivities; MCS common support + block sensitivity | done |
| P1-E4 | Paired panel effects, adjacent contrasts, Holm per (dataset, model, metric, contrast type) | done |
| P1-FEV | Frozen 100-task universe, completed-task fidelity vs fallback leaderboard, failure identities | done |
| P1-E9 | Real-data identity verified (17 FRED series), supports/floors counted, common-support vs HAR | done |
| P2-E5 | Focused checkpoint controls (30 ok + 6 unsupported cells); auto reproduces original to 1e-16 | done |
| P2-E6 | Matched 120 h / calendar-off ci-proto + fixed-checkpoint nested histories | done |
| P2-E10 | Matched TiRex-2-gifteval-zs, official recipe, univariate | done: 97/97, geo-mean ratio 0.9996 MASE / 0.9992 CRPS |
| P2-E7C | Reference controls: null patch + default rerun (identical to each other; the earlier −0.4 % Ember gap is a data-vintage difference, see PROVENANCE.md) | done |
| E8 | Effective context / calendar / timing scope recovered from code + rows (no rerun needed) | done |
| MS | Manuscript + RESULTS + PROTOCOL_CHANGES update from validated outputs | done (gap markers for pending runs) |
| OPT | E5 ext (60 origins + Sub_metering_3), E4 pre-origin sigma, E7 categorical | done |
| OPT | E2A seeds 5-14 (5 models) | done: all 4 ci-proto contrasts Holm-significant |
