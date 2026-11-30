# Revision summary (2026-11-29/30)

Plan: `CI_PROTO_REVISION_AND_RERUN_PLAN.md`. Audited commit `c01c770`. Branch `revision-20261129`.

Commit hashes: on 2026-11-30 the author metadata of the git history was rewritten (file contents, dates and
messages unchanged). Hashes in this repository, including the one in `run_manifest.json`, are the new
hashes of the same commits. Run manifests kept on the experiment machine still hold the old ones.

- **Historical release:** `results/`, unchanged and hashed in `historical_inventory.csv.gz`.
- **Corrected release:** `results_revision_20261129/`. It is kept on the experiment machine and is not
  in git.
- **Analysis amendments:** `ANALYSIS_AMENDMENTS.md`. They were written after the original results had
  been seen, so they are post hoc.
- **Work-item status:** `revision/STATUS.md`.

## Commands (tested)

```bash
uv run --no-sync python -m pytest -q
uv run --no-sync python analysis/reanalyze.py --tasks inventory e2 e2x e7 e3 calibration dependence e4 fev e9 e5 e6 e8 gift tables figures report
uv run --no-sync python experiments/e05_context.py --config configs/revision_v1.yaml --profile full --only F   # E5 checkpoint controls
uv run --no-sync python experiments/e05_context.py --config configs/revision_v1.yaml --profile full --only G   # E5 extension
uv run --no-sync python experiments/e06_scarcity.py --config configs/revision_v1.yaml --profile full --only M  # E6 matched
uv run --no-sync python scripts/rev_e7_controls.py --config configs/revision_v1.yaml --profile full
uv run --no-sync python scripts/rev_e7_categorical.py --config configs/revision_v1.yaml --profile full
uv run --no-sync python scripts/rev_e4_preorigin.py --config configs/revision_v1.yaml --profile full
uv run --no-sync python scripts/rev_e2_seeds.py --config configs/revision_v1.yaml --profile full
envs/tirex2gift/.venv/bin/python -I envs/tirex2gift/run_matched.py --store data/gift_eval \
  --out results_revision_20261129/E10_gift_eval/full/tirex2_matched --memory-fraction 0.8
```

Under WSL, the long-input runs used `CIEXP_CUDA_MEMORY_FRACTION=0.85` and `CIEXP_MAX_POINTS=32768`.
These settings change batching only; they are recorded in the model identity.

## Rerun decisions

| Experiment | New inference | Reason |
|---|---|---|
| E5 | Checkpoint controls: 30 cells succeeded, 6 were unsupported. The extension uses 60 origins plus Sub_metering_3. | The released policy confounds history length with the checkpoint switch at 16,384 steps. |
| E6 | 120-h calendar-off ci-proto, and fixed-checkpoint nested histories (11 conditions). | Separates the matched-input question from the history-length question. |
| E10 | Official TiRex-2 GIFT recipe with `TiRex-2-gifteval-zs`, univariate scoring. | Needed for the reproduction-fidelity claim. |
| E7 | No-op patch control and default rerun; categorical activation on bike sharing. | The reference was loaded through a different path; the categorical toggle was inactive. |
| E4 | C5 with the noise scale estimated before each origin (optional). | Deployable perturbation scale. |
| E2A | Seeds 5–14 for ci-proto, TimesFM-3, Chronos-2, TiRex-2 and Seasonal Naive (optional). | Five seed bundles cannot reach p < 0.05. |
| E1, E3, E8, E9, calibration, DM/MCS | None. | Analysis-only repairs on saved outputs. |

## Incidents during the revision

- **Forecast files overwritten in E6.** Dotted labels ("matched0.2") were read as file suffixes, so
  origin-level forecast files overwrote each other. Fixed. The four affected checkpoints were moved to
  `_superseded/` and recomputed.
- **Patched bundles broken.** A diagnostic `snapshot_download` added non-bundle files (`assets/`) to the
  cached ci-proto snapshot, and `patched_bundle` failed on them. It now copies only the four bundle
  files, which is identical to what the historical runs copied.
- **GPU memory spilling under WSL.** Allocations above VRAM spilled into host memory and slowed runs
  10–50×. E10 and E6 were restarted with a PyTorch memory cap. The E10 rows produced before the cap
  have a different fingerprint and are not mixed with the capped run.

## Outputs

`coverage.csv`, `before_after.csv`, `e2_identity_audit.csv`, `e2_effects.csv`, `e2_effects_15seeds.csv`,
`e7_pairing_audit.csv`, `e3_context_audit.csv`, `calibration_summary.csv`, `dependence_sensitivity.csv`,
`effective_context_E5.csv`, `effective_context_E8.csv`, `benchmark_fidelity.csv`, `rerun_ledger.csv`,
`run_manifest.json`, `figure_sources/`, `reanalysis_log.json`.

## Still open (author side)

- All reruns are complete and in the paper (no `\gap{}` markers remain).
- Authorship and declarations.
- The TimesFM-3 leakage flag on the GIFT leaderboard.
- Bibliography items marked "TODO verify".
