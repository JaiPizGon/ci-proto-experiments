# Provenance and reproducibility scope

What is known, and not known, about the code and data behind the reported results (`reference_results/`, `docs/RESULTS.md`).

## Run record

**Reported values** (`reference_results/`, `docs/RESULTS.md`). Commit hashes are the ones stored in the run manifests. They
belong to the development history, which is not part of this repository.

| Runs | Manifest date | Code snapshot | Configuration | Output directory |
|---|---|---|---|---|
| E1-E10 main | 2026-11-22 to 2026-11-27 | not recorded | `configs/experiments.yaml`, profile `full` | `results/<experiment>/full/` |
| E6 checkpoint controls | 2026-11-30 | `a93254d0e9`, modified tree | `experiments.yaml` + control settings (hash `84907e0c5909ba98`) | `results/E6_data_scarcity/full/` |
| E4 pre-origin noise | 2026-11-30 | `db3228203b`, clean (two checkpoints from a modified tree) | same (hash `7666c26d78a56af0`) | `results/E4_covariates_calendar/full/` |
| E7 controls | 2026-11-30 | `db3228203b`, clean | same (hash `0a677207b66ca46c`) | `results/E7_ablations_robustness/full/` |
| E5 checkpoint controls | 2026-11-30 | `db3228203b`, clean (part F from a modified tree) | same (hash `a6032a77bc027c21`) | `results/E5_context_scaling/full/` |
| E2 seeds 5-14 | 2026-11-30 | `913578a937`, clean | same (hash `4e3146770618ff59`) | `results/E2_leakage_control_extra_seeds/full/` |
| E10 matched TiRex-2 | 2026-11-29/30 | not recorded (weight and recipe hashes stored) | `envs/tirex2gift/run_matched.py` | `results/E10_gift_eval/full/tirex2_matched/` |

The control settings are now part of `configs/experiments.yaml`. The control outputs were written to a separate directory
on the experiment machine; the last column is where the current workflow writes them.

**Analysis check.** `analysis/run_analysis.py` regenerates `reference_results/` from the saved outputs above
(numeric values equal to a relative tolerance of 1e-9). No model was run in this check.

**Full run from a fresh clone.** To be completed by the author from the `manifest.json` files of that run:

| Field | Value |
|---|---|
| Start and end date | TODO |
| Code snapshot (commit, clean or modified) | TODO |
| Configuration (file and hash) | TODO |
| Results location | TODO |
| Agreement with `reference_results/` | TODO |

## Models

Every model is pinned to a Hub commit in `configs/experiments.yaml`, and the pin is enforced at load time. For the
reported values, ci-proto and TiRex-2-gifteval-zs were loaded at their pinned commits. The other comparison models were
not yet pinned at load time. The local Hub cache held only the pinned commit for each of them, except TimesFM-3: the E2
seeds 5-14 resolved to a newer commit (`297aa8f`) with the same `config.json` and `model.safetensors`.

## Code

- The code commit of the reported main E1-E10 runs (22-27 Nov 2026) was not recorded. This commit's code is therefore
  not a proven copy of what ran.
- The control runs (E2 seeds 5-14, E4 pre-origin noise, E5 and E6 checkpoint controls, E7 controls, matched TiRex-2) ran
  on 29-30 Nov 2026. 43 of their 103 checkpoints (E5 controls 30, E6 11, E4 2) were written by a working tree with
  uncommitted changes. The matched TiRex-2 run stored weight and recipe hashes but no commit.
- `run_paper.sh` runs all of these as one workflow, and new runs record the commit, locks, environment, models and data.

Numerical evidence that the code reproduces the saved values is limited to E5 (the released-policy cells agree to 1e-16)
and E7 (a second run of the default differs by 0.02-0.17 % in mean SQL on the four non-Ember sets). GPU inference is not
bit-exact across hardware and drivers.

## Data (`reference_results/data_hashes.csv`)

Hashes were computed on 2026-11-30 from the files used. The inputs were not hashed at run time.

- **Ember daily prices come from two downloads.** E3 daily uses the one of 2026-11-15 (`ember_daily.previous.csv`); the
  E2B window uses the one of 2026-11-26 (`ember_daily.csv`). Ember revised 1,245 overlapping prices in between.
- **E7 mixes both.** Seven Ember variants were scored on the later download and their references on the earlier one. The
  analysis rejects those 14 contrasts. `reference_results/e7_ember_same_download.csv` has the same-download values. With
  a single download, as in a fresh run, all contrasts are testable.
- FRED (E9) and Ember hourly (E3) come from the 2026-11-15 downloads.

Ember and the leaderboards change over time, so a new download can shift E2B, E3 and E7. Saved forecasts, checkpoints and
the Ember files are not distributed.

## Analysis

`docs/ANALYSIS_NOTES.md` states which analysis choices were made after results had been seen.
