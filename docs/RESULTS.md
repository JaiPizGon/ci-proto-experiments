# ci-proto: results

Results of E1-E10 for ci-proto, a 167 M-parameter zero-shot probabilistic TSFM (TiRex-2 with a bidirectional Mamba-3 time
mixer). All values come from one run of this repository's workflow (`bash run_all.sh all`, 1-4 Dec 2026); its record is
[`reference_results/RUN_RECORD.md`](../reference_results/RUN_RECORD.md). Compact tables are in
[`reference_results/`](../reference_results); other paths are outputs under `results/`. Protocol: [`PROTOCOL.md`](PROTOCOL.md).
Post hoc analysis choices: [`ANALYSIS_NOTES.md`](ANALYSIS_NOTES.md). Provenance: [`PROVENANCE.md`](../PROVENANCE.md).

**Set-up.** One NVIDIA GeForce RTX 4070 Ti (12 GB) under Ubuntu (Linux 7.0), driver 595.99, torch 2.14.1 + CUDA 13.0. All
TSFMs run zero-shot, and inputs are truncated to the native window where it is shorter than the requested context. Lower is
better for every error metric; COV80 should be 0.80.

---

## 1. Headline findings

1. **Accuracy is near the top, with small margins.** ci-proto has the highest skill on the synthetic suite (E2), the best mean
   rank on the LTSF benchmarks, the highest fev-bench skill among the models we ran, second place on GIFT-Eval, and the best
   CRPS in 6 of 9 hourly price cells (E3). Gaps to the strongest comparators are usually 1-4 %.
2. **The fev-bench official leaderboard now has stronger entries.** Our ci-proto run ranks 11th of 64 entries by skill and 14th
   by win rate.
3. **E2 significance depends on the post hoc seed extension.** With five seed bundles the smallest attainable p is 0.0625 and no
   contrast is significant after Holm. With 15 (seeds 5-14 added afterwards), all four ci-proto contrasts are.
4. **Cohort mode is best on the daily price panel** at every horizon (MAE, CRPS); univariate ci-proto is mid-pack there.
5. **Longer history is confounded with a checkpoint switch at 16,384 steps.** At equal history the long checkpoint is often
   worse. Within the long checkpoint, more history does not hurt in the E5 controls.
6. **Univariate intervals are too narrow** on daily prices; cohort mode is better calibrated there.
7. **Covariates:** known future covariates help on bike sharing (-17.9 % / -20.2 % MASE, Holm-significant). Past-only
   covariates hurt on Beijing (+30.9 % / +44.0 %, Holm-significant).
8. **With a short input, zero-shot loses to supervised models** (E6, 120 h): lead-24 RMSE 89.6 vs 82.0-82.6.
9. **Cost** is linear in context: 0.013 s at 2 k and 2.06 s / 5.7 GB at 2 M steps (batch 1).

---

## 2. E1 — General benchmarks

### 2a. LTSF zero-shot (ETT ×4, Electricity, Traffic, Weather, Exchange, Solar)

MSE on train-z-scored data, horizons 96/192/336/720, lookbacks 512/2048/full. There are 944 cells in total, all with status
`ok` (`results/E1_general_benchmarks/full/ltsf_zero_shot.csv`).

**Rank over 36 dataset × horizon cells, channel-independent mode, 7 TSFMs:**

| Model | Mean rank, L = 512 | Wins, L = 512 | Mean rank, L = 2048 | Wins, L = 2048 | Mean rank, oracle lookback | Wins, oracle lookback |
|---|---|---|---|---|---|---|
| **ci-proto** | **2.64** | 9 | **2.69** | 10 | **1.89** | **19** |
| TiRex-2 | 3.28 | 9 | 2.94 | **12** | 3.50 | 6 |
| Chronos-2 | 4.72 | 1 | 3.28 | 4 | 3.67 | 0 |
| TimesFM-3 | 4.72 | 4 | 4.39 | 0 | 4.08 | 1 |
| TimesFM-2.5 | 3.83 | 2 | 4.69 | 4 | 4.00 | 5 |
| TiRex | 4.19 | 8 | 4.86 | 3 | 5.47 | 1 |
| Moirai-2 | 4.61 | 3 | 5.14 | 3 | 5.39 | 4 |

The oracle columns pick each model's best lookback per cell on the test set, which favours models with more lookbacks; they are
exploratory. On the five large sets only ci-proto and Seasonal Naive have a `full` lookback (cost-driven, see PROTOCOL.md), so
the fixed-lookback columns are the comparison to use.

**Mean MSE over horizons at the fixed lookback L = 2048** (`figure_sources/tab_ltsf_ds_L2048.csv`). ci-proto is strictly best
on 3 of 9 datasets:

| Dataset | ci-proto | Best other (model) |
|---|---|---|
| ETTh1 | 0.396 | **0.384** (TiRex-2) |
| ETTh2 | **0.327** | 0.328 (TiRex) |
| ETTm1 | **0.355** | 0.361 (TimesFM-3) |
| ETTm2 | 0.260 | **0.253** (Chronos-2) |
| Electricity | **0.152** | 0.153 (Chronos-2) |
| Traffic | 0.345 | **0.324** (TimesFM-2.5) |
| Weather | 0.225 | **0.221** (TiRex-2) |
| Exchange | 0.420 | **0.230** (TiRex-2) |
| Solar | 0.217 | **0.167** (Moirai-2) |

**Weaknesses:**
- **Exchange:** a random-walk-like series where TiRex-2 is far ahead and ci-proto does not beat Seasonal Naive at H = 720
  (MSE 0.86-1.00 vs 0.83).
- **Solar:** Moirai-2 and Chronos-2 are best there.
- **Traffic:** TimesFM-2.5 is best there.

**Joint (multivariate) mode** changes ci-proto's MSE by a mean ratio of 0.91 (Weather), 0.95 (ETTh2, Exchange), 0.98 (ETTh1,
ETTm2) and 1.00 (ETTm1). In single cells it is at most 4 % worse.

**Full history vs 2048** for ci-proto gives a mean MSE ratio of 0.90-0.99 on most sets. The exception is ETTh2 (1.05), where the
longer history hurts.

### 2b. fev-bench (100 tasks), our runs

Source: `figure_sources/tab_fev.csv` and `results/E1_general_benchmarks/full/analysis/`.
- Failed tasks are imputed with Seasonal Naive, per fev's rule.
- Win rate and skill are vs Seasonal Naive, with 95 % bootstrap CIs, among all 64 entries: our runs ("ours") and the official
  tables of `autogluon/fev@da88751`.

| Model | Win rate | Skill (SQL) | Rank by skill (of 64) | Failed tasks |
|---|---|---|---|---|
| ci-proto (official, self-reported) | 0.816 [0.786, 0.847] | 0.515 [0.471, 0.561] | 3 | 0 |
| **ci-proto[cohort] (ours)** | **0.757** [0.717, 0.797] | 0.496 | 14 | 4 |
| **ci-proto (ours)** | 0.737 [0.702, 0.772] | **0.500** [0.453, 0.550] | 11 | 1 |
| TimesFM-3 (ours) | 0.553 | 0.458 | 32 | 0 |
| Chronos-2 (ours) | 0.521 | 0.468 | 26 | 0 |
| TiRex-2 (ours) | 0.517 | 0.455 | 34 | 0 |
| TimesFM-2.5 (ours) | 0.473 | 0.467 | 28 | 0 |
| TiRex (ours) | 0.445 | 0.427 | 42 | 0 |
| Moirai-2 (ours) | 0.314 | 0.399 | 50 | 1 |

- Among the models we ran, ci-proto has the highest skill and its two modes the highest win rates.
- In the full table, newer official entries rank higher, led by TimeRSI-1.5 (skill 0.518) and ChakraTS (win rate 0.889).
- Win rates depend on which entries are compared, so they are not comparable with tables built from a different snapshot.

**Reproduction fidelity** (`benchmark_fidelity.csv`): our numbers divided by the self-reported ones.

| Model | Geometric-mean SQL ratio (ours / official) | Share of tasks within 2 % | Notes |
|---|---|---|---|
| TiRex, TiRex-2, TimesFM-2.5 | ≈ 1.000 | ≥ 0.99 | Matched exactly |
| Moirai-2 | 1.000 | 0.83 | |
| Chronos-2 | 1.008 | 0.75 | |
| **ci-proto** | **1.024** | 0.65 | Median ratio 1.005, Spearman 0.995 |
| TimesFM-3 | 1.063 | 0.54 | |

Our ci-proto run is about 2 % worse than the self-reported entry, which partly explains its lower win rate (0.737 vs 0.816).

**Failures** (`fev_task_failures.csv`), counted as Seasonal Naive:
- ci-proto: `solar_with_weather_15T`
- cohort mode: the same plus `LOOP_SEATTLE_5T`, `LOOP_SEATTLE_1H`, `ercot_1H`
- Moirai-2: `us_consumption_1M`

## 3. E10 — GIFT-Eval (97 configurations)

Source: `results/E10_gift_eval/full/leaderboard.csv`. CRPS and MASE are geometric means normalised by the official Seasonal
Naive. "Avg rank" is the average CRPS rank.

| Model | CRPS | MASE | Avg rank |
|---|---|---|---|
| TimesFM-3 (official) | **0.456** | **0.667** | **3.18** |
| **ci-proto (ours)** | 0.462 | 0.676 | 4.29 |
| TiRex-2 (official) | 0.478 | 0.697 | 6.10 |
| Toto-2.0 (official) | 0.481 | 0.703 | 5.92 |
| Chronos-2 (official) | 0.485 | 0.698 | 5.97 |
| TiRex (official) | 0.488 | 0.716 | 6.58 |
| TimesFM-2.5 (official) | 0.490 | 0.705 | 7.05 |
| Chronos-2 (ours) | 0.494 | 0.703 | 6.74 |
| TiRex-2 (ours) | 0.501 | 0.713 | 7.76 |
| Moirai-2 (official) | 0.516 | 0.728 | 9.44 |

- ci-proto is second, 1.3 % behind TimesFM-3 in CRPS and ahead of every other published model.
- There is no official ci-proto GIFT-Eval entry, so this is new evidence.
- All four models we ran completed all 97 configurations.

**Fidelity:**
- TiRex-2 (ours) is the generic checkpoint through our exporter, a different recipe from the official entry (median CRPS ratio
  1.023).
- The official recipe with `TiRex-2-gifteval-zs` (univariate) reproduces the official entry on all 97 configurations:
  geometric-mean ratio 0.9996 (MASE) and 0.9992 (CRPS); 95/97 within 1 % on MASE and 94/97 on CRPS, all within 5 % (largest
  gaps: us_births monthly 2.3 %, daily 1.5 %).
- Some leaderboard models were trained on GIFT-Eval's pre-training split or test data. Check the leaderboard's leakage flags
  before comparing against TimesFM-3.

## 4. E2 — Leakage control

### 4a. Synthetic suite

740 series identities (8 processes plus 14 families × 10 series, 5 seeds) × 2 horizons = 1,480 cells. Lorenz is deterministic,
so it is the same trajectory in every seed and counts as one fixed component. SQL skill vs Seasonal Naive
(`figure_sources/tab_e2.csv`); the intervals are exploratory seed-bundle intervals.

| Model | Skill, 5 seeds [95 %] |
|---|---|
| **ci-proto** | **0.595** [0.584, 0.605] |
| TimesFM-3 | 0.582 [0.571, 0.594] |
| Chronos-2 | 0.577 [0.565, 0.588] |
| TimesFM-2.5 | 0.554 [0.542, 0.566] |
| TiRex | 0.548 [0.536, 0.559] |
| TiRex-2 | 0.539 [0.529, 0.548] |
| Moirai-2 | 0.529 [0.519, 0.539] |
| AutoTheta | 0.143 [0.125, 0.164] |

- ci-proto has lower loss than every comparator in 5 of 5 seed bundles. The minimum attainable p is 0.0625, so nothing is
  significant after Holm. Ranks are descriptive, because the cells are not independent blocks (no Nemenyi test).
- **15 seeds (post hoc extension, five models):** skill 0.591 vs 0.581 (TimesFM-3), 0.575 (Chronos-2) and 0.532 (TiRex-2). Loss
  ratio vs TimesFM-3 0.977 [0.971, 0.985] (14/15 seeds) and vs Chronos-2 0.963 [0.956, 0.971] (15/15). All four contrasts are
  Holm-significant (p <= 0.0004). Seeds 5-14 alone reproduce the ordering.
- Largest gains: chaotic systems (Lorenz skill 0.68 vs <= 0.51; Mackey–Glass 0.80 vs <= 0.70). Weakest: logistic-seasonal
  series (0.59 vs 0.70 for TimesFM-3) and structural breaks (0.35 vs 0.37).

**Contamination audit** (`contamination_audit.csv`): TimesFM-2.5 (0.37) and TimesFM-3 (0.59) have anomalously low long-lead
RMSE on Beijing relative to the median model. This is an error anomaly, not proof of exposure: both stay in the tables,
flagged.

### 4b. Prospective window (Ember daily prices, 23 markets)

Source: `prospective_summary.csv`. The Ember download ends on 2026-11-28. The hold-out covers 2026-01-01 → 2026-11-28 (7.6 k
windows, after every comparator's training cut-off). The post-release window covers 2026-11-13 → 28 (368 windows at h = 1,
230 at h = 7).

| Model | MAE, hold-out h = 1 | MAE, hold-out h = 7 | CRPS, hold-out h = 1 | CRPS, hold-out h = 7 | COV80, hold-out h = 1 | MAE, post-release h = 1 | MAE, post-release h = 7 |
|---|---|---|---|---|---|---|---|
| ci-proto | 20.06 | **26.39** | 15.84 | 20.91 | 0.72 | 35.17 | 41.97 |
| TimesFM-3 | **20.05** | 26.51 | 15.78 | 20.82 | 0.75 | 34.63 | 42.98 |
| Chronos-2 | 20.13 | 26.40 | 15.79 | **20.67** | 0.75 | 36.02 | **41.82** |
| TiRex-2 | 20.11 | 26.70 | **15.77** | 20.87 | 0.78 | **34.36** | 44.42 |
| TimesFM-2.5 | 20.07 | 26.67 | 15.79 | 20.97 | 0.78 | 34.47 | 43.32 |
| TiRex | 20.37 | 27.24 | 15.96 | 21.18 | 0.78 | 35.34 | 44.70 |
| Moirai-2 | 20.64 | 27.29 | 16.15 | 21.25 | 0.79 | 36.33 | 45.82 |
| AutoTheta | 21.84 | 30.57 | 17.54 | 24.88 | 0.77 | 38.27 | 48.36 |
| Seasonal Naive | 35.71 | 35.41 | 30.70 | 30.42 | 0.51 | 77.55 | 72.55 |

- In the hold-out, MAE and CRPS differences among the top five models are under 0.5 % at h = 1 and 1-1.5 % at h = 7. ci-proto
  has the lowest MAE at h = 7 and the lowest COV80.
- The post-release window is 16 days, too short to support a conclusion.

## 5. E3 — Electricity prices

### 5a. Daily, 23 Ember markets

Test period 2024-2025. Contexts are selected on 2023 validation data. Source: `figure_sources/tab_e3daily.csv`.

| Model | MAE, h = 1 | MAE, h = 7 | MAE, h = 30 | CRPS, h = 1 | CRPS, h = 7 | CRPS, h = 30 |
|---|---|---|---|---|---|---|
| **ci-proto[cohort]** | **15.42** | **19.42** | **21.86** | **12.17** | **15.28** | **17.14** |
| TimesFM-3 | 15.46 | 19.57 | 22.25 | 12.21 | 15.39 | 17.51 |
| Chronos-2 | 15.51 | 19.58 | 21.99 | 12.26 | 15.42 | 17.27 |
| TiRex-2 | 15.57 | 19.60 | 22.30 | 12.26 | 15.42 | 17.56 |
| TimesFM-2.5 | 15.57 | 19.76 | 22.10 | 12.29 | 15.56 | 17.37 |
| ci-proto | 15.63 | 19.84 | 22.41 | 12.37 | 15.69 | 17.64 |
| LEAR-recal | 17.66 | 22.43 | 24.49 | 14.26 | 18.03 | 19.92 |

Diebold–Mariano tests and model confidence sets, with lags in origin units, are in `dependence_sensitivity.csv`.

### 5b. Hourly, Germany / Great Britain / Spain

Horizons 4/24/40 h. Test MAE / CRPS at each model's validation-selected context (`analysis/point_metrics.csv`); ci-proto's
lead-1 COV80 from `calibration_summary.csv`.

| Market, horizon | Best model on CRPS (MAE / CRPS) | Runner-up | ci-proto rank on CRPS | ci-proto COV80 |
|---|---|---|---|---|
| DE, 4 h | **ci-proto** 5.18 / 4.13 | TiRex-2 5.45 / 4.41 | 1 | 0.86 |
| DE, 24 h | **ci-proto** 17.52 / 14.00 | TimesFM-3 17.51 / 14.02 | 1 | 0.86 |
| DE, 40 h | TimesFM-3 19.55 / 15.62 | ci-proto 19.71 / 15.67 | 2 | 0.92 |
| GB, 4 h | **ci-proto** 5.38 / 4.26 | Chronos-2 5.63 / 4.47 | 1 | 0.82 |
| GB, 24 h | TiRex-2 11.64 / 9.36 | Chronos-2 11.97 / 9.46 | 4 | 0.85 |
| GB, 40 h | **ci-proto** 13.54 / 10.80 | TiRex-2 13.59 / 10.91 | 1 | 0.87 |
| ES, 4 h | **ci-proto** 5.08 / 4.02 | TiRex-2 5.23 / 4.16 | 1 | 0.84 |
| ES, 24 h | Chronos-2 11.34 / 8.95 | TimesFM-3 11.94 / 9.47 | 6 | 0.84 |
| ES, 40 h | **ci-proto** 13.73 / 10.78 | Chronos-2 14.35 / 11.30 | 1 | 0.84 |

- ci-proto's gain is largest at the 4-hour horizon: 3-6 % lower CRPS than the runner-up in all three markets.
- Its weak spot is the day-ahead (24 h) horizon in Great Britain and Spain.
- LEAR and LEAR-recal are 43-119 % (MAE) and 52-151 % (CRPS) worse than the best TSFM in the hourly markets.
- ci-proto is in the 90 % CRPS MCS in 8 of 9 cells (not ES, 24 h).
- Hourly intervals are slightly too wide (COV80 0.82-0.92), while daily ones are too narrow (§10).

## 6. E4 — Covariates and calendar features

Beijing (12 stations) and bike sharing, h = 24/168, 52 weekly origins. C0 none; C1 calendar; C2 plus known flags (bike only);
C3 plus past-only weather; C4 plus actual future covariates (bike: temperature; Beijing: five weather variables); C5 is C4 with
noise scaled by the whole-series sigma (retrospective stress test). Mean paired MASE change vs C0 in %, origin-block tests,
`*` Holm p < 0.05 (`figure_sources/tab_e4.csv`).

| Dataset, h | Model | C1 | C2 | C3 | C4 | C5, 1 sigma | C5, 5 sigma |
|---|---|---|---|---|---|---|---|
| Bike, 24 | ci-proto | -0.1 | -9.5 | -6.5 | **-17.9\*** | +0.5 | +2.7 |
| | Chronos-2 | 0 | +1.9 | -0.1 | -7.5 | +19.7 | +110.2\* |
| | TiRex-2 | 0 | -1.2 | -0.6 | -4.7 | -3.2 | -0.5 |
| Bike, 168 | ci-proto | -1.5 | -3.1 | -5.0 | **-20.2\*** | +1.1 | +7.5 |
| | Chronos-2 | 0 | +0.8 | +1.1 | -9.2\* | +5.7 | +42.6\* |
| | TiRex-2 | 0 | -0.1 | +0.1 | -3.0 | -1.6 | +0.1 |
| Beijing, 24 | ci-proto | +0.8 | — | +30.9\* | +5.1 | +62.2\* | +86.7\* |
| | Chronos-2 | 0 | — | -1.7 | -27.4 | +36.2\* | +84.4\* |
| Beijing, 168 | ci-proto | +3.0 | — | +44.0\* | -1.1 | +50.2\* | +63.6\* |
| | Chronos-2 | 0 | — | +1.7 | -35.7\* | +6.7 | +39.4\* |

- On bike sharing, ci-proto uses known future covariates best. With C4 it has the lowest MASE of all models (0.620 / 0.636,
  vs TimesFM-3 at C0: 0.725 / 0.731).
- On Beijing, past-only weather (C3) significantly hurts ci-proto, while Chronos-2 gains most from future weather (C4).
- With sigma estimated before each origin (`preorigin_effects.csv`) the picture is the same: on bike sharing ci-proto stays near
  its C0 level up to 1 sigma (+2.7 % / +7.5 % at 5 sigma, vs +111 % / +43 % for Chronos-2); on Beijing every model degrades
  from 1 sigma on, and ci-proto already at 0.5 sigma (+36-44 %).
- Only Chronos-2, TiRex-2 and ci-proto take covariates.

## 7. E5 — Context scaling (UCI household power, 1-min, about 2.07 M points)

Source: `results/E5_context_scaling/full/context_scaling.csv`. 20 daily origins. The table shows MASE.

| Context | ci-proto, h = 60 | Best other, h = 60 | ci-proto, h = 1440 | TimesFM-3, h = 1440 | TiRex-2, h = 1440 |
|---|---|---|---|---|---|
| 512 | 0.160 | 0.157 | 0.889 | 1.004 | 0.977 |
| 2 048 | 0.151 | 0.150 | 0.772 | 0.760 | 0.830 |
| 8 192 | 0.155 | 0.149 | 0.725 | **0.692** | 0.830 |
| 16 384 | 0.153 | 0.148 | **0.718** | 0.699 | 0.830 |
| 65 536 | 0.151 | 0.148 | 0.743 | (truncated) | 0.830 |
| 131 072 | 0.152 | 0.148 | 0.761 | | |
| 262 144 | 0.152 | 0.148 | 0.773 | | |
| ≥ 524 288 | out of memory (12 GB) | 0.148 | out of memory (12 GB) | | |

- The ci-proto column confounds history length with the switch to `model-long.ckpt` above 16,384 steps (parts F and G):
  - At h = 1440, one extra step across the switch costs +6.2 % MASE. At equal history the long checkpoint is up to 6.3 % worse
    (20 origins; block-sign-flip p = 0.04-0.25).
  - Within the long checkpoint, 16 k to 65 k improves MASE by 2.7 % at h = 1440.
  - With 60 origins and Sub_metering_3, the long checkpoint is 1.7-8.5 % worse at equal history in all 8 cells. The switch is
    Holm-significant for Global_active_power at h = 1440 (+4.3 %) and Sub_metering_3 at h = 60 (+7.6 %). More history within
    the long checkpoint changes MASE by -4.6 to +0.1 %.
  - The auto-policy cells of part F agree with part A to within 1.1e-4 MASE.
- The other models truncate to their native window. `effective_context_E5.csv` lists the history each network actually sees.
- ci-proto with calendar inputs ran out of GPU memory at 524,288 steps, so longer contexts were not run.
- TimesFM-2.5 fails at h = 1440: the horizon exceeds its maximum output length.

**After structural breaks** (`regime_breaks_by_type.csv`, MASE at 256 → 65 k context):
- ci-proto handles seasonality breaks best: 0.75-0.77 at every context, against 0.87-1.58 for the others.
- On trend breaks it collapses at the longest context: 0.89 → 1.44 at 65 k. Context inertia is real here.

## 8. E6 — Data scarcity (Beijing multi-site PM2.5)

Source: `results/E6_data_scarcity/full/summary.csv` and `figure_sources/tab_e6.csv`. RMSE in µg/m³ by lead.
- Zero-shot TSFMs are compared with LSTM, PatchTST, N-BEATS and quantile GBM, each trained on 20-100 % of two years of history.
- ci-proto runs with the 120-step window, a history matched to the training ratio, and the full history.

| Lead (h) | ci-proto, matched 0.2 / 0.8 / full | TiRex-2, full | Chronos-2, full | Moirai-2, full | Best supervised (100 %) | Seasonal Naive |
|---|---|---|---|---|---|---|
| 1 | 18.1 / 18.0 / 19.2 | 18.5 | 19.7 | 18.7 | 19.1 (PatchTST) | 91.5 |
| 6 | 38.0 / 37.5 / 43.0 | 42.5 | 49.7 | 49.6 | 50.1 (GBM) | 91.2 |
| 24 | 43.0 / 40.8 / 55.0 | 51.4 | 77.5 | 81.3 | 82.0 (PatchTST) | 89.5 |
| 48 | 45.9 / 43.2 / 59.7 | 55.8 | 86.3 | 88.3 | 90.9 (GBM) | 107.3 |

- ci-proto at 0.2-0.8 uses the standard checkpoint at the shorter histories and the full history uses the long one. With the
  checkpoint fixed, lead-24 RMSE is 53-55 at every history (long) and 43.0 to 40.9 from 20 % to 80 % (standard).
- With a long history the best zero-shot TSFMs beat every supervised model from lead 6 on. On the supervised models' 120-h
  calendar-free input, ci-proto's lead-24 RMSE is 89.6, against 82.0-82.6 for PatchTST/GBM trained on 100 %.
- TimesFM-2.5 and TimesFM-3 are included and flagged (error anomaly, see 4a): RMSE about 20 and 32 at lead 24.

## 9. E7 — Ablations and missing data

Source: `results/E7_ablations_robustness/full/summary.csv`; paired tests in `analysis/paired_tests.csv`. Values are SQL.

**Inference.** All 590 planned contrasts are paired on identical targets. None is Holm-significant (smallest Holm p = 0.10); the
design cannot reach significance, so the differences below are descriptive. A no-op patch and a second default run give
identical forecasts, so the loading path has no effect. Nominal 50 % block missingness achieves about 40 %. Categorical inputs
(bike sharing): the path is active and equals target encoding, with an effect of -0.4 % SQL [-2.2, +1.1].

**Test-time processing (TTA) flags:**
- `postprocess=False` is the flag with the largest effect: Beijing 0.407 → 0.495, bike 0.459 → 0.484, synthetic 0.626 → 0.640.
- `tta_sign_flip=False` matters as much on Beijing and bike.
- `tta_diff=False` gives a small loss on synthetic data (0.626 → 0.634).
- Disabling calendar covariates *helps* slightly on bike (0.459 → 0.436) and synthetic data (0.626 → 0.597). This repeats the E4
  C1 finding.
- `integer_round`, `clip_nonnegative`, `target_encode_categoricals` and `tta_running_totals` are neutral (|Δ| < 0.1 %). Turning
  `bfloat16` off (fp32) is neutral on bike and slightly better on the synthetic suite (0.626 → 0.615).

**Inference mode:**
- Cohort and joint modes improve Ember daily prices (0.902 → 0.862) and Beijing (0.407 → 0.374). Univariate inference is +4.6 %
  [2.7, 6.7] worse than joint on Ember (paired on the same targets, not Holm-significant in the E7 family).
- They make little or no difference on ETTh1 (0.572 → 0.565), bike or synthetic data.

**Missing values** (SQL at 0 → 50 % missing):

| Dataset | Pattern | ci-proto | Chronos-2 | TiRex-2 | TimesFM-3 | Moirai-2 |
|---|---|---|---|---|---|---|
| Bike sharing | Block | 0.459 → **0.471** | 0.583 → 0.619 | 0.516 → 0.629 | 0.387 → 0.637 | 0.432 → 0.628 |
| Bike sharing | Random | 0.459 → **0.522** | 0.583 → 0.587 | 0.516 → 0.597 | 0.387 → 0.588 | 0.432 → 0.825 |
| Ember daily | Random | 0.902 → 0.914 | 0.868 → 0.910 | 0.874 → 0.913 | 0.879 → 0.948 | 0.879 → 1.050 |
| Synthetic | Random | 0.626 → 0.764 | 0.702 → 1.597 | 0.656 → 0.697 | 0.615 → 0.733 | 0.662 → 1.434 |
| ETTh1 | Block | 0.572 → 0.592 | 0.566 → 0.587 | 0.568 → 0.599 | 0.578 → 0.764 | 0.578 → 0.652 |
| ETTh1 | Random | 0.572 → 0.639 | 0.566 → 0.606 | 0.568 → 0.599 | 0.578 → 0.676 | 0.578 → 0.793 |
| Beijing | Block | 0.407 → 0.425 | 0.302 → 0.319 | 0.307 → 0.367 | 0.218 → 0.314\* | 0.419 → 0.485 |
| Beijing | Random | 0.407 → 0.428 | 0.302 → 0.257 | 0.307 → 0.339 | 0.218 → 0.226\* | 0.419 → 0.570 |

\* TimesFM-3 is flagged on Beijing (§4a).

- ci-proto is the most robust model to block-missing data on bike sharing.
- On Beijing it degrades least among the non-flagged models under block missingness (+4 %, against +6 % for Chronos-2 and
  +16-20 % for TiRex-2 and Moirai-2). Under random missingness it degrades +5 %, while Chronos-2 even improves. Its absolute SQL
  on Beijing (0.407) is, however, worse than that of Chronos-2 and TiRex-2.
- On ETTh1 it is mid-pack: +3.5 % (block) and +12 % (random at 50 %), against +4-7 % for Chronos-2 and +5 % for TiRex-2.
- TiRex-2 and TimesFM-3 are most robust to random missingness on the synthetic suite. Moirai-2 and Chronos-2 degrade most there.

## 10. Probabilistic forecast tests

Sources: `calibration_summary.csv`, `dependence_sensitivity.csv`, `figure_sources/tab_prob.csv`. Validation-selected contexts,
lead-1 panel, valid intervals only (2,680 rows excluded); tested, rejected and untestable counts are separate.

| Model | Sources in the 90 % CRPS MCS (of 26) | Mean abs(COV80 - 0.8) | Kupiec rejections (Holm) / tested |
|---|---|---|---|
| **ci-proto** | **23** | 0.065 | 128 / 230 |
| Chronos-2 | 19 | 0.055 | 88 / 230 |
| TimesFM-3 | 18 | 0.065 | 42 / 230 |
| TiRex-2 | 17 | 0.068 | 26 / 230 |
| TiRex | 16 | 0.061 | 16 / 230 |
| Moirai-2 | 9 | 0.054 | 20 / 230 |
| TimesFM-2.5 | 8 | 0.102 | 41 / 230 |
| ci-proto[cohort] (E3 daily only) | 3 of 3 | **0.037** | 29 / 69 |

- CRPS is ci-proto's strength and calibration its weakness: it has the most Kupiec rejections.
- On the daily price panel univariate COV80 is 0.71-0.72; cohort mode reaches 0.74-0.77. On matched support, Kupiec rejections
  fall from 23 to 3 of 23 markets at h = 7 and 30 (lead 1), but not at h = 1 (23 for both).

## 11. E8 — Inference cost (RTX 4070 Ti, 12 GB)

Source: `results/E8_efficiency/full/efficiency.csv`. Default inference path for each model, batch 1, horizon 64. Latency is the
median of 10 calls after 3 warm-ups.

| Context | ci-proto (fused Mamba-3) | TiRex-2 | Chronos-2 | TimesFM-3 | TimesFM-2.5 | TiRex | Moirai-2 |
|---|---|---|---|---|---|---|---|
| 2 048 | 0.013 s / 0.79 GB | **0.004 s** / 0.35 GB | 0.013 s / 0.47 GB | 0.092 s / 1.27 GB | 0.048 s / 0.91 GB | 0.287 s / 0.14 GB | 0.005 s @ 1680 |
| 16 384 | 0.017 s / 0.82 GB | 0.005 s / 0.35 GB | (native 8 k) | 0.252 s / 1.32 GB | (native 15 k) | (native 2 k) | (native 1.7 k) |
| 262 144 | 0.252 s / 1.96 GB | 0.006 s / 0.35 GB | | | | | |
| 2 097 152 | 2.06 s / 5.72 GB | 0.028 s / 0.36 GB | | | | | |

- **Size:** ci-proto has 167 M parameters, against 82.5 M (TiRex-2), 119 M (Chronos-2), 331 M (TimesFM-3), 231 M
  (TimesFM-2.5), 35 M (TiRex) and 11 M (Moirai-2).
- **FLOPs** per series grow linearly for ci-proto: 27.6 GFLOP at 2 k, 99 at 8 k, 195 at 16 k. TiRex-2 is constant at 5.8.
  Chronos-2 needs 130 at 8 k and TimesFM-3 144 at 8 k.
- **Batch 32 at 2 k:** 0.041 s for ci-proto, 0.018 s for TiRex-2, 0.068 s for Chronos-2 and 0.340 s for TimesFM-3.
- **Fused Mamba-3 kernels:** they make ci-proto 6× (512) to 77× (262 k) faster than its eager fp32 path at batch 1. For example,
  at 262 k it takes 0.25 s fused against 19.3 s eager.
- **CPU:** at 2 k and batch 1, ci-proto takes 3.2 s, against 0.09 s for TiRex-2 and Chronos-2. CPU deployment is a weakness.
- **Cells not measured:** the eager ci-proto variants ran out of memory at >= 1 M steps, and their batch-32 cells at 262 k
  exceeded the 300 s budget. TiRex's optional xLSTM CUDA kernels failed to build, so that variant has no measurements; TiRex's
  default path is unaffected.
- **Effective context:** TiRex-2's network sees at most 2,048 + min(h, 320) steps, so its latency at longer contexts is not
  long-history processing (`effective_context_E8.csv`). E8 uses no calendar inputs, while E5 does.

## 12. E9 — Volatility (negative control)

Data: absolute daily returns of 17 FRED series (equity indices, FX, oil, gas), one-step-ahead, for 2023, 2024 and 2025.
Source: `results/E9_volatility/full/`.
- **No model dominates.** All TSFMs are within 5 % of HAR-RV on RMSE (3-5 % lower in 2023, -1.6 to +1.6 % in 2025).
- **ci-proto** has the second-lowest QLIKE in 2025 (0.527, after TiRex-2 at 0.518) and is in the 90 % MCS for all 6
  year × loss cells.
- **Significance vs HAR-RV:** ci-proto beats it with Holm significance in 6 % (squared loss) and 18 % (QLIKE) of series-years.
  Other TSFMs manage 6-12 % and 14-22 %.
- **Moirai-2** has one extreme QLIKE failure in 2024 (3102).

The QLIKE support excludes 1,850 zero returns. Real-data identity is checked by the analysis (`analysis/pipeline/e9.py`).

This is the expected negative-control result: TSFMs, ci-proto included, add little over HAR-RV for daily volatility.

---

## 13. Limitations

- **Failed tasks:** six fev-bench task runs failed (§2b) and count as Seasonal Naive. No GIFT-Eval configuration failed.
- **Reproduction gap:** ci-proto is 2 % worse on fev-bench than its self-reported entry and TimesFM-3 is 6 % worse. Do not
  claim differences of 2 % or less as wins without the paired tests.
- **Moving leaderboards:** fev-bench ranks and win rates depend on the snapshot of official tables (§2b).
- **Post hoc analysis:** see `ANALYSIS_NOTES.md`; the E2 15-seed result in particular.
- **Cost-driven settings:** stride 96 and restricted lookbacks on the large LTSF sets; E8 latencies are for one 12 GB GPU.
- **Memory:** ci-proto at >= 524,288 steps with calendar inputs (E5) did not fit in 12 GB.
- **Small post-release window:** 16 days. Use it only as a sanity check.

## 14. Claims and support

| Claim | Supported? | Evidence |
|---|---|---|
| Best zero-shot skill on leakage-free synthetic data | **Yes; significant only with the post hoc 15-seed extension** | §4a |
| Top accuracy on standard benchmarks | **Near the top** | fev-bench (best among our runs; 11th of 64 entries), GIFT-Eval (2nd), LTSF (best mean rank at fixed lookbacks) |
| Best for electricity prices | **Intraday horizons and cohort mode** | E3 |
| Exploits ultra-long context | **Not shown** (checkpoint switch; small gains within the long checkpoint) | E5, E6 |
| Runs at million-step contexts | **Yes** | E8: 2 M points in 2.1 s, 5.7 GB |
| Uses known future covariates | **Yes on bike sharing**; past-only covariates hurt on Beijing | E4 |
| Beats supervised models with little data | **Only with a long input history** | E6 |
| Well-calibrated intervals | **No** (univariate); **better** (cohort) | §10 |
| Efficient | **Partly** | E8 |
