# Analysis amendments (revision 2026-11-29)

Written on 2026-11-29 **before** any corrected statistic was computed with the code below, but
**after** the original results (results/, RESULTS.md, manuscript draft) had been seen and after
the first focused E5 checkpoint-control cells had been printed to the run log. These amendments are
therefore *post hoc*. They are not a prospective pre-registration and must not be described as one.
Every amendment is applied whatever direction it moves the results in. When an amendment offers
alternative choices (weights, block lengths), the primary choice is fixed here and the others are
reported as sensitivities.

## A1 E2A synthetic suite: identity, weights, dependence
- Task identity: (family, series, seed, horizon_cfg). Origins are averaged within each cell, and
  origin-level values are kept for diagnostics.
- Primary estimand (finite configured bank):
  1. Per model, compute the clipped log loss ratio vs Seasonal Naive per cell, with clip [0.01, 100].
  2. Weight the two horizons equally within each (family, series, seed).
  3. Weight the 148 cases equally within each seed.
  4. Average the five seed summaries.
  5. Skill = 1 - exp(weighted mean log ratio). Report the clipping counts.
- Lorenz (`synthetic_suite/lorenz_x`) is deterministic, so it is the same trajectory in every seed.
  It is one fixed component: its repeated evaluations are averaged into a single per-horizon value
  that carries 5 cases' weight (its configured design weight). It is never resampled as five
  independent trajectories. Any other byte-identical generated inputs found by the identity audit
  are treated the same way.
- Uncertainty (exploratory, conditional on the configured bank):
  - resample whole seed bundles (all models, cases and paired horizons together), with the Lorenz
    component held fixed;
  - also report leave-one-seed-out and leave-one-family-out.
  - With only 5 bundles, these intervals are labelled exploratory.
- 15-seed extension (added 2026-11-30, after the five-seed results had been seen, so post hoc):
  - seeds 5–14 for ci-proto, TimesFM-3, Chronos-2, TiRex-2 and Seasonal Naive only, with the same
    generator configuration and weights;
  - Holm family: the 4 ci-proto contrasts on SQL (MASE secondary), with a seed-level sign-flip test
    (minimum p ≈ 6e-5 with 15 seeds);
  - a replication check on the new seeds alone is reported alongside.
- Sensitivities:
  - equal weight per generator family, i.e. the 8 canonical processes as one family-level stratum
    each, plus the 14 bank families;
  - equal weight per unique trajectory.
- Friedman/Nemenyi is not retained as inference: its rows are not independent blocks. The ranks are
  reported descriptively, without a critical-difference bar.
- Multiplicity family: SQL is primary, with 9 planned ci-proto vs comparator contrasts (Holm).
  MASE is secondary and reported without the inferential claim.
- Missing cells: every configured cell is counted. Two scores are reported, each with its
  denominator:
  - a fallback-inclusive score, where a failed cell takes Seasonal Naive's loss when the latter is
    valid;
  - a common-success sensitivity.

## A2 E7 ablations
- Pairs are formed on (study, dataset, base_model, series, cutoff).
- Reference per study:
  - tta: `default`;
  - mode: `ci-proto-joint`;
  - missing: the same pattern at rate 0.0, same base model.
- Every expected contrast gets a row: either computed, or marked untestable with a reason.
- Primary test: paired effect on SQL. Each origin's per-series differences are averaged across the
  dataset's series (a fixed panel). Then, on the per-origin means:
  - a moving-block bootstrap CI over origins (block 3, i.e. 72 h for hourly data and 21 days for
    daily);
  - a sign-flip randomisation test.
- Holm family: within (study, metric) across all datasets and variants of ci-proto. The missing
  study also includes comparators, with the family per base model.
- Wilcoxon over pooled station-origin rows is kept only as a legacy column.
- Achieved masking rates are recomputed from the masks. These are reproducible from
  `inject_missing(seed=3)` on the stored inputs.

## A3 E3 electricity prices
- Hourly:
  - selected contexts come from `selected_context_{DE,GB,ES}.csv`, joined on model_key → model
    with an explicit, verified map;
  - fixed-context models (LEAR, LEAR-recal, NBEATS) use their verified single context `full`.
- Daily: the stored file is already reduced to the validation-selected context, which is verified
  against `selected_context_daily.csv`.
- The same selected predictions feed the point metrics, CRPS, calibration, DM and MCS.
  Full-context results are a separate sensitivity.
- Phases (test 2024, robustness 2025) are never pooled.

## A4 Calibration
- Primary panel: evaluated lead = 1 (requested H stated separately). The terminal lead is a
  separate panel.
- Rows are counted only where the target is finite and the q0.1 and q0.9 endpoints are finite and
  ordered. Invalid rows are counted and reported.
- Per-series Kupiec / Christoffersen tests:
  - report raw and Holm-adjusted p-values, n tested, n rejected and n untestable;
  - NaN p-values count as untestable, never as non-rejections.
- Christoffersen transitions are counted only between consecutive origins (gap = one origin step).
  Gaps break the chain.
- Aggregates list their sources, use equal weight per source–horizon cell, and give their
  numerator and denominator.
- Cohort vs univariate comparison: restricted to the daily-electricity sources, leads and origins
  common to both.

## A5 DM / MCS
- DM:
  - lags are expressed in origin units: the mechanical overlap is ceil(H / origin spacing) - 1;
  - HAC Bartlett lag = that overlap. Sensitivities at lags {0, overlap, 2·overlap + 1, n^(1/3)};
  - no HLN correction when the overlap lag is 0 (the HLN horizon is taken in origin units).
- MCS:
  - built on series–origin support common to all models;
  - block lengths {overlap + 1, n^(1/3), 2·n^(1/3)}. The primary is max(overlap + 1, round(n^(1/3)));
  - membership instability across block lengths is reported.

## A6 E4
- Paired panel effect per (dataset, horizon, condition): the station effect is averaged within each
  origin, followed by a block bootstrap over origins.
- Adjacent contrasts: C1 vs C0, C2 vs C1, C3 vs C2, C4 vs C3, C5 vs C4.
- Holm within (dataset, model) across conditions.

## A7 E1 / fev
- Fixed-lookback LTSF results are primary. The best lookback chosen on the test set is labelled
  oracle and exploratory.
- fev fidelity is computed on completed matched tasks only. Fallback-inclusive performance is
  computed on the frozen 100-task manifest, with failure identities listed.

## A8 E9
- Data identity is asserted: a hash of the real equities file.
- QLIKE and RMSE supports are counted separately, as are prediction-floor hits.
- All panel comparisons use common support.

## A9 E5 / E6 / E8 / E10
- Descriptive tables report requested, passed and effective history and the checkpoint.
- E5/E6 causal history claims rest only on the fixed-checkpoint controls.
- E10:
  - the generic-checkpoint TiRex-2 rows are a separately labelled comparison;
  - the reproduction-fidelity claim rests only on the matched `TiRex-2-gifteval-zs` univariate
    official-recipe run.
