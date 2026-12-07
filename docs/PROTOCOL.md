# Experimental protocol

Settings and limits of E1-E10 that a reader needs to interpret the results. Configuration: `configs/experiments.yaml`.
Analysis choices: [`ANALYSIS_NOTES.md`](ANALYSIS_NOTES.md).

## Comparators and modes

- Zero-shot: Chronos-2, TimesFM-3, TimesFM-2.5, TiRex-2, TiRex, Moirai-2.0 (isolated environment `envs/moirai`).
- Statistical and econometric: AutoETS, AutoTheta, Seasonal Naive, Naive, LEAR, LEAR-recal, HAR-RV.
- Supervised: N-BEATS, PatchTST, LSTM, quantile LightGBM.
- ci-proto modes: `ci-proto` (univariate), `ci-proto[cohort]` (chunked joint forecasting), `ci-proto[joint]` (multivariate).
- ci-proto uses `model.ckpt` up to 16,384 steps and `model-long.ckpt` beyond. E5 parts F-G and E6 part M separate this
  checkpoint switch from history length.

## Experiments

- **E1.** fev-bench runs through our harness and is compared task by task with the official files. LTSF uses nine datasets,
  0.7/0.1/0.2 splits and lookbacks 512/2048/full. ETT uses stride 24. The five large sets use stride 96, with the full
  lookback only for ci-proto and Seasonal Naive (the other models truncate to 2-16 k). Joint mode needs <= 32 variates.
- **E2.** Part A: 8 canonical processes plus 14 families x 10 series, seeds 0-4; `e02_extra_seeds.py` adds seeds 5-14 for a
  reduced model set. Part B: Ember 2026 hold-out and post-release window. Part C: contamination audit by lead-time growth.
- **E3.** Daily: 730 origins per market and horizon, 23 Ember markets with >= 99 % coverage, context chosen on 2023
  validation MAE. `forecasts_daily` keeps the test phase at the selected context. Hourly: DE / GB / ES.
- **E4.** Bike sharing and Beijing, 52 weekly origins. C5 scales noise by the whole-series sigma (retrospective stress
  test); `e04_preorigin.py` estimates it before each origin.
- **E5.** Context scaling, regime breaks, and checkpoint controls (parts F, G). The GPU cache is freed before forecasts
  above 131,072 steps.
- **E6.** Training budgets and histories on Beijing PM2.5; part M fixes the checkpoint and adds a 120-h calendar-off input.
- **E7.** Test-time switches, modes and missing data on five domains. `e07_controls.py` (no-op patch, default again) and
  `e07_categorical.py` are the controls.
- **E8.** Each model in explicit variants (default and, where available, eager fp32). A cell whose cold call exceeds 300 s is
  recorded once as `slow`, and larger contexts are `not run`. Counted FLOPs are a lower bound. TiRex pads to 2,048 steps.
  E8 must run alone on the GPU.
- **E9.** 17 FRED series; the target is the absolute daily return. A missing data file stops the run.
- **E10.** Official GIFT-Eval splits and metrics (97 configurations), plus the official TiRex-2 recipe with
  `TiRex-2-gifteval-zs`, univariate.

## Horizons and failures

- TiRex-2 outputs at most 320 steps. Longer horizons in E1 and E10 roll out with the median fed back.
- CUDA driver faults (seen under WSL2) exit with code 75, and the runner restarts the process and resumes. Tasks that crash the driver
  every time are listed in `_cuda_fatal_<model>.txt`, count as failures and are never hidden (fev imputes Seasonal Naive).
- ci-proto with calendar inputs at >= 524,288 steps ran out of memory on the 12 GB GPU of the reported run (E5).
- A missing model or dataset is an error in full runs; `--allow-missing` records it as `unsupported`.
- Checkpoints are reused only when their fingerprint matches.

## Limitations

- Licensed intraday markets and single-stock equities are replaced by public data; GEFCom2014 by Beijing.
- The ci-proto training corpus is undisclosed, so E2 bounds benchmark leakage but cannot exclude it on public datasets.
- The post-release window covers few days. `scripts/refresh_prospective.sh` extends it.
- TimesFM-2.5 and TimesFM-3 have implausibly low Beijing errors: they are kept in the tables and flagged.
