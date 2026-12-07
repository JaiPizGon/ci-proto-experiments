# Provenance and reproducibility scope

What is known about the code, data, models and hardware behind the reported results (`reference_results/`,
`docs/RESULTS.md`), and what is not.

## Run record

All reported values come from one run of `bash run_all.sh all`. Its full record is
[`reference_results/RUN_RECORD.md`](reference_results/RUN_RECORD.md).

| Field | Value |
|---|---|
| Dates | Inference 2026-12-01 11:42 to 2026-12-04 06:41 (CET); analysis on 2026-12-04 |
| Code snapshot | Local commit `b9e581d`, tree `308e9f8`, clean working tree in every run manifest |
| Configuration | `configs/experiments.yaml`, sha256 `a5c037ae…ce540`, profile `full` |
| Hardware | NVIDIA GeForce RTX 4070 Ti (12 GB), driver 595.99.02, Ubuntu (Linux 7.0.0, x86_64) |
| Software | Python 3.12.12, torch 2.14.1 + CUDA 13.0 (locked in `uv.lock`), continuousintelligence 0.1.1 |
| Stages | All 17 inference stages finished; E1 and E10 needed their retry pass for failed tasks |
| Results | `results/<experiment>/full/` on the run machine; compact tables in `reference_results/` |

**Code.** The snapshot tree equals this repository's code plus 85 files of an earlier version that were present in the run
folder (`revision/`, `revision_report/`, `analysis/revision/`, older `scripts/`, `configs/revision_v1.yaml`,
`analysis/reanalyze.py`, `docs/PROTOCOL_CHANGES.md`, `docs/RESULTS.html`) and two executable-bit changes. None of those files
is called by `run_all.sh`, `run_paper.sh` or `analysis/run_analysis.py`. The snapshot is kept by the author as a git bundle
(`ci-proto-code.bundle`).

**Changes since the run.** None changes an input or a computation:

- Download addresses that pointed to moving branches are pinned to fixed commits, chosen so that the files are the ones the run
  used: the official GIFT-Eval result tables (`gift-eval@40124b1`, all 17 files identical by SHA-256), the fev-bench task list
  (`autogluon/fev@da88751`; `tasks.yaml` unchanged since 2025-10-01), ETT (`ETDataset@450ea77`), the Time-Series-Library files
  (Hub revision `2b66e59`) and Solar (`d5be4e8`). The ETT and Time-Series-Library files were checked by SHA-256 against the
  run's inputs; the upstream histories of all of them end before the run.
- `run_all.sh data` compares the downloaded inputs with the run's hashes and writes `results/report/data_vs_reference.txt`.
- Documentation, `.gitignore`, `CITATION.cff` and `reference_results/`.

Every other code and configuration file is identical to the snapshot.

## Models

Every model is pinned to a Hub commit in `configs/experiments.yaml`, and the pin is enforced at load time. The run manifests
record the commit actually loaded, and it matches the pin for every model: ci-proto `ee30313`, Chronos-2 `29ec376`,
TimesFM-3 `43046b8`, TimesFM-2.5 `1d95242`, TiRex-2 `3526361`, TiRex `43ebaaf`, Moirai-2 `30f43ff`; the matched E10 run uses
TiRex-2-gifteval-zs `c94872d`.

## Data (`reference_results/data_sha256.txt`)

All inputs were downloaded once, on 2026-12-01, before the first experiment, and hashed after the download. Every experiment
read the same files.

- The Ember daily prices end on 2026-11-28 (E2B post-release window 2026-11-13 to 28).
- Pinned to fixed versions: the GIFT-Eval data (Hub revision `3084173`), the official GIFT-Eval result tables
  (`gift-eval@40124b1`), the official fev-bench tables and task list (`autogluon/fev@da88751`), ETT, the Time-Series-Library
  files and Solar. A new download of these gives the same files.
- Not pinnable: Ember (daily and hourly prices) and FRED serve only their current data, and the UCI and OpenML files have no
  version; `run_all.sh data` reports which inputs differ from the run's (`results/report/data_vs_reference.txt`).

Ember and FRED change over time, so a new download can shift E2B, E3, E7 and E9.
Saved forecasts, checkpoints and the downloaded files are archived by the author and not distributed.

## Reproducibility

- GPU inference is not bit-exact across hardware and drivers. Within this run, the auto-policy cells of E5 part F agree with
  part A to 1.1e-4 MASE.
- `analysis/run_analysis.py` regenerates `reference_results/` from the saved outputs in minutes; the inference takes about
  three days on the hardware above.

## Analysis

`docs/ANALYSIS_NOTES.md` states which analysis choices were made after results had been seen.
