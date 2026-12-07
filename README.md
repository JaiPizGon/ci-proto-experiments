# Forecasting Models: Comparative Experimental Study

A comprehensive experimental framework for evaluating and comparing different families of time-series forecasting models under a unified, reproducible evaluation protocol.

The repository accompanies a research study investigating the predictive performance, generalisation capabilities, robustness, data requirements and computational efficiency of forecasting models across a range of time-series forecasting tasks.

Rather than focusing on a single forecasting architecture, the study considers several complementary families of forecasting methods:

- **Statistical forecasting models:** established statistical approaches and conventional forecasting baselines.
- **Machine-learning models:** supervised approaches using engineered features and historical observations.
- **Deep-learning models:** neural forecasting architectures designed to capture temporal dependencies and nonlinear patterns.
- **Time-series foundation models (TSFMs):** pretrained models capable of zero-shot or limited-adaptation forecasting across different datasets and domains.

The evaluation includes **ci-proto** ([Continuous Intelligence](https://github.com/continuousintelligence/ci)), a 167M-parameter zero-shot probabilistic time-series foundation model that adapts TiRex-2 with a convolution-free bidirectional Mamba-3 time mixer. It is evaluated alongside other forecasting approaches, including Chronos-2, TimesFM-3, TimesFM 2.5, TiRex-2, TiRex and Moirai 2.0.

The experimental design draws on protocols previously published in Q1 journals and established time-series forecasting benchmarks. This allows the evaluated models to be compared under consistent conditions and, where appropriate, against published results.

The complete experimental execution was performed on a single computer, from beginning to end, in one run of `run_all.sh`. This includes environment configuration, dependency installation, dataset acquisition, model downloads, GPU inference, all ten experiments (E1–E10), control runs, statistical analysis, and final figure and report generation. No reported experiment required transferring execution to a separate workstation, computing server or cloud-computing environment.

The full rationale, literature review, experimental design and analysis plan are documented in the project document *"ci-proto paper — experimental protocol grounded in Q1 literature"*.

## Contents

- [Reproducibility and reported results](#reproducibility-and-reported-results)
- [Publication experimental protocol](#publication-experimental-protocol)
- [Repository structure](#repository-structure)
- [Forecasting model families](#forecasting-model-families)
- [Experimental design](#experimental-design)
- [Evaluation metrics and statistical methods](#evaluation-metrics-and-statistical-methods)
- [Running individual experiments](#running-individual-experiments)
- [Execution environment and computational provenance](#execution-environment-and-computational-provenance)
- [Provenance and third-party material](#provenance-and-third-party-material)
- [Data licences](#data-licences)
- [Research scope](#research-scope)

---

## Reproducibility and reported results

The reported values are in [`docs/RESULTS.md`](docs/RESULTS.md), and their compact tables in [`reference_results/`](reference_results). The workflow below (E1–E10, their control runs and one analysis) writes a single `results/` directory. Results are expected to reproduce approximately, not bit for bit; [`PROVENANCE.md`](PROVENANCE.md) lists what is known about the reported values and their limits.

The entire experimental workflow was executed locally on the same computer, using its NVIDIA GPU throughout the study. The commands and configurations documented in this README describe the experimental procedure and provide the basis for independent reproduction.

The original downloaded Ember files and saved model outputs are not distributed in this repository (see [`PROVENANCE.md`](PROVENANCE.md)). Consequently, a fresh reproduction requires downloading the external datasets and model weights and executing the experiments again.

> [!IMPORTANT]
> Expect days of computation for a complete reproduction. The full protocol involves inference across multiple forecasting model families, including pretrained foundation models. Execution time depends on the hardware, GPU memory, model configurations and dataset availability.

The reported study was completed on an NVIDIA GeForce RTX 4070 Ti (12 GB) under Ubuntu, in about three days of inference. The execution scripts support checkpoint-based resumption, allowing interrupted experiments to continue without unnecessarily repeating completed computations.

Commands are run from the repository root.

To run everything on a new machine in one resumable script, use `bash run_all.sh all` (`bash run_all.sh` lists the stages). It also downloads the fev-bench tables and writes `results/RUN_RECORD.md` (dates, code snapshot, configuration, hardware, stage status).

### 0. Requirements

- Linux (tested on Ubuntu; WSL2 also works) with an NVIDIA GPU and driver 580 or newer (CUDA 13). The reported study was executed on an NVIDIA GeForce RTX 4070 Ti (12 GB) under Ubuntu. With 8 GB, some long-context cells run out of memory.
- `uv` ≥ 0.7 and Git.
- Approximately 15 GB of disk space for data, plus additional space for model weights and experimental outputs.
- Internet access to Hugging Face, GitHub, Ember, UCI, OpenML and FRED.
- No licensed raw datasets are required (see [Data licences](#data-licences)).

### 1. Environment setup

```sh
git clone https://github.com/JaiPizGon/ci-proto-experiments.git
cd ci-proto-experiments
git checkout v1.0.0   # the release that produced the reported results

uv sync --extra chronos --extra stats --extra fm --extra bench --extra neural

(cd envs/moirai     && uv sync)
(cd envs/gifteval   && uv sync)
(cd envs/tirex2gift && uv sync)

uv run --no-sync python -m pytest -q
```

The test suite contains 25 CPU-only tests and takes approximately one minute.

On Linux, the lock file installs the CUDA build of PyTorch (2.14.1 in the reported runs). Use `uv run --no-sync` because a plain `uv run` can remove optional packages.

Model weights are downloaded from the Hugging Face Hub on first use, at the commits pinned in `configs/experiments.yaml` (`global.ci_proto.revision` and `global.model_revisions`). The pins are enforced when a model is loaded: an unavailable commit stops the run.


### 2. Dataset acquisition and preparation

```sh
uv run --no-sync python scripts/get_data.py ember ember_hourly household beijing ett ltsf_large bike fred

scripts/prepare_gifteval.sh
```

The preparation procedure downloads and prepares the datasets used across the experimental suite.

- E10 downloads the official GIFT-Eval leaderboard tables into `data/gift_results/`.
- The official fev-bench tables (`autogluon/fev@da88751`) are downloaded by `bash run_all.sh data`. Without it, copy the per-model CSV files of `benchmarks/fev_bench/results/` at that commit into `data/fev_results/` before the analysis step.

**Moving data sources.** Ember prices and official benchmark leaderboards may be revised over time. The reported experiments used one download of every source, made on 2026-12-01 (Ember daily prices up to 2026-11-28). Sources with versions (GIFT-Eval, fev-bench, ETT, Time-Series-Library, Solar) are pinned to the files the run used; Ember and FRED serve only current data. `bash run_all.sh data` writes `results/report/data_vs_reference.txt`, listing which inputs differ from the run's. [`reference_results/data_sha256.txt`](reference_results/data_sha256.txt) records the SHA-256 hash of every input file.

These files are not distributed. Using newer downloads may therefore produce differences in E2B, E3, E7, E9 and the leaderboard ranks.

### 3. Full execution: E1–E10 and control runs

```sh
./run_paper.sh full infer
```

This executes the complete suite, then the control runs: E2 seeds 5–14, E4 pre-origin noise, E5 and E6 checkpoint controls, E7 controls and the matched TiRex-2 reproduction.

Results are written to:

```text
results/<experiment>/full/
```

The experiments execute sequentially and can resume from existing checkpoints.

To execute an individual experiment:

```sh
./run_paper.sh full infer e05_context
```

Logs are stored in `results/logs/`.

The control runs cap GPU memory (under WSL this avoids slow transfers into host RAM), and E6 uses a smaller batch limit; `run_paper.sh` sets both, on any system. Run a single control with, for example, `./run_paper.sh full infer e06_matched` (also `e02_extra_seeds`, `e04_preorigin`, `e05_checkpoint_controls`, `e07_controls`, `e07_categorical`, `e10_tirex2_matched`).

### 4. Statistical analysis and figures

```sh
./run_paper.sh full analyze
```

This runs `analysis/run_analysis.py`, which never runs a model. It writes:

- Per-experiment statistics under `results/<experiment>/full/analysis/`.
- Compact tables under `results/report/`, to compare with `reference_results/`.
- Figures under `results/figures/full/`.

The analysis needs the model outputs of step 3.

### Checking a reproduction

The repository includes several mechanisms to support reproducibility and experimental traceability.

- **Manifests.** Every run writes a `manifest.json` containing the Git commit, lock hashes, package versions, GPU information, model files and their SHA-256 hashes, and per-cell execution status.
- **Checkpoint fingerprints.** Checkpoints in `_ckpt/` contain fingerprints (`.meta.json`). If a fingerprint does not match, the checkpoint is moved to `_quarantine/` and recomputed.
- **Numerical differences.** GPU inference is not guaranteed to be bit-exact across hardware architectures and drivers. Small numerical differences are expected. Within the reported run, the E5 cells computed twice (parts A and F) agree to 1.1e-4 MASE.

---

## Publication experimental protocol

The experimental suite was developed for a comparative journal study involving multiple families of forecasting models.

The protocol incorporates the following elements:

- Multiple forecasting model families, including statistical, supervised machine-learning, deep-learning and pretrained time-series foundation models.
- Common datasets and evaluation metrics wherever methodologically appropriate.
- Leakage-free evaluation and rolling-origin forecasting.
- Different historical context lengths and data-availability conditions.
- Probabilistic and point-forecast evaluation.
- Statistical significance testing and multiple-comparison corrections.
- Model efficiency and computational cost.
- External benchmark validation using fev-bench and GIFT-Eval.

See [`docs/PROTOCOL.md`](docs/PROTOCOL.md) for settings and limits, and [`docs/ANALYSIS_NOTES.md`](docs/ANALYSIS_NOTES.md) for the analysis choices, which are post hoc.

```sh
uv sync --extra chronos --extra stats --extra fm --extra bench --extra neural

(cd envs/moirai && uv sync)
(cd envs/tirex2gift && uv sync)

./run_paper.sh smoke infer
./run_paper.sh full infer
```

The smoke execution takes approximately 1–2 hours. The full protocol executes E1–E10 and took about three days on a 12 GB GPU.

E10 runs the official GIFT-Eval splits and metrics in its own environment. The main runner prepares this environment through `scripts/prepare_gifteval.sh`.

To execute E10 independently:

```sh
./run_paper.sh full infer e10_gifteval
```

Download the datasets first ([step 2](#2-dataset-acquisition-and-preparation)). After the full execution, continue with [step 4](#4-statistical-analysis-and-figures).

### Alternative laptop runner (reduced protocol)

The repository additionally provides a simplified runner for laptop development, smoke testing and quick experimental checks.

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy Bypass -File .\run_experiments.ps1
```

**Linux / macOS / WSL:**

```sh
./run_experiments.sh
```

> [!WARNING]
> This reduced profile is **not** the protocol used to generate the reported publication results.

The complete E1–E10 publication protocol, including the E3 hourly block, E9, E10, foundation-model inference, control runs and statistical analysis, was executed with `run_all.sh`, using the full commands documented above.

The reduced laptop profile executes a smaller subset of E1–E8, with fewer origins, shorter contexts and fewer forecasting models. It is intended for development and quick validation rather than reproduction of the complete publication results. It does not execute E9 or E10 and skips the hourly block of E3.

> [!CAUTION]
> The scripts install a reduced environment using `uv sync --extra chronos`. This removes the other optional packages, so do not run them in a checkout configured for the complete study.

The runner downloads public datasets, executes the tests and runs the reduced experiments, followed by statistical analysis. Results are written to `results/SUMMARY_laptop.md`.

**GPU:** `uv sync` installs the CPU build of PyTorch on Windows. For an NVIDIA GPU, after syncing:

```sh
uv pip install torch --index-url https://download.pytorch.org/whl/cu128 --reinstall
```

Continue using `uv run --no-sync`.

---

## Repository structure

```text
ciexp/                        Evaluation core
  metrics.py                  Forecasting metrics
  stats.py                    Statistical tests and comparisons
  protocols.py                Rolling origins, context grids and leakage controls
  models.py                   Forecasting model integrations
  data.py                     Dataset loaders and synthetic data
  runner.py                   Backtesting and evaluation pipeline
  adapters.py                 fev-bench and GIFT-Eval integrations

configs/
  experiments.yaml            Experimental design and model configurations

experiments/
  e01...e10                   Experiments and their control runs

analysis/
  run_analysis.py             Reported statistics, tables and figures
  pipeline/                   One module per analysis task
  paper.py, report.py,
  probabilistic.py            Descriptive and exploratory outputs
  summarize.py                Summary generation

scripts/
  get_data.py                 Dataset downloads
  prepare_gifteval.sh         GIFT-Eval preparation
  refresh_prospective.sh      Extends the E2 prospective window

envs/
  moirai/                     Moirai-2 environment
  gifteval/                   GIFT-Eval environment
  tirex2gift/                 Matched TiRex-2 environment

tests/
  test_core.py                CPU-only tests

docs/                         Results, protocol and analysis notes
reference_results/            Compact tables of the reported values
results/                      Run outputs (not in Git)

run_paper.sh                  Full publication runner
run_experiments.ps1           Reduced Windows runner
run_experiments.sh            Reduced Linux/macOS/WSL runner
```

Downloaded datasets and large experimental outputs are not included in Git.

---

## Forecasting model families

The study considers different approaches to time-series forecasting, allowing the strengths and limitations of each family to be investigated under multiple experimental conditions.

### 1. Statistical forecasting models

Traditional statistical methods provide reference points for evaluating more complex approaches. They are useful for assessing whether improvements from machine learning and deep learning justify their additional computational and data requirements.

### 2. Supervised machine-learning models

Conventional supervised approaches provide a complementary perspective, particularly when sufficient historical observations and relevant explanatory variables are available.

### 3. Deep-learning forecasting models

Neural architectures are evaluated for their ability to capture nonlinear temporal relationships and learn representations from historical observations.

### 4. Pretrained time-series foundation models

The study also evaluates pretrained models designed to generalise across datasets and forecasting tasks, including zero-shot forecasting and other supported inference configurations.

The evaluated foundation models include:

- ci-proto
- Chronos-2
- TimesFM-3
- TimesFM 2.5
- TiRex-2
- TiRex
- Moirai 2.0

Model availability and configurations are controlled through the experiment configuration files. The model implementations and comparison settings are documented in [`ciexp/models.py`](ciexp/models.py) and [`configs/experiments.yaml`](configs/experiments.yaml).

---

## Experimental design

The study comprises ten experiments, each investigating a different aspect of forecasting model performance and generalisation.

| ID  | Script               | Experimental objective |
| --- | -------------------- | ---------------------- |
| E1  | `e01_benchmarks.py`  | Benchmark performance using fev-bench and the LTSF protocol of S-Mamba (*Neurocomputing* 619, 2025). |
| E2  | `e02_leakage.py`     | Data leakage effects and leakage-free forecasting comparisons, including TiRex-2 variants. |
| E3  | `e03_epf.py`         | Energy price forecasting, including daily and hourly evaluations, based on *Energy and AI* 100914 (2026) and 100886 (2026). |
| E4  | `e04_covariates.py`  | Effects of covariate availability and multivariate information on forecasting performance. |
| E5  | `e05_context.py`     | Effects of historical context length, lookback windows and context inertia. |
| E6  | `e06_scarcity.py`    | Forecasting performance under limited training and historical data availability, based on *Water Research X* 30 (2026) 100469. |
| E7  | `e07_ablations.py`   | Component ablations and architectural comparisons, adapted from S-Mamba, RecMamba and FSMamba. |
| E8  | `e08_efficiency.py`  | Computational efficiency, inference cost and per-patch forecasting performance. |
| E9  | `e09_volatility.py`  | Financial time-series forecasting and volatility evaluation, based on *Finance Research Letters* 110 (2026) 110606. |
| E10 | `e10_gifteval.py`    | External evaluation using GIFT-Eval (Aksu et al., 2024), covering 97 configurations and a matched TiRex-2 reproduction. |

Together, these experiments provide complementary evidence about forecasting performance rather than relying on a single benchmark or evaluation metric.

---

## Evaluation metrics and statistical methods

The evaluation framework includes point-forecast and probabilistic forecasting metrics.

### Forecasting metrics

- MAE and RMSE
- sMAPE and MASE
- WQL and SQL
- CRPS
- Prediction interval coverage and interval score
- QLIKE
- KGE

### Statistical analysis

- Diebold–Mariano tests with HAC variance estimation and HLN correction
- Holm multiple-testing correction
- Benjamini–Hochberg correction
- Model Confidence Set
- Skill scores and win rates
- Paired bootstrap confidence intervals
- Friedman–Nemenyi ranks (exploratory outputs only)

The statistical implementation is available in [`ciexp/stats.py`](ciexp/stats.py), while the forecasting metrics are implemented in [`ciexp/metrics.py`](ciexp/metrics.py).

---

## Running individual experiments

The experiments can also be executed independently.

```sh
pip install -r requirements-core.txt
pytest -q

# Smoke tests: synthetic data and sample data, CPU baselines
python experiments/e02_leakage.py --quick
python experiments/e03_epf.py --quick

# Full experiments
pip install -r requirements-full.txt

python experiments/e03_epf.py --data-dir data

python analysis/report.py epf \
  --results results/E3_electricity_prices/full \
  --reference "ci-proto[joint]"

python analysis/report.py bench \
  --results results/E2_leakage_control/full \
  --metric SQL
```

Common options:

| Argument   | Effect |
| ---------- | ------ |
| `--models` | Overrides the model list using keys from the `models` section of the configuration. |
| `--device` | Forces CPU or CUDA for ci-proto. |
| `--out`    | Changes the output directory. |

Every run generates a `manifest.json` containing the configuration, package versions, GPU and ci-proto backend information.

> [!IMPORTANT]
> The ci-proto Hugging Face commit is pinned in `configs/experiments.yaml` (`global.ci_proto.revision`).

---

## Execution environment and computational provenance

All experiments reported in the study were executed on a single computer, from initial setup to final results.

The computer was used for:

- Initial repository setup and software environment installation.
- Dataset acquisition and preprocessing.
- Downloading and loading the forecasting models.
- GPU-based model inference.
- Execution of all ten experiments (E1–E10).
- Control runs.
- Statistical analysis and significance testing.
- Generation of result tables, figures and reports.

The reported hardware was an NVIDIA GeForce RTX 4070 Ti with 12 GB of VRAM, driver 595.99, running Ubuntu (Linux 7.0). The run took place from 1 to 4 December 2026; its record is [`reference_results/RUN_RECORD.md`](reference_results/RUN_RECORD.md).

No experiment contributing to the reported results was executed on a separate workstation, dedicated server or cloud-computing GPU instance.

Some experimental cells failed or were unsupported, primarily because of memory limitations at very long context lengths. These cases are documented in [`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/PROTOCOL.md`](docs/PROTOCOL.md). They are not represented as successful evaluations.

The execution provenance, input data information, and model configurations are documented in [`PROVENANCE.md`](PROVENANCE.md).

The repository is intended to make the full experimental procedure independently reproducible. Exact numerical identity is not guaranteed across hardware, drivers, software environments or updated external data sources.

---

## Provenance and third-party material

[`PROVENANCE.md`](PROVENANCE.md) documents which code and datasets produced each result and identifies the information that could not be established.

The code is released under the MIT licence, Copyright (c) 2026 Universidad Pontificia Comillas.

The MIT licence does **not** cover:

- `envs/tirex2gift/recipe/`: files copied from NX-AI/tirex-2, Apache-2.0, including code by Salesforce. See `LICENSE.tirex-2` and `NOTICE.tirex-2` in that folder.
- `envs/gifteval/dataset_properties.json`: unmodified file from Salesforce GIFT-Eval, Copyright (c) 2024 Salesforce, Inc., Apache-2.0.
- Model weights, Python packages and datasets, which are downloaded separately under their respective terms.

Some model weights have restrictions or specific conditions of use. In particular, TimesFM-3 and Moirai-2 have non-commercial restrictions.

---

## Data licences

All input data are freely downloadable. No raw datasets are included in this repository.

The six-day bike-sharing sample (`bike_sharing.csv`) used by one test is installed with the ci-proto package (Fanaee-T, 2013, CC BY 4.0). The full bike-sharing data are obtained from OpenML through `scripts/get_data.py bike`.

| Data | Experiments | Source and terms |
| ---- | ----------- | ---------------- |
| Ember daily and hourly wholesale prices | E2B, E3, E7, calibration | Ember, CC BY 4.0. Replaces the licensed EPEX/N2EX/NEMS markets of the replicated protocols. |
| UCI household power, Beijing air quality and bike sharing | E4–E7 | UCI / OpenML, CC BY 4.0. |
| ETT and LTSF datasets | E1, E7 | Public research releases (ETDataset, Time-Series-Library). |
| fev-bench and GIFT-Eval | E1, E10 | Their public Hugging Face/GitHub releases and respective licences. |
| FRED daily closes (18 series downloaded, 17 used) | E9 | Publicly available financial and economic data. E9 excludes Bitcoin (`CBBTCUSD`) and series with returns on 90% or fewer of the S&P 500 trading days. Exchange rates (Federal Reserve H.10) and oil/gas prices (EIA) are public domain. S&P 500, Dow Jones, NASDAQ Composite and NASDAQ-100 are copyrighted by their index providers. They may be downloaded and used for research but cannot be redistributed. |

---

## Research scope

The central objective of this repository is to provide a reproducible comparative evaluation of forecasting models belonging to different methodological families.

By combining benchmark performance, leakage controls, covariate analysis, context-length experiments, data-scarcity evaluations, ablation studies, computational efficiency measurements, financial forecasting and external benchmark validation, the experimental framework provides a broader assessment of forecasting model capabilities.

The emphasis is not exclusively on identifying the model with the lowest forecasting error, but also on understanding the conditions under which different forecasting approaches perform well, their robustness to changes in the available information, and the computational resources required to achieve their performance.