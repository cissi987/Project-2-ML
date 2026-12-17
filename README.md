# Where and When Can We Trust Neural PM2.5 Predictions?

Data-efficient uncertainty quantification (UQ) for urban PM2.5 in space and time in Lausanne.
CS-433 Machine Learning (EPFL), ML4Science project with the HOMES Lab (EPFL); measurements by Sparrow City AG.

**Authors:** Clémentine Baudou, Lucas Olivier. **Supervision:** Prof. Kenan Zhang and Anna Paulish (HOMES Lab, EPFL).

We compare three neural UQ methods built on the same Gaussian network: a network predicting a Gaussian (PDP), MC dropout and a deep ensemble. We ask two questions:

- **Space.** How well do they predict PM2.5, and their own uncertainty, at places never measured, when trained on 10, 25, 50 or 100% of the measured places?
- **Time.** How well do they forecast the following week, compared with a climatology baseline?

The report is [`report/report.pdf`](report/report.pdf).

**The data are confidential and are not in this repository** (data-use agreement with Sparrow City AG, see [Data](#2-data)). Everything else needed to reproduce the report is here:

- the code;
- all aggregate results;
- every figure;
- a script that checks each number of the report against the results.

## Contents

1. [Installation](#1-installation)
2. [Data](#2-data)
3. [Running the studies](#3-running-the-studies)
4. [Preprocessing](#4-preprocessing)
5. [Reproducibility](#5-reproducibility)
6. [Outputs and where each result of the report comes from](#6-outputs-and-where-each-result-of-the-report-comes-from)
7. [Building and checking the report](#7-building-and-checking-the-report)
8. [Confidentiality](#8-confidentiality)

## Repository layout

```
├── README.md
├── requirements.txt         packages needed (pip install -r requirements.txt)
├── requirements-lock.txt    exact package versions of the final run
├── RUN-STUDIES.py           runs both notebooks from start to end (step 3)
├── SPATIAL-STUDY.ipynb      spatial study: data, split, PDP, MC dropout, deep ensemble, nine further splits, evaluation
├── TEMPORAL-STUDY.ipynb     temporal study: rolling-origin forecast backtest and forecast of the next month
├── results/                 non-confidential aggregate scores of the final run
│   ├── spatial/             aggregates.csv, bootstrap_ci.csv, paired_*.csv, curves.csv, method_tables/, README.txt
│   └── temporal/            backtest_*.csv, skill_by_horizon.csv, tuning_*.csv, best_configs.json, forecast_*.csv, README.txt
├── figures/                 non-confidential figures of the final run (PDF and PNG)
│   ├── spatial/             fig_data_efficiency.pdf and fig_stations.pdf (Figs. 1 and 2 of the report), scores, calibration, ...
│   └── temporal/            backtest, forecast_next_month
├── report/                  report.tex, report.pdf, literature.bib, IEEEtran style,
│                            report_numbers.py (checks every number of the report against results/)
└── data/                    NOT IN THE REPOSITORY (you create it, step 2)
    ├── may2024_lausanne_table.csv     the confidential input table
    └── private/                       written by the runs: row-level predictions, split block lists, executed notebooks
```

## 1. Installation

You need Python 3.8 or later. A CPU is enough: the final run used no GPU.

```
git clone https://github.com/cissi987/Project-2-ML.git
cd Project-2-ML
python -m venv .venv && source .venv/bin/activate      # optional (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

The two requirement files:

- `requirements.txt` lists the packages:
  - numpy, pandas, scipy, matplotlib;
  - scikit-learn 1.1 or later;
  - PyTorch;
  - Jupyter.
- `requirements-lock.txt` gives the exact versions of the final run. Install it with `pip install -r requirements-lock.txt` to match them.

To list the versions of your own environment, run:

```
python RUN-STUDIES.py --versions
```

It prints them and rewrites `requirements-lock.txt`.

## 2. Data

**Why it is not here.** The input table was prepared by the HOMES Lab (EPFL) from non-public measurements of Sparrow City AG. Under the data-use agreement it may be used only for this course project, may not be uploaded to public repositories, websites or external AI services, and may be passed on to anyone outside the authorized project team only with prior written permission. It is therefore neither in this repository nor in the submission.

**How to get access.**

- *Who to contact:* the HOMES Lab at EPFL, which supervised the project: Prof. Kenan Zhang and Anna Paulish. The lab decides on each request, together with Sparrow City AG when needed.
- *Who has access:* the authorized project team: the two authors and the HOMES Lab supervisors. The course staff (our TA mentor) get access through the HOMES Lab for grading.
- *Conditions:* use for assessing or reproducing this project only, secure storage, no public upload, and deletion of all copies at the end of the course project unless the lab approves otherwise in writing.
- *What you receive:* two CSV files from the HOMES Lab: the data table, `may2024_lausanne_table.csv` (described below), and a second file describing its columns. Only the data table is read by the code. Nothing else is needed.

**Where to put it.** Save the table as `data/may2024_lausanne_table.csv` in the repository folder. The `data/` folder is excluded by `.gitignore`. To use another path, run `python RUN-STUDIES.py --data PATH`, or change `DATA_PATH` in the first code cell of each notebook.

**What it contains.**

- 13,730 usable measurements, from 1 May to 11 June 2024:
  - 86% from instrumented cars;
  - 14% from fixed stations.
- One row per measurement. The columns used are:

| Column | Meaning |
| --- | --- |
| `row_id` | unique identifier of the row |
| `datetime` | time stamp of the measurement |
| `hour_of_day` | hour of the day, 0 to 23 |
| `source` | `car` or `station` |
| `vehicle` | identifier of the car or station; the temporal study uses it for the climatology of the same station |
| `spatial_block` | block of the 8 × 8 grid over the data extent, as `b<x>_<y>` |
| `pm25` | PM2.5 concentration (µg/m³): the target |
| `wind_u`, `wind_v`, `sunshine_10min` | meteorology |
| `log_dist_major_road`, `road_length_100m`, `road_length_300m`, `residents_kde_300m`, `bld_coverage_v2`, `green_forest_300m` | road traffic and land use around the place |
| `z_inlet_m`, `a_mean`, `s_mean` | inlet height, terrain elevation of the grid cell, mean vehicle speed in the cell during the hour (0 for stations) |

- Optional columns: `x_grid`, `y_grid` and `t_hours` are used only if `USE_COORDS` or `USE_TIME` is switched on. Both are off in the report.

## 3. Running the studies

Run the commands from the repository folder, in this order.

```
python RUN-STUDIES.py --smoke     # 1. quick check that everything runs (about 6 min); writes to smoke_run/ only
python RUN-STUDIES.py             # 2. full run of both studies (about 70 min on a laptop CPU); writes results/ and figures/
cd report && python report_numbers.py   # 3. checks every number of the report against the new results (section 7)
```

**What `RUN-STUDIES.py` does:**

- It runs `SPATIAL-STUDY.ipynb`, then `TEMPORAL-STUDY.ipynb`, each in its own Jupyter kernel, and prints the time of every cell.
- The notebooks in the folder are left without outputs. The executed copies go to `data/private/runs/`, which is never committed, because printed outputs come from the data.
- The two studies are independent, so their order does not matter. You can also open a notebook and *Run All* from the repository folder.

| Command | What it does |
| --- | --- |
| `python RUN-STUDIES.py --only spatial` | one study only (`spatial` or `temporal`) |
| `python RUN-STUDIES.py --set N_REPEATS=3` | changes a parameter for this run only (repeatable) |
| `python RUN-STUDIES.py --only spatial --set RUN_OTHER_SPLITS=False` | main split only, without the nine further split strategies (about half of the spatial compute) |
| `python RUN-STUDIES.py --only spatial --set "RUN_METHODS=['ensemble']"` | one method only; the other methods' predictions are read from an earlier full run in `data/private/spatial/`, and the notebook stops at once if they are missing |
| `python RUN-STUDIES.py --only temporal --set RUN_ABLATION=False` | temporal study without the feature ablation |
| `python RUN-STUDIES.py --keep-going` | runs the temporal study even if the spatial one fails |
| `python RUN-STUDIES.py --help` | all options |

**Runtime and hardware of the final run:**

- Machine: MacBook Pro, Apple M1 Pro, CPU only, Python 3.8.8 with the package versions of `requirements-lock.txt`. Total: 66 minutes.
- Spatial study: 44.5 minutes, half of it in the nine further split strategies (section 7).
- Temporal study: 22 minutes, most of it in the backtest (section 8).
- `--smoke` takes a few minutes. It uses fewer blocks, epochs, trials, members and origins, so its numbers are not meaningful.

**What the notebooks contain.** All settings are in the first code cell of each notebook (tagged `parameters`); the defaults are the settings of the report.

| Notebook | Sections | Writes |
| --- | --- | --- |
| `SPATIAL-STUDY.ipynb` | 0 parameters · 1 data · 2 spatial split and training subsets · 3 preprocessing and shared scores · 4 PDP (tuning, ablation, data efficiency) · 5 MC dropout · 6 deep ensemble (tuning, ensemble size, data efficiency) · 7 nine further split strategies · 8 evaluation (scores, block bootstrap, figures, report figures, privacy check) | `results/spatial/`, `figures/spatial/`, `data/private/spatial/` |
| `TEMPORAL-STUDY.ipynb` | 0 parameters · 1 data, weather features and the regional level · 2 quick look · 3 forecast origins · 4 models · 5 tuning · 6 scenarios · 7 backtest machinery · 8 backtest results · 9 verdict and feature ablation · 10 forecast of the next month · 11 report sentence · 12 privacy check | `results/temporal/`, `figures/temporal/`, `data/private/temporal/` |

## 4. Preprocessing

All preprocessing is in the notebooks (section 1, and sections 2–3 of the spatial study, sections 1–3 of the temporal study). No separate step is needed.

**Done by the HOMES Lab before we received the table:**

- assigning each measurement to a cell of a 100 m grid (Swiss LV95 coordinates, EPSG:2056) and to a spatial block;
- extracting the meteorological, land-use and traffic features.

**Cleaning (both studies):**

- Rows with a missing value in a used column, or with a negative PM2.5, are removed. 13,730 measurements remain.
- No further deduplication: each row is one measurement with its own `row_id`.

**Feature construction (both studies):**

- 12 columns of the table;
- the hour of the day as sine and cosine;
- an indicator for cars versus stations.

Coordinates and time stamps are not used as features, so that the models transfer to unseen places.

The temporal study also uses:

- derived weather features: wind speed, its 6-hour and 24-hour means, and the 24-hour mean sunshine;
- the regional daily level, the daily mean of log(1 + PM2.5) at the stations. The model sees the previous day's level, so it never sees its own day; days without enough station hours take the last known level.

**Target and scaling.**

- The target is log(1 + PM2.5), standardized.
- Each feature is standardized with the mean and standard deviation of the training subset only, then clipped to the range seen in training (`CLIP_FEATURES`).

**Train / validation / test split.**

- **Spatial study:**
  - Whole spatial blocks are held out: 10 test blocks (4,740 rows), 6 validation blocks (1,289 rows) and 34 training blocks (7,701 rows).
  - The test blocks are the random draw, out of 300 (seed 42), whose share of station rows and PM2.5 quantiles are closest to the rest. No model output is involved.
  - Data efficiency: nested subsets of 10, 25, 50 and 100% of the training blocks, i.e. 4, 9, 17 and 34 places. Each fraction below 100% is drawn 5 times. The single training station block is kept in every subset.
  - Nine further split strategies test the robustness of the comparison: random, checkerboard, east and west regions, and 5-fold blocks.
- **Temporal study:**
  - Rolling-origin backtest: a forecast origin every 2 days, 11 origins from 15 May to 4 June.
  - At each origin, the models train on the data before it, with the last 5 days before it for early stopping and recalibration. They are scored on every measurement of the next 7 days.

**Use of the held-out data.**

- Tuning, early stopping, the recalibration factor and the removal of failed ensemble members use the validation data only.
- The test data are used once, for the final scores.

## 5. Reproducibility

**Seeds.**

- `SEED = 42` in both notebooks fixes:
  - the spatial split;
  - the draws of the training blocks (`SEED + 1 + draw`);
  - the network initializations (`SEED + 1000 × draw`; ensemble member `k` adds `k`);
  - the dropout masks;
  - the random searches;
  - the forecast scenarios.
- On the same machine with the same package versions, a re-run gives the same numbers.

**Across machines.** On another machine or another PyTorch version the last digits can differ.

- The random forest of the temporal study uses all CPU cores (`n_jobs=-1`), which changes its results by about 1e-16 between runs.
- The report gives the numbers of the final run in `results/`.

**Selected settings.**

- Each method is tuned once, with all training blocks, by random search on the validation NLL:
  - PDP and MC dropout: 30 configurations each;
  - deep ensemble: the 3 best PDP configurations, re-evaluated as ensembles of 5;
  - forecast models: tuned at the first origin, before every test week.
- Every trial and the selected values are in:
  - `results/spatial/method_tables/tuning_*.csv`;
  - `results/temporal/tuning_*.csv` and `best_configs.json`.
- The search spaces, the selected values and the settings fixed in advance, each with its reason, are in Appendix A of the report.

**Trained models.**

- No checkpoints are published: the weights are fitted to the confidential data, and the data-use agreement does not allow publishing material derived from the data without approval.
- Retraining everything takes about 70 minutes on a laptop CPU, with the settings above.

## 6. Outputs and where each result of the report comes from

| In the report | Source |
| --- | --- |
| Fig. 1 (data efficiency) and Fig. 2 (cars vs. test station) | `figures/spatial/fig_data_efficiency.pdf`, `fig_stations.pdf` (section 8.6 of the spatial study, from `aggregates.csv`) |
| Table I (mean ± SD over the 5 draws or seeds) | `results/spatial/aggregates.csv` |
| Recalibrated coverage, uncertainty components, station bias | `results/spatial/aggregates.csv` (recalibrated variant; car and station groups) |
| Comparison of the methods (block-bootstrap intervals) | `results/spatial/paired_differences.csv`, `bootstrap_ci.csv` |
| Wins over the nine further split strategies | `results/spatial/paired_wins.csv` |
| Data description (counts, means, blocks) | `results/spatial/method_tables/split_summary.csv`, `subset_sizes.csv` |
| Hyperparameters, ablation, ensemble size, member removal (Appendix A) | `results/spatial/method_tables/tuning_*.csv`, `ablation_pdp.csv`, `ensemble_size.csv`, `summary_*ensemble.csv`; `results/temporal/tuning_*.csv`, `best_configs.json` |
| Table II (seven-day forecast: skill, day 1, origins won, coverage) | `results/temporal/backtest_summary.csv` (variant `w`), `skill_by_horizon.csv` |
| Forecast details (per-origin coverage and bias, cars and station, observed-weather upper bound) | `results/temporal/backtest_per_origin.csv`, `backtest_by_group.csv`, `backtest_summary_by_group.csv` |

`results/spatial/README.txt` and `results/temporal/README.txt` describe every file and column.

## 7. Building and checking the report

```
cd report
python report_numbers.py
pdflatex report && bibtex report && pdflatex report && pdflatex report
```

**`report_numbers.py`** recomputes every number of the text, of Tables I–III and of Appendix A (73 numbers) from `results/`, and tests 20 qualitative claims (for example, which method is best).

- It prints `ok` for each item, or `UPDATE` with the new text when a number changed after a new run.
- It exits with 0 when everything matches.
- Two forecast intervals need scipy.

**The figures** are read from `figures/spatial/`.

## 8. Confidentiality

What must never be committed:

- **`data/`**: the measurements and everything derived from them row by row (test predictions, split block lists, the hourly forecast, executed notebooks). It is excluded by `.gitignore`, together with any `*.csv` outside `results/`, saved model weights and `smoke_run/`.
- **Notebook outputs**: printed tables in a saved notebook come from the data. `RUN-STUDIES.py` leaves the notebooks without outputs. If you ran a notebook by hand, clear its outputs before committing:
  ```
  jupyter nbconvert --clear-output --inplace SPATIAL-STUDY.ipynb TEMPORAL-STUDY.ipynb
  ```

What may be published:

- `results/` and `figures/` contain aggregates only.
- At the end of each notebook, every table is checked: no row-level column, no group of fewer than 30 measurements.
- No figure shows a single measurement, a place or a station name.
- The HOMES Lab approved publishing these results and figures, but not the data.

Before pushing, check `git status` for anything outside the notebooks, `RUN-STUDIES.py`, the requirement files, `results/`, `figures/` and `report/`.

The use of AI tools in this project is described in Appendix B of the report.
