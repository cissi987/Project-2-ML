# Project-2-ML

Uncertainty quantification (UQ) for urban PM2.5 in Lausanne: CS-433 Machine Learning, EPFL, ML4Science project with the HOMES Lab (EPFL); measurements by Sparrow City AG.

**The data are confidential and are not in this repository** (data-use agreement with Sparrow City AG). The notebooks run only with the data file, which the HOMES Lab provides to authorized team members.

## Versions

### Spatial+Temporal-v3 (current, used in the report)
Complete analysis behind the final report, in two studies:
- **Spatial study** (`SPATIAL-STUDY.ipynb`): predicting PM2.5 at unseen places with three UQ methods built on the same Gaussian network:
  1. PDP (network predicting a Gaussian)
  2. PDP + MC dropout
  3. PDP + deep ensembles

  Each method is trained on 10, 25, 50 and 100% of the training places (5 draws), and on nine further split strategies for robustness. The same notebook evaluates the three methods and writes the non-confidential scores and figures, including the two figures of the report.
- **Temporal study** (`TEMPORAL-STUDY.ipynb`): forecasting the following week with a rolling-origin backtest (11 origins, 7-day horizon) of the same three methods, plus a random forest and gradient boosting, against a climatology baseline, with conformal calibration and a forecast of the next month.
- **`RUN-STUDIES.py`** runs both notebooks from start to end.
- **Report** (LaTeX).

### Spatial-v2
The second iteration, with a complete analysis of the spatial split and the same three models as in Spatial-v1. Run the three model notebooks first and the export notebook last.

### Spatial-v1
The first iteration of the three models (PDP, PDP + MC dropout, PDP + deep ensembles), with the data split spatially in the city to predict pollution at an unseen location.

## Spatial+Temporal-v3

### Folder layout
```
Spatial+Temporal-v3/
├── SPATIAL-STUDY.ipynb      spatial study: data, split, PDP, MC dropout, deep ensemble, robustness, evaluation
├── TEMPORAL-STUDY.ipynb     temporal study: rolling-origin backtest and forecast of the next month
├── RUN-STUDIES.py           runs both notebooks
├── data/                    NEVER COMMITTED
│   ├── may2024_lausanne_table.csv     the confidential input table (you add it)
│   └── private/                       written by the notebooks: row-level predictions, split block lists,
│       ├── spatial/                   hourly forecast, executed notebooks (runs/)
│       ├── temporal/
│       └── runs/
├── results/                 non-confidential aggregate scores (committed)
│   ├── spatial/             aggregates.csv, bootstrap_ci.csv, paired_*.csv, curves.csv, method_tables/, README.txt
│   └── temporal/            backtest_*.csv, skill_by_horizon.csv, forecast_*.csv, tuning_*.csv, report_sentence.txt, README.txt
├── figures/                 non-confidential figures (committed), PDF and PNG
│   ├── spatial/             fig_data_efficiency.pdf, fig_stations.pdf (report), scores, calibration, PIT, spread-skill, ...
│   └── temporal/            backtest, forecast_next_month
└── report/                  report.tex, literature.bib, IEEEtran style, report_numbers.py (checks the report against results/);
                             figures are read from ../figures/spatial/
```

### 1. Environment
Python 3.8 or later, with:
```
pip install numpy pandas scipy matplotlib "scikit-learn>=1.1" torch jupyter
```
- A CPU is enough.
- scikit-learn 1.1 or later is needed by the temporal study.
- After installing or upgrading a package, restart the notebook kernel.

### 2. Data
Put the data file at `data/may2024_lausanne_table.csv`. Open the `Spatial+Temporal-v3/` folder itself in VS Code or Jupyter, so that relative paths start there (`RUN-STUDIES.py` does this for you).

### 3. Run the two studies
```
python RUN-STUDIES.py             # both studies (about 1 h 10 min on a laptop CPU)
python RUN-STUDIES.py --smoke     # quick check that everything runs (a few minutes; results not meaningful)
python RUN-STUDIES.py --only spatial
python RUN-STUDIES.py --set N_REPEATS=3 --set "RUN_METHODS=['pdp']"   # change parameters for one run
python RUN-STUDIES.py --help
```
`RUN-STUDIES.py` runs each notebook in its own kernel, prints the progress cell by cell and saves the executed copy to `data/private/runs/` (never committed, because printed outputs come from the data). The notebooks in the folder stay without outputs. You can also open a notebook and *Run All*; the two studies are independent.

| Notebook | Sections | Writes |
| --- | --- | --- |
| `SPATIAL-STUDY.ipynb` | 0 parameters · 1 data · 2 spatial split and training subsets · 3 preprocessing and shared scores · 4 PDP (tuning, ablation, data efficiency) · 5 MC dropout · 6 deep ensemble (tuning, ensemble size, data efficiency) · 7 nine further split strategies · 8 evaluation (scores, block bootstrap, figures, report figures, privacy check) | `results/spatial/`, `figures/spatial/`, `data/private/spatial/` |
| `TEMPORAL-STUDY.ipynb` | 0 parameters · 1 data, weather features and the regional level · 2 quick look · 3 forecast origins · 4 models · 5 tuning · 6 scenarios · 7 backtest machinery · 8 backtest results · 9 verdict and feature ablation · 10 forecast of the next month · 11 report sentence · 12 privacy check | `results/temporal/`, `figures/temporal/`, `data/private/temporal/` |

- All settings are in the first code cell of each notebook (tagged `parameters`). The defaults are the settings of the report.
- Spatial study: `SPLIT_MODE = "balanced_random"`, `N_REPEATS = 5`, `SEED = 42`. `RUN_METHODS` selects the methods trained in a run (the others are read from an earlier run in `data/private/spatial/`); `RUN_OTHER_SPLITS = False` skips section 7, which takes most of the compute.
- Temporal study:
  - `TUNE_AT = "earliest"`: tune before the first test week;
  - `CONFORMAL_MODE = "blocked"`: calibrate on non-overlapping test weeks;
  - `LEVEL_FEATURE = "lag1"`: use the previous day's level.
- `SMOKE_TEST = True` in either notebook gives a quick run whose results are not meaningful.

Useful partial runs (each writes its own part of `results/` and `figures/`):

| Command | What it runs |
| --- | --- |
| `python RUN-STUDIES.py --only spatial --set RUN_OTHER_SPLITS=False` | spatial study on the main split only (skips the nine other splits, most of the compute) |
| `python RUN-STUDIES.py --only spatial --set "RUN_METHODS=['ensemble']"` | one method only; the others are read from an earlier run in `data/private/spatial/` (if that run is not there, the notebook stops at the start instead of writing an incomplete comparison) |
| `python RUN-STUDIES.py --only temporal --set RUN_ABLATION=False` | temporal study without the feature ablation |
| `python RUN-STUDIES.py --only temporal --set ORIGIN_STEP_DAYS=3` | fewer forecast origins (faster) |

### Reproducibility
- **Seeds.** `SEED = 42` fixes the spatial split, the draws of training blocks (`SEED + 1 + draw`), the network initializations (`SEED + 1000 × draw`; ensemble member `k`: `+ k`), the dropout masks and the scenarios. On the same machine with the same package versions a re-run gives the same numbers; the two notebooks reproduce the former per-method notebooks bit for bit (checked on synthetic data with the same columns).
- **Floating point.** On another machine or PyTorch version the last digits can differ. The random forest of the temporal study uses all CPU cores (`n_jobs=-1`), which changes results at the level of 1e-16 between runs.
- **Runtime.** `RUN-STUDIES.py` prints the time of every cell and a summary. A CPU is enough: on our laptop (MacBook, CPU only) the full run took 66 minutes, 44.5 min for the spatial study (half of it in the nine further splits, section 7) and 22 min for the temporal study (most of it in the backtest, section 8). `--smoke` takes a few minutes.
- **Hyperparameters.** Every search, its space and the selected values are in `results/*/tuning_*.csv` and in Appendix A of the report; the settings fixed in advance are explained there too.

### How the evaluation stays unbiased
- **Spatial study.** Whole blocks are held out. The preprocessing (standardization, clipping range) is fitted on the training subset of each fraction only. Tuning, early stopping, the recalibration factor and the removal of failed ensemble members use the validation blocks only; the test blocks are used once, for the final scores. The test set is chosen among 300 random draws for its similarity to the rest (station share and PM2.5 quantiles), without any model output.
- **Temporal study.** At every origin the models see only data measured before it. Hyperparameters are tuned at the earliest origin, before every test week; conformal factors come only from origins whose test week does not overlap the scored one (`w_seq`: only earlier test weeks); the model sees the previous day's regional level, and days without enough station data take the last known level; the climatology baselines use the data before the origin. Two minor look-aheads that affect training data only are documented in the notebook overview.
- **Equal tuning budget.** PDP and MC dropout are both tuned with 30 random configurations (`PDP_N_TRIALS`, `MC_N_TRIALS`); the MC-dropout space is smaller because its network has its own architecture. The ensemble re-evaluates the three best PDP configurations.
- **Known optimism, stated in the report.** The neural methods are compared on the same origins that score them; some safeguards (feature clipping, equal training budget, removal of failed members) were added after looking at test scores of earlier versions.

### 4. Report
```
cd report
python report_numbers.py      # checks every number and claim of report.tex against results/ (after a new run: lists what to update)
pdflatex report && bibtex report && pdflatex report && pdflatex report
```
The two figures are drawn by section 8.6 of `SPATIAL-STUDY.ipynb` into `figures/spatial/`, where the report reads them. `report_numbers.py` recomputes every number of the text, Tables I–III and Appendix A (about 70) from the aggregate files, prints `UPDATE` with the new text for any that changed, and tests the qualitative claims (e.g. which method is best); it exits with 0 when everything matches.

### Where each result in the report comes from

| In the report | Source |
| --- | --- |
| Fig. 1 (data efficiency) and Fig. 2 (cars vs. test station) | `figures/spatial/fig_data_efficiency.pdf`, `fig_stations.pdf` (section 8.6 of the spatial study, from `aggregates.csv`) |
| Recalibrated coverage, uncertainty components, station bias | `results/spatial/aggregates.csv` (recalibrated variant; car and station groups) |
| Comparison of the methods (block-bootstrap intervals) | `results/spatial/paired_differences.csv`, `bootstrap_ci.csv` |
| Wins over the nine other split strategies | `results/spatial/paired_wins.csv` |
| Table I (mean ± SD over the 5 draws or seeds) | `results/spatial/aggregates.csv` (columns `crps`, `crps_sd`, ...) |
| Hyperparameters, ablation (β-NLL, dropout, ensemble size); Appendix A (Table III, member removal) | `results/spatial/method_tables/tuning_*.csv`, `ablation_pdp.csv`, `ensemble_size.csv`, `summary_*ensemble.csv` (column `member_val_nll_all`); `results/temporal/tuning_*.csv`, `best_configs.json` |
| Data description (counts, means, blocks) | `results/spatial/method_tables/split_summary.csv`, `subset_sizes.csv`; also printed in section 1 of the spatial study |
| Table II (seven-day forecast: skill, day 1, origins won, coverage) | `results/temporal/backtest_summary.csv` (variant `w`), `results/temporal/skill_by_horizon.csv` |
| Forecast details (per-origin coverage and bias, car and station scores, observed-weather upper bound, ensemble minus PDP) | `results/temporal/backtest_per_origin.csv`, `backtest_by_group.csv`, `backtest_summary_by_group.csv`; also printed in sections 8–9 of the temporal study |
| Gradient-boosting instability (not reported) | `results/temporal/recalibration.csv` |

## Confidentiality: what must never be committed
- `data/`: the measurements and everything derived from them row by row (`data/private/`: test predictions, split block lists, the hourly forecast, executed notebooks). The whole folder is excluded by `.gitignore`.
- **Notebook outputs**: printed tables in a saved notebook come from the data. `RUN-STUDIES.py` leaves the notebooks without outputs; if you ran a notebook by hand, clear its outputs before committing:
  ```
  jupyter nbconvert --clear-output --inplace SPATIAL-STUDY.ipynb TEMPORAL-STUDY.ipynb
  ```

`results/` and `figures/` contain only aggregates: every table is checked at the end of each notebook (no row-level column, no group of fewer than 30 measurements), and no figure plots a single measurement, a place or a station name. The supervisors approved publishing results and figures, but not the data. Before pushing, check `git status` for anything outside the notebooks, `RUN-STUDIES.py`, `results/`, `figures/` and `report/`.
