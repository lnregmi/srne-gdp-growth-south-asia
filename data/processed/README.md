# Processed data

Written by the scripts in `code/`; each file can be rebuilt from `data/raw/`.

| File | Written by | Content |
|---|---|---|
| `global_panel_wdi2025.csv` | `01_build_panel.py` | 214 economies x 1960–2025: growth `y` and the predictors of Table 1 |
| `sim_results.csv` | `02_simulation.py` | test RMSE and MAE of every learner in each of the 3,000 simulation replications |
| `adewale_headtohead_predictions.csv` | `03_split_check_nigeria.py` | test-year predictions under both splits |
| `global_forecasts.csv`, `global_forecasts_seed{1..4}.csv` | `04_pooled_ensembles.py` | one-year-ahead forecasts of NPE, PE, their learners and AR, RW, MEAN10, origins 1990–2025 |
| `global_seedavg_scored.csv` | `05_evaluate_pooled.py` | seed-averaged forecasts with CRPS and coverage |
| `srne_forecasts.csv`, `srne_forecasts_seed{1..4}.csv` | `06_srne.py` | level, components, regime weights `w_*`, SRNE forecast, CRPS and coverage of every model |
| `nowcast_transfer_forecasts.csv`, `arc_forecasts.csv`, `nepal_srne_forecasts.csv` | `07_nepal.py` | Nepal nowcasts and the searched specifications |
| `score_weights.csv` | `08_explain.py` | score weight of every country-year |
| `table*.csv` | steps 02–08 | work tables; `09_paper_tables.py` assembles the paper's tables from them |

Units: growth, forecasts and errors in per cent or percentage points (pp); CRPS in pp.
