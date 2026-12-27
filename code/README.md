# Code

Run the numbered scripts in order from this folder (see the top-level README).
Each numbered script names, in its docstring, the section, tables and figures it rebuilds.

Modules imported by the numbered scripts:

| Module | Role |
|---|---|
| `_paths.py` | folders of the package, resolved from this file |
| `_style.py` | figure style: Times New Roman, one colour per model, panel labels below each panel |
| `figures.py` | draws Figs. 2-5 from the tables in `data/processed` |
| `global_panel.py` | loads the WDI files, builds the panel, fits the pooled learners (Table 2 settings) |
| `nesba.py` | AR benchmark with the order chosen by AIC (`fit_ar`) |
| `evaluate_tools.py` | CRPS, Diebold-Mariano (plain and Newey-West), model confidence set, combinations |
| `sim.py` | data-generating processes and learners of the simulation |
| `rq2_evaluate.py` | seed-averaged evaluation of the pooled ensembles |
| `rq3_transfer.py` | Nepal nowcast with the pooled forecast as an input |
| `rq5_adewale.py` | learners of Adewale et al. (2024) under both splits |
| `rq6_srne.py` | SRNE: score-driven level, deviation ensembles, regime weights, densities, tests |
| `rq7_arc.py` | AR-anchored designs searched for Nepal |
| `rq8_nepal_srne.py` | monthly-indicator SRNE for Nepal |
| `rq9_spa.py` | superior predictive ability test over the Nepal search |
