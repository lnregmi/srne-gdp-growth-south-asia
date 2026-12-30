"""04 - Expanding-window forecasts of the pooled ensembles and benchmarks, seeds 0-4 (Section 2.8).

Origins 1990-2025; NPE (RF, ERT, HGB, kNN), PE (OLS, ridge, LASSO, Bayesian ridge, MLP), AR, RW, MEAN10.
About 3 min per seed on 2 cores. Writes data/processed/global_forecasts.csv (seed 0) and global_forecasts_seed{1..4}.csv.
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC
import global_panel as G

P = pd.read_csv(os.path.join(PROC, "global_panel_wdi2025.csv"))
for s in range(5):
    name = "global_forecasts.csv" if s == 0 else f"global_forecasts_seed{s}.csv"
    G.run(P, seed=s, verbose=False).to_csv(os.path.join(PROC, name), index=False)
    print("seed", s, "done", flush=True)
