"""02 - Simulation of Section 2.11: NPE against PE under five known processes (Table 3, Fig. 2).

5 processes x 3 training sizes x 200 replications = 3,000 fits (about 15 min on 2 cores).
Writes data/processed/sim_results.csv, data/processed/table21_simulation.csv, results/figures/fig2_simulation.pdf
"""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, FIG
from _style import apply_style
import sim
import matplotlib.pyplot as plt

out = os.path.join(PROC, "sim_results.csv")
if not os.path.exists(out) or "--rerun" in sys.argv:
    jobs = [(d, n, r) for d in "LTUIS" for n in (30, 60, 300) for r in range(200)]
    rows = Parallel(n_jobs=-1, verbose=2)(delayed(sim.one)(*j) for j in jobs)
    pd.DataFrame(rows).to_csv(out, index=False)
S = pd.read_csv(out)

rows = []
for (d, n), g in S.groupby(["dgp", "n"], sort=False):
    rows.append(dict(DGP=d, n=n, reps=len(g), RMSE_NPE=g.rmse_NPE.mean(), RMSE_PE=g.rmse_PE.mean(),
                     RMSE_ORACLE=g.rmse_ORACLE.mean(), ratio_NPE_PE=(g.rmse_NPE / g.rmse_PE).mean(),
                     NPE_win_share=(g.rmse_NPE < g.rmse_PE).mean() * 100))
T = pd.DataFrame(rows); T.to_csv(os.path.join(PROC, "table21_simulation.csv"), index=False)
print(T.round(3).to_string(index=False))

import figures
apply_style()
fig = figures.fig2_simulation(PROC); fig.savefig(os.path.join(FIG, "fig2_simulation.pdf")); plt.close(fig)
