"""02 - Simulation of Section 2.11: NPE against PE under five known processes (Table 3, Fig. 2).

5 processes x 3 training sizes x 200 replications = 3,000 fits (about 15 min on 2 cores).
Writes data/processed/sim_results.csv, data/processed/table21_simulation.csv, results/figures/fig2_simulation.png
"""
import os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, FIG
from _style import apply_style, goodness_arrow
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

apply_style()
names = {"L": "Linear", "S": "Linear + shocks", "T": "Threshold", "U": "Inverted-U", "I": "Interaction"}
order = ["L", "S", "T", "U", "I"]; ns = [30, 60, 300]
cols = {30: "#c6dbef", 60: "#6baed6", 300: "#08519c"}; hatch = {30: "", 60: "//", 300: ""}; mk = {30: "o", 60: "s", 300: "^"}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
x = np.arange(5); w = 0.26
for k, n in enumerate(ns):
    v = [T[(T.DGP == d) & (T.n == n)].NPE_win_share.iloc[0] for d in order]
    r = [T[(T.DGP == d) & (T.n == n)].ratio_NPE_PE.iloc[0] for d in order]
    ax[0].bar(x + (k - 1) * w, v, w, color=cols[n], edgecolor="#333333", hatch=hatch[n], lw=0.5, label=f"n = {n}")
    ax[1].plot(x + (k - 1) * w, r, ls="none", marker=mk[n], ms=6, color=cols[n], mec="#333333", mew=0.6, label=f"n = {n}")
ax[0].axhline(50, color="#6B6B6B", ls="--", lw=0.8); ax[0].set_ylabel("Replications NPE better [%]"); ax[0].set_ylim(0, 105)
ax[1].axhline(1, color="#6B6B6B", ls="--", lw=0.8); ax[1].set_ylabel("Test RMSE ratio NPE / PE [\u2013]"); ax[1].set_ylim(0.945, 1.025)
ax[1].grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
for a in ax:
    a.set_xticks(x); a.set_xticklabels([names[d] for d in order], rotation=25, ha="right")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside upper center", ncols=3, frameon=False)
goodness_arrow(ax[1], "lower = NPE better", loc="upper left")
for a, lab in zip(ax, "ab"):
    a.text(0.5, -0.48, f"{lab})", transform=a.transAxes, ha="center")
fig.savefig(os.path.join(FIG, "fig2_simulation.png")); plt.close(fig)
