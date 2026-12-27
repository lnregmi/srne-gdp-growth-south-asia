"""06 - The proposed ensemble SRNE for seeds 0-4 (Sections 2.3-2.7, 3.4-3.7; Tables 6-9, Fig. 3).

Each seed runs rq6_srne.py in a fresh process (about 5 min per seed on 2 cores):
stage 1 fits the Student-t level and the deviation ensembles at every origin, stage 2 forms the
regime weights, the regime-conditional densities, the scores and the tests.
Pass --reuse-stage1 to keep data/processed/srne_stage1*.csv from an earlier run.

Writes data/processed/srne_forecasts.csv (seed 0), srne_forecasts_seed{1..4}.csv, table31-33 per seed,
table40_srne_seed_robustness.csv, table41_srne_by_country.csv and results/figures/fig3_accuracy.png.
"""
import os, sys, subprocess
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _paths import PROC, FIG
from _style import apply_style
import matplotlib.pyplot as plt

for s in range(5):
    suf = "" if s == 0 else f"_seed{s}"
    if "--reuse-stage1" not in sys.argv:
        p = os.path.join(PROC, f"srne_stage1{suf}.csv")
        if os.path.exists(p):
            os.remove(p)
    subprocess.run([sys.executable, os.path.join(HERE, "rq6_srne.py")], check=True, env={**os.environ, "SRNE_SEED": str(s)})
    print("seed", s, "done", flush=True)

# ---- seed robustness (Table 7 ranges) and accuracy by economy (Table 9)
rows = []
for s in range(5):
    suf = "" if s == 0 else f"_seed{s}"
    sc = pd.read_csv(os.path.join(PROC, f"table31_srne_scores{suf}.csv"))
    te = pd.read_csv(os.path.join(PROC, f"table32_srne_tests{suf}.csv"))
    sa = sc[sc["sample"] == "South Asia (6)"].set_index("model"); t = te[te["sample"] == "South Asia (6)"]
    r = dict(seed=s, SRNE_RMSE=sa.loc["SRNE", "RMSE"], PE_RMSE=sa.loc["PE", "RMSE"], NPE_RMSE=sa.loc["NPE", "RMSE"],
             AR_RMSE=sa.loc["AR", "RMSE"], SRNE_CRPS=sa.loc["SRNE", "CRPS_regime"], PE_CRPS=sa.loc["PE", "CRPS_regime"],
             AR_CRPS=sa.loc["AR", "CRPS_regime"], SRNE_cov80=sa.loc["SRNE", "cov80_regime"])
    for b in ["PE", "NPE", "AR"]:
        for loss, tag in (("squared error", "SE"), ("CRPS (regime density)", "CRPS")):
            r[f"pNW_{tag}_vs_{b}"] = t[(t.b == b) & (t.test == "DM year-averaged " + loss)].p_nw.iloc[0]
    rows.append(r)
pd.DataFrame(rows).to_csv(os.path.join(PROC, "table40_srne_seed_robustness.csv"), index=False)

F = pd.read_csv(os.path.join(PROC, "srne_forecasts.csv"))
SA6 = ["NPL", "IND", "BGD", "LKA", "PAK", "BTN"]
E = F[(F.year >= 2000) & F.country.isin(SA6) & F[["SRNE", "AR", "PE", "NPE"]].notna().all(1)]
rows = []
for c, g in E.groupby("country"):
    r = dict(country=c, n=len(g))
    for m in ["SRNE", "AR", "PE", "NPE"]:
        r["RMSE_" + m] = np.sqrt(((g.y - g[m]) ** 2).mean()); r["CRPS_" + m] = g["crpsK_" + m].mean()
    rows.append(r)
pd.DataFrame(rows).set_index("country").to_csv(os.path.join(PROC, "table41_srne_by_country.csv"))

# ---- Fig. 3 (drawn by figures.py)
import figures
apply_style()
fig = figures.fig3_accuracy(PROC); fig.savefig(os.path.join(FIG, "fig3_accuracy.png")); plt.close(fig)
