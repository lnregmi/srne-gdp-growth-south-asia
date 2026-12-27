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

# ---- Fig. 3
rows = []
for s in range(5):
    suf = "" if s == 0 else f"_seed{s}"
    sa = pd.read_csv(os.path.join(PROC, f"table31_srne_scores{suf}.csv")); sa = sa[sa["sample"] == "South Asia (6)"].set_index("model")
    for m in ["SRNE", "NPE", "PE", "AR"]:
        rows.append(dict(seed=s, model=m, RMSE=sa.loc[m, "RMSE"], CRPS=sa.loc[m, "CRPS_regime"]))
SA = pd.DataFrame(rows).groupby("model")[["RMSE", "CRPS"]].agg(["mean", "min", "max"])
NP = F[(F.country == "NPL") & (F.year >= 2000)].sort_values("year")
apply_style()
FOC = "#1F4E9E"
col = {"SRNE": FOC, "NPE": "#7A7A7A", "PE": "#7A7A7A", "AR": "#3D3D3D", "MEAN10": "#7A7A7A"}
mk = {"SRNE": "o", "NPE": "s", "PE": "D", "AR": "^", "MEAN10": "v"}
fig, ax = plt.subplots(2, 2, figsize=(7.224, 5.2), layout="constrained")
order = ["AR", "PE", "NPE", "SRNE"]
for a, met, xl in ((ax[0, 0], "RMSE", "RMSE [pp]"), (ax[0, 1], "CRPS", "CRPS [pp]")):
    for i, m in enumerate(order):
        v = SA.loc[m, met]; lo, hi = max(0.0, v["mean"] - v["min"]), max(0.0, v["max"] - v["mean"])
        a.errorbar(v["mean"], i, xerr=[[lo], [hi]], fmt=mk[m], color=col[m], ms=6, capsize=2,
                   mfc=col[m] if m == "SRNE" else "white", mew=1.2)
        a.text(v["max"] + (0.012 if met == "RMSE" else 0.006), i, f"{v['mean']:.3f}", va="center", fontsize=7, color=col[m])
    a.set_yticks(range(4)); a.set_yticklabels(order); a.set_xlabel(xl)
    a.margins(x=0.3, y=0.18); a.grid(axis="x", color="0.9", lw=0.5); a.set_axisbelow(True)
ax[0, 0].set_title("South Asia, point forecast"); ax[0, 1].set_title("South Asia, density forecast")
nep = ["PE", "NPE", "SRNE", "MEAN10", "AR"]; a = ax[1, 0]
for i, m in enumerate(nep):
    r = np.sqrt(((NP.y - NP[m]) ** 2).mean())
    a.plot([r], [i], mk[m], color=col[m], ms=6, mfc=col[m] if m == "SRNE" else "white", mew=1.2)
    a.text(r + 0.012, i, f"{r:.2f}", va="center", fontsize=7, color=col[m])
a.set_yticks(range(len(nep))); a.set_yticklabels(nep); a.set_xlabel("RMSE [pp]")
a.margins(x=0.35, y=0.15); a.grid(axis="x", color="0.9", lw=0.5); a.set_axisbelow(True); a.set_title("Nepal, point forecast")
a = ax[1, 1]
for yr in (2016, 2017, 2020):
    a.axvspan(yr - 0.5, yr + 0.5, color="0.92", lw=0)
a.plot(NP.year, NP.y, "-", color="black", lw=1.3, label="Realised growth")
a.plot(NP.year, NP.AR, "--", color=col["AR"], lw=1.0, marker="^", ms=3, mfc="white", label="AR")
a.plot(NP.year, NP.SRNE, "-", color=FOC, lw=1.0, marker="o", ms=3, label="SRNE")
a.set_xlabel("Year"); a.set_ylabel("Real GDP growth [%]"); a.set_title("Nepal, realised and forecast growth"); a.set_ylim(-3.5, 12)
a.legend(loc="upper left", fontsize=8, ncols=3, handlelength=1.6, columnspacing=0.8)
for a_, l_ in zip(ax.flat, "abcd"):
    a_.text(0.5, -0.30, f"{l_})", transform=a_.transAxes, ha="center", va="top", fontsize=9)
fig.savefig(os.path.join(FIG, "fig3_accuracy.png")); plt.close(fig)
