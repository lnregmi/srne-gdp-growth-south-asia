"""08 - Explanation of the ensemble (Sections 2.10 and 3.8; Figs. 4 and 5).

Fig. 4: score weight of the Student-t level, Student-t against Gaussian level of Nepal, regime weights.
Fig. 5: Shapley attribution (SHAP) and partial dependence of the random forest on the pooled panel
        and of the random forest of the six-month Nepali nowcast.
Writes data/processed/score_weights.csv, table_explain_*.csv, table26/27, pd_curves.csv and results/figures/fig4, fig5 (PDF)
(drawn by figures.py).
"""
import os, sys, pickle
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _paths import RAW, PROC, FIG
from _style import apply_style
import global_panel as G
import rq6_srne as S
import matplotlib.pyplot as plt

# ============================================================ Fig. 4: level and combination stages
R = pd.read_csv(os.path.join(PROC, "srne_forecasts.csv"))
g25 = float(R.loc[R.year == 2025, "gamma"].iloc[0])                       # step of the last origin
frames, wld, countries = G.load(RAW)
GR = frames["growth"][countries.index].sort_index()
rows = []
for c in GR.columns:
    ap, e, s, ll = S.gas_filter(GR[c].values.astype(float), g25)
    rows.append(pd.DataFrame(dict(country=c, year=GR.index.values, y=GR[c].values, alpha=ap, e=e, s=s)))
W = pd.concat(rows, ignore_index=True).dropna(subset=["e", "s"])
W["z"] = W.e / W.s; W["w"] = (S.NU + 1) / (S.NU + W.z ** 2)
W.to_csv(os.path.join(PROC, "score_weights.csv"), index=False)
band = pd.cut(W.z.abs(), [0, 1, 2, 3, np.inf], right=False)
B = W.groupby(band, observed=True).w.agg(["count", "mean"]); B.index = B.index.astype(str)
B.to_csv(os.path.join(PROC, "table_explain_score_weight_bands.csv")); print("step", g25); print(B.round(3))

def gauss_filter(y, gamma):
    a_pred = np.full(len(y), np.nan); obs = np.where(~np.isnan(y))[0]; start = obs[4]; a = np.median(y[obs[:5]])
    for t in range(start + 1, len(y)):
        a_pred[t] = a
        if not np.isnan(y[t]):
            a = a + gamma * (y[t] - a)
    return a_pred

y = GR["NPL"].values.astype(float)
NP = pd.DataFrame(dict(year=GR.index.values, y=y, level_t=S.gas_filter(y, g25)[0], level_gauss=gauss_filter(y, g25)))
NP = NP[NP.year >= 2005]; NP.to_csv(os.path.join(PROC, "table_explain_nepal_levels.csv"), index=False)
print(NP[NP.year.between(2015, 2022)].round(2).to_string(index=False))

wc = ["w_GAS", "w_GAS_NPE", "w_GAS_PE", "w_AR"]
E = R[(R.year >= 2000) & R[wc].notna().all(1) & R.surp.notna()].copy()
Q = E[wc].describe(percentiles=[0.05, 0.5, 0.95]).T
Q["corr_sd10"] = E[wc].corrwith(E.sd10).values
Q.to_csv(os.path.join(PROC, "table_explain_regime_weights.csv")); print(len(E), "forecasts"); print(Q.round(3))
n21 = E[(E.country == "NPL") & (E.year == 2021)][wc].values[0]; print("Nepal 2021", np.round(n21, 3))

# ============================================================ Fig. 5: SHAP and partial dependence
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
P = pd.read_csv(os.path.join(PROC, "global_panel_wdi2025.csv")); tr = P[P.y.notna()]
Ztr, _, ytr = G.prep(tr[G.FEATS], tr[G.FEATS].iloc[:5], tr.y.values)
rf = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=0).fit(Ztr, ytr)
idx = np.random.default_rng(0).choice(len(Ztr), 1500, replace=False)
gimp = pd.Series(np.abs(shap.TreeExplainer(rf).shap_values(Ztr[idx])).mean(0), index=G.FEATS).sort_values(ascending=False)

I = pickle.load(open(os.path.join(PROC, "nowcast_inputs.pkl"), "rb"))
mon, ta, jjas, g, ind = I["mon"], I["ta"], I["jjas"], I["g"], I["ind"]
order = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]
fxr = pd.read_excel(os.path.join(RAW, "Exchange-rate.xlsx"), header=None).iloc[4:]
fxr["fylab"] = fxr[0].ffill(); fxr = fxr[fxr[1].notna()].copy()
fxr["fy"] = fxr.fylab.astype(str).str.strip().str[:4].astype(int) + 1
fxr["h"] = fxr[1].astype(str).str.strip().str[:3].str.lower().map({m: i + 1 for i, m in enumerate(order)})
fxr["USD"] = pd.to_numeric(fxr[4], errors="coerce"); fx = fxr[fxr.h.notna() & (fxr.fy >= 1990)].set_index(["fy", "h"]).USD
fy_months = [(8, -1), (9, -1), (10, -1), (11, -1), (12, -1), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)]
m_ = mon.set_index(["fy", "h"]); NOW = ["y1", "ind1", "credit", "m2", "tour", "fxdep", "rain"]; h = 6; rows = []
for t in range(1999, 2026):
    try:
        cr = (m_.loc[(t, h), "CREDIT"] / m_.loc[(t - 1, h), "CREDIT"] - 1) * 100; m2 = (m_.loc[(t, h), "M2"] / m_.loc[(t - 1, h), "M2"] - 1) * 100
        mths = fy_months[:h - 1]; cur = sum(ta.loc[t + o, mm] for mm, o in mths); prv = sum(ta.loc[t - 1 + o, mm] for mm, o in mths)
        fxc = np.mean([fx.loc[(t, k)] for k in range(1, h)]); fxp = np.mean([fx.loc[(t - 1, k)] for k in range(1, h)])
    except KeyError:
        continue
    rows.append(dict(year=t, y=g.loc[t], y1=g.loc[t - 1], ind1=ind.loc[t - 1], credit=cr, m2=m2, tour=(cur / prv - 1) * 100,
                     fxdep=(fxc / fxp - 1) * 100, rain=(jjas.loc[t - 1] / jjas.loc[t - 31:t - 2].mean() - 1) * 100))
BN = pd.DataFrame(rows).set_index("year")
rfn = RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5, random_state=0).fit(BN[NOW].values, BN.y.values)
nimp = pd.Series(np.abs(shap.TreeExplainer(rfn).shap_values(BN[NOW].values)).mean(0), index=NOW).sort_values(ascending=False)
pd.DataFrame({"global_feature": gimp.index, "global_mean_abs_shap": gimp.values}).to_csv(os.path.join(PROC, "table26_shap_global.csv"), index=False)
pd.DataFrame({"nepal_feature": nimp.index, "nepal_mean_abs_shap": nimp.values}).to_csv(os.path.join(PROC, "table27_shap_nepal.csv"), index=False)
print(gimp.round(3)); print(nimp.round(3))
pdn = {f: partial_dependence(rfn, BN[NOW].values, [NOW.index(f)], grid_resolution=20) for f in ["credit", "rain"]}
lo_, hi_ = tr[G.FEATS].quantile(0.01), tr[G.FEATS].quantile(0.99)
Xc = tr[G.FEATS].clip(lo_, hi_, axis=1).fillna(tr[G.FEATS].median()); mu, sd = Xc.mean(), Xc.std(ddof=0)
pdg = {f: partial_dependence(rf, Ztr[idx], [G.FEATS.index(f)], grid_resolution=20) for f in ["y1", "m10", "wld1"]}

rows = []
for f in ["y1", "m10", "wld1"]:
    r = pdg[f]; rows.append(pd.DataFrame(dict(model="global", feature=f, value=r["grid_values"][0] * sd[f] + mu[f], pd=r["average"][0])))
for f in ["credit", "rain"]:
    r = pdn[f]; rows.append(pd.DataFrame(dict(model="nepal", feature=f, value=r["grid_values"][0], pd=r["average"][0])))
pd.concat(rows, ignore_index=True).to_csv(os.path.join(PROC, "pd_curves.csv"), index=False)

import figures
apply_style()
for fn, name in ((figures.fig4_srne_explanation, "fig4_srne_explanation"), (figures.fig5_shap_explanation, "fig5_shap_explanation")):
    fig = fn(PROC); fig.savefig(os.path.join(FIG, name + ".pdf")); plt.close(fig)
