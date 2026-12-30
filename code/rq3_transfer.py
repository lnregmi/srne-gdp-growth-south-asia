"""Monthly nowcast of Nepal (Section 2.9 of the paper), with and without the pooled forecast.
The transferred input is the seed-averaged global NPE (or PE) forecast for Nepal in year t, trained only on
country-years before t. It enters the Nepal nowcast as one extra feature."""
import os, sys, pickle, warnings, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as Ck
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nesba import fit_ar
warnings.filterwarnings("ignore")
from _paths import PROC, RAW
C = PROC; OUT = PROC
I = pickle.load(open(f"{C}/nowcast_inputs.pkl", "rb"))
mon, ta, jjas, g, ind = I["mon"], I["ta"], I["jjas"], I["g"], I["ind"]
# exchange rate re-parsed (FY label stripped of leading spaces; months matched by abbreviation)
D = RAW
order = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]
fxr = pd.read_excel(D + "/Exchange-rate.xlsx", header=None).iloc[4:]
fxr["fylab"] = fxr[0].ffill(); fxr = fxr[fxr[1].notna()].copy()
fxr["fy"] = fxr.fylab.astype(str).str.strip().str[:4].astype(int) + 1
fxr["h"] = fxr[1].astype(str).str.strip().str[:3].str.lower().map({m: i + 1 for i, m in enumerate(order)})
fxr["USD"] = pd.to_numeric(fxr[4], errors="coerce"); fx = fxr[fxr.h.notna() & (fxr.fy >= 1990)].set_index(["fy", "h"]).USD
GL = pd.read_csv(f"{C}/global_seedavg_scored.csv"); GL = GL[GL.country == "NPL"].set_index("year")
fy_months = [(8, -1), (9, -1), (10, -1), (11, -1), (12, -1), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)]
m_ = mon.set_index(["fy", "h"])

def feats(t, h):
    try:
        cr = (m_.loc[(t, h), "CREDIT"] / m_.loc[(t - 1, h), "CREDIT"] - 1) * 100
        m2 = (m_.loc[(t, h), "M2"] / m_.loc[(t - 1, h), "M2"] - 1) * 100
        mths = fy_months[:h - 1]
        cur = sum(ta.loc[t + o, mm] for mm, o in mths); prv = sum(ta.loc[t - 1 + o, mm] for mm, o in mths)
        fxc = np.mean([fx.loc[(t, k)] for k in range(1, h)]); fxp = np.mean([fx.loc[(t - 1, k)] for k in range(1, h)])
    except KeyError:
        return None
    base = jjas.loc[t - 31:t - 2].mean()
    return dict(y1=g.loc[t - 1], ind1=ind.loc[t - 1], credit=cr, m2=m2, tour=(cur / prv - 1) * 100,
                fxdep=(fxc / fxp - 1) * 100, rain=(jjas.loc[t - 1] / base - 1) * 100,
                glob=GL.NPE.get(t, np.nan), globpe=GL.PE.get(t, np.nan))

NOW = ["y1", "ind1", "credit", "m2", "tour", "fxdep", "rain"]

def zs(A, B):
    mu, sd = A.mean(), A.std() + 1e-9
    return ((A - mu) / sd).clip(-3, 3).values, ((B - mu) / sd).clip(-3, 3).values

def npe(Z, y, z):
    rf = RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5, random_state=0).fit(Z, y).predict(z)
    et = ExtraTreesRegressor(500, min_samples_leaf=3, max_features=0.5, random_state=0).fit(Z, y).predict(z)
    kn = KNeighborsRegressor(min(5, len(y)), weights="distance").fit(Z, y).predict(z)
    gp = GaussianProcessRegressor(Ck(1.0) * RBF(np.ones(Z.shape[1]), (1e-2, 1e3)) + WhiteKernel(1.0), normalize_y=True,
                                  random_state=0).fit(Z, y).predict(z)
    return float(np.mean([rf, et, kn, gp]))

def ridge(Z, y, z):
    return float(RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z, y).predict(z)[0])

rows = []
for h in (3, 6, 9):
    B = []
    for t in range(1999, 2026):
        f = feats(t, h)
        if f and not any(pd.isna(v) for k, v in f.items() if k in NOW):
            f.update(year=t, y=g.loc[t]); B.append(f)
    B = pd.DataFrame(B).set_index("year")
    for t in B.index:
        tr = B[(B.index < t)]
        if len(tr) < 10 or pd.isna(B.glob[t]):
            continue
        trg = tr[tr.glob.notna()]
        Z, z = zs(tr[NOW], B.loc[[t], NOW])
        r = dict(h=h, year=t, y=B.y[t], AR=fit_ar(g.loc[:t - 1].dropna().values)[1], RW=g.loc[t - 1],
                 MEAN10=g.loc[t - 10:t - 1].mean(), GLOBAL_NPE=B.glob[t], GLOBAL_PE=B.globpe[t],
                 RIDGE_now=ridge(Z, tr.y.values, z), NPE_now=npe(Z, tr.y.values, z))
        if len(trg) >= 8:   # transferred input available on enough training years
            Zg, zg = zs(trg[NOW + ["glob"]], B.loc[[t], NOW + ["glob"]])
            r["RIDGE_now_TL"] = ridge(Zg, trg.y.values, zg); r["NPE_now_TL"] = npe(Zg, trg.y.values, zg)
        rows.append(r)
N = pd.DataFrame(rows); N.to_csv(f"{OUT}/nowcast_transfer_forecasts.csv", index=False)

def hln(e1, e2):
    d = e1 ** 2 - e2 ** 2; n = len(d); s = d.mean() / np.sqrt(d.var(ddof=1) / n)
    s *= np.sqrt((n - 1) / n)
    return 2 * stats.t.sf(abs(s), n - 1)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

M = ["AR", "RW", "MEAN10", "GLOBAL_PE", "GLOBAL_NPE", "RIDGE_now", "RIDGE_now_TL", "NPE_now", "NPE_now_TL"]
tab = []
for excl in (False, True):
    for h, S in N.groupby("h"):
        S = S.dropna(subset=M)
        if excl:
            S = S[~S.year.isin([2016, 2020, 2021])]
        ps = []
        for m in M:
            e = S.y - S[m]
            base = {"RIDGE_now_TL": "RIDGE_now", "NPE_now_TL": "NPE_now"}.get(m)
            tab.append(dict(shock_years_excluded=excl, h_months=h, model=m, n=len(S), years=f"{S.year.min()}-{S.year.max()}",
                            RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(),
                            p_vs_AR=hln(e, S.y - S.AR) if m != "AR" else np.nan,
                            p_vs_no_transfer=hln(e, S.y - S[base]) if base else np.nan))
        sub = [r for r in tab if r["shock_years_excluded"] == excl and r["h_months"] == h and r["model"] != "AR"]
        for r, a in zip(sub, holm([r["p_vs_AR"] for r in sub])):
            r["p_vs_AR_holm"] = a
T = pd.DataFrame(tab); T.to_csv(f"{OUT}/table25_nepal_transfer.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
