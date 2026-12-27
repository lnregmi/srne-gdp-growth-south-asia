"""rq8_nepal_srne.py - RQ8 (PROTOCOL.md): Nepal monthly-indicator SRNE; primary model N-SRNE fixed in advance."""
import os, sys, pickle, warnings, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as Ck
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, RAW
H = PROC
from nesba import fit_ar
import rq6_srne as r6
warnings.filterwarnings("ignore")
C = r6.CACHE
I = pickle.load(open(f"{C}/nowcast_inputs.pkl", "rb"))
mon, ta, jjas, g, ind = I["mon"], I["ta"], I["jjas"], I["g"], I["ind"]
order = ["aug", "sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul"]
fxr = pd.read_excel(RAW + "/Exchange-rate.xlsx", header=None).iloc[4:]
fxr["fylab"] = fxr[0].ffill(); fxr = fxr[fxr[1].notna()].copy()
fxr["fy"] = fxr.fylab.astype(str).str.strip().str[:4].astype(int) + 1
fxr["h"] = fxr[1].astype(str).str.strip().str[:3].str.lower().map({m: i + 1 for i, m in enumerate(order)})
fxr["USD"] = pd.to_numeric(fxr[4], errors="coerce"); fx = fxr[fxr.h.notna() & (fxr.fy >= 1990)].set_index(["fy", "h"]).USD
fy_months = [(8, -1), (9, -1), (10, -1), (11, -1), (12, -1), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0)]
m_ = mon.set_index(["fy", "h"])
R6 = pd.read_csv(H + "/srne_forecasts.csv"); ALPHA = R6[R6.country == "NPL"].set_index("year").alpha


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
                fxdep=(fxc / fxp - 1) * 100, rain=(jjas.loc[t - 1] / base - 1) * 100)


NOW = ["y1", "ind1", "credit", "m2", "tour", "fxdep", "rain"]
FD = NOW + ["gap1"]


def zs(A, B):
    mu, sd = A.mean(), A.std() + 1e-9
    return ((A - mu) / sd).clip(-3, 3).values, ((B - mu) / sd).clip(-3, 3).values


def npe(Z, y, z):
    rf = RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5, random_state=0).fit(Z, y).predict(z)
    et = ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.5, random_state=0).fit(Z, y).predict(z)
    kn = KNeighborsRegressor(min(5, len(y)), weights="distance").fit(Z, y).predict(z)
    gp = GaussianProcessRegressor(Ck(1.0) * RBF(np.ones(Z.shape[1]), (1e-2, 1e3)) + WhiteKernel(1.0), normalize_y=True,
                                  random_state=0).fit(Z, y).predict(z)
    return np.mean([rf, et, kn, gp], 0)


def ridge(Z, y, z):
    return RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z, y).predict(z)


def corrected(tr, te, learner):
    """alpha + lambda * learner(d); lambda from leave-one-out predictions on the training years."""
    d = (tr.y - tr.alpha).values
    loo = np.empty(len(tr))
    for j in range(len(tr)):
        m = np.arange(len(tr)) != j
        Z, z = zs(tr[FD].iloc[m], tr[FD].iloc[[j]]); loo[j] = learner(Z, d[m], z)[0]
    lam = float(np.clip(loo @ d / (loo @ loo + 1e-9), 0, 1))
    Z, z = zs(tr[FD], te[FD]); c = learner(Z, d, z)[0]
    return te.alpha.iloc[0] + lam * c, lam


rows = []
for h in (3, 6, 9):
    B = []
    for t in range(1999, 2026):
        f = feats(t, h)
        if f and not any(pd.isna(v) for v in f.values()) and t in ALPHA.index and not pd.isna(ALPHA[t]):
            f.update(year=t, y=g.loc[t], alpha=ALPHA[t]); B.append(f)
    B = pd.DataFrame(B).set_index("year"); B["gap1"] = B.y1 - B.alpha
    for t in B.index:
        tr = B[B.index < t]
        if len(tr) < 10:
            continue
        te = B.loc[[t]]
        ar = fit_ar(g.loc[:t - 1].dropna().values)[1]
        cN, lN = corrected(tr, te, npe); cR, lR = corrected(tr, te, ridge)
        Z, z = zs(tr[NOW], te[NOW])
        rows.append(dict(h=h, year=t, y=B.y[t], AR=ar, MEAN10=g.loc[t - 10:t - 1].mean(), ALPHA=te.alpha.iloc[0],
                         A_NPE=cN, lam_npe=lN, A_RIDGE=cR, lam_ridge=lR,
                         N_SRNE=0.5 * (ar + cN), N_SRNE_RIDGE=0.5 * (ar + cR),
                         NPE_now=npe(Z, tr.y.values, z)[0], RIDGE_now=ridge(Z, tr.y.values, z)[0]))
        print(h, t, round(lN, 2), flush=True)
N = pd.DataFrame(rows); N.to_csv(H + "/nepal_srne_forecasts.csv", index=False)
M = ["N_SRNE", "A_NPE", "A_RIDGE", "N_SRNE_RIDGE", "ALPHA", "NPE_now", "RIDGE_now", "MEAN10", "AR"]


def crps_own(S, m, min_past=5):
    out = []
    for k in range(len(S)):
        past = (S.y - S[m]).values[:k]
        out.append(r6.crps_sorted(S[m].values[k] + past, S.y.values[k]) if len(past) >= min_past else np.nan)
    return np.array(out)


tab, tests = [], []
for excl in (False, True):
    for h, S in N.groupby("h"):
        S = S.sort_values("year").reset_index(drop=True)
        cr = {m: crps_own(S, m) for m in M}
        if excl:
            keep = ~S.year.isin([2016, 2020, 2021]); S = S[keep].reset_index(drop=True); cr = {m: v[keep.values] for m, v in cr.items()}
        for m in M:
            e = S.y - S[m]
            tab.append(dict(shock_years_excluded=excl, h_months=h, model=m, n=len(S), years=f"{S.year.min()}-{S.year.max()}",
                            RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(), CRPS=np.nanmean(cr[m]),
                            n_crps=int((~np.isnan(cr[m])).sum())))
        s, p = r6.hln_dm(((S.y - S.N_SRNE) ** 2).values, ((S.y - S.AR) ** 2).values)
        t_cw, p_cw = r6.clark_west(S.y.values, S.AR.values, S.N_SRNE.values)
        tests.append(dict(shock_years_excluded=excl, h_months=h, test="HLN-DM squared error, N-SRNE vs AR",
                          mean_loss_diff=((S.y - S.N_SRNE) ** 2 - (S.y - S.AR) ** 2).mean(), stat=s, p=p))
        tests.append(dict(shock_years_excluded=excl, h_months=h, test="Clark-West one-sided, N-SRNE vs AR", stat=t_cw, p=p_cw))
TT = pd.DataFrame(tests)
for excl in (False, True):
    ix = TT.index[(TT.shock_years_excluded == excl) & TT.test.str.startswith("HLN")]
    ps = TT.loc[ix, "p"].values; o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(ps) - k) * ps[i])); adj[i] = run
    TT.loc[ix, "p_holm"] = adj
T = pd.DataFrame(tab); T.to_csv(H + "/table36_nepal_srne.csv", index=False); TT.to_csv(H + "/table37_nepal_srne_tests.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(3).to_string(index=False)); print(TT.round(4).to_string(index=False))
print(N.groupby("h")[["lam_npe", "lam_ridge"]].describe().round(2).to_string())
