"""Nigeria check of Section 3.2 (Table 4): the design of Adewale et al. (2024), random split against time order."""
import os, warnings, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as Ck
from xgboost import XGBRegressor
warnings.filterwarnings("ignore")
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, RAW
H = PROC
F = ["health_exp", "net_migration", "population", "life_exp", "electricity", "internet"]

def load():
    ng = pd.read_csv(f"{RAW}/nigeria_adewale_indicators.csv")
    npl = pd.read_csv(f"{RAW}/nepal_indicators.csv").set_index("year").loc[2000:2021].reset_index()
    npl = npl.rename(columns={"gdp_level": "gdp_const"})
    return {"Nigeria": ng, "Nepal": npl}

def the_hybrid(Xtr, ytr, Xte, seed):
    """Trend-aware hybrid ensemble: ridge on log GDP + gated nonparametric correction of its LOO residuals."""
    sc = StandardScaler().fit(Xtr); Z, z = sc.transform(Xtr), sc.transform(Xte)
    ly = np.log(ytr); rb = RidgeCV(alphas=np.logspace(-4, 3, 40)).fit(Z, ly)
    n = len(ly); loo = np.empty(n)
    for j in range(n):
        m = np.arange(n) != j
        loo[j] = Ridge(alpha=rb.alpha_).fit(Z[m], ly[m]).predict(Z[j:j + 1])[0]
    r = ly - loo
    def corr(Zt, rt, Zq):
        rf = RandomForestRegressor(100, min_samples_leaf=2, random_state=seed).fit(Zt, rt).predict(Zq)
        et = ExtraTreesRegressor(100, min_samples_leaf=2, random_state=seed).fit(Zt, rt).predict(Zq)
        gp = GaussianProcessRegressor(Ck(1.0) * RBF(np.ones(Zt.shape[1]), (1e-2, 1e3)) + WhiteKernel(1e-2),
                                      normalize_y=True, random_state=seed).fit(Zt, rt).predict(Zq)
        return np.mean([rf, et, gp], 0)
    # gate: leave-one-out correction predictions on the training years
    c_loo = np.array([corr(Z[np.arange(n) != j], r[np.arange(n) != j], Z[j:j + 1])[0] for j in range(n)])
    lam = float(np.clip(c_loo @ r / (c_loo @ c_loo + 1e-12), 0, 1))
    base = rb.predict(z)
    return np.exp(base + lam * corr(Z, r, z)), np.exp(base), lam

def models(Xtr, ytr, Xte, seed):
    out = {}
    out["RF (Adewale)"] = RandomForestRegressor(100, random_state=seed).fit(Xtr, ytr).predict(Xte)
    out["XGBoost (Adewale)"] = XGBRegressor(n_estimators=100, random_state=seed, verbosity=0).fit(Xtr, ytr).predict(Xte)
    sc = StandardScaler().fit(Xtr)
    out["LR (Adewale)"] = LinearRegression().fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
    out["RF on log GDP"] = np.exp(RandomForestRegressor(100, random_state=seed).fit(Xtr, np.log(ytr)).predict(Xte))
    hyb, base, lam = the_hybrid(Xtr, ytr, Xte, seed)
    out["Ridge on log GDP (THE base)"] = base; out["THE (proposed)"] = hyb
    return out, lam

def metrics(y, p):
    e = y - p
    return dict(R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), RMSE_bn=np.sqrt((e ** 2).mean()) / 1e9,
                MAE_bn=np.abs(e).mean() / 1e9, MAPE=np.mean(np.abs(e / y)) * 100)

if __name__ == "__main__":
    data = load(); rows = []; preds = []
    for cname, d in data.items():
        for target in ("gdp_const", "gdp_curr"):
            if target not in d:
                continue
            X, y = d[F].values.astype(float), d[target].values.astype(float)
            # chronological split: train 2000-2017, test 2018-2021
            tr, te = d.year.values <= 2017, d.year.values >= 2018
            out, lam = models(X[tr], y[tr], X[te], 0)
            for m, p in out.items():
                rows.append(dict(country=cname, target=target, split="chronological", model=m, lam=lam, **metrics(y[te], p)))
                preds += [dict(country=cname, target=target, model=m, year=int(yr), actual=a, pred=b) for yr, a, b in zip(d.year[te], y[te], p)]
            # random 18/4 splits, 30 repetitions
            acc = {}
            for s in range(30):
                rng = np.random.default_rng(s); te_i = rng.choice(len(y), 4, replace=False); tr_m = np.ones(len(y), bool); tr_m[te_i] = False
                o, lam_s = models(X[tr_m], y[tr_m], X[te_i], s)
                for m, p in o.items():
                    acc.setdefault(m, []).append(metrics(y[te_i], p))
            for m, L in acc.items():
                L = pd.DataFrame(L)
                rows.append(dict(country=cname, target=target, split="random (30 repeats)", model=m, lam=np.nan,
                                 R2=L.R2.median(), RMSE_bn=L.RMSE_bn.mean(), MAE_bn=L.MAE_bn.mean(), MAPE=L.MAPE.mean()))
            print(cname, target, "done", flush=True)
    T = pd.DataFrame(rows); T.to_csv(f"{H}/table30_adewale_headtohead.csv", index=False)
    pd.DataFrame(preds).to_csv(f"{H}/adewale_headtohead_predictions.csv", index=False)
    pd.set_option("display.width", 250); print(T.round(3).to_string(index=False))
