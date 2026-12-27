"""
altern.py - alternative nonparametric ensembles for one-year-ahead GDP growth, single country, expanding window.
All methods use the same lagged predictors (standardized on training years, clipped at +-3 SD) and the same
adaptive conformal inference layer (alpha=0.2, gamma=0.05). Each method returns a point forecast and a
predictive sample.

  EMP    ridge ARX + empirical distribution of its leave-one-out residuals (reference: ties the earlier NPE)
  BAG    bagged ridge: 200 moving-block bootstrap refits (block 3); sample = bootstrap prediction + LOO residual
  KTIME  kernel time-varying ridge: exponential time weights (half-life 10 years); weighted LOO residuals
  KSTATE kernel state-weighted ridge: Gaussian kernel on predictor distance (bandwidth = median distance)
  COMBG  global combination of AR, RW, ridge, 10-year mean; weights 1/MSE of past out-of-sample errors
  COMBK  state-dependent combination: same candidates, weights 1/MSE over the 10 nearest past states (kNN)
"""
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV, Ridge
from nesba import fit_ar, wq, crps

ALPHAS = np.logspace(-2, 3, 30)


def zscore(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0, ddof=1) + 1e-9
    return np.clip((X - mu) / sd, -3, 3)


def loo_resid(Z, y, alpha, w=None):
    n = len(y); e = np.empty(n)
    for j in range(n):
        m = np.arange(n) != j
        e[j] = y[j] - Ridge(alpha=alpha).fit(Z[m], y[m], sample_weight=None if w is None else w[m]).predict(Z[j:j + 1])[0]
    return e


def ridge_point_dist(Z, y, z, w=None):
    rb = RidgeCV(alphas=ALPHAS).fit(Z, y, sample_weight=w)
    e = loo_resid(Z, y, rb.alpha_, w)
    pw = np.ones(len(e)) / len(e) if w is None else w / w.sum()
    return float(rb.predict(z[None])[0]), e, pw, rb.alpha_


def bagged(Z, y, z, rng, B=200, block=3):
    rb = RidgeCV(alphas=ALPHAS).fit(Z, y); n = len(y)
    e = loo_resid(Z, y, rb.alpha_)
    preds = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        preds[b] = Ridge(alpha=rb.alpha_).fit(Z[idx], y[idx]).predict(z[None])[0]
    samp = preds[rng.integers(0, B, 1000)] + e[rng.integers(0, n, 1000)]
    return float(preds.mean()), samp, np.full(1000, 1e-3)


def run_country(d, cols, years=range(1985, 2024), min_train=15, alpha=0.2, gamma=0.05, seed=0):
    rng = np.random.default_rng(seed)
    d = d.sort_values("year").reset_index(drop=True)
    yv = d.growth.values; X = d[cols].values.astype(float); yrs = d.year.values
    ok = ~np.isnan(X).any(1) & ~np.isnan(yv)
    # rolling out-of-sample candidate forecasts for the combinations (from the first year with >=10 rows)
    cand = {}
    for i in range(len(d)):
        tr = np.flatnonzero(ok[:i])
        if not ok[i] or len(tr) < 10:
            continue
        Z = zscore(X, tr); hist = yv[:i][~np.isnan(yv[:i])]
        rp = RidgeCV(alphas=ALPHAS).fit(Z[tr], yv[tr]).predict(Z[i:i + 1])[0]
        cand[i] = dict(AR=fit_ar(hist)[1], RW=hist[-1], RIDGE=rp, MEAN=hist[-10:].mean())
    names = ["AR", "RW", "RIDGE", "MEAN"]
    a_t = {}; out = []
    for i in range(len(d)):
        if yrs[i] not in years or not ok[i]:
            continue
        tr = np.flatnonzero(ok[:i])
        if len(tr) < min_train:
            continue
        Z = zscore(X, tr); z = Z[i]; Ztr, ytr = Z[tr], yv[tr]
        res = {}
        p, e, pw, _ = ridge_point_dist(Ztr, ytr, z); res["EMP"] = (p, p + e, pw)
        p, s, w = bagged(Ztr, ytr, z, rng); res["BAG"] = (p, s, w)
        age = yrs[i] - yrs[tr]; wt = 0.5 ** (age / 10.0)
        p, e, pw, _ = ridge_point_dist(Ztr, ytr, z, wt); res["KTIME"] = (p, p + e, pw)
        dist = np.sqrt(((Ztr - z) ** 2).sum(1)); h = np.median(dist) + 1e-9; ws = np.exp(-0.5 * (dist / h) ** 2) + 1e-3
        p, e, pw, _ = ridge_point_dist(Ztr, ytr, z, ws); res["KSTATE"] = (p, p + e, pw)
        past = [k for k in sorted(cand) if k < i]
        if len(past) >= 8 and i in cand:
            F = np.array([[cand[k][m] for m in names] for k in past]); E = yv[past][:, None] - F
            f_now = np.array([cand[i][m] for m in names])
            for tag, rows in (("COMBG", np.arange(len(past))),
                              ("COMBK", np.argsort(np.sqrt(((Z[past] - z) ** 2).sum(1)))[:min(10, len(past))])):
                mse = (E[rows] ** 2).mean(0) + 1e-6; wm = (1 / mse) / (1 / mse).sum()
                samp = np.concatenate([f_now[m] + E[:, m] for m in range(len(names))])
                sw = np.concatenate([np.full(len(past), wm[m] / len(past)) for m in range(len(names))])
                res[tag] = (float(f_now @ wm), samp, sw)
        hist = yv[:i][~np.isnan(yv[:i])]
        for tag, (p, s, w) in res.items():
            a = np.clip(a_t.get(tag, alpha), 0.005, 0.995)
            lo, hi = wq(s, w, a / 2), wq(s, w, 1 - a / 2)
            out.append(dict(year=yrs[i], method=tag, actual=yv[i], point=p, lo=lo, hi=hi,
                            q10=wq(s, w, 0.1), crps=crps(s, w, yv[i]), AR=fit_ar(hist)[1], RW=hist[-1]))
            miss = float(not (lo <= yv[i] <= hi)); a_t[tag] = a_t.get(tag, alpha) + gamma * (alpha - miss)
    return pd.DataFrame(out)
