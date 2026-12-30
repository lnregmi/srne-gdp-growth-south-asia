"""Shared evaluation tools: empirical CRPS, combinations, DM tests (plain, Newey-West), model confidence set."""
import numpy as np, pandas as pd
from scipy import stats


def combo(R, cands, name, min_past=5):
    """Country-level inverse-MSE combination from past out-of-sample errors only."""
    out = np.full(len(R), np.nan)
    for c, g in R.groupby("country"):
        E = (g[cands].values - g.y.values[:, None]) ** 2; F = g[cands].values
        for k, i in enumerate(g.index):
            past = E[:k]; past = past[~np.isnan(past).any(1)]
            if len(past) < min_past or np.isnan(F[k]).any():
                continue
            w = 1 / (past.mean(0) + 1e-6); out[i] = F[k] @ (w / w.sum())
    R[name] = out


def crps_emp(samples, y):
    s = np.sort(samples)
    return np.mean(np.abs(s - y)) - 0.5 * np.mean(np.abs(s[:, None] - s[None, :]))


def add_crps(R, models, start=2000, min_own=8):
    """Predictive sample = point + own-country past OOS errors (>=8), else the global pool of past errors."""
    for m in models:
        e = R.y - R[m]; cr = np.full(len(R), np.nan); cov = np.full(len(R), np.nan)
        for c, g in R.groupby("country"):
            ec = e[g.index].values
            for k, i in enumerate(g.index):
                if R.year[i] < start or np.isnan(R[m][i]):
                    continue
                past = ec[:k][~np.isnan(ec[:k])]
                if len(past) < min_own:
                    past = e[(R.year < R.year[i])].dropna().values
                s = R[m][i] + past; cr[i] = crps_emp(s, R.y[i])
                lo, hi = np.quantile(s, [0.1, 0.9]); cov[i] = float(lo <= R.y[i] <= hi)
        R["crps_" + m] = cr; R["cov_" + m] = cov


def dm_plain(d):
    d = np.asarray(d, float); n = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=1) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


def dm_nw(d, lag=2):
    """DM with Newey-West long-run variance (Driscoll-Kraay type when d is a cross-section average per year)."""
    d = np.asarray(d, float); n = len(d); u = d - d.mean()
    v = u @ u / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    s = d.mean() / np.sqrt(v / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


def mcs(L, names, alpha=0.10, B=2000, block=3, seed=0):
    """Model confidence set (Hansen, Lunde, Nason 2011), T_max statistic, moving-block bootstrap over time.
    L: T x M loss matrix. Returns dict name -> MCS p-value (models with p >= alpha are in the set)."""
    rng = np.random.default_rng(seed)
    T = L.shape[0]; nb = int(np.ceil(T / block))
    idx = np.array([np.concatenate([np.arange(s, s + block) for s in rng.integers(0, T - block + 1, nb)])[:T] for _ in range(B)])
    live = list(range(L.shape[1])); pvals = {}; pmax = 0.0
    while len(live) > 1:
        Ls = L[:, live]
        dbar = (Ls - Ls.mean(1, keepdims=True)).mean(0)
        boot = np.array([(Ls[ix] - Ls[ix].mean(1, keepdims=True)).mean(0) for ix in idx])
        var = ((boot - dbar) ** 2).mean(0) + 1e-12
        t = dbar / np.sqrt(var); Tmax = t.max()
        Tb = ((boot - dbar) / np.sqrt(var)).max(1)
        p = (Tb >= Tmax).mean(); pmax = max(pmax, p)
        worst = live[int(np.argmax(t))]
        pvals[names[worst]] = pmax
        if p >= alpha:          # the remaining models form the set; their p-value is at least pmax
            for k in live:
                pvals[names[k]] = pmax
            return pvals
        live.remove(worst)
    if len(live) == 1:
        pvals[names[live[0]]] = 1.0
    return pvals
