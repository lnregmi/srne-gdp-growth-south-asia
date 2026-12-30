"""
SRNE: score-driven, regime-weighted nonparametric density ensemble (Sections 2.3-2.7 of the paper).

Stage 1 (fit):  Student-t GAS local level per country; deviation models (NPE on d, PE on d) at origins 1990-2025.
Stage 2 (eval): regime-weighted combination, regime-conditional densities, scores and tests for Nepal, South Asia, global.
Usage: python rq6_srne.py
"""
import os, sys, glob, warnings, numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, RAW
H = PROC
import global_panel as gp

CACHE = PROC
NU, GRID, K = 5.0, np.round(np.arange(0.05, 0.951, 0.05), 2), 200
SA6 = ["NPL", "IND", "BGD", "LKA", "PAK", "BTN"]
SEED = int(os.environ.get("SRNE_SEED", "0")); SUF = "" if SEED == 0 else f"_seed{SEED}"


# ---------------------------------------------------------------- Stage 1a: GAS local level
def robust_scale(h):
    h = h[~np.isnan(h)]
    if len(h) < 3:
        return 2.0
    return max(0.5, 1.4826 * np.median(np.abs(h - np.median(h))))


def gas_filter(y, gamma):
    """y: growth by consecutive years (NaN allowed). Returns alpha_pred (before y_t), e_t, s_t, loglik_t."""
    n = len(y); a_pred = np.full(n, np.nan); e = np.full(n, np.nan); s = np.full(n, np.nan); ll = np.full(n, np.nan)
    obs = np.where(~np.isnan(y))[0]
    if len(obs) < 6:
        return a_pred, e, s, ll
    start = obs[min(4, len(obs) - 1)]
    a = np.median(y[obs[:5]])
    for t in range(start + 1, n):
        a_pred[t] = a
        s[t] = robust_scale(y[max(0, t - 10):t])
        if np.isnan(y[t]):
            continue
        e[t] = y[t] - a
        z2 = e[t] ** 2 / s[t] ** 2
        ll[t] = -np.log(s[t]) - (NU + 1) / 2 * np.log1p(z2 / NU)
        a = a + gamma * (NU + 1) / (NU + z2) * e[t]
    return a_pred, e, s, ll


def gas_all(G):
    """G: year x country growth. Returns dict gamma -> long frame (country, year, alpha, e, s, ll)."""
    out = {}
    for g in GRID:
        rows = []
        for c in G.columns:
            y = G[c].values.astype(float)
            ap, e, s, ll = gas_filter(y, g)
            rows.append(pd.DataFrame(dict(country=c, year=G.index.values, alpha=ap, e=e, s=s, ll=ll)))
        out[g] = pd.concat(rows, ignore_index=True)
    return out


# ---------------------------------------------------------------- Stage 1b: deviation models
def fit_stage1():
    folder = RAW
    frames, wld, countries = gp.load(folder)
    P = gp.build(frames, wld, countries)
    G = frames["growth"][countries.index].sort_index()
    GA = gas_all(G)
    LL = pd.DataFrame({g: GA[g].groupby("year").ll.sum() for g in GRID})       # year x gamma, pooled log-lik
    res, gam = [], []
    for T in range(1990, 2026):
        g = GRID[int(np.argmax(LL.loc[LL.index < T].sum().values))]
        gam.append(dict(origin=T, gamma=g))
        A = GA[g][["country", "year", "alpha", "e", "s"]].copy()
        A["surp"] = A.groupby("country").e.shift(1) / A.groupby("country").s.shift(1)   # last standardised error
        Q = P.merge(A[["country", "year", "alpha", "surp"]], on=["country", "year"], how="left")
        Q["gap1"] = Q.y1 - Q.alpha
        Q = Q[Q.alpha.notna()]
        tr = Q[(Q.year < T) & Q.y.notna()]; te = Q[(Q.year == T) & Q.y.notna()]
        if len(te) == 0:
            continue
        F = gp.FEATS + ["alpha", "gap1"]
        Ztr, Zte, dtr = gp.prep(tr[F], te[F], (tr.y - tr.alpha).values)
        pr = gp.fit_predict(Ztr, dtr, Zte, seed=SEED)
        d = te[["country", "region", "year", "y", "alpha", "surp", "wld1", "sd10"]].copy()
        d["gamma"] = g
        d["GAS"] = d.alpha
        d["GAS_NPE"] = d.alpha + pr["NPE"]
        d["GAS_PE"] = d.alpha + pr["PE"]
        for m in gp.NONPAR + gp.PARAM:
            d["dev_" + m] = pr[m]
        res.append(d)
        print(T, "gamma", g, len(tr), len(te), flush=True)
    R = pd.concat(res, ignore_index=True)
    R.to_csv(CACHE + f"/srne_stage1{SUF}.csv", index=False)
    pd.DataFrame(gam).to_csv(CACHE + f"/srne_gamma{SUF}.csv", index=False)
    return R


# ---------------------------------------------------------------- Stage 2: combination, densities, scores
COMP = ["GAS", "GAS_NPE", "GAS_PE", "AR"]


def crps_sorted(s, y):
    s = np.sort(s); n = len(s)
    return np.mean(np.abs(s - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n ** 2


def regime_weights(R, models_for_density):
    """kNN-state weights (SRNE) and regime-conditional density CRPS for each model; past = years < T only."""
    st = ["wld1", "surp", "sd10"]
    srne = np.full(len(R), np.nan); dens = {m: np.full(len(R), np.nan) for m in models_for_density}
    cov = {m: np.full(len(R), np.nan) for m in models_for_density}
    W = np.full((len(R), len(COMP)), np.nan)
    for T in sorted(R.year.unique()):
        past = R[(R.year < T) & R[COMP + st].notna().all(1)]
        cur = R[(R.year == T)]
        if len(past) < K:
            continue
        mu, sd = past[st].mean(), past[st].std()
        Zp = ((past[st] - mu) / sd).values
        Ep = (past[COMP].values - past.y.values[:, None]) ** 2
        Ed = {m: (past.y - past[m]).values for m in models_for_density}
        for i, row in cur.iterrows():
            if row[st].isna().any():
                continue
            z = ((row[st] - mu) / sd).values.astype(float)
            nn = np.argpartition(((Zp - z) ** 2).sum(1), K)[:K]
            w = 1 / (Ep[nn].mean(0) + 1e-6); w /= w.sum(); W[i] = w
            f = row[COMP].values.astype(float)
            if not np.isnan(f).any():
                srne[i] = f @ w
            for m in models_for_density:
                if m == "SRNE":
                    continue
                if np.isnan(row[m]):
                    continue
                e = Ed[m][nn]; e = e[~np.isnan(e)]
                smp = row[m] + e
                dens[m][i] = crps_sorted(smp, row.y)
                lo, hi = np.quantile(smp, [0.1, 0.9]); cov[m][i] = float(lo <= row.y <= hi)
    R["SRNE"] = srne
    for j, c in enumerate(COMP):
        R["w_" + c] = W[:, j]
    return dens, cov


def ablations(R):
    R["SRNE_EQ"] = R[COMP].mean(1, skipna=False)
    g = np.full(len(R), np.nan)
    for T in sorted(R.year.unique()):
        past = R[(R.year < T) & (R.year >= T - 10) & R[COMP].notna().all(1)]
        if len(past) < K:
            continue
        w = 1 / (((past[COMP].values - past.y.values[:, None]) ** 2).mean(0) + 1e-6); w /= w.sum()
        idx = R.index[(R.year == T)]
        g[idx] = R.loc[idx, COMP].values @ w
    R["SRNE_GLOB"] = g
    from evaluate_tools import combo
    R.sort_values(["country", "year"], inplace=True); R.reset_index(drop=True, inplace=True)
    combo(R, COMP, "SRNE_CTRY")


def crps_rq2(R, m, start=2000, min_own=8):
    """RQ2 rule: own-country past OOS errors (>=8) else global pool of past errors; sorted-formula CRPS."""
    e = (R.y - R[m]); cr = np.full(len(R), np.nan); cv = np.full(len(R), np.nan)
    for c, g in R.groupby("country"):
        ec = e[g.index].values
        for k, i in enumerate(g.index):
            if R.year[i] < start or np.isnan(R[m][i]):
                continue
            past = ec[:k][~np.isnan(ec[:k])]
            if len(past) < min_own:
                past = e[(R.year < R.year[i])].dropna().values
            smp = R[m][i] + past; cr[i] = crps_sorted(smp, R.y[i])
            lo, hi = np.quantile(smp, [0.1, 0.9]); cv[i] = float(lo <= R.y[i] <= hi)
    return cr, cv


def hln_dm(l1, l2):
    d = np.asarray(l1) - np.asarray(l2); n = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=1) / n) * np.sqrt((n - 1) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)


def clark_west(y, f_small, f_big):
    adj = (y - f_small) ** 2 - ((y - f_big) ** 2 - (f_small - f_big) ** 2); n = len(adj)
    t = adj.mean() / np.sqrt(adj.var(ddof=1) / n)
    return t, stats.t.sf(t, n - 1)


def nw_var(d, lag=2):
    u = d - d.mean(); n = len(d); v = u @ u / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return v


def fluct_cv(mu, draws=20000, steps=1000, seed=0):
    rng = np.random.default_rng(seed)
    B = np.concatenate([np.zeros((draws, 1)), np.cumsum(rng.standard_normal((draws, steps)), 1) / np.sqrt(steps)], 1)
    w = int(round(mu * steps))
    stat = np.abs(B[:, w:] - B[:, :-w]).max(1) / np.sqrt(mu)
    return np.quantile(stat, 0.95)


def fluctuation(d, m=8):
    d = np.asarray(d, float); P = len(d); sig = np.sqrt(nw_var(d))
    F = np.array([d[j:j + m].sum() / (sig * np.sqrt(m)) for j in range(P - m + 1)])
    return F, fluct_cv(m / P)


def main():
    p1 = CACHE + f"/srne_stage1{SUF}.csv"
    S = pd.read_csv(p1) if os.path.exists(p1) else fit_stage1()
    B = pd.read_csv(CACHE + ("/global_forecasts.csv" if SEED == 0 else f"/global_forecasts_seed{SEED}.csv"))[["country", "year", "PE", "NPE", "AR", "RW", "MEAN10"]]
    R = S.merge(B, on=["country", "year"], how="left").sort_values(["year", "country"]).reset_index(drop=True)
    # Deviation from the protocol (Section 3.10 of the paper): clip every point forecast to the 1st-99th percentile of growth observed
    # before its year, the same range to which training targets are winsorised. Needed because AR explodes for NRU 1992-93.
    G = pd.read_csv(CACHE + "/global_forecasts.csv")[["year", "y"]]
    for T in sorted(R.year.unique()):
        lo, hi = np.nanquantile(G.y[G.year < T], [0.01, 0.99]) if (G.year < T).sum() > 100 else (-50, 50)
        ix = R.year == T
        for m in ["GAS", "GAS_NPE", "GAS_PE", "PE", "NPE", "AR", "RW", "MEAN10"]:
            R.loc[ix, m] = R.loc[ix, m].clip(lo, hi)
    MODELS = ["SRNE", "SRNE_EQ", "SRNE_GLOB", "SRNE_CTRY", "GAS_NPE", "GAS_PE", "GAS", "NPE", "PE", "AR", "RW", "MEAN10"]
    dens, cov = regime_weights(R, [m for m in MODELS if not m.startswith("SRNE")])
    # SRNE density: its own past errors at the nearest states (needs SRNE in the past pool) -> second pass
    d2, c2 = regime_weights_density_only(R, ["SRNE"])
    dens.update(d2); cov.update(c2)
    for m in MODELS:
        if m in dens:
            R["crpsK_" + m] = dens[m]; R["covK_" + m] = cov[m]
    ablations(R)
    for m in MODELS:
        R["crps2_" + m], R["cov2_" + m] = crps_rq2(R, m)
    R.to_csv((H if SEED == 0 else CACHE) + f"/srne_forecasts{SUF}.csv", index=False)

    E = R[(R.year >= 2000) & R[["SRNE", "SRNE_CTRY", "PE", "NPE", "AR", "GAS_NPE", "GAS_PE"]].notna().all(1)].copy()
    def score(D, tag):
        rows = []
        for m in MODELS:
            e = D.y - D[m]
            rows.append(dict(sample=tag, model=m, n=int(e.notna().sum()), RMSE=np.sqrt(np.nanmean(e ** 2)),
                             MAE=np.nanmean(np.abs(e)), CRPS_regime=D.get("crpsK_" + m, pd.Series(np.nan)).mean(),
                             cov80_regime=D.get("covK_" + m, pd.Series(np.nan)).mean(),
                             CRPS_rq2=D["crps2_" + m].mean(), cov80_rq2=D["cov2_" + m].mean()))
        return pd.DataFrame(rows)
    NP = E[E.country == "NPL"]; SA = E[E.country.isin(SA6)]
    T1 = pd.concat([score(NP, "Nepal"), score(SA, "South Asia (6)"), score(E, "Global")])
    T1.to_csv((H if SEED == 0 else CACHE) + f"/table31_srne_scores{SUF}.csv", index=False)

    # ---- tests
    tests = []
    for b in ["AR", "PE", "NPE"]:
        s, p = hln_dm((NP.y - NP.SRNE) ** 2, (NP.y - NP[b]) ** 2)
        tests.append(dict(sample="Nepal", test="HLN-DM squared error", a="SRNE", b=b, stat=s, p=p))
        s, p = hln_dm(NP.crpsK_SRNE, NP["crpsK_" + b])
        tests.append(dict(sample="Nepal", test="HLN-DM CRPS (regime density)", a="SRNE", b=b, stat=s, p=p))
    for fam in ["HLN-DM squared error", "HLN-DM CRPS (regime density)"]:
        idx = [i for i, t in enumerate(tests) if t["test"] == fam]
        ps = np.array([tests[i]["p"] for i in idx]); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
        for r, j in enumerate(o):
            run = max(run, min(1, (len(ps) - r) * ps[j])); adj[j] = run
        for i, a in zip(idx, adj):
            tests[i]["p_holm"] = a
    for c in COMP:
        t, p = clark_west(NP.y.values, NP[c].values, NP.SRNE.values)
        tests.append(dict(sample="Nepal", test="Clark-West (one-sided)", a="SRNE", b=c, stat=t, p=p))
    for tag, D in (("South Asia (6)", SA), ("Global", E)):
        for b in ["PE", "NPE", "AR", "GAS_PE"]:
            for loss, la, lb in (("squared error", (D.y - D.SRNE) ** 2, (D.y - D[b]) ** 2),
                                 ("CRPS (regime density)", D.crpsK_SRNE, D["crpsK_" + b])):
                d = (la - lb).groupby(D.year).mean().values
                s, p = stats.ttest_1samp(d, 0)[0], stats.ttest_1samp(d, 0)[1]
                snw = d.mean() / np.sqrt(nw_var(d) / len(d)); pnw = 2 * stats.t.sf(abs(snw), len(d) - 1)
                tests.append(dict(sample=tag, test="DM year-averaged " + loss, a="SRNE", b=b, stat=s, p=p, stat_nw=snw, p_nw=pnw))
    pd.DataFrame(tests).to_csv((H if SEED == 0 else CACHE) + f"/table32_srne_tests{SUF}.csv", index=False)

    # ---- fluctuation tests (South Asia, year-averaged squared-error differences)
    fl = []
    for a, b in (("SRNE", "PE"), ("SRNE", "AR"), ("GAS_NPE", "GAS_PE")):
        d = ((SA.y - SA[a]) ** 2 - (SA.y - SA[b]) ** 2).groupby(SA.year).mean()
        F, cv = fluctuation(d.values)
        for j, f in enumerate(F):
            fl.append(dict(a=a, b=b, window_start=int(d.index[j]), window_end=int(d.index[j + 7]), F=f, cv5=cv))
    pd.DataFrame(fl).to_csv((H if SEED == 0 else CACHE) + f"/table33_srne_fluctuation{SUF}.csv", index=False)
    pd.set_option("display.width", 220)
    print(T1.round(3).to_string(index=False)); print(pd.DataFrame(tests).round(4).to_string(index=False))
    FL = pd.DataFrame(fl); print(FL.groupby(["a", "b"]).agg(Fmin=("F", "min"), Fmax=("F", "max"), cv=("cv5", "first")))


def regime_weights_density_only(R, models):
    st = ["wld1", "surp", "sd10"]
    dens = {m: np.full(len(R), np.nan) for m in models}; cov = {m: np.full(len(R), np.nan) for m in models}
    for T in sorted(R.year.unique()):
        past = R[(R.year < T) & R[models + st].notna().all(1)]
        cur = R[R.year == T]
        if len(past) < K:
            continue
        mu, sd = past[st].mean(), past[st].std(); Zp = ((past[st] - mu) / sd).values
        for i, row in cur.iterrows():
            if row[st].isna().any():
                continue
            z = ((row[st] - mu) / sd).values.astype(float)
            nn = np.argpartition(((Zp - z) ** 2).sum(1), K)[:K]
            for m in models:
                if np.isnan(row[m]):
                    continue
                smp = row[m] + (past.y.values - past[m].values)[nn]
                dens[m][i] = crps_sorted(smp, row.y)
                lo, hi = np.quantile(smp, [0.1, 0.9]); cov[m][i] = float(lo <= row.y <= hi)
    return dens, cov


if __name__ == "__main__":
    main()
