
"""
psne_aci.py — Pooled Shock-aware Nonparametric Ensemble with Adaptive Conformal Inference
for annual real GDP growth forecasting (one-step-ahead, expanding-window rolling origin).

Input: long-format DataFrame with columns
    country, year, growth   (real GDP growth, %)
    + optional exogenous columns (e.g. remit_growth, partner_growth, shock)
Layer 1: per-country AR(p) linear base (p in {1,2} by AIC, OLS)       -> L_t, residual N_t
Layer 2: pooled nonparametric learners on residuals of all countries, similarity-weighted to target
         QRF (random forest, quantile weights), QET (extra trees, quantile weights),
         GP (Gaussian process), kNN analog ensemble                    -> predictive samples
Layer 3: Hedge weights on CRPS (with floor)                            -> combined predictive distribution
Layer 4: Adaptive conformal inference on the combined quantiles        -> interval with long-run coverage
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from scipy import stats

# ---------- Layer 1: linear base ----------
def fit_ar(y, pmax=2):
    """OLS AR(p) with intercept; p chosen by AIC. Returns (p, coef, fitted array aligned to y with NaN)."""
    best = None
    for p in range(1, pmax + 1):
        if len(y) <= p + 5: continue
        Y = y[p:]; X = np.column_stack([np.ones(len(Y))] + [y[p - j - 1:len(y) - j - 1] for j in range(p)])
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = Y - X @ b; n = len(Y)
        aic = n * np.log(res @ res / n) + 2 * (p + 1)
        if best is None or aic < best[0]: best = (aic, p, b)
    _, p, b = best
    fitted = np.full(len(y), np.nan)
    for t in range(p, len(y)):
        fitted[t] = b[0] + sum(b[j + 1] * y[t - j - 1] for j in range(p))
    return p, b, fitted

def ar_forecast(y, p, b):
    return b[0] + sum(b[j + 1] * y[len(y) - j - 1] for j in range(p))

# ---------- feature construction ----------
def build_rows(df, T, exog):
    """For every country, fit AR on years <= T; return training rows (target = residual, t <= T)
    and the one-step forecast row (t = T+1) with L_hat."""
    train, fc = [], {}
    for k, g in df.groupby("country"):
        g = g.sort_values("year").set_index("year")
        gt = g.loc[:T]
        y = gt["growth"].values
        if len(y) < 15: continue
        p, b, fitted = fit_ar(y)
        r = y - fitted
        yrs = gt.index.values
        def feat(i, r_hist, y_hist, ex_row):  # features for year index i using info up to i-1
            f = [r_hist[i - 1], r_hist[i - 2], y_hist[i - 1]]
            f += [ex_row[c] for c in exog]
            return f
        exl = gt[exog].shift(1) if exog else None   # exogenous lagged one year
        for i in range(p + 2, len(y)):
            if np.isnan(r[i - 2]) or (exog and exl.iloc[i].isna().any()): continue
            train.append([k, yrs[i]] + feat(i, r, y, exl.iloc[i] if exog else {}) + [r[i]])
        if T + 1 in g.index:
            rr = np.append(r, np.nan); yy = np.append(y, np.nan)
            exrow = gt[exog].iloc[-1] if exog else {}
            fc[k] = dict(x=feat(len(y), rr, yy, exrow), L=ar_forecast(y, p, b), y=g.loc[T + 1, "growth"])
    cols = ["country", "year", "r1", "r2", "g1"] + [f"{c}_l1" for c in exog] + ["target"]
    return pd.DataFrame(train, columns=cols), fc

# ---------- Layer 2: learners giving weighted predictive samples ----------
def tree_quantile_samples(model, Xtr, ytr, x):
    leaves_tr = model.apply(Xtr); leaves_x = model.apply(x.reshape(1, -1))[0]
    w = np.zeros(len(ytr))
    for j in range(leaves_tr.shape[1]):
        m = leaves_tr[:, j] == leaves_x[j]; w[m] += 1.0 / m.sum()
    return ytr, w / w.sum()

def learner_samples(name, Xtr, ytr, wtr, x, rng):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z, z = (Xtr - mu) / sd, (x - mu) / sd
    if name == "QRF":
        m = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=-1).fit(Z, ytr, sample_weight=wtr)
        v, w = tree_quantile_samples(m, Z, ytr, z); w = w * wtr; return v, w / w.sum()
    if name == "QET":
        m = ExtraTreesRegressor(300, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=-1).fit(Z, ytr, sample_weight=wtr)
        v, w = tree_quantile_samples(m, Z, ytr, z); w = w * wtr; return v, w / w.sum()
    if name == "GP":
        kern = C(1.0) * RBF(np.ones(Z.shape[1])) + WhiteKernel(1.0)
        m = GaussianProcessRegressor(kern, normalize_y=True, random_state=0).fit(Z, ytr)
        mean, std = m.predict(z.reshape(1, -1), return_std=True)
        s = rng.normal(mean[0], std[0], 400); return s, np.full(400, 1 / 400)
    if name == "kNN":
        d = np.sqrt(((Z - z) ** 2).sum(1)); k = min(15, len(d))
        idx = np.argsort(d)[:k]; w = wtr[idx] / (d[idx] + 0.25)
        return ytr[idx], w / w.sum()
    raise ValueError(name)

# ---------- utilities ----------
def wquantile(s, w, q):
    o = np.argsort(s); s, w = s[o], w[o]; cw = np.cumsum(w) - 0.5 * w; cw /= w.sum()
    return np.interp(q, cw, s)

def crps(s, w, y):
    o = np.argsort(s); s, w = s[o], w[o] / w.sum()
    t1 = np.sum(w * np.abs(s - y))
    F = np.cumsum(w); t2 = np.sum(F[:-1] * (1 - F[:-1]) * np.diff(s))   # 0.5 E|X-X'| for weighted samples
    return t1 - t2

def dm_test(e1, e2, h=1):
    """Diebold–Mariano with Harvey–Leybourne–Newbold correction, squared loss. Negative = model 1 better."""
    d = e1 ** 2 - e2 ** 2; n = len(d); dbar = d.mean()
    v = np.var(d, ddof=0) / n
    stat = dbar / np.sqrt(v); stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), n - 1)

# ---------- full rolling evaluation ----------
def run(df, target, exog=(), start_year=2000, learners=("QRF", "QET", "GP", "kNN"),
        alpha=0.2, gamma=0.05, eta=0.5, w_min=0.05, bandwidth=1.5, pooled=True, seed=0):
    exog = list(exog); rng = np.random.default_rng(seed)
    years = sorted(df.loc[df.country == target, "year"].unique())
    origins = [T for T in years if T + 1 in years and T + 1 > start_year]
    W = np.ones(len(learners)) / len(learners); a_t = alpha
    out = []
    for T in origins:
        tr, fc = build_rows(df, T, exog)
        if target not in fc: continue
        if not pooled: tr = tr[tr.country == target]
        F = [c for c in tr.columns if c not in ("country", "year", "target")]
        Xtr, ytr = tr[F].values.astype(float), tr["target"].values.astype(float)
        x = np.array(fc[target]["x"], float); L = fc[target]["L"]; y = fc[target]["y"]
        # similarity weights to target's current feature vector
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        dist2 = (((Xtr - mu) / sd - (x - mu) / sd) ** 2).sum(1)
        wtr = np.exp(-dist2 / (2 * bandwidth ** 2 * Xtr.shape[1]))
        wtr[tr.country.values == target] = np.maximum(wtr[tr.country.values == target], 1.0)  # own history full weight
        S = [learner_samples(n, Xtr, ytr, wtr, x, rng) for n in learners]
        # combined mixture (Hedge weights from previous origins)
        cs = np.concatenate([s for s, _ in S]); cw = np.concatenate([w * W[i] for i, (_, w) in enumerate(S)])
        cs = cs + L
        point = float(np.sum(cs * cw) / cw.sum())
        eq_point = L + np.mean([np.sum(s * w) for s, w in S])
        a_use = np.clip(a_t, 0.005, 0.995)
        lo, hi = wquantile(cs, cw, a_use / 2), wquantile(cs, cw, 1 - a_use / 2)
        lo0, hi0 = wquantile(cs, cw, alpha / 2), wquantile(cs, cw, 1 - alpha / 2)
        crps_m = np.array([crps(s + L, w, y) for s, w in S])
        row = dict(year=T + 1, actual=y, RW=df[(df.country == target) & (df.year == T)].growth.iloc[0],
                   AR=L, EqEns=eq_point, PSNE=point, lo=lo, hi=hi, lo_model=lo0, hi_model=hi0,
                   alpha_t=a_t, crps_PSNE=crps(cs, cw, y))
        for i, n in enumerate(learners):
            row[n] = L + np.sum(S[i][0] * S[i][1]); row["w_" + n] = W[i]
        out.append(row)
        # Layer 4: ACI update; Layer 3: Hedge update
        miss = float(not (lo <= y <= hi)); a_t = a_t + gamma * (alpha - miss)
        W = W * np.exp(-eta * crps_m); W = W / W.sum(); W = np.maximum(W, w_min); W = W / W.sum()
    return pd.DataFrame(out)

def summarize(res, models=("RW", "AR", "QRF", "QET", "GP", "kNN", "EqEns", "PSNE"), bench="AR"):
    rows = []
    for m in models:
        e = res["actual"] - res[m]
        dm, p = dm_test(e.values, (res["actual"] - res[bench]).values) if m != bench else (np.nan, np.nan)
        rows.append(dict(model=m, RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)), DM_vs_AR=dm, p_DM=p))
    t = pd.DataFrame(rows)
    cov = dict(ACI_coverage=np.mean((res.actual >= res.lo) & (res.actual <= res.hi)),
               ACI_width=np.mean(res.hi - res.lo),
               model_coverage=np.mean((res.actual >= res.lo_model) & (res.actual <= res.hi_model)),
               model_width=np.mean(res.hi_model - res.lo_model), mean_CRPS=res.crps_PSNE.mean(), n=len(res))
    return t, cov
