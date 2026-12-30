
"""
nesba.py - Nonparametric Ensemble with Sparse Bayesian feature selection and Adaptive conformal intervals
One-year-ahead real GDP growth forecasting for a single country (Nepal), expanding-window rolling origin.

Input CSV (one row per year): year, gdp_growth [%], optional gdp_level, predictor columns.
Every predictor enters lagged by one year; trending level predictors should be given as growth rates or differences.
"""
import warnings, numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import ARDRegression, LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

# ---------------- Layer 1: AR base ----------------
def fit_ar(y, pmax=2):
    best = None
    for p in range(1, pmax + 1):
        Y = y[p:]; X = np.column_stack([np.ones(len(Y))] + [y[p - j - 1:len(y) - j - 1] for j in range(p)])
        b, *_ = np.linalg.lstsq(X, Y, rcond=None); res = Y - X @ b
        aic = len(Y) * np.log(res @ res / len(Y)) + 2 * (p + 1)
        if best is None or aic < best[0]: best = (aic, p, b)
    _, p, b = best
    fitted = np.full(len(y), np.nan)
    for t in range(p, len(y)): fitted[t] = b[0] + sum(b[j + 1] * y[t - j - 1] for j in range(p))
    fc = b[0] + sum(b[j + 1] * y[len(y) - j - 1] for j in range(p))
    return fitted, fc

# ---------------- Layer 2: SBL-ARD selection ----------------
def sbl_select(Z, r, threshold_lambda=1e3):
    m = ARDRegression(threshold_lambda=threshold_lambda, fit_intercept=True, max_iter=500).fit(Z, r)
    keep = np.flatnonzero(np.abs(m.coef_) > 1e-6)
    return keep if len(keep) else np.array([int(np.argmax(np.abs(np.corrcoef(Z.T, r)[-1, :-1])))])

# ---------------- Layer 3: learners -> weighted samples of the residual ----------------
def _leaf_weights(model, Ztr, z):
    lt, lx = model.apply(Ztr), model.apply(z[None])[0]; w = np.zeros(len(Ztr))
    for j in range(lt.shape[1]):
        m = lt[:, j] == lx[j]; w[m] += 1 / m.sum()
    return w / w.sum()

def learner(name, Ztr, r, z, rng, bart_draws=300):
    if name == "QRF":
        m = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=-1).fit(Ztr, r)
        return r, _leaf_weights(m, Ztr, z)
    if name == "ERT":
        m = ExtraTreesRegressor(300, min_samples_leaf=5, max_features=0.6, random_state=0, n_jobs=-1).fit(Ztr, r)
        return r, _leaf_weights(m, Ztr, z)
    if name == "GPR":
        k = C(1.0) * RBF(np.ones(Ztr.shape[1]), length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1.0)
        m = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(Ztr, r)
        mu, sd = m.predict(z[None], return_std=True); s = rng.normal(mu[0], sd[0], 400)
        return s, np.full(400, 1 / 400)
    if name == "kNN":
        d = np.sqrt(((Ztr - z) ** 2).sum(1)); idx = np.argsort(d)[:min(15, len(d))]; w = 1 / (d[idx] + 0.25)
        return r[idx], w / w.sum()
    if name == "BART":
        import pymc as pm, pymc_bart as pmb
        with pm.Model() as mod:
            X = pm.Data("X", Ztr)
            mu = pmb.BART("mu", X, r, m=50)
            sig = pm.HalfNormal("sig", 2.0)
            pm.Normal("y", mu, sig, observed=r, shape=mu.shape)
            idata = pm.sample(draws=bart_draws, tune=bart_draws, chains=2, cores=1, random_seed=0,
                              progressbar=False, compute_convergence_checks=False)
        with mod:
            pm.set_data({"X": z[None]})
            pp = pm.sample_posterior_predictive(idata, var_names=["y"], random_seed=0, progressbar=False)
        s = pp.posterior_predictive["y"].values.reshape(-1)
        return s, np.full(len(s), 1 / len(s))
    raise ValueError(name)

# ---------------- utilities ----------------
def wq(s, w, q):
    o = np.argsort(s); s, w = s[o], w[o] / w.sum(); c = np.cumsum(w) - 0.5 * w
    return np.interp(q, c, s)

def crps(s, w, y):
    o = np.argsort(s); s, w = s[o], w[o] / w.sum(); F = np.cumsum(w)
    return np.sum(w * np.abs(s - y)) - np.sum(F[:-1] * (1 - F[:-1]) * np.diff(s))

def dm_test(e1, e2, h=1):
    d = e1 ** 2 - e2 ** 2; n = len(d)
    s = d.mean() / np.sqrt(np.var(d) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)

def design(df, cols):
    """Rows t with target y_t and predictors at t-1 (lagged exog + lagged growth)."""
    d = df.sort_values("year").reset_index(drop=True)
    X = d[cols].shift(1); X["y_lag1"] = d["gdp_growth"].shift(1)
    return d["year"].values, d["gdp_growth"].values, X

# ---------------- NESBA rolling evaluation ----------------
def run_nesba(df, predictors, a24_cols, first_forecast=2000,
              learners=("BART", "QRF", "ERT", "GPR", "kNN"), alpha=0.2, gamma=0.05,
              eta=0.5, w_min=0.05, use_sbl=True, hedge=True, interval="aci", seed=0, bart_draws=300, verbose=True, min_train=15, base="ar", norm="standard", loo=False, gate=False):
    rng = np.random.default_rng(seed)
    years, y, X = design(df, predictors)
    Xa = design(df, a24_cols)[2] if a24_cols else None
    W = np.ones(len(learners)) / len(learners); a_t = alpha; past_err = []; out = []; hp, hu = [], []
    for i, yr in enumerate(years):
        if yr < first_forecast: continue
        tr = np.arange(i)                                  # years before the forecast year
        ok = tr[X.iloc[tr].notna().all(1).values]
        if len(ok) < min_train: continue
        if base == "ridge":
            # regularized ARX base: lagged predictors and lagged growth enter jointly (clipped at +-3 SD)
            from sklearn.linear_model import RidgeCV
            okr = ok
            from sklearn.preprocessing import RobustScaler
            sc = (RobustScaler() if norm == "robust" else StandardScaler()).fit(X.iloc[okr])
            Z = np.clip(sc.transform(X.iloc[okr]), -3, 3); z = np.clip(sc.transform(X.iloc[[i]]), -3, 3)[0]
            rb = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z, y[okr])
            Lhat = float(rb.predict(z[None])[0])
            if loo:   # cross-fitted (leave-one-out) residuals: the target the layer must predict out of sample
                from sklearn.linear_model import Ridge
                yo = y[okr]; pl = np.empty(len(yo))
                for j in range(len(yo)):
                    msk = np.arange(len(yo)) != j
                    pl[j] = Ridge(alpha=rb.alpha_).fit(Z[msk], yo[msk]).predict(Z[j:j + 1])[0]
                r = yo - pl
            else:
                r = y[okr] - rb.predict(Z)
        else:
            fitted, Lhat = fit_ar(y[:i])
            okr = ok[~np.isnan(fitted[ok])]
            r = y[okr] - fitted[okr]
            sc = StandardScaler().fit(X.iloc[okr]); Z = sc.transform(X.iloc[okr]); z = sc.transform(X.iloc[[i]])[0]
        keep = sbl_select(Z, r) if use_sbl else np.arange(Z.shape[1])
        Zs, zs = Z[:, keep], z[keep]
        if norm == "robust":   # standardized residual target, back-transformed after the learners
            rm, rsd = r.mean(), r.std() + 1e-9
            S = [((v * rsd + rm), w) for v, w in (learner(n, Zs, (r - rm) / rsd, zs, rng, bart_draws) for n in learners)]
        else:
            S = [learner(n, Zs, r, zs, rng, bart_draws) for n in learners]
        Wuse = W if hedge else np.ones(len(learners)) / len(learners)
        cs = np.concatenate([s for s, _ in S]) + Lhat
        cw = np.concatenate([w * Wuse[k] for k, (_, w) in enumerate(S)])
        point = float(np.sum(cs * cw) / cw.sum())
        pr = point - Lhat; lam = 1.0
        if gate:   # validated gate: slope of realized on predicted residual over past origins, clipped to [0, 1]
            lam = float(np.clip(np.dot(hp, hu) / np.dot(hp, hp), 0, 1)) if len(hp) >= 5 and np.dot(hp, hp) > 0 else 0.0
            cs = cs + (lam - 1) * pr; point = Lhat + lam * pr
        if interval == "aci":
            a = np.clip(a_t, 0.005, 0.995); lo, hi = wq(cs, cw, a / 2), wq(cs, cw, 1 - a / 2)
        elif interval == "split" and len(past_err) >= 5:
            q = np.quantile(np.abs(past_err), 1 - alpha); lo, hi = point - q, point + q
        else:
            lo, hi = wq(cs, cw, alpha / 2), wq(cs, cw, 1 - alpha / 2)
        # benchmarks
        mlp = MLPRegressor(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000, random_state=0).fit(Z, r)
        rlag = np.column_stack([np.r_[np.nan, r[:-1]], np.r_[np.nan, np.nan, r[:-2]]]); okl = ~np.isnan(rlag).any(1)
        ann = MLPRegressor(hidden_layer_sizes=(5,), alpha=1.0, max_iter=3000, random_state=0).fit(rlag[okl], r[okl])
        if Xa is not None:
            okA = tr[Xa.iloc[tr].notna().all(1).values]
            scA = StandardScaler().fit(Xa.iloc[okA]); ZA = scA.transform(Xa.iloc[okA]); zA = scA.transform(Xa.iloc[[i]])
            import xgboost as xgb
            a24 = dict(
                A24_RF=RandomForestRegressor(300, random_state=0, n_jobs=-1).fit(ZA, y[okA]).predict(zA)[0],
                A24_XGB=xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0).fit(ZA, y[okA]).predict(zA)[0],
                A24_LR=LinearRegression().fit(ZA, y[okA]).predict(zA)[0])
        else:
            a24 = dict(A24_RF=np.nan, A24_XGB=np.nan, A24_LR=np.nan)
        row = dict(year=yr, actual=y[i], RW=y[i - 1], AR=fit_ar(y[:i])[1], BASE=Lhat, NESBA=point, lo=lo, hi=hi,
                   lo_model=wq(cs, cw, alpha / 2), hi_model=wq(cs, cw, 1 - alpha / 2),
                   crps=crps(cs, cw, y[i]), n_selected=len(keep),
                   selected="|".join(np.array(list(X.columns))[keep]),
                   MLP=Lhat + mlp.predict(z[None])[0],
                   ARIMA_ANN=Lhat + ann.predict(np.array([[r[-1], r[-2]]]))[0],
                   EqEns=Lhat + np.mean([np.sum(s * w) for s, w in S]), **a24)
        cm = np.array([crps(s + Lhat, w, y[i]) for s, w in S])
        for k, n in enumerate(learners): row[n] = Lhat + np.sum(S[k][0] * S[k][1]); row["w_" + n] = Wuse[k]
        out.append(row)
        if verbose: print(yr, round(y[i], 2), round(point, 2), f"[{lo:.2f},{hi:.2f}]", "sel", len(keep), flush=True)
        row["lam"] = lam; row["res_pred"] = pr
        hp.append(pr); hu.append(y[i] - Lhat)
        miss = float(not (lo <= y[i] <= hi)); a_t += gamma * (alpha - miss); past_err.append(y[i] - point)
        W = W * np.exp(-eta * cm); W /= W.sum(); W = np.maximum(W, w_min); W /= W.sum()
    return pd.DataFrame(out)

def summarize(res, models=("RW", "AR", "ARIMA_ANN", "MLP", "A24_RF", "A24_XGB", "A24_LR", "EqEns", "NESBA")):
    rows = []; naive = np.mean(np.abs(np.diff(res.actual.values)))
    eN = (res.actual - res.NESBA).values
    for m in models:
        if res[m].isna().all(): continue
        e = (res.actual - res[m]).values
        dm, p = (np.nan, np.nan) if m == "NESBA" else dm_test(e, eN)
        rows.append(dict(model=m, RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                         MASE=np.mean(np.abs(e)) / naive, DM_vs_NESBA=dm, p_value=p))
    cal = pd.DataFrame([
        dict(interval="model quantiles", coverage=np.mean((res.actual >= res.lo_model) & (res.actual <= res.hi_model)) * 100,
             width=np.mean(res.hi_model - res.lo_model)),
        dict(interval="NESBA interval (as run)", coverage=np.mean((res.actual >= res.lo) & (res.actual <= res.hi)) * 100,
             width=np.mean(res.hi - res.lo))])
    return pd.DataFrame(rows), cal

def a24_original(df, a24_level_cols, target="gdp_level", train_frac=0.8):
    """Replication of the contemporaneous 80/20 design of Adewale et al. (2024)."""
    import xgboost as xgb
    d = df.dropna(subset=[target] + list(a24_level_cols)).sort_values("year")
    n = int(round(len(d) * train_frac)); X, y = d[list(a24_level_cols)].values, d[target].values
    out = []
    for name, m in [("A24_RF", RandomForestRegressor(300, random_state=0)),
                    ("A24_XGB", xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=0)),
                    ("A24_LR", LinearRegression())]:
        pr = m.fit(X[:n], y[:n]).predict(X[n:]); e = y[n:] - pr
        out.append(dict(model=name, n_train=n, n_test=len(d) - n, RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)),
                        R2=1 - np.sum(e ** 2) / np.sum((y[n:] - y[n:].mean()) ** 2)))
    return pd.DataFrame(out)
