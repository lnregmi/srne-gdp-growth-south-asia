"""
ens_compare.py - controlled comparison of a nonparametric ensemble (NPE) and a parametric ensemble (PE)
inside one identical pipeline, for single countries and for a pooled South Asia panel.

Pipeline (identical for both families):
  ridge ARX base (RidgeCV, inputs standardized within country on training years, clipped at +-3 SD)
  -> leave-one-out cross-fitted base residuals
  -> sparse Bayesian (ARD) feature selection on the residuals
  -> five learners give predictive samples of the residual
  -> Hedge weights on CRPS (eta=0.5, floor 0.05)
  -> validated gate lambda in [0,1] (slope of realized on predicted residual over past origins, >=5 origins)
  -> adaptive conformal inference (alpha=0.2, gamma=0.05) per country
Only the learner family differs:
  NPE: BART, QRF, ERT, GPR, kNN   (learned, data-driven predictive distributions)
  PE : OLS, Ridge, LASSO, BayesRidge, MLP   (Gaussian predictive distributions)
"""
import warnings, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV, Ridge, LinearRegression, LassoCV, BayesianRidge
from sklearn.neural_network import MLPRegressor
from nesba import learner as np_learner, sbl_select, wq, crps, fit_ar
warnings.filterwarnings("ignore")

NPE = ("BART", "QRF", "ERT", "GPR", "kNN")
PE = ("OLS", "Ridge", "LASSO", "BayesRidge", "MLP")
NS = 400


def p_learner(name, Ztr, r, z, rng):
    n, p = Ztr.shape
    if name == "OLS":
        X = np.column_stack([np.ones(n), Ztr]); x0 = np.r_[1.0, z]
        b, *_ = np.linalg.lstsq(X, r, rcond=None); e = r - X @ b
        s2 = e @ e / max(n - p - 1, 1); lev = x0 @ np.linalg.pinv(X.T @ X) @ x0
        mu, sd = x0 @ b, np.sqrt(s2 * (1 + lev))
    elif name == "Ridge":
        m = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Ztr, r); e = r - m.predict(Ztr)
        mu, sd = m.predict(z[None])[0], np.sqrt(e @ e / max(n - p - 1, 1))
    elif name == "LASSO":
        m = LassoCV(alphas=np.logspace(-3, 1, 30), cv=5, max_iter=5000).fit(Ztr, r); e = r - m.predict(Ztr)
        k = int((np.abs(m.coef_) > 1e-8).sum())
        mu, sd = m.predict(z[None])[0], np.sqrt(e @ e / max(n - k - 1, 1))
    elif name == "BayesRidge":
        m = BayesianRidge().fit(Ztr, r); mu, sd = m.predict(z[None], return_std=True); mu, sd = mu[0], sd[0]
    elif name == "GAUSS":      # no learning: Gaussian with the sd of all cross-fitted residuals
        mu, sd = 0.0, r.std(ddof=1)
    elif name == "GAUSS15":    # no learning: Gaussian with the sd of the last 15 residuals (local volatility)
        mu, sd = 0.0, r[-15:].std(ddof=1)
    elif name == "EMP":        # no learning: empirical distribution of all cross-fitted residuals
        return r.copy(), np.full(len(r), 1 / len(r))
    elif name == "EMP15":      # no learning: empirical distribution of the last 15 residuals
        return r[-15:].copy(), np.full(min(15, len(r)), 1 / min(15, len(r)))
    elif name == "MLP":
        m = MLPRegressor(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000, random_state=0).fit(Ztr, r)
        e = r - m.predict(Ztr); mu, sd = m.predict(z[None])[0], np.sqrt(e @ e / max(n - 1, 1))
    else:
        raise ValueError(name)
    return rng.normal(mu, max(sd, 1e-6), NS), np.full(NS, 1 / NS)


def get_learner(name, Ztr, r, z, rng, bart_draws):
    if name in NPE:
        out = np_learner(name, Ztr, r, z, rng, bart_draws)
        if name == "BART":   # pymc leaves one idle child process per fit; end them to keep memory flat
            import multiprocessing as mp
            for ch in mp.active_children():
                ch.terminate(); ch.join(5)
        return out
    return p_learner(name, Ztr, r, z, rng)


def make_features(P, feats):
    """Lagged predictors (t-1) per country; returns long frame with target y_t and lagged columns."""
    P = P.sort_values(["country", "year"]).copy()
    out = []
    for c, d in P.groupby("country"):
        d = d.copy()
        for f in feats:
            d["L_" + f] = d[f].shift(1)
        out.append(d)
    return pd.concat(out, ignore_index=True)


def standardize_within(D, cols, train_mask):
    """z-score each column within country using that country's training rows; clip at +-3."""
    Z = np.full((len(D), len(cols)), np.nan)
    for c in D.country.unique():
        idx = (D.country == c).values; tr = idx & train_mask
        if tr.sum() < 3:
            continue
        mu = D.loc[tr, cols].mean().values; sd = D.loc[tr, cols].std().values + 1e-9
        Z[idx] = np.clip((D.loc[idx, cols].values - mu) / sd, -3, 3)
    return Z


def run(D, cols, learners, years, pooled, alpha=0.2, gamma=0.05, eta=0.5, w_min=0.05,
        min_train=15, bart_draws=300, seed=0, verbose=False):
    """D: long frame (country, year, growth, L_* columns). pooled=True trains one model on all countries."""
    rng = np.random.default_rng(seed)
    countries = sorted(D.country.unique())
    W = np.ones(len(learners)) / len(learners)
    a_t = {c: alpha for c in countries}; hp, hu = [], []; out = []
    ok_all = D[cols + ["growth"]].notna().all(1).values
    groups = [countries] if pooled else [[c] for c in countries]
    Wg = {tuple(g): W.copy() for g in groups}; hpg = {tuple(g): [] for g in groups}; hug = {tuple(g): [] for g in groups}
    for T in years:
        for g in groups:
            key = tuple(g); ing = D.country.isin(g).values
            trm = ing & (D.year < T).values & ok_all
            tem = ing & (D.year == T).values & ok_all
            if tem.sum() == 0:
                continue
            # countries in the test set need >= min_train own training rows
            te_idx = [i for i in np.flatnonzero(tem) if (trm & (D.country == D.country.iat[i]).values).sum() >= min_train]
            if not te_idx:
                continue
            Z = standardize_within(D, cols, trm)
            if pooled:
                oh = pd.get_dummies(D.country).reindex(columns=countries, fill_value=0).values.astype(float)
                Xb = np.column_stack([Z, oh])
            else:
                Xb = Z
            tri = np.flatnonzero(trm & ~np.isnan(Z).any(1))
            y = D.growth.values
            rb = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xb[tri], y[tri])
            # leave-one-out cross-fitted residuals
            pl = np.empty(len(tri))
            for j in range(len(tri)):
                msk = np.arange(len(tri)) != j
                pl[j] = Ridge(alpha=rb.alpha_).fit(Xb[tri][msk], y[tri][msk]).predict(Xb[tri][j:j + 1])[0]
            r = y[tri] - pl
            keep = sbl_select(Z[tri], r)
            Ztr = Z[tri][:, keep]
            Wk = Wg[key]; cm_rows = []
            for i in te_idx:
                c = D.country.iat[i]
                Lhat = float(rb.predict(Xb[i:i + 1])[0]); z = Z[i, keep]
                S = [get_learner(n, Ztr, r, z, rng, bart_draws) for n in learners]
                cs = np.concatenate([s for s, _ in S]) + Lhat
                cw = np.concatenate([w * Wk[k] for k, (_, w) in enumerate(S)])
                point = float(np.sum(cs * cw) / cw.sum()); pr = point - Lhat
                H, U = hpg[key], hug[key]
                lam = float(np.clip(np.dot(H, U) / np.dot(H, H), 0, 1)) if len(H) >= 5 and np.dot(H, H) > 0 else 0.0
                cs = cs + (lam - 1) * pr; point = Lhat + lam * pr
                a = np.clip(a_t[c], 0.005, 0.995)
                lo, hi = wq(cs, cw, a / 2), wq(cs, cw, 1 - a / 2)
                q10 = wq(cs, cw, 0.1)
                ys = D.growth.values[:i]; yc = D[(D.country == c) & (D.year < T)].sort_values("year").growth.dropna().values
                row = dict(country=c, year=T, actual=y[i], point=point, base=Lhat, lam=lam, res_pred=pr,
                           lo=lo, hi=hi, lo_raw=wq(cs, cw, alpha / 2), hi_raw=wq(cs, cw, 1 - alpha / 2),
                           q10=q10, crps=crps(cs, cw, y[i]), n_sel=len(keep),
                           AR=fit_ar(yc)[1], RW=yc[-1])
                out.append(row)
                cm_rows.append([crps(s + Lhat, w, y[i]) for s, w in S])
                miss = float(not (lo <= y[i] <= hi)); a_t[c] += gamma * (alpha - miss)
                if verbose:
                    print(c, T, round(y[i], 2), round(point, 2), round(lam, 2), flush=True)
            # updates after all test rows of this origin (no look-ahead within the year)
            for row in out[-len(te_idx):]:
                hpg[key].append(row["res_pred"]); hug[key].append(row["actual"] - row["base"])
            cm = np.mean(np.array(cm_rows), 0)
            Wk = Wk * np.exp(-eta * cm); Wk /= Wk.sum(); Wk = np.maximum(Wk, w_min); Wg[key] = Wk / Wk.sum()
    return pd.DataFrame(out)
