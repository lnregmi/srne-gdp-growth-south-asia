"""
rq7_arc.py - RQ7 (PROTOCOL.md addendum): AR-anchored designs, chosen on development countries (not South Asia),
then confirmed once on Nepal and South Asia.
"""
import os, sys, glob, warnings, numpy as np, pandas as pd
from scipy import stats
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, RAW
H = PROC
import global_panel as gp
import rq6_srne as r6

CACHE = r6.CACHE
SA6 = r6.SA6


def stage1():
    p = CACHE + "/rq7_stage1.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    frames, wld, countries = gp.load(RAW)
    P = gp.build(frames, wld, countries)
    R6 = pd.read_csv(H + "/srne_forecasts.csv")       # clipped RQ6 forecasts (AR, NPE, GAS_NPE, alpha, ...)
    keep = ["country", "year", "alpha", "surp", "AR", "NPE", "PE", "GAS", "GAS_NPE", "GAS_PE", "SRNE", "SRNE_EQ"]
    Q = P.merge(R6[keep], on=["country", "year"], how="inner")
    Q["gap1"] = Q.y1 - Q.alpha; Q["ar_alpha"] = Q.AR - Q.alpha; Q["ar_y1"] = Q.AR - Q.y1
    F = gp.FEATS + ["alpha", "gap1", "AR", "ar_alpha", "ar_y1"]
    out = []
    for T in range(1995, 2026):
        tr = Q[(Q.year < T) & Q.y.notna() & Q[["AR", "alpha"]].notna().all(1)]
        te = Q[(Q.year == T) & Q.y.notna() & Q[["AR", "alpha"]].notna().all(1)]
        if len(te) == 0 or len(tr) < 200:
            continue
        Ztr, Zte, rtr = gp.prep(tr[F], te[F], (tr.y - tr.AR).values)
        pr = gp.fit_predict(Ztr, rtr, Zte, seed=0)
        d = te.drop(columns=[c for c in te.columns if c in gp.FEATS and c not in ("wld1", "sd10")]).copy()
        d["cN"] = pr["NPE"]; d["cP"] = pr["PE"]
        out.append(d); print(T, len(tr), len(te), flush=True)
    S = pd.concat(out, ignore_index=True); S.to_csv(p, index=False)
    return S


def apply_lambda(S, c, name):
    lam = np.full(len(S), np.nan); f = np.full(len(S), np.nan)
    for T in sorted(S.year.unique()):
        past = S[(S.year < T)]
        if len(past) < 500:
            l = 0.0
        else:
            e = (past.y - past.AR).values; x = past[c].values
            l = float(np.clip(x @ e / (x @ x + 1e-9), 0, 1))
        ix = (S.year == T).values
        lam[ix] = l; f[ix] = S.AR.values[ix] + l * S[c].values[ix]
    S[name] = f; S["lam_" + name] = lam


def shrink_combo(S, comps, name, kappa=10.0):
    S.sort_values(["country", "year"], inplace=True); S.reset_index(drop=True, inplace=True)
    out = np.full(len(S), np.nan)
    for T in sorted(S.year.unique()):
        past = S[(S.year < T) & (S.year >= T - 10) & S[comps].notna().all(1)]
        if len(past) < 200:
            continue
        wg = 1 / (((past[comps].values - past.y.values[:, None]) ** 2).mean(0) + 1e-6); wg /= wg.sum()
        for i in S.index[S.year == T]:
            c = S.country[i]
            own = S[(S.country == c) & (S.year < T) & S[comps].notna().all(1)]
            n = len(own)
            if n > 0:
                wc = 1 / (((own[comps].values - own.y.values[:, None]) ** 2).mean(0) + 1e-6); wc /= wc.sum()
                w = (n * wc + kappa * wg) / (n + kappa)
            else:
                w = wg
            f = S.loc[i, comps].values.astype(float)
            if not np.isnan(f).any():
                out[i] = f @ w
    S[name] = out


def main():
    S = stage1()
    # clip corrected forecasts as in RQ6
    apply_lambda(S, "cN", "ARC_NPE"); apply_lambda(S, "cP", "ARC_PE")
    G = pd.read_csv(CACHE + "/global_forecasts.csv")[["year", "y"]]
    for T in S.year.unique():
        lo, hi = np.nanquantile(G.y[G.year < T], [0.01, 0.99]); ix = S.year == T
        for m in ["ARC_NPE", "ARC_PE"]:
            S.loc[ix, m] = S.loc[ix, m].clip(lo, hi)
    S["EQ3"] = S[["AR", "GAS_NPE", "NPE"]].mean(1, skipna=False)
    S["EQ_ARC"] = S[["ARC_NPE", "GAS_NPE"]].mean(1, skipna=False)
    shrink_combo(S, ["AR", "GAS_NPE", "NPE"], "SHR")
    CAND = ["ARC_NPE", "ARC_PE", "SHR", "EQ3", "EQ_ARC", "SRNE_EQ"]
    MODELS = CAND + ["AR", "NPE", "PE", "GAS_NPE", "SRNE"]
    S = S.sort_values(["year", "country"]).reset_index(drop=True)
    dens, cov = r6.regime_weights_density_only(S, MODELS)
    for m in MODELS:
        S["crpsK_" + m] = dens[m]; S["covK_" + m] = cov[m]
    S.to_csv(H + "/arc_forecasts.csv", index=False)

    E = S[(S.year >= 2000) & S[MODELS].notna().all(1)]
    def score(D, tag):
        return pd.DataFrame([dict(sample=tag, model=m, n=len(D), RMSE=np.sqrt(((D.y - D[m]) ** 2).mean()),
                                  MAE=(D.y - D[m]).abs().mean(), CRPS=D["crpsK_" + m].mean(),
                                  cov80=D["covK_" + m].mean()) for m in MODELS])
    DEV = E[~E.country.isin(SA6)]
    dev = score(DEV, "Development (non-South Asia)")
    dc = dev[dev.model.isin(CAND)].sort_values("RMSE").reset_index(drop=True)
    best = dc.iloc[0]
    tie = dc[dc.RMSE <= best.RMSE * 1.005]
    chosen = tie.sort_values("CRPS").iloc[0].model
    print("development ranking:\n", dc.round(4).to_string(index=False)); print("SELECTED:", chosen)
    NP = E[E.country == "NPL"]; SA = E[E.country.isin(SA6)]
    T = pd.concat([dev, score(NP, "Nepal"), score(SA, "South Asia (6)")])
    T["selected"] = T.model == chosen
    T.to_csv(H + "/table34_arc_scores.csv", index=False)
    tests = []
    for b in ["AR", "PE", "NPE", "SRNE"]:
        for loss, la, lb in (("squared error", (NP.y - NP[chosen]) ** 2, (NP.y - NP[b]) ** 2),
                             ("CRPS", NP["crpsK_" + chosen], NP["crpsK_" + b])):
            s, p = r6.hln_dm(la.values, lb.values)
            tests.append(dict(sample="Nepal", test="HLN-DM " + loss, a=chosen, b=b, mean_diff=(la - lb).mean(), stat=s, p=p))
        for loss, la, lb in (("squared error", (SA.y - SA[chosen]) ** 2, (SA.y - SA[b]) ** 2),
                             ("CRPS", SA["crpsK_" + chosen], SA["crpsK_" + b])):
            d = (la - lb).groupby(SA.year).mean().values
            s = d.mean() / np.sqrt(r6.nw_var(d) / len(d)); p = 2 * stats.t.sf(abs(s), len(d) - 1)
            tests.append(dict(sample="South Asia (6)", test="DM year-averaged NW " + loss, a=chosen, b=b,
                              mean_diff=d.mean(), stat=s, p=p))
    # Clark-West: does the correction add to AR? (AR nested in ARC)
    for tag, D in (("Nepal", NP), ("South Asia (6)", SA)):
        t, p = r6.clark_west(D.y.values, D.AR.values, D[chosen].values)
        tests.append(dict(sample=tag, test="Clark-West one-sided", a=chosen, b="AR", stat=t, p=p))
    pd.DataFrame(tests).to_csv(H + "/table35_arc_tests.csv", index=False)
    lam = S.groupby("year")[["lam_ARC_NPE", "lam_ARC_PE"]].first()
    lam.to_csv(H + "/arc_lambda_by_year.csv")
    pd.set_option("display.width", 220)
    print(T[T["sample"] != "Development (non-South Asia)"].round(3).to_string(index=False))
    print(pd.DataFrame(tests).round(4).to_string(index=False))
    print(lam.round(2).T.to_string())


if __name__ == "__main__":
    main()
