"""rq9_spa.py - Is the best Nepal model better than AR after accounting for the search over all logged variants?
Hansen (2005) test for superior predictive ability (SPA), stationary bootstrap (mean block 3, B = 10 000), squared-error loss.
Family A: annual forecasts 2000-2025 (all RQ2, RQ6, RQ7 models for NPL).
Family B: monthly nowcasts 2009-2025, each model x horizon (RQ3, RQ8 models)."""
import os, numpy as np, pandas as pd
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC
H = PROC


def stationary_idx(n, B, mean_block, rng):
    p = 1 / mean_block; idx = np.empty((B, n), int)
    idx[:, 0] = rng.integers(0, n, B)
    for t in range(1, n):
        new = rng.random(B) < p
        idx[:, t] = np.where(new, rng.integers(0, n, B), (idx[:, t - 1] + 1) % n)
    return idx


def spa(L0, L, B=10000, mean_block=3, seed=0):
    """L0: (n,) benchmark loss; L: (n, K) candidate losses. Returns dict with SPA_c, SPA_l and RC p-values."""
    d = L0[:, None] - L; n, K = d.shape; dbar = d.mean(0)
    idx = stationary_idx(n, B, mean_block, np.random.default_rng(seed))
    db = d[idx].mean(1)                                       # (B, K)
    om = np.sqrt(n * ((db - dbar) ** 2).mean(0)) + 1e-12
    T = max((np.sqrt(n) * dbar / om).max(), 0)
    thr = -np.sqrt(2 * np.log(np.log(n)))
    out = {}
    for name, mu in (("SPA_c", np.where(np.sqrt(n) * dbar / om >= thr, dbar, 0.0)),
                     ("SPA_l", np.maximum(dbar, 0.0)), ("RC", dbar)):
        Tb = np.maximum((np.sqrt(n) * (db - dbar + mu) / om).max(1), 0)
        out[name] = float((Tb >= T).mean())
    out["T"] = T; out["best"] = int(np.argmax(dbar / om))
    return out


rows, res = [], []
# ---- Family A: annual
A = pd.read_csv(H + "/srne_forecasts.csv"); A = A[(A.country == "NPL") & (A.year >= 2000)].set_index("year")
C = pd.read_csv(H + "/arc_forecasts.csv"); C = C[(C.country == "NPL") & (C.year >= 2000)].set_index("year")
for m in ["ARC_NPE", "ARC_PE", "SHR", "EQ3", "EQ_ARC"]:
    A[m] = C[m]
cand = ["SRNE", "SRNE_EQ", "SRNE_GLOB", "SRNE_CTRY", "GAS_NPE", "GAS_PE", "GAS", "NPE", "PE", "MEAN10", "RW",
        "ARC_NPE", "ARC_PE", "SHR", "EQ3", "EQ_ARC"]
A = A.dropna(subset=cand + ["AR"])
LA = np.column_stack([(A.y - A[m]) ** 2 for m in cand]); L0 = ((A.y - A.AR) ** 2).values
r = spa(L0, LA); best = cand[int(np.argmin(LA.mean(0)))]
for k, m in enumerate(cand):
    rows.append(dict(family="A annual 2000-2025", model=m, n=len(A), RMSE=np.sqrt(LA[:, k].mean()), RMSE_AR=np.sqrt(L0.mean())))
res.append(dict(family="A annual 2000-2025", n=len(A), n_models=len(cand), best_by_RMSE=best,
                best_RMSE=np.sqrt(LA.mean(0).min()), AR_RMSE=np.sqrt(L0.mean()), **{k: v for k, v in r.items() if k != "best"}))
# ---- Family B: nowcast
N = pd.read_csv(H + "/nepal_srne_forecasts.csv")
T3 = pd.read_csv(H + "/nowcast_transfer_forecasts.csv")[["h", "year", "RIDGE_now_TL", "NPE_now_TL", "GLOBAL_NPE", "GLOBAL_PE"]]
N = N.merge(T3, on=["h", "year"], how="left")
mods = ["N_SRNE", "A_NPE", "A_RIDGE", "N_SRNE_RIDGE", "ALPHA", "NPE_now", "RIDGE_now", "MEAN10",
        "RIDGE_now_TL", "NPE_now_TL", "GLOBAL_NPE", "GLOBAL_PE"]
W = N.pivot(index="year", columns="h", values=mods + ["y", "AR"]).dropna()
names = [f"{m} h={h}" for m in mods for h in (3, 6, 9)]
LB = np.column_stack([(W[("y", h)] - W[(m, h)]) ** 2 for m in mods for h in (3, 6, 9)])
L0 = ((W[("y", 3)] - W[("AR", 3)]) ** 2).values
r = spa(L0, LB); best = names[int(np.argmin(LB.mean(0)))]
for k, m in enumerate(names):
    rows.append(dict(family="B nowcast 2009-2025", model=m, n=len(W), RMSE=np.sqrt(LB[:, k].mean()), RMSE_AR=np.sqrt(L0.mean())))
res.append(dict(family="B nowcast 2009-2025", n=len(W), n_models=len(names), best_by_RMSE=best,
                best_RMSE=np.sqrt(LB.mean(0).min()), AR_RMSE=np.sqrt(L0.mean()), **{k: v for k, v in r.items() if k != "best"}))
R = pd.DataFrame(res); R.to_csv(H + "/table38_nepal_spa.csv", index=False)
P = pd.DataFrame(rows).sort_values(["family", "RMSE"]); P.to_csv(H + "/table39_nepal_all_models.csv", index=False)
pd.set_option("display.width", 200)
print(R.round(4).to_string(index=False)); print(P.groupby("family").head(6).round(3).to_string(index=False))
