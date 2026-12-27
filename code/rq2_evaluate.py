"""RQ2 evaluation: seed-averaged global panel forecasts, CRPS, DM (plain and Newey-West), MCS, by region."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_tools import combo, add_crps, dm_plain, dm_nw, mcs
from _paths import PROC
C = PROC; OUT = PROC
MOD = ["OLS", "RIDGE", "LASSO", "BAYES", "MLP", "PE", "RF", "ERT", "HGB", "KNN", "NPE", "AR", "RW", "MEAN10"]
runs = [pd.read_csv(f"{C}/global_forecasts.csv")] + [pd.read_csv(f"{C}/global_forecasts_seed{s}.csv") for s in (1, 2, 3, 4)]
key = ["country", "year"]
runs = [r.sort_values(key).reset_index(drop=True) for r in runs]
for r in runs[1:]:
    assert (r[key].values == runs[0][key].values).all()
# seed-to-seed spread of the NPE-PE RMSE gap (evaluation 2000-2025)
gap = []
for s, r in enumerate(runs):
    e = r[r.year >= 2000]
    gap.append(dict(seed=s, RMSE_NPE=np.sqrt(((e.y - e.NPE) ** 2).mean()), RMSE_PE=np.sqrt(((e.y - e.PE) ** 2).mean())))
G = pd.DataFrame(gap); G["gap"] = G.RMSE_NPE - G.RMSE_PE
G.to_csv(f"{OUT}/table22_seed_spread.csv", index=False); print(G.round(4))
R = runs[0][key + ["region", "y", "y1", "m10"]].copy()
for m in MOD:
    R[m] = np.mean([r[m].values for r in runs], 0)
combo(R, ["AR", "RW", "MEAN10", "RIDGE"], "COMB"); combo(R, ["AR", "RW", "MEAN10", "RIDGE", "NPE"], "COMB_NPE")
MOD += ["COMB", "COMB_NPE"]
add_crps(R, MOD)
R.to_csv(f"{C}/global_seedavg_scored.csv", index=False)
SA6 = ["NPL", "IND", "BGD", "LKA", "PAK", "BTN"]
E = R[(R.year >= 2000) & R[MOD].notna().all(1)].copy()
def summarize(S, label):
    rows = []
    for m in MOD:
        e = S.y - S[m]
        r = dict(set=label, model=m, n=len(S), RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(), MedAE=e.abs().median(),
                 CRPS=S["crps_" + m].mean() if m != "AR" else np.nan, Cov80=S["cov_" + m].mean() * 100)
        if m != "PE":
            dsq = ((S.y - S[m]) ** 2 - (S.y - S.PE) ** 2).groupby(S.year).mean()
            r["p_sq_vs_PE"] = dm_plain(dsq)[1]; r["p_sq_vs_PE_NW"] = dm_nw(dsq)[1]
            if m != "AR":
                dcr = (S["crps_" + m] - S.crps_PE).groupby(S.year).mean()
                r["p_crps_vs_PE"] = dm_plain(dcr)[1]; r["p_crps_vs_PE_NW"] = dm_nw(dcr)[1]
        rows.append(r)
    return rows
rows = summarize(E, "All countries") + summarize(E[E.country.isin(SA6)], "South Asia (6)") + summarize(E[E.country == "NPL"], "Nepal")
for reg, S in E.groupby("region"):
    rows += [r for r in summarize(S, reg) if r["model"] in ("NPE", "PE", "RIDGE", "RF", "AR")]
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/table23_global_seedavg.csv", index=False)
# model confidence set on year-averaged squared error and CRPS (all countries)
mset = [m for m in MOD if m != "AR"]
Lsq = np.column_stack([((E.y - E[m]) ** 2).groupby(E.year).mean().values for m in mset])
Lcr = np.column_stack([E["crps_" + m].groupby(E.year).mean().values for m in mset])
psq = mcs(Lsq, mset); pcr = mcs(Lcr, mset)
M = pd.DataFrame(dict(model=mset, MCS_p_sq=[psq[m] for m in mset], MCS_p_crps=[pcr[m] for m in mset]))
M["in_MCS_sq_10pct"] = M.MCS_p_sq >= 0.10; M["in_MCS_crps_10pct"] = M.MCS_p_crps >= 0.10
M.to_csv(f"{OUT}/table24_mcs_global.csv", index=False)
pd.set_option("display.width", 250)
print(T[T.set.isin(["All countries", "South Asia (6)", "Nepal"])].round(3).to_string(index=False))
print(T[~T.set.isin(["All countries", "South Asia (6)", "Nepal"])].round(3).to_string(index=False))
print(M.round(3).to_string(index=False))
