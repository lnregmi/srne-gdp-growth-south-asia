"""09 - Assemble the tables of the paper, numbered as in the manuscript, into results/tables/.

Reads the work tables of data/processed/ written by steps 02-08.
"""
import os, sys, shutil
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, TAB


def rd(name):
    return pd.read_csv(os.path.join(PROC, name))


def save(df, name):
    df.to_csv(os.path.join(TAB, name), index=False); print(name); print(df.round(3).to_string(index=False)); print()


# Table 3: simulation
T = rd("table21_simulation.csv"); order = ["L", "S", "T", "U", "I"]
names = {"L": "Linear (L)", "S": "Linear with shocks (S)", "T": "Threshold (T)", "U": "Inverted-U (U)", "I": "Interaction (I)"}
rows = []
for d in order:
    s = T[T.DGP == d].set_index("n")
    rows.append({"Process": names[d], "n=30 [%]": s.loc[30, "NPE_win_share"], "n=60 [%]": s.loc[60, "NPE_win_share"],
                 "n=300 [%]": s.loc[300, "NPE_win_share"], "Ratio n=300": s.loc[300, "ratio_NPE_PE"]})
save(pd.DataFrame(rows), "table3_simulation.csv")

# Table 4: Nigeria, random against chronological split
T = rd("table30_adewale_headtohead.csv"); T = T[(T.country == "Nigeria") & T.model.isin(["RF (Adewale)", "XGBoost (Adewale)", "LR (Adewale)"])]
rows = []
for m, lab in (("RF (Adewale)", "Random forest"), ("XGBoost (Adewale)", "XGBoost"), ("LR (Adewale)", "Linear regression")):
    r = T[(T.model == m) & (T.split.str.startswith("random"))].iloc[0]; c = T[(T.model == m) & (T.split == "chronological")].iloc[0]
    rows.append({"Learner": lab, "Random R2": r.R2, "Random RMSE [bn USD]": r.RMSE_bn, "Chronological R2": c.R2, "Chronological RMSE [bn USD]": c.RMSE_bn})
save(pd.DataFrame(rows), "table4_split_nigeria.csv")

# Table 5: pooled ensembles, mean over five seeds
T = rd("table23_global_seedavg.csv"); rows = []
for m in ["NPE", "PE", "AR", "MEAN10", "RW"]:
    a = T[(T.set == "All countries") & (T.model == m)].iloc[0]; s = T[(T.set == "South Asia (6)") & (T.model == m)].iloc[0]
    rows.append({"Model": m, "All RMSE": a.RMSE, "All MAE": a.MAE, "All CRPS": a.CRPS, "SA RMSE": s.RMSE, "SA MAE": s.MAE, "SA CRPS": s.CRPS})
save(pd.DataFrame(rows), "table5_pooled_ensembles.csv")

# Table 6: SRNE and benchmarks, seed 0
T = rd("table31_srne_scores.csv"); rows = []
for smp, lab in (("South Asia (6)", "South Asia"), ("Global", "All 214 economies")):
    for m in ["SRNE", "NPE", "PE", "AR", "MEAN10", "RW"]:
        r = T[(T["sample"] == smp) & (T.model == m)].iloc[0]
        rows.append({"Sample": lab, "Model": m, "n": r.n, "RMSE": r.RMSE, "MAE": r.MAE, "CRPS": r.CRPS_regime, "Cov80": r.cov80_regime})
save(pd.DataFrame(rows), "table6_srne_accuracy.csv")

# Table 7: Diebold-Mariano probabilities (Newey-West), ranges over five seeds for South Asia
S = rd("table40_srne_seed_robustness.csv"); T = rd("table32_srne_tests.csv"); rows = []
for b in ["PE", "NPE", "AR"]:
    rows.append({"Sample": "South Asia", "Benchmark": b, "p squared error": f"{S[f'pNW_SE_vs_{b}'].min():.3f}-{S[f'pNW_SE_vs_{b}'].max():.3f}",
                 "p CRPS": f"{S[f'pNW_CRPS_vs_{b}'].min():.3f}-{S[f'pNW_CRPS_vs_{b}'].max():.3f}"})
for smp, lab, bs in (("South Asia (6)", "South Asia", ["GAS_PE"]), ("Global", "All economies", ["PE", "NPE", "AR"])):
    for b in bs:
        q = T[(T["sample"] == smp) & (T.b == b)]
        rows.append({"Sample": lab, "Benchmark": b,
                     "p squared error": f"{q[q.test == 'DM year-averaged squared error'].p_nw.iloc[0]:.3f}",
                     "p CRPS": f"{q[q.test == 'DM year-averaged CRPS (regime density)'].p_nw.iloc[0]:.3f}"})
save(pd.DataFrame(rows), "table7_dm_tests.csv")

# Table 8: ablation, South Asia, seed 0
T = rd("table31_srne_scores.csv"); T = T[T["sample"] == "South Asia (6)"].set_index("model"); rows = []
for m, lab in (("GAS", "GAS (level alone)"), ("GAS_PE", "GAS-PE (level + PE deviation)"), ("GAS_NPE", "GAS-NPE (level + NPE deviation)"),
               ("SRNE_EQ", "Combination, equal weights"), ("SRNE_GLOB", "Combination, recent weights"),
               ("SRNE_CTRY", "Combination, country weights"), ("SRNE", "SRNE, regime weights")):
    rows.append({"Specification": lab, "RMSE": T.loc[m, "RMSE"], "CRPS": T.loc[m, "CRPS_regime"], "Cov80": T.loc[m, "cov80_regime"]})
save(pd.DataFrame(rows), "table8_ablation.csv")

# Table 9: by economy, seed 0
T = rd("table41_srne_by_country.csv").set_index("country")
names = {"BGD": "Bangladesh", "IND": "India", "LKA": "Sri Lanka", "PAK": "Pakistan", "BTN": "Bhutan", "NPL": "Nepal"}
rows = [{"Economy": names[c], **{f"RMSE {m}": T.loc[c, f"RMSE_{m}"] for m in ["SRNE", "PE", "AR"]},
         **{f"CRPS {m}": T.loc[c, f"CRPS_{m}"] for m in ["SRNE", "PE", "AR"]}} for c in names]
save(pd.DataFrame(rows), "table9_by_economy.csv")

# Nepal correction for search (Section 3.6) and explanation (Section 3.8)
shutil.copy(os.path.join(PROC, "table38_nepal_spa.csv"), os.path.join(TAB, "nepal_spa_test.csv"))
for f in ("table_explain_score_weight_bands.csv", "table_explain_nepal_levels.csv", "table_explain_regime_weights.csv",
          "table26_shap_global.csv", "table27_shap_nepal.csv"):
    shutil.copy(os.path.join(PROC, f), os.path.join(TAB, f.replace("table26_", "").replace("table27_", "").replace("table_", "")))
print("tables written to", TAB)
