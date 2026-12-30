"""10 - Compare the rebuilt numbers with the values printed in the manuscript.

Every value below is copied from the manuscript; the script reads results/tables/ and reports each match.
A value matches when it agrees to the number of decimals printed in the paper.
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import TAB


def t(name):
    return pd.read_csv(os.path.join(TAB, name))


checks = []


def chk(label, value, paper, dec):
    ok = round(float(value), dec) == round(float(paper), dec)
    checks.append(ok); print(f"{'ok ' if ok else 'XX '} {label:<55} rebuilt {value:.{dec + 2}f}   paper {paper:.{dec}f}")


T3 = t("table3_simulation.csv").set_index("Process")
for p, v in (("Linear (L)", (38.5, 21.5, 10.5, 1.013)), ("Linear with shocks (S)", (46.5, 27.5, 13.0, 1.011)),
             ("Threshold (T)", (71.5, 68.5, 95.5, 0.981)), ("Inverted-U (U)", (83.0, 77.5, 99.5, 0.955)),
             ("Interaction (I)", (56.0, 39.5, 96.5, 0.979))):
    for col, pv, d in zip(["n=30 [%]", "n=60 [%]", "n=300 [%]", "Ratio n=300"], v, (1, 1, 1, 3)):
        chk(f"{'Fig. 2' if col.startswith('Ratio') else 'Table 3'} {p} {col}", T3.loc[p, col], pv, d)

T4 = t("table4_split_nigeria.csv").set_index("Learner")
for l, v in (("Random forest", (0.970, 17.00, -12.97, 29.96)), ("XGBoost", (0.939, 29.93, -6.94, 22.58)),
             ("Linear regression", (0.990, 9.78, -6.47, 21.92))):
    for col, pv, d in zip(T4.columns, v, (3, 2, 2, 2)):
        chk(f"Table 4 {l} {col}", T4.loc[l, col], pv, d)

T5 = t("table5_pooled_ensembles.csv").set_index("Model")
for m, v in (("NPE", (5.272, 2.931, 2.390, 3.159, 2.161, 1.602)), ("PE", (5.432, 3.072, 2.485, 3.251, 2.301, 1.630)),
             ("MEAN10", (5.687, 3.290, 2.729, 3.170, 2.106, 1.663)), ("RW", (7.134, 3.700, 3.068, 3.918, 2.549, 2.017))):
    for col, pv in zip(T5.columns, v):
        chk(f"Table 5 {m} {col}", T5.loc[m, col], pv, 3)

T6 = t("table6_srne_accuracy.csv").set_index(["Sample", "Model"])
paper6 = {("South Asia", "SRNE"): (3.065, 2.082, 1.550, 0.788), ("South Asia", "NPE"): (3.160, 2.163, 1.616, 0.756),
          ("South Asia", "PE"): (3.262, 2.312, 1.655, 0.744), ("South Asia", "AR"): (3.247, 2.320, 1.716, 0.776),
          ("South Asia", "MEAN10"): (3.170, 2.106, 1.584, 0.827), ("South Asia", "RW"): (3.918, 2.549, 1.725, 0.808),
          ("All 214 economies", "SRNE"): (5.367, 2.965, 2.285, 0.755), ("All 214 economies", "NPE"): (5.272, 2.930, 2.254, 0.764),
          ("All 214 economies", "PE"): (5.430, 3.070, 2.313, 0.753), ("All 214 economies", "AR"): (5.833, 3.391, 2.575, 0.752),
          ("All 214 economies", "MEAN10"): (5.642, 3.275, 2.430, 0.769), ("All 214 economies", "RW"): (6.342, 3.570, 2.522, 0.770)}
for k, v in paper6.items():
    for col, pv in zip(["RMSE", "MAE", "CRPS", "Cov80"], v):
        chk(f"Table 6 {k[0]} {k[1]} {col}", T6.loc[k, col], pv, 3)

T8 = t("table8_ablation.csv").set_index("Specification")
for s, pv in (("GAS (level alone)", 3.071), ("GAS-PE (level + PE deviation)", 3.222), ("GAS-NPE (level + NPE deviation)", 3.108),
              ("Combination, equal weights", 3.061), ("Combination, recent weights", 3.059),
              ("Combination, country weights", 3.065), ("SRNE, regime weights", 3.065)):
    chk(f"Table 8 {s} RMSE", T8.loc[s, "RMSE"], pv, 3)

T9 = t("table9_by_economy.csv").set_index("Economy")
for e, v in (("Bangladesh", (1.335, 1.657, 2.120, 0.783, 0.899, 1.292)), ("India", (3.087, 3.532, 3.269, 1.562, 1.836, 1.847)),
             ("Sri Lanka", (3.722, 3.787, 4.038, 2.034, 2.016, 2.186)), ("Pakistan", (2.168, 2.310, 2.310, 1.167, 1.206, 1.253)),
             ("Bhutan", (4.518, 4.724, 4.599, 2.410, 2.583, 2.386)), ("Nepal", (2.471, 2.572, 2.297, 1.342, 1.388, 1.334))):
    for col, pv in zip(T9.columns, v):
        chk(f"Table 9 {e} {col}", T9.loc[e, col], pv, 3)

SPA = t("nepal_spa_test.csv")
chk("Nepal annual: best RMSE", SPA.best_RMSE.iloc[0], 2.393, 3)
chk("Nepal nowcast: best RMSE", SPA.best_RMSE.iloc[1], 2.516, 3)
chk("Nepal nowcast: AR RMSE", SPA.AR_RMSE.iloc[1], 2.567, 3)
chk("Nepal nowcast: SPA p", SPA.SPA_c.iloc[1], 0.73, 2)

B = t("explain_score_weight_bands.csv")
for i, pv in enumerate((1.14, 0.86, 0.56, 0.22)):
    chk(f"Score weight, band {B.iloc[i, 0]}", B["mean"].iloc[i], pv, 2)
L = t("explain_nepal_levels.csv").set_index("year")
chk("Student-t level of Nepal 2020", L.loc[2020, "level_t"], 6.10, 2); chk("Student-t level of Nepal 2021", L.loc[2021, "level_t"], 4.96, 2)
chk("Gaussian level of Nepal 2020", L.loc[2020, "level_gauss"], 6.75, 2); chk("Gaussian level of Nepal 2021", L.loc[2021, "level_gauss"], 1.74, 2)
W = t("explain_regime_weights.csv").set_index("Unnamed: 0")
for m, pv in (("w_GAS_NPE", 0.266), ("w_GAS_PE", 0.259), ("w_GAS", 0.249), ("w_AR", 0.226)):
    chk(f"Mean regime weight {m}", W.loc[m, "mean"], pv, 3)

print(f"\n{sum(checks)} of {len(checks)} values match the manuscript")
sys.exit(0 if all(checks) else 1)
