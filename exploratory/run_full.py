
import numpy as np, pandas as pd, nesba, time
t0 = time.time()
raw = pd.read_csv("nepal_indicators.csv").sort_values("year")
raw = raw[raw.year >= 1961].reset_index(drop=True)   # 1960 has no growth value
d = raw.copy()
d["internet"] = d["internet"].ffill()                  # 2022-2023 missing in WDI vintage: carried forward
d["population_g"] = d["population"].pct_change() * 100
d["electricity_g"] = d["electricity"].diff(); d["internet_g"] = d["internet"].diff()
d["shock"] = d.year.isin([2015, 2016, 2020]).astype(float)
A24 = ["net_migration", "population_g", "life_exp", "electricity_g", "internet_g"]
DRV = ["remittance", "india_growth", "inflation", "imports"]
MAC = ["india_growth", "inflation", "imports", "shock"]
full = A24 + DRV + ["shock"]
out = {}
# Table 1: contemporaneous 80/20 replication on levels, 2000-2021 (22 years, as in Adewale et al. 2024)
t1 = nesba.a24_original(raw[(raw.year >= 2000) & (raw.year <= 2021)],
                        ["health_exp", "net_migration", "population", "life_exp", "electricity", "internet"], "gdp_level")
t1.to_csv("table1_a24_original.csv", index=False); print(t1.round(4).to_string(index=False), flush=True)
# Setting A: full predictor set, forecasts 2010-2023
kwA = dict(first_forecast=2010, min_train=12, verbose=False)
runsA = {"NESBA (full)": nesba.run_nesba(d, full, A24, **kwA)}
runsA["NESBA (full)"].to_csv("forecasts_A_full.csv", index=False); print("A main", round(time.time()-t0), flush=True)
runsA["without SBL layer"] = nesba.run_nesba(d, full, A24, use_sbl=False, **kwA)
runsA["equal weights"] = nesba.run_nesba(d, full, A24, hedge=False, **kwA)
runsA["split conformal"] = nesba.run_nesba(d, full, A24, interval="split", **kwA)
runsA["without Nepal drivers"] = nesba.run_nesba(d, A24 + ["shock"], A24, **kwA)
print("A ablations", round(time.time()-t0), flush=True)
# Setting B: macro predictor set, forecasts 1985-2023
kwB = dict(first_forecast=1985, min_train=15, verbose=False)
runsB = {"NESBA (full)": nesba.run_nesba(d, MAC, None, **kwB)}
runsB["NESBA (full)"].to_csv("forecasts_B_macro.csv", index=False); print("B main", round(time.time()-t0), flush=True)
runsB["without SBL layer"] = nesba.run_nesba(d, MAC, None, use_sbl=False, **kwB)
runsB["equal weights"] = nesba.run_nesba(d, MAC, None, hedge=False, **kwB)
runsB["split conformal"] = nesba.run_nesba(d, MAC, None, interval="split", **kwB)
print("B ablations", round(time.time()-t0), flush=True)
for tag, runs in (("A", runsA), ("B", runsB)):
    t2, t3 = nesba.summarize(runs["NESBA (full)"])
    t2.to_csv(f"table2{tag}_point_accuracy.csv", index=False)
    sc = runs["split conformal"]
    t3 = pd.concat([t3, pd.DataFrame([dict(interval="split conformal",
          coverage=np.mean((sc.actual >= sc.lo) & (sc.actual <= sc.hi)) * 100, width=np.mean(sc.hi - sc.lo))])])
    t3["mean_CRPS_NESBA"] = runs["NESBA (full)"].crps.mean(); t3.to_csv(f"table3{tag}_intervals.csv", index=False)
    rows = [dict(variant=k, RMSE=np.sqrt(np.mean((r.actual - r.NESBA) ** 2)), mean_CRPS=r.crps.mean(),
                 coverage=np.mean((r.actual >= r.lo) & (r.actual <= r.hi)) * 100) for k, r in runs.items()]
    pd.DataFrame(rows).to_csv(f"table4{tag}_ablation.csv", index=False)
    for k, r in runs.items(): r.to_csv(f"$CS_WORKDIR/.cache/run_{tag}_{k.replace(' ', '_').replace('(', '').replace(')', '')}.csv".replace("$CS_WORKDIR", __import__('os').environ.get('CS_WORKDIR', '.')), index=False)
    print(tag, "\n", t2.round(3).to_string(index=False), "\n", t3.round(2).to_string(index=False), "\n",
          pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
print("done", round(time.time()-t0))
