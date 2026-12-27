
"""
run_nepal.py - full evaluation for the NESBA manuscript (Tables 1-4).
Usage: python run_nepal.py nepal_indicators.csv
Expected columns (one row per year): year, gdp_growth, gdp_level,
  health_exp, net_migration, population, life_exp, electricity, internet,        <- Adewale et al. (2024) set
  remittance, india_growth, rainfall_anom, tourist_growth, imports, inflation     <- Nepal drivers
"""
import sys, numpy as np, pandas as pd, nesba
A24_LEVEL = ["health_exp", "net_migration", "population", "life_exp", "electricity", "internet"]
DRIVERS = ["remittance", "india_growth", "rainfall_anom", "tourist_growth", "imports", "inflation"]

def prepare(df):
    d = df.sort_values("year").copy()
    for c in ["population", "health_exp", "electricity", "internet"]:      # remove common trends
        d[c + "_g"] = d[c].pct_change() * 100 if c == "population" else d[c].diff()
    d["shock"] = d.year.isin([2015, 2016, 2020]).astype(float)
    a24 = ["health_exp_g", "net_migration", "population_g", "life_exp", "electricity_g", "internet_g"]
    return d, a24

def main(path, first_forecast=2000):
    raw = pd.read_csv(path); d, a24 = prepare(raw)
    preds = a24 + DRIVERS + ["shock"]
    # Table 1: original contemporaneous 80/20 design on levels
    t1 = nesba.a24_original(raw, A24_LEVEL, "gdp_level"); t1.to_csv("table1_a24_original.csv", index=False)
    # main run (long sample: drop health expenditure, which starts in 2000)
    long_preds = [p for p in preds if p != "health_exp_g"]; long_a24 = [p for p in a24 if p != "health_exp_g"]
    res = nesba.run_nesba(d, long_preds, long_a24, first_forecast=first_forecast)
    res.to_csv("forecasts_nesba.csv", index=False)
    t2, t3 = nesba.summarize(res); t2.to_csv("table2_point_accuracy.csv", index=False)
    # ablations
    abl = {"NESBA (full)": res,
           "without SBL layer": nesba.run_nesba(d, long_preds, long_a24, first_forecast, use_sbl=False, verbose=False),
           "equal weights": nesba.run_nesba(d, long_preds, long_a24, first_forecast, hedge=False, verbose=False),
           "split conformal": nesba.run_nesba(d, long_preds, long_a24, first_forecast, interval="split", verbose=False),
           "without Nepal drivers": nesba.run_nesba(d, [p for p in long_preds if p not in DRIVERS], long_a24, first_forecast, verbose=False)}
    rows = []
    for k, r in abl.items():
        rows.append(dict(variant=k, RMSE=np.sqrt(np.mean((r.actual - r.NESBA) ** 2)), mean_CRPS=r.crps.mean(),
                         coverage=np.mean((r.actual >= r.lo) & (r.actual <= r.hi)) * 100))
    t4 = pd.DataFrame(rows); t4.to_csv("table4_ablation.csv", index=False)
    sc = abl["split conformal"]
    t3 = pd.concat([t3, pd.DataFrame([dict(interval="split conformal",
              coverage=np.mean((sc.actual >= sc.lo) & (sc.actual <= sc.hi)) * 100, width=np.mean(sc.hi - sc.lo))])])
    t3.to_csv("table3_intervals.csv", index=False)
    # short sample with all predictors (2000-2024)
    res_s = nesba.run_nesba(d[d.year >= 2000], preds, a24, first_forecast=2016, verbose=False)
    nesba.summarize(res_s)[0].to_csv("table2b_short_sample.csv", index=False)
    for t in (t1, t2, t3, t4): print(t.round(3).to_string(index=False), "\n")

if __name__ == "__main__":
    main(sys.argv[1])
