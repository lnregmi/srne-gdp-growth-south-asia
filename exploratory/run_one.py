
import sys, os, numpy as np, pandas as pd, nesba
tag, variant = sys.argv[1], sys.argv[2]
raw = pd.read_csv("nepal_indicators.csv").sort_values("year"); raw = raw[raw.year >= 1961].reset_index(drop=True)
d = raw.copy(); d["internet"] = d["internet"].ffill()
d["population_g"] = d["population"].pct_change() * 100
d["electricity_g"] = d["electricity"].diff(); d["internet_g"] = d["internet"].diff()
d["shock"] = d.year.isin([2015, 2016, 2020]).astype(float)
A24 = ["net_migration", "population_g", "life_exp", "electricity_g", "internet_g"]
DRV = ["remittance", "india_growth", "inflation", "imports"]
MAC = ["india_growth", "inflation", "imports", "shock"]
if tag == "A": preds, a24, kw = A24 + DRV + ["shock"], A24, dict(first_forecast=2010, min_train=12)
else: preds, a24, kw = MAC, None, dict(first_forecast=1985, min_train=15)
opt = {"v3": dict(base="ridge", loo=True, gate=True), "v3loo": dict(base="ridge", loo=True), "v2n": dict(base="ridge", norm="robust"), "v2": dict(base="ridge"), "full": {}, "nosbl": dict(use_sbl=False), "equal": dict(hedge=False), "split": dict(interval="split")}.get(variant, {})
if variant == "nodrivers": preds = A24 + ["shock"]
r = nesba.run_nesba(d, preds, a24, verbose=False, **kw, **opt)
r.to_csv(os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", f"run_{tag}_{variant}.csv"), index=False)
print(tag, variant, len(r))
