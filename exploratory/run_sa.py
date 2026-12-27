"""Worker: python run_sa.py FAMILY(NPE|PE) MODE(single|panel) [COUNTRY ...]
Writes $CS_WORKDIR/.cache/sa_<family>_<mode>_<tag>.csv"""
import os, sys, gc, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ens_compare as E

fam, mode = sys.argv[1], sys.argv[2]
only = sys.argv[3:]
P = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "southasia_panel.csv"))
P["imports"] = P.groupby("country").imports.transform(lambda s: s.interpolate(limit_area="inside"))
P["shock"] = ((P.year == 2020) | ((P.country == "NPL") & P.year.isin([2015, 2016]))).astype(float)
D = E.make_features(P, ["growth", "india_growth", "defl", "imports", "shock"])
learners = E.NPE if fam == "NPE" else E.PE
years = range(1985, 2024)
cache = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache"); os.makedirs(cache, exist_ok=True)
base_cols = ["L_growth", "L_india_growth", "L_defl", "L_imports", "L_shock"]
if mode == "panel":
    res = E.run(D, base_cols, learners, years, pooled=True, verbose=True)
    res.to_csv(os.path.join(cache, f"sa_{fam}_panel_all.csv"), index=False)
else:
    outs = []
    for c in (only or sorted(D.country.unique())):
        cols = [k for k in base_cols if not (c == "IND" and k == "L_india_growth")]
        r = E.run(D[D.country == c], cols, learners, years, pooled=False)
        outs.append(r); print(c, len(r), flush=True); gc.collect()
        pd.concat(outs).to_csv(os.path.join(cache, f"sa_{fam}_single_{'_'.join(only) or 'all'}.csv"), index=False)
