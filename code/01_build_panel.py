"""01 - Build the country panel (Section 2.2, Table 1) and the Nepali monthly inputs (Section 3.6).

Reads data/raw/ and writes
  data/processed/global_panel_wdi2025.csv   one row per country-year, target y and the 14 predictors
  data/processed/nowcast_inputs.pkl         monthly Nepal Rastra Bank series, monsoon rainfall, annual growth
"""
import os, sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import RAW, PROC
import global_panel as G

# ---- World Development Indicators panel
frames, wld, countries = G.load(RAW)
P = G.build(frames, wld, countries)
P.to_csv(os.path.join(PROC, "global_panel_wdi2025.csv"), index=False)
print("economies", P.country.nunique(), "| country-years with growth", int(P.y.notna().sum()),
      "| years", P.year.min(), "-", P.year.max())
print("South Asia:", sorted(P[P.region == "South Asia"].country.unique()))

# ---- Nepal Rastra Bank monetary aggregates: fiscal-year blocks of 12 rows from Mid-August
ma = pd.read_excel(os.path.join(RAW, "Monetary-survey-DDD.xlsx"), sheet_name="MA", header=None).iloc[3:351]
ma = ma[ma[1].astype(str).str.startswith("Mid")].reset_index(drop=True)
ma["fy"] = 1998 + np.arange(len(ma)) // 12; ma["h"] = np.arange(len(ma)) % 12 + 1
assert (ma.loc[ma.h == 6, 0].astype(int).values == ma.loc[ma.h == 6, "fy"].values).all()
mon = ma.rename(columns={2: "M1", 4: "M2", 6: "CREDIT"})[["fy", "h", "M1", "M2", "CREDIT"]].astype(float)

# ---- tourist arrivals: calendar year x month
ta = pd.read_excel(os.path.join(RAW, "Tourist-arrivals-2.xlsx"), header=None).iloc[2:]
ta = ta[pd.to_numeric(ta[0], errors="coerce").notna()].iloc[:, :13]
ta.columns = ["year"] + list(range(1, 13))
ta = ta.set_index(ta.year.astype(int)).drop(columns="year").apply(pd.to_numeric, errors="coerce")

# ---- exchange rate: fiscal-year blocks August-July, month-end middle rate
fx = pd.read_excel(os.path.join(RAW, "Exchange-rate.xlsx"), header=None).iloc[4:]
fx["fylab"] = fx[0].ffill(); fx = fx[fx[1].notna()]
fx["fy"] = fx.fylab.astype(str).str[:4].astype(int) + 1; fx["mname"] = fx[1].astype(str).str.strip()
order = ["August", "September", "October", "November", "December", "January", "February", "March",
         "April", "May", "June", "July"]
fx["h"] = fx.mname.map({m: i + 1 for i, m in enumerate(order)}); fx["USD"] = pd.to_numeric(fx[4], errors="coerce")
fx = fx[fx.h.notna()][["fy", "h", "USD"]]

# ---- monsoon (June-September) rainfall of Nepal [mm]: CRU TS 4.07 to 2022 (NPL.json);
#      2023-2025 monthly values of CRU TS 4.10, read from the World Bank Climate Change Knowledge Portal API
r = json.load(open(os.path.join(RAW, "NPL.json")))["data"]["NPL"]
rain = pd.Series(r); rain.index = pd.to_datetime(rain.index)
jj = rain[rain.index.month.isin([6, 7, 8, 9])]
jjas = jj.groupby(jj.index.year).sum()
jjas.loc[2023] = 189.68 + 312.93 + 259.09 + 196.70
jjas.loc[2024] = 183.36 + 337.39 + 247.87 + 215.74
jjas.loc[2025] = 202.82 + 344.72 + 331.08 + 201.28

g = P[P.country == "NPL"].set_index("year").y
ind = P[P.country == "IND"].set_index("year").y
pickle.dump(dict(mon=mon, ta=ta, fx=fx, jjas=jjas, g=g, ind=ind), open(os.path.join(PROC, "nowcast_inputs.pkl"), "wb"))
print("monetary FY", int(mon.fy.min()), "-", int(mon.fy.max()), "| tourists", ta.index.min(), "-", ta.index.max(),
      "| monsoon", jjas.index.min(), "-", jjas.index.max())
