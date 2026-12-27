"""
global_panel.py - global panel experiment: does a nonparametric ensemble beat a parametric ensemble when it is
trained on all countries (World Bank WDI, 1960-2025)?

Target y_t: real GDP growth [%] of a country in year t. Features (all known at the end of year t-1):
  y1, y2       growth at t-1, t-2
  m10, sd10    mean and SD of growth over t-10..t-1 (>=5 years)
  agri1        agriculture value-added growth at t-1
  infl1        sign(x)*log(1+|x|) of GDP-deflator inflation at t-1
  imp1, dimp1  imports [% of GDP] at t-1 and its change t-2 -> t-1
  rem1         personal remittances [% of GDP] at t-1
  wld1, reg1   world and own-region mean growth at t-1
Missing features: training-median imputation plus a missing indicator (agri, rem, imp).
Expanding window: origins T = 1990..2025; each origin trains on all country-years < T and forecasts year T.
Training targets and features are winsorized at the training 1st/99th percentiles; evaluation uses raw values.

Models (pooled across countries):
  parametric : OLS, RIDGE, LASSO, BAYES (Bayesian ridge), MLP (8 hidden units)    -> PE = mean
  nonparametric: RF, ERT, HGB (histogram gradient boosting), KNN (k=50)          -> NPE = mean
Country-level benchmarks: AR (AIC, p<=2, own history), RW, MEAN10.
"""
import glob, io, zipfile, warnings, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from nesba import fit_ar
warnings.filterwarnings("ignore")

IND = {"NY.GDP.MKTP.KD.ZG": "growth", "NV.AGR.TOTL.KD.ZG": "agri", "NY.GDP.DEFL.KD.ZG": "defl",
       "NE.IMP.GNFS.ZS": "imports", "BX.TRF.PWKR.DT.GD.ZS": "remit"}
FEATS = ["y1", "y2", "m10", "sd10", "agri1", "infl1", "imp1", "dimp1", "rem1", "wld1", "reg1",
         "miss_agri", "miss_rem", "miss_imp"]
PARAM = ["OLS", "RIDGE", "LASSO", "BAYES", "MLP"]
NONPAR = ["RF", "ERT", "HGB", "KNN"]


def load(folder):
    frames, meta = {}, None
    for z in sorted(glob.glob(folder + "/API_*.zip")):
        if "(1)" in z:
            continue
        with zipfile.ZipFile(z) as f:
            n = [x for x in f.namelist() if x.startswith("API_")][0]
            df = pd.read_csv(io.BytesIO(f.read(n)), skiprows=4)
            if meta is None:
                meta = pd.read_csv(io.BytesIO(f.read([x for x in f.namelist() if "Metadata_Country" in x][0])))
        code = df["Indicator Code"].iloc[0]
        yrs = [c for c in df.columns if c.isdigit()]
        frames[IND[code]] = df.set_index("Country Code")[yrs].T.astype(float)
        frames[IND[code]].index = frames[IND[code]].index.astype(int)
    wld = frames["growth"]["WLD"]
    countries = meta.loc[meta.Region.notna(), ["Country Code", "Region"]].set_index("Country Code").Region
    return frames, wld, countries


def build(frames, wld, countries):
    g = frames["growth"][countries.index]
    reg_mean = g.T.groupby(countries).mean().T          # region x year mean growth
    rows = []
    for c in countries.index:
        y = g[c]; a = frames["agri"][c]; d = frames["defl"][c]; im = frames["imports"][c]; rm = frames["remit"][c]
        for t in y.index:
            if t - 1 not in y.index:
                continue
            hist = y.loc[t - 10:t - 1].dropna()
            rows.append(dict(country=c, region=countries[c], year=t, y=y.get(t),
                             y1=y.get(t - 1), y2=y.get(t - 2, np.nan),
                             m10=hist.mean() if len(hist) >= 5 else np.nan,
                             sd10=hist.std() if len(hist) >= 5 else np.nan,
                             agri1=a.get(t - 1), infl1=np.sign(d.get(t - 1)) * np.log1p(abs(d.get(t - 1))),
                             imp1=im.get(t - 1), dimp1=im.get(t - 1) - im.get(t - 2, np.nan),
                             rem1=rm.get(t - 1), wld1=wld.get(t - 1), reg1=reg_mean.loc[t - 1, countries[c]]))
    P = pd.DataFrame(rows)
    for v, m in (("agri1", "miss_agri"), ("rem1", "miss_rem"), ("imp1", "miss_imp")):
        P[m] = P[v].isna().astype(float)
    return P[P.y1.notna() & P.m10.notna()].reset_index(drop=True)


def prep(Xtr, Xte, ytr):
    lo, hi = Xtr.quantile(0.01), Xtr.quantile(0.99)
    med = Xtr.median()
    Xtr = Xtr.clip(lo, hi, axis=1).fillna(med); Xte = Xte.clip(lo, hi, axis=1).fillna(med)
    ylo, yhi = np.quantile(ytr, [0.01, 0.99])
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), np.clip(ytr, ylo, yhi)


def fit_predict(Ztr, ytr, Zte, seed=0):
    out = {}
    out["OLS"] = LinearRegression().fit(Ztr, ytr).predict(Zte)
    out["RIDGE"] = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(Ztr, ytr).predict(Zte)
    out["LASSO"] = LassoCV(alphas=np.logspace(-3, 1, 30), cv=5, max_iter=5000, random_state=seed).fit(Ztr, ytr).predict(Zte)
    out["BAYES"] = BayesianRidge().fit(Ztr, ytr).predict(Zte)
    out["MLP"] = MLPRegressor(hidden_layer_sizes=(8,), alpha=1.0, max_iter=2000, early_stopping=True,
                              random_state=seed).fit(Ztr, ytr).predict(Zte)
    out["RF"] = RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=seed).fit(Ztr, ytr).predict(Zte)
    out["ERT"] = ExtraTreesRegressor(300, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=seed).fit(Ztr, ytr).predict(Zte)
    out["HGB"] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                               min_samples_leaf=20, random_state=seed).fit(Ztr, ytr).predict(Zte)
    out["KNN"] = KNeighborsRegressor(50, weights="distance").fit(Ztr, ytr).predict(Zte)
    out["PE"] = np.mean([out[m] for m in PARAM], 0)
    out["NPE"] = np.mean([out[m] for m in NONPAR], 0)
    return out


def run(P, origins=range(1990, 2026), seed=0, verbose=True):
    res = []
    for T in origins:
        tr = P[(P.year < T) & P.y.notna()]; te = P[(P.year == T) & P.y.notna()]
        if len(te) == 0:
            continue
        Ztr, Zte, ytr = prep(tr[FEATS], te[FEATS], tr.y.values)
        pr = fit_predict(Ztr, ytr, Zte, seed)
        d = te[["country", "region", "year", "y", "y1", "m10"]].copy()
        for k, v in pr.items():
            d[k] = v
        d["RW"] = d.y1; d["MEAN10"] = d.m10
        ar = []
        for c in d.country:
            h = P[(P.country == c) & (P.year < T)].sort_values("year").y.dropna().values
            ar.append(fit_ar(h)[1] if len(h) >= 10 else np.nan)
        d["AR"] = ar
        res.append(d)
        if verbose:
            print(T, len(tr), len(te), flush=True)
    return pd.concat(res, ignore_index=True)
