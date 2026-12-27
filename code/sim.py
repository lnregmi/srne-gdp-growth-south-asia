"""sim.py - RQ1 simulation: NPE vs PE under known data-generating processes (settings in PROTOCOL.md)."""
import sys, os, warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as Ck
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")

def f_raw(dgp, X):
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    if dgp in ("L", "S"): return 0.6 * x1 + 0.4 * x2 - 0.3 * x3
    if dgp == "T": return (x1 > 0.5).astype(float) - 0.5 * (x2 < -0.5)
    if dgp == "U": return -(x1 ** 2 - 1)
    if dgp == "I": return x1 * x2
    raise ValueError(dgp)

# scale so SD(f)=1.25, estimated once on a large reference draw
_ref = np.random.default_rng(12345).normal(size=(200000, 5))
SCALE = {d: 1.25 / f_raw(d, _ref).std() for d in "LTUIS"}

def draw(dgp, n, rng):
    X = rng.normal(size=(n, 5)); e = rng.normal(0, 2.5, n)
    if dgp == "S": e = e - 8 * (rng.random(n) < 0.08)
    return X, 4 + SCALE[dgp] * f_raw(dgp, X) + e

def one(dgp, n, rep):
    rng = np.random.default_rng(rep * 1000 + n + ord(dgp))
    Xtr, ytr = draw(dgp, n, rng); Xte, yte = draw(dgp, 500, rng)
    sc = StandardScaler().fit(Xtr); Z, z = sc.transform(Xtr), sc.transform(Xte)
    p = {}
    p["RF"] = RandomForestRegressor(200, min_samples_leaf=3, max_features=0.6, random_state=rep, n_jobs=1).fit(Z, ytr).predict(z)
    p["ERT"] = ExtraTreesRegressor(200, min_samples_leaf=3, max_features=0.6, random_state=rep, n_jobs=1).fit(Z, ytr).predict(z)
    p["KNN"] = KNeighborsRegressor(max(3, n // 10), weights="distance").fit(Z, ytr).predict(z)
    p["GPR"] = GaussianProcessRegressor(Ck(1.0) * RBF(np.ones(5), (1e-2, 1e3)) + WhiteKernel(1.0), normalize_y=True,
                                        random_state=rep).fit(Z, ytr).predict(z)
    p["OLS"] = LinearRegression().fit(Z, ytr).predict(z)
    p["RIDGE"] = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Z, ytr).predict(z)
    p["LASSO"] = LassoCV(cv=5, random_state=rep, max_iter=5000).fit(Z, ytr).predict(z)
    p["MLP"] = MLPRegressor(hidden_layer_sizes=(8,), alpha=1.0, max_iter=3000, random_state=rep).fit(Z, ytr).predict(z)
    p["NPE"] = np.mean([p[k] for k in ("RF", "ERT", "KNN", "GPR")], 0)
    p["PE"] = np.mean([p[k] for k in ("OLS", "RIDGE", "LASSO", "MLP")], 0)
    p["ORACLE"] = 4 + SCALE[dgp] * f_raw(dgp, Xte) - (8 * 0.08 if dgp == "S" else 0)
    row = dict(dgp=dgp, n=n, rep=rep)
    for k, v in p.items():
        row["rmse_" + k] = float(np.sqrt(((yte - v) ** 2).mean())); row["mae_" + k] = float(np.abs(yte - v).mean())
    return row

if __name__ == "__main__":
    out = sys.argv[1]
    jobs = [(d, n, r) for d in "LTUIS" for n in (30, 60, 300) for r in range(200)]
    rows = Parallel(n_jobs=2, verbose=5)(delayed(one)(*j) for j in jobs)
    pd.DataFrame(rows).to_csv(out, index=False)
