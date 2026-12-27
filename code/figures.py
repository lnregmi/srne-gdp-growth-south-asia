"""Figures 2-5 of the paper, drawn from the saved result tables in data/processed.

Each function returns a matplotlib figure; draw_all() saves them to results/figures.
The figures carry no titles and no reading aids: the captions in the manuscript explain each panel.
"""
import os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from _style import apply_style, panel_xlabel, light_grid, PAL, SEQ3, MARK

NU = 5.0  # degrees of freedom of the Student-t score (rq6_srne.NU)


def fig2_simulation(proc):
    T = pd.read_csv(os.path.join(proc, "table21_simulation.csv"))
    names = {"L": "Linear", "S": "Linear + shocks", "T": "Threshold", "U": "Inverted-U", "I": "Interaction"}
    order = ["L", "S", "T", "U", "I"]; ns = [30, 60, 300]; mk = {30: "o", 60: "s", 300: "^"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.85), layout="constrained")
    x = np.arange(5); w = 0.26
    for k, n in enumerate(ns):
        v = [T[(T.DGP == d) & (T.n == n)].NPE_win_share.iloc[0] for d in order]
        r = [T[(T.DGP == d) & (T.n == n)].ratio_NPE_PE.iloc[0] for d in order]
        ax[0].bar(x + (k - 1) * w, v, w, color=SEQ3[k], edgecolor="#1A1A1A", lw=0.5, label=f"$n$ = {n}")
        ax[1].plot(x + (k - 1) * w, r, ls="none", marker=mk[n], ms=6, color=SEQ3[k], mec="#1A1A1A", mew=0.6,
                   label=f"$n$ = {n}")
    ax[0].axhline(50, color=PAL["REF"], ls="--", lw=0.8)
    ax[0].set_ylabel("Replications with lower NPE error [%]"); ax[0].set_ylim(0, 105); light_grid(ax[0], "y")
    ax[1].axhline(1, color=PAL["REF"], ls="--", lw=0.8)
    ax[1].set_ylabel("Test RMSE ratio NPE / PE [\u2013]"); ax[1].set_ylim(0.945, 1.025); light_grid(ax[1], "y")
    for a, lab in zip(ax, "ab"):
        a.set_xticks(x); a.set_xticklabels([names[d] for d in order], rotation=25, ha="right")
        panel_xlabel(a, "Data-generating process", lab)
    ax[0].legend(loc="upper left", title="Training size", title_fontsize=9)
    ax[1].legend(loc="lower left", title="Training size", title_fontsize=9)
    return fig


def fig3_accuracy(proc):
    rows = []
    for s in range(5):
        suf = "" if s == 0 else f"_seed{s}"
        sa = pd.read_csv(os.path.join(proc, f"table31_srne_scores{suf}.csv"))
        sa = sa[sa["sample"] == "South Asia (6)"].set_index("model")
        for m in ["SRNE", "NPE", "PE", "AR"]:
            rows.append(dict(seed=s, model=m, RMSE=sa.loc[m, "RMSE"], CRPS=sa.loc[m, "CRPS_regime"]))
    SA = pd.DataFrame(rows).groupby("model")[["RMSE", "CRPS"]].agg(["mean", "min", "max"])
    F = pd.read_csv(os.path.join(proc, "srne_forecasts.csv"))
    NP = F[(F.country == "NPL") & (F.year >= 2000)].sort_values("year")
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    order = ["AR", "PE", "NPE", "SRNE"]
    for a, met, xl, lab in ((ax[0, 0], "RMSE", "RMSE [pp]", "a"), (ax[0, 1], "CRPS", "CRPS [pp]", "b")):
        for i, m in enumerate(order):
            v = SA.loc[m, met]; lo, hi = max(0.0, v["mean"] - v["min"]), max(0.0, v["max"] - v["mean"])
            a.errorbar(v["mean"], i, xerr=[[lo], [hi]], fmt=MARK[m], color=PAL[m], ms=7, capsize=2.5, lw=1.1,
                       mfc=PAL[m] if m == "SRNE" else "white", mew=1.3)
            a.text(v["max"] + (0.014 if met == "RMSE" else 0.007), i, f"{v['mean']:.3f}", va="center", fontsize=9,
                   color=PAL[m])
        a.set_yticks(range(4)); a.set_yticklabels(order); a.margins(x=0.3, y=0.18); light_grid(a, "x")
        a.errorbar([], [], xerr=[[], []], fmt="o", color="#4D4D4D", ms=5, capsize=2.5, lw=1.1, mfc="white", mew=1.2,
                   label="Mean (marker) and range (bar) over five seeds")
        a.set_ylim(-0.6, 4.1); a.legend(loc="upper right", fontsize=8.5, handlelength=1.4, borderaxespad=0.2)
        panel_xlabel(a, xl, lab)
    nep = ["PE", "NPE", "SRNE", "MEAN10", "AR"]; a = ax[1, 0]
    for i, m in enumerate(nep):
        r = np.sqrt(((NP.y - NP[m]) ** 2).mean())
        a.plot([r], [i], MARK[m], color=PAL[m], ms=7, mfc=PAL[m] if m == "SRNE" else "white", mew=1.3)
        a.text(r + 0.014, i, f"{r:.2f}", va="center", fontsize=9, color=PAL[m])
    a.set_yticks(range(len(nep))); a.set_yticklabels(nep); a.margins(x=0.35, y=0.15); light_grid(a, "x")
    panel_xlabel(a, "RMSE [pp]", "c")
    a = ax[1, 1]
    for yr in (2016, 2017, 2020):
        a.axvspan(yr - 0.5, yr + 0.5, color=PAL["SHADE"], lw=0, zorder=0)
    a.plot(NP.year, NP.y, "-", color="#000000", lw=1.4, label="Realised")
    a.plot(NP.year, NP.AR, "--", color=PAL["AR"], lw=1.0, marker="^", ms=3.6, mfc="white", label="AR")
    a.plot(NP.year, NP.SRNE, "-", color=PAL["SRNE"], lw=1.1, marker="o", ms=3.6, label="SRNE")
    a.fill_between([], [], color=PAL["SHADE"], label="Shock year")
    a.set_ylabel("Real GDP growth [%]"); a.set_ylim(-3.5, 14)
    a.legend(loc="upper left", ncols=2, columnspacing=0.9)
    panel_xlabel(a, "Year", "d")
    return fig


def fig4_srne_explanation(proc):
    W = pd.read_csv(os.path.join(proc, "score_weights.csv"))
    NP = pd.read_csv(os.path.join(proc, "table_explain_nepal_levels.csv"))
    R = pd.read_csv(os.path.join(proc, "srne_forecasts.csv"))
    wc = ["w_GAS", "w_GAS_NPE", "w_GAS_PE", "w_AR"]
    E = R[(R.year >= 2000) & R[wc].notna().all(1) & R.surp.notna()]
    n21 = E[(E.country == "NPL") & (E.year == 2021)][wc].values[0]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
    zz = np.linspace(-6, 6, 400)
    ax[0].plot(zz, (NU + 1) / (NU + zz ** 2), color=PAL["SRNE"], lw=1.6, label="Student-$t$, $\\nu=5$")
    ax[0].axhline(1, color=PAL["GAUSS"], ls="--", lw=1.2, label="Gaussian")
    nep = W[(W.country == "NPL") & W.year.isin([2016, 2017, 2020])]
    ax[0].scatter(nep.z, nep.w, s=22, color="#000000", zorder=3)
    pos = {2016: (-2.3, 0.10, "left"), 2020: (-5.8, 0.78, "left"), 2017: (5.8, 0.78, "right")}
    for _, r in nep.iterrows():
        x0, y0, ha = pos[int(r.year)]
        ax[0].annotate(f"Nepal {int(r.year)}", (r.z, r.w), xytext=(x0, y0), ha=ha, va="center", fontsize=9,
                       arrowprops=dict(arrowstyle="-", color="#4D4D4D", lw=0.6, shrinkA=1, shrinkB=3))
    ax[0].set_ylabel("Score weight $w_{c,t}$ [\u2013]"); ax[0].set_xlim(-6, 6); ax[0].set_ylim(0, 1.8)
    ax[0].legend(loc="upper left", fontsize=9)
    panel_xlabel(ax[0], "Standardised error $e_{c,t}/s_{c,t}$ [\u2013]", "a")
    for yr in (2016, 2020):
        ax[1].axvspan(yr - 0.5, yr + 0.5, color=PAL["SHADE"], lw=0, zorder=0)
    ax[1].plot(NP.year, NP.y, color="#000000", lw=1.1, marker="o", ms=2.5, label="Realised growth")
    ax[1].plot(NP.year, NP.level_t, color=PAL["SRNE"], lw=1.6, label="Student-$t$ level")
    ax[1].plot(NP.year, NP.level_gauss, color=PAL["GAUSS"], lw=1.3, ls="--", label="Gaussian level")
    ax[1].fill_between([], [], color=PAL["SHADE"], label="Shock year")
    ax[1].set_ylabel("Growth and level [%]"); ax[1].set_ylim(-3.5, 17.5)
    ax[1].legend(loc="upper left", fontsize=8.5, ncols=2, columnspacing=0.8, handlelength=1.5)
    panel_xlabel(ax[1], "Year", "b")
    xs = np.arange(4); mean = E[wc].mean().values; lo = E[wc].quantile(.05).values; hi = E[wc].quantile(.95).values
    ax[2].errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="o", color=PAL["SRNE"], ms=5, capsize=3, lw=1.2,
                   label="Mean, 5\u201395 % range")
    ax[2].scatter(xs + 0.22, n21, marker="D", s=22, color=PAL["ACCENT"], edgecolor="#1A1A1A", lw=0.5, zorder=3,
                  label="Nepal 2021")
    ax[2].axhline(0.25, color=PAL["REF"], ls=":", lw=1, label="Equal weight")
    ax[2].set_xticks(xs, ["GAS", "GAS-\nNPE", "GAS-\nPE", "AR"]); ax[2].set_ylabel("Weight $\\omega_m$ [\u2013]")
    ax[2].set_ylim(0.12, 0.34); ax[2].legend(loc="lower left", fontsize=9); light_grid(ax[2], "y")
    panel_xlabel(ax[2], "Component", "c")
    return fig


def fig5_shap_explanation(proc):
    gi = pd.read_csv(os.path.join(proc, "table26_shap_global.csv")).iloc[:8][::-1]
    ni = pd.read_csv(os.path.join(proc, "table27_shap_nepal.csv"))[::-1]
    PD = pd.read_csv(os.path.join(proc, "pd_curves.csv"))
    lab_g = {"y1": "Growth $t-1$", "m10": "10-year mean growth", "wld1": "World growth $t-1$",
             "reg1": "Regional growth $t-1$", "y2": "Growth $t-2$", "infl1": "Inflation $t-1$ (log)",
             "sd10": "10-year growth SD", "agri1": "Agriculture growth $t-1$"}
    lab_n = {"credit": "Private credit growth", "tour": "Tourist arrivals growth", "rain": "Monsoon rainfall anomaly",
             "m2": "Broad money (M2) growth", "y1": "Growth $t-1$", "ind1": "India growth $t-1$",
             "fxdep": "NPR/USD depreciation"}
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0), layout="constrained")
    ax[0, 0].barh([lab_g.get(k, k) for k in gi.global_feature], gi.global_mean_abs_shap, color=PAL["SRNE"], height=0.65,
                  label="Random forest, pooled panel")
    ax[1, 0].barh([lab_n[k] for k in ni.nepal_feature], ni.nepal_mean_abs_shap, color=PAL["NPE"], height=0.65,
                  label="Random forest, Nepali nowcast")
    for a in (ax[0, 0], ax[1, 0]):
        a.legend(loc="lower right")
    for a, lab in ((ax[0, 0], "a"), (ax[1, 0], "c")):
        light_grid(a, "x"); panel_xlabel(a, "Mean |SHAP| [pp]", lab)
    shades = {"y1": ("-", "o", PAL["SRNE"]), "m10": ("--", "s", "#4F7FC9"), "wld1": (":", "^", "#1A1A1A")}
    for f, (ls, mk, c) in shades.items():
        d = PD[(PD.model == "global") & (PD.feature == f)]
        ax[0, 1].plot(d.value, d.pd, ls=ls, marker=mk, ms=3, color=c, label=lab_g[f])
    for f, ls, mk, c in (("credit", "-", "o", PAL["NPE"]), ("rain", "--", "s", PAL["ACCENT"])):
        d = PD[(PD.model == "nepal") & (PD.feature == f)]
        ax[1, 1].plot(d.value, d.pd, ls=ls, marker=mk, ms=3, color=c, label=lab_n[f])
    for a, lab, loc in ((ax[0, 1], "b", "upper left"), (ax[1, 1], "d", "upper left")):
        a.set_ylabel("Partial dependence of growth [%]"); a.legend(loc=loc); a.margins(0.05); light_grid(a)
        panel_xlabel(a, "Predictor value [%]", lab)
    lo_, hi_ = ax[1, 1].get_ylim(); ax[1, 1].set_ylim(lo_, hi_ + 0.45 * (hi_ - lo_))
    return fig


def draw_all(proc, figdir):
    apply_style()
    out = {}
    for name, fn in (("fig2_simulation", fig2_simulation), ("fig3_accuracy", fig3_accuracy),
                     ("fig4_srne_explanation", fig4_srne_explanation), ("fig5_shap_explanation", fig5_shap_explanation)):
        fig = fn(proc); path = os.path.join(figdir, name + ".pdf"); fig.savefig(path); out[name] = (fig, path)
    return out
