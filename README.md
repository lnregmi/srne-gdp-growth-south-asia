# Score-driven regime-weighted nonparametric density ensemble learning for calibrated and explainable gross domestic product growth forecasting in South Asia

Replication material for the paper *Score-driven regime-weighted nonparametric
density ensemble learning for calibrated and explainable gross domestic product
growth forecasting in South Asia*.

The study forecasts annual real GDP growth of 214 economies over 2000–2025 in
expanding windows, with six South Asian economies (Nepal, India, Bangladesh,
Sri Lanka, Pakistan, Bhutan) as the target region. The proposed ensemble (SRNE)
consists of four components: a Student-*t* score-driven level, a nonparametric
deviation model pooled across economies, a regime-weighted combination, and a
regime-conditional density. Every table and figure of the paper is rebuilt from
the raw files by the scripts in `code/`.

## Layout

```
data/raw/          source files as published (World Bank, Nepal Rastra Bank, CRU TS rainfall)
data/processed/    the panel, the out-of-sample forecasts and the work tables derived from them
code/              numbered scripts which rebuild the panel, the forecasts, the tests and the figures
results/tables/    the tables of the paper, numbered as in the manuscript, as CSV
results/figures/   the figures of the paper, as PDF (vector)
exploratory/       scripts of the exploratory variants listed in the paper's Appendix A
PROTOCOL.md        the analysis protocol, written before the confirmatory runs
```

## Reproducing

```bash
pip install -r requirements.txt
cd code
python 01_build_panel.py          # country panel (Table 1) and Nepali monthly inputs           ~10 s
python 02_simulation.py           # simulation, Table 3 and Fig. 2                               ~35 min
python 03_split_check_nigeria.py  # random against chronological split, Table 4                 ~5 min
python 04_pooled_ensembles.py     # pooled NPE, PE and benchmarks, seeds 0-4                     ~17 min
python 05_evaluate_pooled.py      # seed-averaged scores, DM tests, model confidence set, Table 5 ~5 min
python 06_srne.py                 # SRNE for seeds 0-4, Tables 6-9 and Fig. 3                    ~24 min
python 07_nepal.py                # Nepal nowcast, monthly SRNE and the SPA test (Section 3.6)    ~10 min
python 08_explain.py              # score weights, regime weights, SHAP; Figs. 4 and 5            ~3 min
python 09_paper_tables.py         # assemble the paper's tables into results/tables/
python 10_check.py                # compare every rebuilt number with the manuscript
python 11_redraw_figures.py       # optional: redraw Figs. 2-5 from data/processed in seconds
```

Times are for two CPU cores; the release run took 98 minutes in all. Steps 02, 04 and 06 dominate. The out-of-sample
forecasts are already in `data/processed/`, so steps 09 and 10 run in seconds
without the earlier steps. `06_srne.py --reuse-stage1` keeps the stage-1 fits of
an earlier run.

## Map from the paper to the code

| Paper | Script | Output |
|---|---|---|
| Table 1, predictors | `01_build_panel.py`, `global_panel.py` | `data/processed/global_panel_wdi2025.csv` |
| Table 2, learner settings | `global_panel.py` (`fit_predict`) | settings in the code |
| Table 3, Fig. 2, simulation | `02_simulation.py`, `sim.py` | `table3_simulation.csv`, `fig2_simulation.pdf` |
| Table 4, split check | `03_split_check_nigeria.py`, `rq5_adewale.py` | `table4_split_nigeria.csv` |
| Table 5, pooled ensembles | `04_pooled_ensembles.py`, `05_evaluate_pooled.py` | `table5_pooled_ensembles.csv` |
| Eqs. (3)–(17), SRNE | `rq6_srne.py` | `data/processed/srne_forecasts*.csv` |
| Tables 6–9, Fig. 3 | `06_srne.py`, `09_paper_tables.py` | `table6`–`table9`, `fig3_accuracy.pdf` |
| Section 3.6, Nepal and SPA test | `07_nepal.py`, `rq3`, `rq7`, `rq8`, `rq9` | `nepal_spa_test.csv` |
| Fig. 4, explanation of SRNE | `08_explain.py` | `fig4_srne_explanation.pdf`, `explain_*.csv` |
| Fig. 5, SHAP and partial dependence | `08_explain.py` | `fig5_shap_explanation.pdf`, `shap_*.csv` |
| Appendix A, variant log | `exploratory/`, `PROTOCOL.md` | `tableA1_variant_log.csv` |

Fig. 1 is a diagram drawn in the manuscript source and has no script.

## Expected output

`10_check.py` compares 163 values printed in the paper with the rebuilt ones,
to the decimals printed, and ends with `163 of 163 values match the manuscript`
on the release run. The headline values:

| step | result | paper |
|---|---|---|
| `02_simulation` | NPE wins 95.5–99.5 % of replications for nonlinear processes at n = 300, 10.5–13.0 % for linear ones | Table 3 |
| `05_evaluate_pooled` | all economies, RMSE NPE **5.272**, PE **5.432** pp | Table 5 |
| `06_srne` | South Asia, RMSE SRNE **3.065**, NPE 3.160, PE 3.262, AR 3.247 pp; CRPS SRNE **1.550** pp | Table 6 |
| `06_srne` | SRNE below PE in RMSE in all six economies, below AR in five | Table 9 |
| `07_nepal` | Nepal: best nowcast 2.516 against AR 2.567 pp, SPA p = **0.73** | Section 3.6 |
| `08_explain` | mean score weight 1.14 (error below 1 SD) to 0.22 (above 3 SD) | Section 3.8 |

## Notes on the evaluation

* Every forecast of year *T* uses only the years before *T*: parameters,
  preprocessing statistics and past errors are recomputed at each origin.
* Every point forecast of every model is clipped to the 1st–99th percentile of
  the growth observed before its year (Eq. (22) of the paper), because the AR
  benchmark diverged for Nauru in 1992–1993. The clipping was added after the
  first scoring run and is the one deviation from `PROTOCOL.md`.
* Stochastic learners use seeds 0–4; Tables 6, 8 and 9 report seed 0, and
  Table 7 and Fig. 3 report the range over the five seeds.

## What is not in this release

The manuscript. Everything needed to rebuild its numbers is here.

## Licence

No licence is set yet. Add one before making the repository public, and read
`data/raw/README.md` first: the raw files are redistributed from the World Bank,
Nepal Rastra Bank and the Climatic Research Unit, whose terms govern them and may
differ from the licence covering the code.

## Citation

See `CITATION.cff`.
