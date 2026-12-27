# Code and data for the SRNE paper

This repository contains the code and data that reproduce every table and figure of

> U. Paudel, L. Regmi, N. Paudel, S. P. Panday. *Score-driven regime-weighted nonparametric
> density ensemble for calibrated probabilistic forecasting with application to gross domestic
> product growth in South Asia.* Submitted to Applied Soft Computing.

## Contents

| Folder | Content |
|---|---|
| `data/raw/` | source data: World Bank WDI (214 economies, 1960–2025), Nepal Rastra Bank monthly series, CRU TS rainfall |
| `code/` | scripts `01`–`11` that rebuild the results from the raw data |
| `data/processed/` | country panel, seed-0 forecasts and the summary tables the paper's tables and figures are drawn from |
| `results/` | the paper's tables (CSV) and figures (PDF) |

`PROTOCOL.md` is the analysis protocol fixed before the confirmatory runs.

## Reproduce

```bash
pip install -r requirements.txt
cd code
python 01_build_panel.py        # panel
python 02_simulation.py         # Table 3, Fig. 2
python 03_split_check_nigeria.py   # Table 4
python 04_pooled_ensembles.py   # pooled ensembles, seeds 0-4
python 05_evaluate_pooled.py    # Table 5
python 06_srne.py               # Tables 6-9, Fig. 3
python 07_nepal.py              # Section 3.6
python 08_explain.py            # Figs. 4-5
python 09_paper_tables.py       # results/tables
python 10_check.py              # compares 163 numbers with the manuscript
```

The full run takes about 100 minutes on two CPU cores and ends with
`163 of 163 values match the manuscript`. Steps 09–11 run in seconds from the files in
`data/processed/` (`11_redraw_figures.py` redraws the figures).

## Licence

Code: MIT. Processed data and results: CC BY 4.0. Raw files keep their publishers' terms
(see `LICENSE-DATA.md`).

## Citation

See `CITATION.cff`.
