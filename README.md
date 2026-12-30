# Code and data for the SRNE paper

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25684599.svg)](https://doi.org/10.5281/zenodo.25684599)

Code and data which reproduce every table and figure of *Score-driven regime-weighted
nonparametric density ensemble for calibrated probabilistic forecasting with application to
gross domestic product growth in South Asia* (U. Paudel, L. Regmi, N. Paudel, S. P. Panday;
submitted to Applied Soft Computing).

## Contents

| Folder | Content |
|---|---|
| `data/raw/` | Source files: World Bank WDI (214 economies, 1960–2025), Nepal Rastra Bank monthly series, CRU TS rainfall |
| `code/` | Scripts `01`–`11`, run in order |
| `data/processed/` | Panel, out-of-sample forecasts and summary tables written by the scripts |
| `results/` | Tables (CSV) and figures (PDF) of the paper |

## Reproduce

Python 3.13:

```bash
pip install -r requirements.txt
cd code
python 01_build_panel.py           # country panel
python 02_simulation.py            # Table 3, Fig. 2
python 03_split_check_nigeria.py   # Table 4
python 04_pooled_ensembles.py      # pooled ensembles, seeds 0-4
python 05_evaluate_pooled.py       # Table 5
python 06_srne.py                  # Tables 6-9, Fig. 3
python 07_nepal.py                 # Nepal results, Section 3.7
python 08_explain.py               # Figs. 4-5
python 09_paper_tables.py          # results/tables
python 10_check.py                 # compares 163 numbers with the paper
```

The full run takes about 100 minutes on two CPU cores and ends with
`163 of 163 values match the manuscript`.

**Quick check (seconds):** `data/processed/` already holds the outputs of steps 01–08, so
`python 09_paper_tables.py`, `python 10_check.py` and `python 11_redraw_figures.py` rebuild the
tables, the check and the figures without the long run.

## Licence

Code: MIT (`LICENSE`). Processed data and results: CC BY 4.0. Raw files keep the terms of
their publishers (World Bank and CRU TS: CC BY 4.0; Nepal Rastra Bank: public statistics).
