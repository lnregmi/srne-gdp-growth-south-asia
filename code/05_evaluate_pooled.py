"""05 - Seed-averaged accuracy, Diebold-Mariano tests and model confidence set of the pooled ensembles (Section 3.3, Table 5).

Runs rq2_evaluate.py, which writes data/processed/table22_seed_spread.csv, table23_global_seedavg.csv,
table24_mcs_global.csv and global_seedavg_scored.csv.
"""
import os, sys, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rq2_evaluate.py"), run_name="__main__")
