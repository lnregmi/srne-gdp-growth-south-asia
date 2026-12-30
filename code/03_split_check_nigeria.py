"""03 - Random against chronological split for the learners of Adewale et al. (2024) (Section 3.2, Table 4).

Runs rq5_adewale.py, which writes data/processed/table30_adewale_headtohead.csv.
"""
import os, sys, runpy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rq5_adewale.py"), run_name="__main__")
