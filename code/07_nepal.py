"""07 - Nepal: monthly nowcast with transfer, AR-anchored designs, monthly SRNE and the SPA test (Section 3.6).

Runs, in order,
  rq3_transfer.py     nowcast from Nepal Rastra Bank monthly indicators with the pooled forecast as an input
  rq7_arc.py          five AR-anchored designs, selected on non-South-Asian economies
  rq8_nepal_srne.py   monthly-indicator version of SRNE, fixed before its run
  rq9_spa.py          superior predictive ability test over all searched specifications for Nepal
Writes nowcast_transfer_forecasts.csv, arc_forecasts.csv, nepal_srne_forecasts.csv, table25, table34-39 in data/processed/.
"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from _paths import PROC
if "--rerun" in sys.argv:
    p = os.path.join(PROC, "rq7_stage1.csv")
    if os.path.exists(p):
        os.remove(p)
for f in ("rq3_transfer.py", "rq7_arc.py", "rq8_nepal_srne.py", "rq9_spa.py"):
    print("=====", f, flush=True)
    runpy.run_path(os.path.join(HERE, f), run_name="__main__")
