"""Folders of the replication package, resolved from this file's location."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
for _d in (PROC, TAB, FIG):
    os.makedirs(_d, exist_ok=True)
