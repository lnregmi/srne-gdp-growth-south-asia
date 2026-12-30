"""11 - Redraw Figs. 2-5 from the saved tables in data/processed, without refitting any model.

Steps 02, 06 and 08 draw the same figures through figures.py; this script only redraws them,
for example after a change of style.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _paths import PROC, FIG
import figures
import matplotlib.pyplot as plt

for name, (fig, path) in figures.draw_all(PROC, FIG).items():
    plt.close(fig); print("wrote", path)
