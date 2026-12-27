"""Shared matplotlib style of the paper's figures.

Times New Roman (TeX Gyre Termes or Nimbus Roman where Times New Roman is not installed),
9/8/7 pt, open frame, one colour per model in every figure (colour-blind safe), no titles
inside the plots and panel labels a), b), ... below each panel.
"""
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# One colour per model, kept identical across figures (based on the Okabe-Ito palette, darkened).
PAL = {
    "SRNE": "#0B3C8C",     # deep blue, the proposed ensemble
    "NPE": "#007F5F",      # bluish green
    "PE": "#C04A00",       # vermilion
    "AR": "#333333",       # near black
    "MEAN10": "#8C8C8C",   # grey
    "GAUSS": "#C04A00",    # Gaussian score, drawn dashed
    "ACCENT": "#B07800",   # amber, single highlighted cases
    "SHADE": "#E8E8E8",    # shock-year bands
    "REF": "#6B6B6B",      # reference lines
}
SEQ3 = ["#BDD7EE", "#5B9BD5", "#1F3A68"]   # light to dark blue, three ordered groups
MARK = {"SRNE": "o", "NPE": "s", "PE": "D", "AR": "^", "MEAN10": "v"}


def _register_times():
    for pat in ("/usr/share/fonts/**/*imes*New*Roman*.ttf", "/usr/share/fonts/**/*texgyretermes*.otf",
                "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf",
                "/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-*.otf",
                "/usr/share/fonts/**/NimbusRoman-*.otf"):
        for f in glob.glob(pat, recursive=True):
            try:
                font_manager.fontManager.addfont(f)
            except Exception:
                pass


def apply_style(sizes=(9, 8, 7)):
    _register_times()
    base, mid, small = sizes
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "axes.edgecolor": "#1A1A1A", "axes.labelcolor": "#1A1A1A",
        "xtick.color": "#1A1A1A", "ytick.color": "#1A1A1A", "text.color": "#1A1A1A",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "lines.linewidth": 1.3, "legend.frameon": False, "legend.handlelength": 1.8,
        "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def panel_xlabel(ax, label, letter):
    """Axis label with the panel letter, not bold, centred on its own line below the panel."""
    ax.set_xlabel(f"{label}\n\n{letter})", linespacing=1.1)


def light_grid(ax, axis="both"):
    ax.grid(axis=axis, color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
