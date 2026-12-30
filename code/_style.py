"""Shared matplotlib style of the paper's figures.

Times New Roman (Liberation Serif, a TrueType font with the same metrics, where Times New Roman is not installed),
10/9.5/9 pt, open frame, one colour per model in every figure (colour-blind safe), no titles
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


def apply_style(sizes=(10, 9.5, 9)):
    _register_times()
    base, mid, small = sizes
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base, "axes.labelsize": base, "legend.fontsize": mid,
        "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.9, "axes.edgecolor": "#1A1A1A", "axes.labelcolor": "#1A1A1A",
        "xtick.color": "#1A1A1A", "ytick.color": "#1A1A1A", "text.color": "#1A1A1A",
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.labelpad": 2.5, "figure.constrained_layout.w_pad": 0.02, "figure.constrained_layout.h_pad": 0.02,
        "figure.constrained_layout.wspace": 0.04, "figure.constrained_layout.hspace": 0.04,
        "lines.linewidth": 1.5, "legend.frameon": False, "legend.handlelength": 1.8,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })


def panel_xlabel(ax, label, letter):
    """Axis label with the panel letter, not bold, centred on its own line below the panel."""
    ax.set_xlabel(f"{label}\n{letter})", linespacing=1.25)


def light_grid(ax, axis="both"):
    ax.grid(axis=axis, color="#E3E3E3", lw=0.5); ax.set_axisbelow(True)
