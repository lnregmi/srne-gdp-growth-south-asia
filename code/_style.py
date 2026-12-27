"""Plain matplotlib settings shared by the figure scripts (Times-like serif, 9/8/7 pt)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def apply_style(sizes=(9, 8, 7)):
    base, mid, small = sizes
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def goodness_arrow(ax, text, loc="upper left"):
    x, ha = (0.02, "left") if "left" in loc else (0.98, "right")
    arrow = "\u2193 " if text.lower().startswith("lower") else "\u2191 "
    ax.text(x, 0.98, arrow + text, transform=ax.transAxes, ha=ha, va="top",
            fontsize=plt.rcParams["legend.fontsize"], color="#6B6B6B")
