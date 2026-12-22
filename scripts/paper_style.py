"""Shared matplotlib style for the paper figures.

Figures are drawn at the width at which they are printed (the text width of the paper is 6.77 in), so the
font sizes below are the sizes on the page: close to the caption size, in a sans-serif font.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT_WIDTH = 6.77  # inches; letter paper with 2.2 cm margins
BLACK, GRID = "#000000", "#b0b0b0"


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": BLACK,
        "text.color": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    })


def clean(ax, grid="y"):
    """Faint dashed grid on one axis, no top or right border."""
    getattr(ax, f"{grid}axis").grid(True, color=GRID, linewidth=0.5, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)


def save(fig, path, png=None):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    if png:
        fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
