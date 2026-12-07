"""Shared matplotlib style (reference categorical palette, recessive grid)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"   # blue, orange, aqua, yellow
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
SERIES = [C1, C2, C3, C4]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
})


def save(fig, figdir, name):
    import os
    os.makedirs(figdir, exist_ok=True)
    fig.savefig(os.path.join(figdir, name + ".pdf"))
    fig.savefig(os.path.join(figdir, name + ".png"))
    plt.close(fig)
