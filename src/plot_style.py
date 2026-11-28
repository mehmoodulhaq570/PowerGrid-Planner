"""Shared plot style for all project figures.

Copied from the reference project (Solar FYP, experiment/figures.py):
serif font, bold 16 pt titles, bold 14 pt axis labels, 13 pt ticks, 12 pt legend,
dashed light grid, default matplotlib colours, 300 dpi PNG with tight bounding box.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TITLE, LABEL, TICK, LEGEND = 16, 14, 13, 12
plt.rcParams.update({"font.family": "serif", "font.size": 13, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})

# colours (same as the reference project)
C_ACTUAL, C_PRED = "#32CD32", "#FF2400"
C_BLUE, C_ORANGE, C_GREEN, C_RED, C_PURPLE, C_GRAY = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#7f7f7f")


def style(ax, title=None, xlabel=None, ylabel=None, tick=TICK):
    if title is not None:
        ax.set_title(title, fontsize=TITLE, fontweight="bold")
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontsize=LABEL, fontweight="bold")
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontsize=LABEL, fontweight="bold")
    ax.tick_params(axis="both", labelsize=tick)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)
    print(f"saved {name}.png")
