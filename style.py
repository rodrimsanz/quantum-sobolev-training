"""Colours and matplotlib settings shared by the figures of the repository."""

import matplotlib.pyplot as plt

INK, GREY = "#1c1c1c", "#6b6b6b"
CORAL, SLATE, MUSTARD, TEAL = "#f06b54", "#6f7fbd", "#e9b85c", "#4f9aa6"
MINT, ROSE, SKY = "#dcebdf", "#ecd8d6", "#dfe4f2"


def use_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 11, "text.color": INK,
        "axes.titlelocation": "left", "axes.titlesize": 12, "axes.edgecolor": INK,
        "axes.labelcolor": INK, "axes.linewidth": 1.1, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 7,
        "savefig.dpi": 160, "savefig.bbox": "tight", "figure.constrained_layout.use": True,
    })


def dots(color, **kwargs):
    """Marker with a dark outline, used in every plot."""
    return dict(marker="o", color=color, markeredgecolor=INK, markeredgewidth=1.1, **kwargs)
