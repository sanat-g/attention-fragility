"""Shared styling for paper figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


METHOD_LABELS = {
    "rotated_uniform": "Rotated",
    "turboquant_like": "TQ-Like",
    "turboquant_faithful": "TQ-Faithful",
}

METHOD_COLORS = {
    "rotated_uniform": "#E69F00",
    "turboquant_like": "#009E73",
    "turboquant_faithful": "#0072B2",
}

METHOD_MARKERS = {
    "rotated_uniform": "o",
    "turboquant_like": "o",
    "turboquant_faithful": "o",
}


def set_paper_style() -> None:
    """Apply consistent paper styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "normal",
            "figure.titlesize": 14,
            "figure.titleweight": "normal",
            "font.family": "sans-serif",
            "font.size": 10,
            "legend.fontsize": 9,
            "lines.linewidth": 1.5,
            "lines.markersize": 5.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.facecolor": "white",
        }
    )


def clean_axes(ax) -> None:
    """Remove clutter and soften grids."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.tick_params(colors="#333333", width=0.8)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)


def save_figure(fig, path: Path) -> None:
    """Save PNG and vector PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
