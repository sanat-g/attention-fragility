#!/usr/bin/env python3
"""Generate selected paper-ready figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, ScalarFormatter


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plot_style import (  # noqa: E402
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_MARKERS,
    clean_axes,
    save_figure,
    set_paper_style,
)


METHOD_ORDER = ["turboquant_faithful", "turboquant_like", "rotated_uniform"]
BUCKET_ORDER = [f"q{i}" for i in range(1, 6)]
BIT_WIDTHS = [2, 3, 4, 8]


def parse_args() -> argparse.Namespace:
    """Parse figure paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=ROOT / "outputs/final/data/kv_attention_summary.csv",
    )
    parser.add_argument(
        "--predictor-csv",
        type=Path,
        default=ROOT / "outputs/final/data/kv_attention_predictor_diagnostics.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/final/figures/paper_figures",
    )
    return parser.parse_args()


def method_name(quantizer: str, sketch_dim: float | None = None) -> str:
    """Format method labels."""
    label = METHOD_LABELS.get(quantizer, quantizer)
    if quantizer == "turboquant_faithful" and pd.notna(sketch_dim):
        return f"{label} ({int(sketch_dim)})"
    return label


def plot_margin_metric(
    summary: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: Path,
    percent: bool = False,
) -> None:
    """Plot margin curves by bit width."""
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.25, 5.7),
        sharex=True,
        constrained_layout=True,
    )
    axes = axes.ravel()

    for ax, bit_width in zip(axes, BIT_WIDTHS):
        bit_df = summary[summary["bit_width"] == bit_width]
        for quantizer in METHOD_ORDER:
            subset = bit_df[bit_df["quantizer"] == quantizer].copy()
            if subset.empty:
                continue
            subset["margin_bucket"] = subset["margin_bucket"].astype(str)
            subset = subset.set_index("margin_bucket").reindex(BUCKET_ORDER)
            sketch_dim = subset["tq_sketch_dim"].dropna()
            sketch_value = sketch_dim.iloc[0] if not sketch_dim.empty else None
            ax.plot(
                BUCKET_ORDER,
                subset[metric],
                color=METHOD_COLORS[quantizer],
                marker=METHOD_MARKERS[quantizer],
                markeredgecolor="white",
                markeredgewidth=0.7,
                label=method_name(quantizer, sketch_value),
            )

        ax.set_title(f"{bit_width}-bit", pad=5)
        clean_axes(ax)
        ax.set_xlim(-0.15, 4.15)
        ax.margins(y=0.08)
        if percent:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.set_ylim(bottom=0)
        elif bit_width == 8:
            formatter = ScalarFormatter(useMathText=True)
            formatter.set_powerlimits((-3, 3))
            ax.yaxis.set_major_formatter(formatter)

    fig.suptitle(title, y=1.15)
    fig.supxlabel("Margin Bucket (Low to High)", fontsize=11)
    fig.supylabel(ylabel, fontsize=11)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=len(labels),
        frameon=False,
        handlelength=2.4,
        columnspacing=1.5,
    )
    save_figure(fig, output_path)
    plt.close(fig)


def plot_predictor_auroc(diagnostics: pd.DataFrame, output_path: Path) -> None:
    """Plot predictor AUROC by method."""
    plot_df = diagnostics[
        (diagnostics["bit_width"].astype(str) == "all")
        & (diagnostics["predictor"] == "fragility_score")
    ].copy()

    tasks = [
        ("auroc_top1_flip", "Top-1 Flip"),
        ("auroc_high_kl", "High-KL Failure"),
    ]
    x = np.arange(len(tasks))
    width = 0.22

    fig, ax = plt.subplots(figsize=(7.25, 4.4))
    for index, quantizer in enumerate(METHOD_ORDER):
        row = plot_df[plot_df["quantizer"] == quantizer]
        if row.empty:
            continue
        values = [float(row[column].iloc[0]) for column, _ in tasks]
        sketch_dim = row["tq_sketch_dim"].iloc[0]
        offsets = x + (index - 1) * width
        bars = ax.bar(
            offsets,
            np.asarray(values) - 0.8,
            width=width,
            bottom=0.8,
            color=METHOD_COLORS[quantizer],
            edgecolor="white",
            linewidth=0.8,
            label=method_name(quantizer, sketch_dim),
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.3f}" for value in values],
            padding=3,
            fontsize=8,
            color="#222222",
        )

    fig.suptitle("Predictor AUROC by Quantizer", x=0.5, y=0.97)
    ax.set_ylabel("AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in tasks])
    ax.set_ylim(0.80, 0.98)
    ax.set_yticks(np.arange(0.80, 0.981, 0.04))
    clean_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.82),
        ncol=3,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.4,
    )
    fig.subplots_adjust(top=0.78, left=0.11, right=0.98, bottom=0.14)
    save_figure(fig, output_path)
    plt.close(fig)


def main() -> None:
    """Build the selected figures."""
    args = parse_args()
    set_paper_style()

    summary = pd.read_csv(args.summary_csv)
    diagnostics = pd.read_csv(args.predictor_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_margin_metric(
        summary,
        metric="flip_rate",
        title="Flip Rate vs. Margin Bucket by Quantizer",
        ylabel="Top-1 Flip Rate",
        output_path=args.output_dir / "flip_rate_vs_margin_bucket_by_quantizer",
        percent=True,
    )
    plot_margin_metric(
        summary,
        metric="attention_kl_median",
        title="Median Attention KL vs. Margin Bucket by Quantizer",
        ylabel="Median Attention KL",
        output_path=args.output_dir / "median_attention_kl_vs_margin_bucket_by_quantizer",
    )
    plot_predictor_auroc(
        diagnostics,
        args.output_dir / "predictor_auroc_by_quantizer",
    )

    print(f"Wrote paper figures to {args.output_dir}")
    for path in sorted(args.output_dir.iterdir()):
        print(f"- {path}")


if __name__ == "__main__":
    main()
