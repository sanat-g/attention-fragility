from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, setup_matplotlib_cache

setup_matplotlib_cache()
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_bucket_lineplot(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    plot_summary = summary.copy()
    if (plot_summary["bit_width"] > 0).any():
        plot_summary = plot_summary[plot_summary["bit_width"] > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    buckets = sorted(plot_summary["margin_bucket"].astype(str).unique())
    sem_col = metric.replace("_mean", "_sem")
    if metric == "flip_rate":
        sem_col = "flip_rate_sem"
    for bits in sorted(plot_summary["bit_width"].unique(), reverse=True):
        subset = plot_summary[plot_summary["bit_width"] == bits].copy()
        subset["margin_bucket"] = subset["margin_bucket"].astype(str)
        subset = subset.set_index("margin_bucket").reindex(buckets)
        yerr = subset[sem_col] if sem_col in subset.columns else None
        ax.errorbar(buckets, subset[metric], yerr=yerr, marker="o", capsize=3, label=f"{bits}-bit")
    ax.set_xlabel("Attention margin bucket (q1 = lowest margin)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(title="Bit width")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_bucket_metric_plot(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    plot_summary = summary.copy()
    if (plot_summary["bit_width"] > 0).any():
        plot_summary = plot_summary[plot_summary["bit_width"] > 0]
    fig, ax = plt.subplots(figsize=(8, 5))
    buckets = sorted(plot_summary["margin_bucket"].astype(str).unique())
    for bits in sorted(plot_summary["bit_width"].unique(), reverse=True):
        subset = plot_summary[plot_summary["bit_width"] == bits].copy()
        subset["margin_bucket"] = subset["margin_bucket"].astype(str)
        subset = subset.set_index("margin_bucket").reindex(buckets)
        ax.plot(buckets, subset[metric], marker="o", label=f"{bits}-bit")
    ax.set_xlabel("Attention margin bucket (q1 = lowest margin)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(title="Bit width")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_bitwidth_barplot(summary: pd.DataFrame, metric: str, ylabel: str, out_path: str | Path) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    plot_summary = summary.copy()
    if (plot_summary["bit_width"] > 0).any():
        plot_summary = plot_summary[plot_summary["bit_width"] > 0]
    by_bits = plot_summary.groupby("bit_width", observed=True)[metric].mean().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(x) for x in by_bits.index], by_bits.values)
    ax.set_xlabel("Bit width")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_default_plots(summary: pd.DataFrame, figure_dir: str | Path) -> None:
    figure_dir = ensure_dir(figure_dir)
    save_bucket_lineplot(summary, "attention_kl_mean", "Attention KL", figure_dir / "attention_kl_vs_margin_bucket.png")
    save_bucket_lineplot(summary, "flip_rate", "Top-1 flip rate", figure_dir / "flip_rate_vs_margin_bucket.png")
    save_bucket_lineplot(
        summary,
        "attention_output_mse_mean",
        "Attention output MSE",
        figure_dir / "output_mse_vs_margin_bucket.png",
    )
    save_bucket_lineplot(summary, "topk_overlap_mean", "Top-k overlap", figure_dir / "topk_overlap_vs_margin_bucket.png")
    save_bitwidth_barplot(summary, "attention_kl_mean", "Mean attention KL", figure_dir / "attention_kl_by_bitwidth.png")
    save_bitwidth_barplot(summary, "flip_rate", "Mean top-1 flip rate", figure_dir / "flip_rate_by_bitwidth.png")


def save_auroc_plot(diagnostics: pd.DataFrame, out_path: str | Path) -> None:
    # Backward-compatible default: high-KL AUROC across all bit widths.
    save_predictor_metric_plot(
        diagnostics,
        "auroc_high_kl",
        "AUROC for top-10% KL failure",
        out_path,
    )


def save_predictor_metric_plot(
    diagnostics: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    plot_df = diagnostics[diagnostics["bit_width"].astype(str) == "all"].copy()
    if "target" in plot_df.columns:
        plot_df = plot_df[plot_df["target"].astype(str) == "attention_kl"]
    plot_df = plot_df.dropna(subset=[metric]).sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(plot_df["predictor"], plot_df[metric])
    if metric.startswith("auroc") or metric.startswith("average_precision"):
        ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Predictor")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_predictor_diagnostic_plots(diagnostics: pd.DataFrame, figure_dir: str | Path) -> None:
    figure_dir = ensure_dir(figure_dir)
    save_predictor_metric_plot(
        diagnostics,
        "auroc_high_kl",
        "AUROC for top-10% KL failure",
        figure_dir / "predictor_auroc_high_kl.png",
    )
    save_predictor_metric_plot(
        diagnostics,
        "auroc_top1_flip",
        "AUROC for top-1 flip",
        figure_dir / "predictor_auroc_top1_flip.png",
    )
    save_predictor_metric_plot(
        diagnostics,
        "spearman_attention_kl",
        "Spearman correlation with attention KL",
        figure_dir / "predictor_spearman_attention_kl.png",
    )


def _save_heatmap(matrix: pd.DataFrame, title: str, out_path: Path, cbar_label: str) -> None:
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(matrix.values, aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_layer_head_heatmaps(layer_head_summary: pd.DataFrame, figure_dir: str | Path) -> None:
    figure_dir = ensure_dir(Path(figure_dir) / "layer_head_heatmaps")
    plot_df = layer_head_summary.copy()
    if (plot_df["bit_width"] > 0).any():
        plot_df = plot_df[plot_df["bit_width"] > 0]
    for bit_width in sorted(plot_df["bit_width"].unique(), reverse=True):
        subset = plot_df[plot_df["bit_width"] == bit_width]
        for metric, label in [("flip_rate", "Top-1 flip rate"), ("attention_kl_mean", "Attention KL")]:
            matrix = subset.groupby(["layer", "head"], observed=True)[metric].mean().unstack("head").sort_index()
            _save_heatmap(
                matrix,
                f"{label} by layer/head ({bit_width}-bit)",
                figure_dir / f"{metric}_{bit_width}bit.png",
                label,
            )


def save_layer_head_metric_heatmaps(
    summary: pd.DataFrame,
    metrics: list[tuple[str, str]],
    figure_dir: str | Path,
) -> None:
    figure_dir = ensure_dir(Path(figure_dir) / "layer_head_heatmaps")
    plot_df = summary.copy()
    if (plot_df["bit_width"] > 0).any():
        plot_df = plot_df[plot_df["bit_width"] > 0]
    for bit_width in sorted(plot_df["bit_width"].unique(), reverse=True):
        subset = plot_df[plot_df["bit_width"] == bit_width]
        for metric, label in metrics:
            matrix = subset.pivot(index="layer", columns="head", values=metric).sort_index()
            _save_heatmap(
                matrix,
                f"{label} by layer/head ({bit_width}-bit)",
                figure_dir / f"{metric}_{bit_width}bit.png",
                label,
            )


def save_mode_bucket_plot(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    plot_df = summary.copy()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.flatten()
    buckets = sorted(plot_df["margin_bucket"].astype(str).unique())
    modes = ["k_only", "v_only", "kv"]
    for ax, bit_width in zip(axes, sorted(plot_df["bit_width"].unique())):
        bit_df = plot_df[plot_df["bit_width"] == bit_width]
        for mode in modes:
            subset = bit_df[bit_df["quantization_mode"] == mode].copy()
            if subset.empty:
                continue
            subset["margin_bucket"] = subset["margin_bucket"].astype(str)
            subset = subset.set_index("margin_bucket").reindex(buckets)
            ax.plot(buckets, subset[metric], marker="o", label=mode)
        ax.set_title(f"{bit_width}-bit")
        ax.grid(alpha=0.25)
        ax.set_xlabel("Margin bucket")
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Mode", loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_mode_overall_plot(summary: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    overall = summary.groupby(["quantization_mode", "bit_width"], observed=True).agg(
        flip_rate=("flip_rate", "mean"),
        median_kl=("attention_kl_median", "mean"),
        output_mse=("output_mse_mean", "mean"),
        topk_overlap=("topk_overlap_mean", "mean"),
    ).reset_index()
    metrics = [
        ("flip_rate", "Flip rate"),
        ("median_kl", "Median attention KL"),
        ("output_mse", "Output MSE"),
        ("topk_overlap", "Top-k overlap"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()
    for ax, (metric, ylabel) in zip(axes, metrics):
        for mode in ["k_only", "v_only", "kv"]:
            subset = overall[overall["quantization_mode"] == mode].sort_values("bit_width")
            if subset.empty:
                continue
            ax.plot(subset["bit_width"].astype(str), subset[metric], marker="o", label=mode)
        ax.set_xlabel("Bit width")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Mode", loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_quantizer_bucket_plot(
    summary: pd.DataFrame,
    metric: str,
    ylabel: str,
    out_path: str | Path,
) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.flatten()
    buckets = sorted(summary["margin_bucket"].astype(str).unique())
    quantizers = sorted(summary["quantizer"].astype(str).unique())
    for ax, bit_width in zip(axes, sorted(summary["bit_width"].unique())):
        bit_df = summary[summary["bit_width"] == bit_width]
        for quantizer in quantizers:
            subset = bit_df[bit_df["quantizer"] == quantizer].copy()
            if subset.empty:
                continue
            subset["margin_bucket"] = subset["margin_bucket"].astype(str)
            subset = subset.set_index("margin_bucket").reindex(buckets)
            ax.plot(buckets, subset[metric], marker="o", label=quantizer)
        ax.set_title(f"{bit_width}-bit")
        ax.set_xlabel("Margin bucket")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Quantizer", loc="upper center", ncol=min(3, len(labels)))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_quantizer_overall_plot(summary: pd.DataFrame, out_path: str | Path) -> None:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    overall = summary.groupby(["quantizer", "bit_width"], observed=True).agg(
        flip_rate=("flip_rate", "mean"),
        median_kl=("attention_kl_median", "mean"),
        output_mse=("output_mse_mean", "mean"),
        topk_overlap=("topk_overlap_mean", "mean"),
        k_mse=("k_quant_mse_mean", "mean"),
        v_mse=("v_quant_mse_mean", "mean"),
    ).reset_index()
    metrics = [
        ("flip_rate", "Flip rate"),
        ("median_kl", "Median attention KL"),
        ("output_mse", "Output MSE"),
        ("topk_overlap", "Top-k overlap"),
        ("k_mse", "K quant MSE"),
        ("v_mse", "V quant MSE"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    quantizers = sorted(overall["quantizer"].astype(str).unique())
    for ax, (metric, ylabel) in zip(axes, metrics):
        for quantizer in quantizers:
            subset = overall[overall["quantizer"] == quantizer].sort_values("bit_width")
            if subset.empty:
                continue
            ax.plot(subset["bit_width"].astype(str), subset[metric], marker="o", label=quantizer)
        ax.set_xlabel("Bit width")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Quantizer", loc="upper center", ncol=min(3, len(labels)))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
