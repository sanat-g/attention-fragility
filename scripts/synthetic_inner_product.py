#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.turboquant import (
    rotated_uniform_quantize,
    symmetric_uniform_quantize,
    turboquant_faithful_quantize,
    turboquant_like_quantize,
    turboquant_prod_attention_scores,
    turboquant_prod_quantize,
)
from src.utils import ensure_dir, setup_matplotlib_cache

setup_matplotlib_cache()
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark query-key inner-product preservation under quantization.")
    parser.add_argument("--head_dim", type=int, default=64)
    parser.add_argument("--num_keys", type=int, default=128)
    parser.add_argument("--num_trials", type=int, default=1000)
    parser.add_argument("--bit_widths", nargs="+", type=int, default=[2, 3, 4, 8])
    parser.add_argument(
        "--quantizers",
        nargs="+",
        choices=["fake_uniform", "rotated_uniform", "turboquant_like", "turboquant_faithful"],
        default=["fake_uniform", "rotated_uniform"],
    )
    parser.add_argument("--sketch_dim", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--tq_mse_bits", type=int, default=None)
    parser.add_argument("--tq_sketch_dim", type=int, default=None)
    parser.add_argument(
        "--tq_scalar_mode",
        choices=["uniform", "lloyd_max_approx", "sphere_lloyd_max"],
        default="sphere_lloyd_max",
    )
    parser.add_argument("--tq_residual_scaling", choices=["norm_match", "paper_like"], default="paper_like")
    parser.add_argument("--tq_score_mode", choices=["direct", "reconstruct"], default="direct")
    parser.add_argument("--tq_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/figures/inner_product"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def quantize_keys(
    k: torch.Tensor,
    bit_width: int,
    quantizer: str,
    seed: int,
    sketch_dim: int | None = None,
    alpha: float = 1.0,
    tq_mse_bits: int | None = None,
    tq_sketch_dim: int | None = None,
    tq_scalar_mode: str = "sphere_lloyd_max",
    tq_residual_scaling: str = "paper_like",
    tq_seed: int = 0,
) -> torch.Tensor:
    # Reconstruct keys for scoring.
    if quantizer == "fake_uniform":
        k_hat, _ = symmetric_uniform_quantize(k, bit_width, per_vector=True)
        return k_hat
    if quantizer == "rotated_uniform":
        k_hat, _ = rotated_uniform_quantize(k, bit_width, seed=seed)
        return k_hat
    if quantizer == "turboquant_like":
        k_hat, _ = turboquant_like_quantize(k, bit_width, seed=seed, sketch_dim=sketch_dim, alpha=alpha)
        return k_hat
    if quantizer == "turboquant_faithful":
        k_hat, _ = turboquant_faithful_quantize(
            k,
            bit_width,
            seed=tq_seed + seed,
            sketch_dim=tq_sketch_dim,
            mse_bits=tq_mse_bits,
            scalar_mode=tq_scalar_mode,
            residual_scaling=tq_residual_scaling,
        )
        return k_hat
    raise ValueError(f"Unknown quantizer: {quantizer}")


def quantized_logits(
    keys: torch.Tensor,
    q: torch.Tensor,
    bit_width: int,
    quantizer: str,
    seed: int,
    args: argparse.Namespace,
) -> torch.Tensor:
    # Score one synthetic key set.
    if quantizer == "turboquant_faithful" and args.tq_score_mode == "direct":
        state = turboquant_prod_quantize(
            keys,
            bit_width,
            seed=args.tq_seed + seed,
            sketch_dim=args.tq_sketch_dim or args.head_dim,
            mse_bits=args.tq_mse_bits,
            scalar_mode=args.tq_scalar_mode,
        )
        return turboquant_prod_attention_scores(q, state) / math.sqrt(args.head_dim)
    keys_hat = quantize_keys(
        keys,
        bit_width,
        quantizer,
        seed=seed,
        sketch_dim=args.sketch_dim,
        alpha=args.alpha,
        tq_mse_bits=args.tq_mse_bits,
        tq_sketch_dim=args.tq_sketch_dim or args.head_dim,
        tq_scalar_mode=args.tq_scalar_mode,
        tq_residual_scaling=args.tq_residual_scaling,
        tq_seed=args.tq_seed,
    )
    return keys_hat @ q / math.sqrt(args.head_dim)


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int = 5) -> float:
    # Compare top-k key sets.
    actual_k = min(k, a.numel())
    a_idx = torch.topk(a, actual_k).indices
    b_idx = torch.topk(b, actual_k).indices
    return float((a_idx[:, None] == b_idx[None, :]).any(dim=1).float().mean())


def safe_corr(a: torch.Tensor, b: torch.Tensor) -> float:
    # Avoid invalid correlations.
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    denom = torch.linalg.vector_norm(a_centered) * torch.linalg.vector_norm(b_centered)
    if float(denom) == 0.0:
        return float("nan")
    return float(torch.dot(a_centered, b_centered) / denom)


def run_trials(args: argparse.Namespace) -> pd.DataFrame:
    # Generate synthetic QK rankings.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    rows = []
    for trial in range(args.num_trials):
        q = torch.randn(args.head_dim, generator=generator)
        keys = torch.randn(args.num_keys, args.head_dim, generator=generator)
        logits = keys @ q / math.sqrt(args.head_dim)
        top2 = torch.topk(logits, k=2)
        margin = float(top2.values[0] - top2.values[1])
        top1 = int(top2.indices[0])

        for bit_width in args.bit_widths:
            for quantizer in args.quantizers:
                logits_hat = quantized_logits(keys, q, bit_width, quantizer, args.seed + trial, args)
                error = logits_hat - logits
                error_std = float(error.std(unbiased=False))
                q_top1 = int(torch.argmax(logits_hat))
                rows.append(
                    {
                        "trial": trial,
                        "head_dim": args.head_dim,
                        "num_keys": args.num_keys,
                        "quantizer": quantizer,
                        "bit_width": bit_width,
                        "margin": margin,
                        "logit_error_mean": float(error.mean()),
                        "logit_error_std": error_std,
                        "logit_error_abs_mean": float(error.abs().mean()),
                        "logit_error_mse": float(torch.mean(error**2)),
                        "logit_correlation": safe_corr(logits, logits_hat),
                        "top1_flip": int(top1 != q_top1),
                        "top5_overlap": topk_overlap(logits, logits_hat, k=5),
                        "fragility_score": error_std / (margin + 1e-8),
                        "tq_mse_bits": args.tq_mse_bits,
                        "tq_sketch_dim": args.tq_sketch_dim or args.head_dim,
                        "tq_scalar_mode": args.tq_scalar_mode if quantizer == "turboquant_faithful" else "",
                        "tq_residual_scaling": args.tq_residual_scaling
                        if quantizer == "turboquant_faithful"
                        else "",
                        "tq_score_mode": args.tq_score_mode if quantizer == "turboquant_faithful" else "",
                    }
                )
    return pd.DataFrame(rows)


def add_margin_buckets(df: pd.DataFrame) -> pd.DataFrame:
    # Split trials by margin.
    base = df[["trial", "margin"]].drop_duplicates().copy()
    base["margin_bucket"] = pd.qcut(base["margin"].rank(method="first"), q=5, labels=[f"q{i}" for i in range(1, 6)])
    return df.merge(base, on=["trial", "margin"], how="left")


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Build overall and bucket summaries.
    overall = df.groupby(["quantizer", "bit_width"], observed=True).agg(
        n=("trial", "size"),
        logit_error_mean=("logit_error_mean", "mean"),
        logit_error_std=("logit_error_std", "mean"),
        logit_error_abs_mean=("logit_error_abs_mean", "mean"),
        logit_error_mse=("logit_error_mse", "mean"),
        logit_correlation=("logit_correlation", "mean"),
        top1_flip_rate=("top1_flip", "mean"),
        top5_overlap=("top5_overlap", "mean"),
        margin=("margin", "mean"),
        fragility_score=("fragility_score", "mean"),
    ).reset_index()
    margin_summary = df.groupby(["quantizer", "bit_width", "margin_bucket"], observed=True).agg(
        sample_count=("trial", "size"),
        margin_mean=("margin", "mean"),
        top1_flip_rate=("top1_flip", "mean"),
        logit_error_mse=("logit_error_mse", "mean"),
        top5_overlap=("top5_overlap", "mean"),
    ).reset_index()
    return overall, margin_summary


def save_bitwidth_plot(overall: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    # Plot bit-width trends.
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for quantizer in sorted(overall["quantizer"].unique()):
        subset = overall[overall["quantizer"] == quantizer].sort_values("bit_width")
        ax.plot(subset["bit_width"].astype(str), subset[metric], marker="o", label=quantizer)
    ax.set_xlabel("Bit width")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(title="Quantizer")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_margin_plot(summary: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    # Plot margin-bucket trends.
    ensure_dir(out_path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.flatten()
    buckets = sorted(summary["margin_bucket"].astype(str).unique())
    for ax, bit_width in zip(axes, sorted(summary["bit_width"].unique())):
        bit_df = summary[summary["bit_width"] == bit_width]
        for quantizer in sorted(bit_df["quantizer"].unique()):
            subset = bit_df[bit_df["quantizer"] == quantizer].copy()
            subset["margin_bucket"] = subset["margin_bucket"].astype(str)
            subset = subset.set_index("margin_bucket").reindex(buckets)
            ax.plot(buckets, subset[metric], marker="o", label=quantizer)
        ax.set_title(f"{bit_width}-bit")
        ax.set_xlabel("Margin bucket")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, title="Quantizer", loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(overall: pd.DataFrame, margin_summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    lines = [
        "# Inner-Product Preservation Benchmark",
        "",
        "This benchmark compares standalone query-key inner-product preservation for the existing quantizers. `turboquant_faithful` is a faithful research implementation of TurboQuant-style inner-product quantization, using a random rotation, an approximate Lloyd-Max scalar MSE quantizer, and a QJL-style residual. It is not a production TurboQuant kernel.",
        "",
        "## Overall Metrics",
        "",
    ]
    for _, row in overall.iterrows():
        lines.append(
            f"- `{row['quantizer']}`, {int(row['bit_width'])}-bit: "
            f"logit_error_std={row['logit_error_std']:.6f}, "
            f"logit_error_mse={row['logit_error_mse']:.6f}, "
            f"corr={row['logit_correlation']:.6f}, "
            f"top1_flip_rate={row['top1_flip_rate']:.4f}, "
            f"top5_overlap={row['top5_overlap']:.4f}."
        )
    q = margin_summary[margin_summary["margin_bucket"].astype(str).isin(["q1", "q5"])]
    effects = q.pivot(index=["quantizer", "bit_width"], columns="margin_bucket", values="top1_flip_rate").reset_index()
    if {"q1", "q5"}.issubset(effects.columns):
        effects["q1_minus_q5_flip_rate"] = effects["q1"] - effects["q5"]
        lines.extend(["", "## Margin-Bucket Flip Effects", ""])
        for _, row in effects.iterrows():
            lines.append(
                f"- `{row['quantizer']}`, {int(row['bit_width'])}-bit: "
                f"q1={row['q1']:.4f}, q5={row['q5']:.4f}, effect={row['q1_minus_q5_flip_rate']:.4f}."
            )
    lines.extend(
        [
            "",
            "## Interpretation Guide",
            "",
            "- If rotated_uniform has lower logit-error MSE/std than fake_uniform, it preserves query-key inner products better in this synthetic setting.",
            "- Better average inner-product preservation does not necessarily eliminate ranking flips, because flips depend on local candidate margins.",
            "- If q1 has higher flip rate than q5, the standalone inner-product benchmark mirrors the attention-margin result.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_dir(args.data_dir)
    ensure_dir(args.figure_dir)
    ensure_dir(args.report_dir)
    events = add_margin_buckets(run_trials(args))
    overall, margin_summary = summarize(events)
    events.to_csv(args.data_dir / "inner_product_benchmark.csv", index=False)
    margin_summary.to_csv(args.data_dir / "inner_product_margin_summary.csv", index=False)

    save_bitwidth_plot(overall, "logit_error_std", "Logit error std", args.figure_dir / "logit_error_std_vs_bit_width.png")
    save_bitwidth_plot(overall, "logit_error_mse", "Logit error MSE", args.figure_dir / "logit_error_mse_vs_bit_width.png")
    save_bitwidth_plot(overall, "top1_flip_rate", "Top-1 flip rate", args.figure_dir / "top1_flip_rate_vs_bit_width.png")
    save_margin_plot(margin_summary, "top1_flip_rate", "Top-1 flip rate", args.figure_dir / "top1_flip_rate_vs_margin_bucket.png")
    save_margin_plot(margin_summary, "top5_overlap", "Top-5 overlap", args.figure_dir / "top5_overlap_vs_margin_bucket.png")
    write_report(overall, margin_summary, args.report_dir / "inner_product_benchmark_report.md")

    print(overall.to_string(index=False))
    print(f"Wrote {args.data_dir / 'inner_product_benchmark.csv'}")
    print(f"Wrote {args.data_dir / 'inner_product_margin_summary.csv'}")
    print(f"Wrote figures to {args.figure_dir}")
    print(f"Wrote {args.report_dir / 'inner_product_benchmark_report.md'}")


if __name__ == "__main__":
    main()
