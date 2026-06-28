#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.kv_attention import run_attention  # noqa: E402
from src.utils import ensure_dir, set_seed, setup_matplotlib_cache  # noqa: E402

setup_matplotlib_cache()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sketch-dimension cost/quality ablation for faithful TurboQuant KV attention.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen_0_5b.yaml"))
    parser.add_argument("--prompt_file", type=Path, default=Path("prompts/validation_prompts.txt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_prompts", type=int, default=10)
    parser.add_argument("--bit_widths", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--quantization_mode", choices=["kv"], default="kv")
    parser.add_argument("--quantizers", nargs="+", choices=["turboquant_faithful"], default=["turboquant_faithful"])
    parser.add_argument("--tq_score_mode", choices=["direct"], default="direct")
    parser.add_argument("--tq_sketch_dims", nargs="+", type=int, default=[512, 1024])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/figures/turboquant_sketchdim_cost_quality"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def summarize(events: pd.DataFrame) -> pd.DataFrame:
    # Summarize each sketch dimension.
    keys = ["quantizer", "bit_width", "tq_sketch_dim"]
    overall = events.groupby(keys, dropna=False, observed=True).agg(
        sample_count=("attention_kl", "size"),
        top1_flip_rate=("top1_flip", "mean"),
        attention_kl_mean=("attention_kl", "mean"),
        attention_kl_median=("attention_kl", "median"),
        attention_kl_p90=("attention_kl", lambda x: x.quantile(0.90)),
        topk_overlap=("topk_overlap", "mean"),
        output_mse=("attention_output_mse", "mean"),
        k_quant_mse=("k_quant_mse", "mean"),
        v_quant_mse=("v_quant_mse", "mean"),
        head_dim=("head_dim", "median"),
    ).reset_index()
    q = events[events["margin_bucket"].astype(str).isin(["q1", "q5"])]
    q_summary = q.groupby(keys + ["margin_bucket"], dropna=False, observed=True).agg(
        flip_rate=("top1_flip", "mean"),
    ).reset_index()
    q1 = q_summary[q_summary["margin_bucket"].astype(str) == "q1"][keys + ["flip_rate"]].rename(
        columns={"flip_rate": "q1_flip"}
    )
    q5 = q_summary[q_summary["margin_bucket"].astype(str) == "q5"][keys + ["flip_rate"]].rename(
        columns={"flip_rate": "q5_flip"}
    )
    out = overall.merge(q1, on=keys, how="left").merge(q5, on=keys, how="left")
    out["q1_q5_gap"] = out["q1_flip"] - out["q5_flip"]
    out["cost_proxy"] = out["tq_sketch_dim"] / out["head_dim"]
    return out.sort_values(["bit_width", "tq_sketch_dim"]).reset_index(drop=True)


def save_plots(summary: pd.DataFrame, figure_dir: Path) -> None:
    # Plot quality against cost proxy.
    ensure_dir(figure_dir)
    metrics = [
        ("top1_flip_rate", "Top-1 flip rate", "flip_rate_vs_cost_proxy.png"),
        ("attention_kl_p90", "p90 attention KL", "p90_kl_vs_cost_proxy.png"),
        ("output_mse", "Output MSE", "output_mse_vs_cost_proxy.png"),
        ("q1_q5_gap", "q1-q5 flip gap", "q1_q5_gap_vs_cost_proxy.png"),
    ]
    for metric, ylabel, filename in metrics:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for bit_width, group in summary.groupby("bit_width", observed=True):
            group = group.sort_values("cost_proxy")
            ax.plot(group["cost_proxy"], group[metric], marker="o", label=f"{bit_width}-bit")
            for _, row in group.iterrows():
                ax.annotate(str(int(row["tq_sketch_dim"])), (row["cost_proxy"], row[metric]), fontsize=8)
        ax.set_xlabel("Cost proxy: sketch_dim / head_dim")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=160)
        plt.close(fig)


def pct_change(new: float, old: float) -> float:
    # Express 512 versus 1024.
    if old == 0 or math.isnan(old):
        return float("nan")
    return (new - old) / old


def write_report(summary: pd.DataFrame, out_path: Path) -> None:
    # Write cost-quality takeaway.
    ensure_dir(out_path.parent)
    lines = [
        "# TurboQuant Sketch-Dimension Cost/Quality Report",
        "",
        "This focused ablation evaluates reference-aligned `turboquant_faithful` in KV mode across the configured sketch dimensions. The cost proxy is `sketch_dim / head_dim`.",
        "",
        "## Overall Results",
        "",
        "| Bits | Sketch dim | Cost proxy | Flip | Mean KL | Median KL | p90 KL | Top-k | Output MSE | q1 flip | q5 flip | q1-q5 gap |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {int(row['bit_width'])} | {int(row['tq_sketch_dim'])} | {row['cost_proxy']:.1f} | "
            f"{row['top1_flip_rate']:.4f} | {row['attention_kl_mean']:.6g} | {row['attention_kl_median']:.6g} | "
            f"{row['attention_kl_p90']:.6g} | {row['topk_overlap']:.4f} | {row['output_mse']:.6g} | "
            f"{row['q1_flip']:.4f} | {row['q5_flip']:.4f} | {row['q1_q5_gap']:.4f} |"
        )

    lines.extend(["", "## 512 vs 1024", ""])
    for bit_width, group in summary.groupby("bit_width", observed=True):
        by_dim = group.set_index("tq_sketch_dim")
        if 512 not in by_dim.index or 1024 not in by_dim.index:
            continue
        row512 = by_dim.loc[512]
        row1024 = by_dim.loc[1024]
        lines.append(
            f"- {int(bit_width)}-bit: 512 vs 1024 changes flip by {pct_change(row512['top1_flip_rate'], row1024['top1_flip_rate']):+.1%}, "
            f"p90 KL by {pct_change(row512['attention_kl_p90'], row1024['attention_kl_p90']):+.1%}, "
            f"and output MSE by {pct_change(row512['output_mse'], row1024['output_mse']):+.1%}."
        )

    lines.extend(
        [
            "",
            "## Main Answers",
            "",
            "- 1024 should remain the main paper setting unless 512 has a small quality loss in the generated table.",
            "- 512 is a plausible systems tradeoff only if the generated 512-vs-1024 deltas are acceptable for the target bit widths.",
            "- Lower sketch dimensions should be considered too noisy if they have a large flip/KL/output-MSE penalty relative to 1024.",
            "- Margin fragility persists if q1-q5 gaps remain positive at every sketch dimension.",
            "- This report uses a cost proxy only; it is not a latency or kernel benchmark.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = ensure_dir(args.data_dir)
    figure_dir = ensure_dir(args.figure_dir)
    report_dir = ensure_dir(args.report_dir)

    # Reuse the KV attention runner.
    events = run_attention(args)
    summary = summarize(events)
    summary_path = data_dir / "turboquant_sketchdim_cost_quality.csv"
    report_path = report_dir / "turboquant_sketchdim_cost_quality_report.md"
    summary.to_csv(summary_path, index=False)
    save_plots(summary, figure_dir)
    write_report(summary, report_path)

    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote figures to {figure_dir}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
