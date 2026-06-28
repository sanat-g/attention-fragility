#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.oracle_fallback import (  # noqa: E402
    add_reductions,
    aggregate_metrics,
    corrected_view,
)
from scripts.non_oracle_fallback import collect_events, select_mask  # noqa: E402
from src.utils import ensure_dir, set_seed, setup_matplotlib_cache  # noqa: E402

setup_matplotlib_cache()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


GATES = {
    "estimated_qjl_fragility": "estimated_fragility_score",
    "quantized_margin": "quantized_margin_score",
}

ORACLE_POLICIES = ["oracle_fragility_percentile", "oracle_margin_percentile"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate fixed-threshold fallback gates on faithful TurboQuant KV attention.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen_0_5b.yaml"))
    parser.add_argument("--prompt_file", type=Path, default=Path("prompts/validation_prompts.txt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--calibration_prompts", type=int, default=5)
    parser.add_argument("--validation_prompts", type=int, default=5)
    parser.add_argument("--bit_widths", nargs="+", type=int, default=[2, 3, 4, 8])
    parser.add_argument("--quantizer", choices=["turboquant_faithful"], default="turboquant_faithful")
    parser.add_argument("--quantization_mode", choices=["kv"], default="kv")
    parser.add_argument("--tq_score_mode", choices=["direct"], default="direct")
    parser.add_argument("--tq_sketch_dim", type=int, default=1024)
    parser.add_argument("--target_fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30, 0.40])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/figures/fixed_threshold_gating"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def calibrate_thresholds(calibration: pd.DataFrame, target_fractions: list[float]) -> pd.DataFrame:
    # Pick thresholds on calibration prompts.
    rows = []
    for gate_name, score_col in GATES.items():
        for target_fraction in target_fractions:
            threshold = score_threshold(calibration[score_col], target_fraction)
            rows.append(
                {
                    "threshold_style": "global_threshold",
                    "gate": gate_name,
                    "score_column": score_col,
                    "bit_width": "all",
                    "target_fraction": target_fraction,
                    "threshold": threshold,
                    "calibration_corrected_fraction": float((calibration[score_col] >= threshold).mean()),
                }
            )
            for bit_width, group in calibration.groupby("bit_width", observed=True):
                threshold = score_threshold(group[score_col], target_fraction)
                rows.append(
                    {
                        "threshold_style": "per_bitwidth_threshold",
                        "gate": gate_name,
                        "score_column": score_col,
                        "bit_width": int(bit_width),
                        "target_fraction": target_fraction,
                        "threshold": threshold,
                        "calibration_corrected_fraction": float((group[score_col] >= threshold).mean()),
                    }
                )
    return pd.DataFrame(rows)


def score_threshold(scores: pd.Series, target_fraction: float) -> float:
    # Convert budget into threshold.
    if target_fraction <= 0:
        return float("inf")
    if target_fraction >= 1:
        return float("-inf")
    return float(scores.quantile(1.0 - target_fraction, interpolation="lower"))


def threshold_mask(validation: pd.DataFrame, threshold_row: pd.Series) -> pd.Series:
    # Apply one calibrated threshold.
    score_col = str(threshold_row["score_column"])
    if threshold_row["threshold_style"] == "global_threshold":
        return validation[score_col] >= float(threshold_row["threshold"])
    mask = pd.Series(False, index=validation.index)
    bit_width = int(threshold_row["bit_width"])
    bit_mask = validation["bit_width"] == bit_width
    mask.loc[bit_mask] = validation.loc[bit_mask, score_col] >= float(threshold_row["threshold"])
    return mask


def per_bitwidth_threshold_mask(validation: pd.DataFrame, threshold_group: pd.DataFrame) -> pd.Series:
    # Apply thresholds per bit width.
    mask = pd.Series(False, index=validation.index)
    for _, threshold_row in threshold_group.iterrows():
        score_col = str(threshold_row["score_column"])
        bit_width = int(threshold_row["bit_width"])
        bit_mask = validation["bit_width"] == bit_width
        mask.loc[bit_mask] = validation.loc[bit_mask, score_col] >= float(threshold_row["threshold"])
    return mask


def evaluate_thresholds(validation: pd.DataFrame, thresholds: pd.DataFrame, seed: int) -> pd.DataFrame:
    # Evaluate all deployable gates.
    rows = []
    baseline = aggregate_metrics(validation)
    for policy, fraction in [("no_fallback", 0.0), ("full_fallback", 1.0)]:
        mask = pd.Series(policy == "full_fallback", index=validation.index)
        corrected = corrected_view(validation, mask)
        row = {
            "policy": policy,
            "threshold_style": "baseline",
            "gate": "",
            "target_fraction": fraction,
            "actual_corrected_fraction": float(mask.mean()),
            "threshold": np.nan,
            **aggregate_metrics(corrected),
        }
        add_reductions(row, baseline)
        rows.append(row)

    global_rows = thresholds[thresholds["threshold_style"] == "global_threshold"]
    for _, threshold_row in global_rows.iterrows():
        mask = threshold_mask(validation, threshold_row)
        corrected = corrected_view(validation, mask)
        row = {
            "policy": f"{threshold_row['threshold_style']}:{threshold_row['gate']}",
            "threshold_style": threshold_row["threshold_style"],
            "gate": threshold_row["gate"],
            "target_fraction": float(threshold_row["target_fraction"]),
            "actual_corrected_fraction": float(mask.mean()),
            "threshold": float(threshold_row["threshold"]),
            **aggregate_metrics(corrected),
        }
        add_reductions(row, baseline)
        rows.append(row)

    per_bit_rows = thresholds[thresholds["threshold_style"] == "per_bitwidth_threshold"]
    for (gate, target_fraction), threshold_group in per_bit_rows.groupby(["gate", "target_fraction"], observed=True):
        mask = per_bitwidth_threshold_mask(validation, threshold_group)
        corrected = corrected_view(validation, mask)
        row = {
            "policy": f"per_bitwidth_threshold:{gate}",
            "threshold_style": "per_bitwidth_threshold",
            "gate": gate,
            "target_fraction": float(target_fraction),
            "actual_corrected_fraction": float(mask.mean()),
            "threshold": np.nan,
            **aggregate_metrics(corrected),
        }
        add_reductions(row, baseline)
        rows.append(row)

    for target_fraction in sorted(thresholds["target_fraction"].unique()):
        for policy in ORACLE_POLICIES + ["random_baseline"]:
            masks = []
            for bit_width, group in validation.groupby("bit_width", observed=True):
                masks.append(select_mask(group, policy, float(target_fraction), seed + int(bit_width * 1000 + target_fraction * 10000)))
            mask = pd.concat(masks).sort_index()
            corrected = corrected_view(validation, mask)
            row = {
                "policy": policy,
                "threshold_style": "percentile_or_random",
                "gate": policy,
                "target_fraction": float(target_fraction),
                "actual_corrected_fraction": float(mask.mean()),
                "threshold": np.nan,
                **aggregate_metrics(corrected),
            }
            add_reductions(row, baseline)
            rows.append(row)
    return pd.DataFrame(rows)


def save_line_plot(summary: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    # Plot recovery curves.
    ensure_dir(out_path.parent)
    plot_df = summary[~summary["policy"].isin(["no_fallback", "full_fallback"])].copy()
    keep = [
        "global_threshold:estimated_qjl_fragility",
        "per_bitwidth_threshold:estimated_qjl_fragility",
        "global_threshold:quantized_margin",
        "per_bitwidth_threshold:quantized_margin",
        "oracle_fragility_percentile",
        "random_baseline",
    ]
    plot_df = plot_df[plot_df["policy"].isin(keep)]
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, group in plot_df.groupby("policy", observed=True):
        group = group.sort_values("actual_corrected_fraction")
        ax.plot(group["actual_corrected_fraction"], group[metric], marker="o", label=policy)
    ax.set_xlabel("Actual corrected fraction on validation")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_comparison_plot(summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[np.isclose(summary["target_fraction"], 0.20)].copy()
    plot_df = plot_df[~plot_df["policy"].isin(["no_fallback", "full_fallback"])]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(plot_df))
    ax.bar(x - 0.18, plot_df["relative_flip_reduction"], width=0.36, label="Flip recovery")
    ax.bar(x + 0.18, plot_df["relative_kl_reduction"], width=0.36, label="Mean KL recovery")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["policy"], rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_threshold_style_plot(summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[
        summary["policy"].isin(
            [
                "global_threshold:estimated_qjl_fragility",
                "per_bitwidth_threshold:estimated_qjl_fragility",
            ]
        )
    ].copy()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for policy, group in plot_df.groupby("policy", observed=True):
        group = group.sort_values("actual_corrected_fraction")
        ax.plot(group["actual_corrected_fraction"], group["relative_kl_reduction"], marker="o", label=policy)
    ax.set_xlabel("Actual corrected fraction on validation")
    ax.set_ylabel("Mean KL recovery")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, thresholds: pd.DataFrame, validation: pd.DataFrame, out_path: Path) -> None:
    # Summarize validation behavior.
    ensure_dir(out_path.parent)
    no_fb = summary[summary["policy"] == "no_fallback"].iloc[0]
    twenty = summary[np.isclose(summary["target_fraction"], 0.20)].copy()
    deployable = twenty[
        twenty["policy"].isin(
            [
                "global_threshold:estimated_qjl_fragility",
                "per_bitwidth_threshold:estimated_qjl_fragility",
                "global_threshold:quantized_margin",
                "per_bitwidth_threshold:quantized_margin",
            ]
        )
    ].sort_values("relative_kl_reduction", ascending=False)
    best = deployable.iloc[0]
    threshold_20 = thresholds[np.isclose(thresholds["target_fraction"], 0.20)].copy()

    lines = [
        "# Fixed-Threshold Gating Report",
        "",
        "This calibrates fixed deployable gates on the calibration prompt split and evaluates them on the validation prompt split. No validation labels are used for threshold selection.",
        "",
        "## Validation Baseline",
        "",
        f"- No fallback: flip={no_fb['top1_flip_rate']:.4f}, mean_KL={no_fb['attention_kl_mean']:.6g}, p90_KL={no_fb['attention_kl_p90']:.6g}, output_MSE={no_fb['output_mse']:.6g}.",
        "",
        "## 20% Target Correction",
        "",
    ]
    for _, row in twenty.sort_values("relative_kl_reduction", ascending=False).iterrows():
        lines.append(
            f"- `{row['policy']}`: actual_fraction={row['actual_corrected_fraction']:.3f}, "
            f"flip_recovery={row['relative_flip_reduction']:.3f}, KL_recovery={row['relative_kl_reduction']:.3f}, "
            f"output_recovery={row['relative_output_mse_reduction']:.3f}."
        )
    lines.extend(["", "## Calibrated 20% Thresholds", ""])
    for _, row in threshold_20.sort_values(["gate", "threshold_style", "bit_width"]).iterrows():
        lines.append(
            f"- `{row['threshold_style']}` `{row['gate']}` bit_width={row['bit_width']}: threshold={row['threshold']:.6g}, "
            f"calibration_fraction={row['calibration_corrected_fraction']:.3f}."
        )
    lines.extend(
        [
            "",
            "## Main Answers",
            "",
            f"- Best deployable fixed-threshold 20% gate: `{best['policy']}`.",
            "- Kernel signals needed: quantized top-2 logits, query norm, TurboQuant residual norm metadata, bit width, and sketch dimension.",
            f"- Validation events: {len(validation)}.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = ensure_dir(args.data_dir)
    figure_dir = ensure_dir(args.figure_dir)
    report_dir = ensure_dir(args.report_dir)

    total_prompts = args.calibration_prompts + args.validation_prompts
    args.max_prompts = total_prompts
    events = collect_events(args)
    # Split without validation tuning.
    calibration = events[events["prompt_id"] < args.calibration_prompts].copy()
    validation = events[
        (events["prompt_id"] >= args.calibration_prompts)
        & (events["prompt_id"] < total_prompts)
    ].copy()
    if calibration.empty or validation.empty:
        raise ValueError("Calibration or validation split is empty.")

    thresholds = calibrate_thresholds(calibration, args.target_fractions)
    summary = evaluate_thresholds(validation, thresholds, args.seed)

    summary_path = data_dir / "fixed_threshold_gating_summary.csv"
    thresholds_path = data_dir / "fixed_threshold_gating_thresholds.csv"
    validation_path = data_dir / "fixed_threshold_gating_validation.csv"
    summary.to_csv(summary_path, index=False)
    thresholds.to_csv(thresholds_path, index=False)
    validation.to_csv(validation_path, index=False)

    save_line_plot(summary, "relative_flip_reduction", "Flip recovery", figure_dir / "flip_recovery_vs_corrected_fraction.png")
    save_line_plot(summary, "relative_kl_reduction", "Mean KL recovery", figure_dir / "mean_kl_recovery_vs_corrected_fraction.png")
    save_line_plot(summary, "relative_output_mse_reduction", "Output MSE recovery", figure_dir / "output_mse_recovery_vs_corrected_fraction.png")
    save_comparison_plot(summary, figure_dir / "calibrated_vs_oracle_comparison.png")
    save_threshold_style_plot(summary, figure_dir / "global_vs_per_bitwidth_thresholds.png")
    report_path = report_dir / "fixed_threshold_gating_report.md"
    write_report(summary, thresholds, validation, report_path)

    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote {thresholds_path}")
    print(f"Wrote {validation_path}")
    print(f"Wrote figures to {figure_dir}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
