#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.fixed_threshold_gating import calibrate_thresholds, evaluate_thresholds  # noqa: E402
from scripts.non_oracle_fallback import collect_events  # noqa: E402
from src.utils import ensure_dir, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-split fixed-threshold stability check for faithful TurboQuant KV gating.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen_0_5b.yaml"))
    parser.add_argument("--prompt_file", type=Path, default=Path("prompts/validation_prompts.txt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_prompts", type=int, default=10)
    parser.add_argument("--bit_widths", nargs="+", type=int, default=[2, 3, 4, 8])
    parser.add_argument("--quantizer", choices=["turboquant_faithful"], default="turboquant_faithful")
    parser.add_argument("--quantization_mode", choices=["kv"], default="kv")
    parser.add_argument("--tq_score_mode", choices=["direct"], default="direct")
    parser.add_argument("--tq_sketch_dim", type=int, default=1024)
    parser.add_argument("--target_fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30, 0.40])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def split_events(events: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Build reversed prompt splits.
    prompt_ids = sorted(events["prompt_id"].unique())
    if len(prompt_ids) < 2:
        raise ValueError("Need at least two prompts for threshold stability splits.")
    midpoint = len(prompt_ids) // 2
    first_half = set(prompt_ids[:midpoint])
    second_half = set(prompt_ids[midpoint:])
    if split_name == "A":
        calibration = events[events["prompt_id"].isin(first_half)].copy()
        validation = events[events["prompt_id"].isin(second_half)].copy()
    elif split_name == "B":
        calibration = events[events["prompt_id"].isin(second_half)].copy()
        validation = events[events["prompt_id"].isin(first_half)].copy()
    else:
        raise ValueError(f"Unknown split {split_name}")
    if calibration.empty or validation.empty:
        raise ValueError(f"Split {split_name} has empty calibration or validation events.")
    return calibration, validation


def write_report(summary: pd.DataFrame, thresholds: pd.DataFrame, out_path: Path) -> None:
    # Compare split-level stability.
    ensure_dir(out_path.parent)
    twenty = summary[np.isclose(summary["target_fraction"], 0.20)].copy()
    est = twenty[twenty["policy"].isin(["global_threshold:estimated_qjl_fragility", "per_bitwidth_threshold:estimated_qjl_fragility"])]
    rand = twenty[twenty["policy"] == "random_baseline"]
    qmargin = twenty[twenty["policy"].isin(["global_threshold:quantized_margin", "per_bitwidth_threshold:quantized_margin"])]
    threshold_20 = thresholds[
        (thresholds["gate"] == "estimated_qjl_fragility") & np.isclose(thresholds["target_fraction"], 0.20)
    ].copy()

    lines = [
        "# Fixed-Threshold Stability Report",
        "",
        "This compares two reversed calibration/validation splits using the same faithful TurboQuant KV setup.",
        "",
        "- Split A: calibrate the first half of prompts, validate the second half.",
        "- Split B: calibrate the second half of prompts, validate the first half.",
        "",
        "## 20% Target Results",
        "",
        "| Split | Policy | Actual corrected | Flip recovery | Mean-KL recovery | Output-MSE recovery |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in twenty.sort_values(["split", "relative_kl_reduction"], ascending=[True, False]).iterrows():
        lines.append(
            f"| {row['split']} | {row['policy']} | {row['actual_corrected_fraction']:.3f} | "
            f"{row['relative_flip_reduction']:.3f} | {row['relative_kl_reduction']:.3f} | "
            f"{row['relative_output_mse_reduction']:.3f} |"
        )

    lines.extend(["", "## 20% Estimated-Fragility Thresholds", ""])
    lines.extend(
        [
            "| Split | Threshold style | Bit width | Threshold | Calibration fraction |",
            "|---|---|---|---:|---:|",
        ]
    )
    for _, row in threshold_20.sort_values(["split", "threshold_style", "bit_width"]).iterrows():
        lines.append(
            f"| {row['split']} | {row['threshold_style']} | {row['bit_width']} | "
            f"{row['threshold']:.6g} | {row['calibration_corrected_fraction']:.3f} |"
        )

    global_thresholds = threshold_20[
        (threshold_20["threshold_style"] == "global_threshold") & (threshold_20["bit_width"].astype(str) == "all")
    ].sort_values("split")
    if len(global_thresholds) == 2:
        a = float(global_thresholds.iloc[0]["threshold"])
        b = float(global_thresholds.iloc[1]["threshold"])
        rel = abs(a - b) / max(abs(a), 1e-12)
        stability = f"The two global 20% estimated-fragility thresholds differ by {rel:.1%} relative to Split A."
    else:
        stability = "Global 20% estimated-fragility threshold comparison was unavailable."

    lines.extend(
        [
            "",
            "## Main Answers",
            "",
            f"- Threshold similarity: {stability}",
            "- The 20% estimated-fragility gate beats random if its flip/KL recoveries exceed the random rows in both splits.",
            "- It beats quantized-margin gating if its recoveries exceed the quantized-margin rows in both splits.",
            "- Global vs per-bitwidth stability should be judged from the 20% rows above; small 5-prompt calibration sets can make per-bit thresholds noisy.",
            "- This is still a compact v1 stability check, not a production calibration study.",
        ]
    )

    if not est.empty and not rand.empty and not qmargin.empty:
        lines.extend(["", "## Compact Verdict", ""])
        for split in sorted(summary["split"].unique()):
            split_est = est[(est["split"] == split) & (est["policy"] == "global_threshold:estimated_qjl_fragility")]
            split_rand = rand[rand["split"] == split]
            split_qm = qmargin[(qmargin["split"] == split) & (qmargin["policy"] == "global_threshold:quantized_margin")]
            if split_est.empty or split_rand.empty or split_qm.empty:
                continue
            e = split_est.iloc[0]
            r = split_rand.iloc[0]
            q = split_qm.iloc[0]
            lines.append(
                f"- Split {split}: global estimated fragility gives KL recovery {e['relative_kl_reduction']:.3f} "
                f"vs random {r['relative_kl_reduction']:.3f} and quantized margin {q['relative_kl_reduction']:.3f}."
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = ensure_dir(args.data_dir)
    report_dir = ensure_dir(args.report_dir)

    # Collect once, split twice.
    events = collect_events(args)
    summary_frames = []
    threshold_frames = []
    for split_name in ["A", "B"]:
        # Calibrate and validate separately.
        calibration, validation = split_events(events, split_name)
        thresholds = calibrate_thresholds(calibration, args.target_fractions)
        summary = evaluate_thresholds(validation, thresholds, args.seed + (0 if split_name == "A" else 100000))
        thresholds.insert(0, "split", split_name)
        summary.insert(0, "split", split_name)
        threshold_frames.append(thresholds)
        summary_frames.append(summary)

    combined_summary = pd.concat(summary_frames, ignore_index=True)
    combined_thresholds = pd.concat(threshold_frames, ignore_index=True)
    summary_path = data_dir / "fixed_threshold_stability_summary.csv"
    thresholds_path = data_dir / "fixed_threshold_stability_thresholds.csv"
    report_path = report_dir / "fixed_threshold_stability_report.md"
    combined_summary.to_csv(summary_path, index=False)
    combined_thresholds.to_csv(thresholds_path, index=False)
    write_report(combined_summary, combined_thresholds, report_path)

    print(combined_summary.to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote {thresholds_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
