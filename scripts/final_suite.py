#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "outputs" / "final"
DATA = FINAL / "data"
FIGURES = FINAL / "figures"
REPORT = FINAL / "report"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the official 50-prompt final artifact suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen_0_5b.yaml"))
    parser.add_argument("--prompt_file", type=Path, default=Path("prompts/validation_prompts.txt"))
    parser.add_argument("--max_prompts", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip_synthetic", action="store_true")
    parser.add_argument("--skip_kv", action="store_true")
    parser.add_argument("--skip_gating", action="store_true")
    parser.add_argument("--skip_stability", action="store_true")
    parser.add_argument("--skip_sketchdim", action="store_true")
    parser.add_argument("--caffeinate", action="store_true", help="Prefix heavy commands with caffeinate -dimsu on macOS.")
    return parser.parse_args()


def ensure_dirs() -> None:
    # Build official output folders.
    for path in [
        DATA,
        FIGURES,
        REPORT,
        FIGURES / "kv_attention",
        FIGURES / "fixed_threshold_gating",
        FIGURES / "sketchdim_cost_quality",
        FIGURES / "synthetic_inner_product",
    ]:
        path.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: list[str], *, caffeinate: bool = False) -> None:
    # Run one suite command.
    final_cmd = ["caffeinate", "-dimsu", *cmd] if caffeinate else cmd
    print("\n$", " ".join(str(x) for x in final_cmd), flush=True)
    subprocess.run(final_cmd, cwd=ROOT, check=True)


def copy_if_exists(src: Path, dst: Path) -> None:
    # Keep final filenames tidy.
    if not src.exists():
        raise FileNotFoundError(f"Expected output missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def run_kv(args: argparse.Namespace) -> None:
    # Run final KV attention.
    run_cmd(
        [
            sys.executable,
            "scripts/kv_attention.py",
            "--config",
            str(args.config),
            "--prompt_file",
            str(args.prompt_file),
            "--max_prompts",
            str(args.max_prompts),
            "--bit_widths",
            "2",
            "3",
            "4",
            "8",
            "--quantization_mode",
            "kv",
            "--quantizers",
            "rotated_uniform",
            "turboquant_like",
            "turboquant_faithful",
            "--tq_score_mode",
            "direct",
            "--tq_sketch_dims",
            "1024",
            "--seed",
            str(args.seed),
            "--data-dir",
            str(DATA),
            "--figure-dir",
            str(FIGURES / "kv_attention"),
            "--report-dir",
            str(REPORT),
        ],
        caffeinate=args.caffeinate,
    )
    copy_if_exists(DATA / "turboquant_faithful_attention_kv_summary.csv", DATA / "kv_attention_summary.csv")
    copy_if_exists(
        DATA / "turboquant_faithful_attention_kv_predictor_diagnostics.csv",
        DATA / "kv_attention_predictor_diagnostics.csv",
    )
    copy_if_exists(REPORT / "turboquant_faithful_attention_kv_report.md", REPORT / "kv_attention_report.md")


def run_gating(args: argparse.Namespace) -> None:
    # Calibrate fixed fallback gates.
    run_cmd(
        [
            sys.executable,
            "scripts/fixed_threshold_gating.py",
            "--config",
            str(args.config),
            "--prompt_file",
            str(args.prompt_file),
            "--calibration_prompts",
            "25",
            "--validation_prompts",
            "25",
            "--bit_widths",
            "2",
            "3",
            "4",
            "8",
            "--quantizer",
            "turboquant_faithful",
            "--quantization_mode",
            "kv",
            "--tq_score_mode",
            "direct",
            "--tq_sketch_dim",
            "1024",
            "--target_fractions",
            "0.05",
            "0.10",
            "0.20",
            "0.30",
            "0.40",
            "--seed",
            str(args.seed),
            "--data-dir",
            str(DATA),
            "--figure-dir",
            str(FIGURES / "fixed_threshold_gating"),
            "--report-dir",
            str(REPORT),
        ],
        caffeinate=args.caffeinate,
    )


def run_stability(args: argparse.Namespace) -> None:
    # Check reversed prompt splits.
    run_cmd(
        [
            sys.executable,
            "scripts/threshold_stability.py",
            "--config",
            str(args.config),
            "--prompt_file",
            str(args.prompt_file),
            "--max_prompts",
            str(args.max_prompts),
            "--bit_widths",
            "2",
            "3",
            "4",
            "8",
            "--quantizer",
            "turboquant_faithful",
            "--quantization_mode",
            "kv",
            "--tq_score_mode",
            "direct",
            "--tq_sketch_dim",
            "1024",
            "--target_fractions",
            "0.05",
            "0.10",
            "0.20",
            "0.30",
            "0.40",
            "--seed",
            str(args.seed),
            "--data-dir",
            str(DATA),
            "--report-dir",
            str(REPORT),
        ],
        caffeinate=args.caffeinate,
    )


def run_sketchdim(args: argparse.Namespace) -> None:
    # Compare sketch cost and quality.
    run_cmd(
        [
            sys.executable,
            "scripts/sketchdim_cost_quality.py",
            "--config",
            str(args.config),
            "--prompt_file",
            str(args.prompt_file),
            "--max_prompts",
            str(args.max_prompts),
            "--bit_widths",
            "2",
            "3",
            "4",
            "--quantization_mode",
            "kv",
            "--quantizers",
            "turboquant_faithful",
            "--tq_score_mode",
            "direct",
            "--tq_sketch_dims",
            "512",
            "1024",
            "--seed",
            str(args.seed),
            "--data-dir",
            str(DATA),
            "--figure-dir",
            str(FIGURES / "sketchdim_cost_quality"),
            "--report-dir",
            str(REPORT),
        ],
        caffeinate=args.caffeinate,
    )
    copy_if_exists(DATA / "turboquant_sketchdim_cost_quality.csv", DATA / "sketchdim_cost_quality.csv")
    copy_if_exists(REPORT / "turboquant_sketchdim_cost_quality_report.md", REPORT / "sketchdim_cost_quality_report.md")


def run_synthetic(args: argparse.Namespace) -> None:
    # Run synthetic ranking benchmark.
    run_cmd(
        [
            sys.executable,
            "scripts/synthetic_inner_product.py",
            "--head_dim",
            "64",
            "--num_keys",
            "128",
            "--num_trials",
            "1000",
            "--bit_widths",
            "2",
            "3",
            "4",
            "8",
            "--quantizers",
            "rotated_uniform",
            "turboquant_like",
            "turboquant_faithful",
            "--tq_score_mode",
            "direct",
            "--tq_sketch_dim",
            "1024",
            "--seed",
            str(args.seed),
            "--data-dir",
            str(DATA),
            "--figure-dir",
            str(FIGURES / "synthetic_inner_product"),
            "--report-dir",
            str(REPORT),
        ],
        caffeinate=False,
    )
    copy_if_exists(DATA / "inner_product_benchmark.csv", DATA / "synthetic_inner_product_summary.csv")
    copy_if_exists(REPORT / "inner_product_benchmark_report.md", REPORT / "synthetic_inner_product_report.md")


def row_for(df: pd.DataFrame, **filters: object) -> pd.Series | None:
    mask = pd.Series(True, index=df.index)
    for key, value in filters.items():
        mask &= df[key].astype(str) == str(value)
    subset = df[mask]
    if subset.empty:
        return None
    return subset.iloc[0]


def table_from_kv() -> list[str]:
    path = DATA / "kv_attention_summary.csv"
    if not path.exists():
        return ["KV attention summary missing."]
    df = pd.read_csv(path)
    overall = df.groupby(["quantizer", "bit_width", "tq_sketch_dim"], dropna=False, observed=True).agg(
        flip=("flip_rate", "mean"),
        median_kl=("attention_kl_median", "mean"),
        p90_kl=("attention_kl_p90", "mean"),
        topk=("topk_overlap_mean", "mean"),
        output_mse=("output_mse_mean", "mean"),
        q1_flip=("q1_flip_rate", "mean"),
        q5_flip=("q5_flip_rate", "mean"),
        q1_q5_gap=("q1_q5_flip_gap", "mean"),
    ).reset_index()
    lines = [
        "| Bits | Quantizer | Sketch | Flip | Median KL | p90 KL | Top-k | Output MSE | q1-q5 gap |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in overall.sort_values(["bit_width", "quantizer", "tq_sketch_dim"]).iterrows():
        sketch = "" if pd.isna(row["tq_sketch_dim"]) else str(int(row["tq_sketch_dim"]))
        lines.append(
            f"| {int(row['bit_width'])} | {row['quantizer']} | {sketch} | {row['flip']:.4f} | "
            f"{row['median_kl']:.6g} | {row['p90_kl']:.6g} | {row['topk']:.4f} | "
            f"{row['output_mse']:.6g} | {row['q1_q5_gap']:.4f} |"
        )
    return lines


def table_from_gating() -> list[str]:
    path = DATA / "fixed_threshold_gating_summary.csv"
    if not path.exists():
        return ["Fixed-threshold gating summary missing."]
    df = pd.read_csv(path)
    twenty = df[df["target_fraction"].round(2) == 0.20].copy()
    lines = [
        "| Policy | Actual corrected | Flip recovery | Mean-KL recovery | Output-MSE recovery |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in twenty.sort_values("relative_kl_reduction", ascending=False).iterrows():
        lines.append(
            f"| {row['policy']} | {row['actual_corrected_fraction']:.3f} | "
            f"{row['relative_flip_reduction']:.3f} | {row['relative_kl_reduction']:.3f} | "
            f"{row['relative_output_mse_reduction']:.3f} |"
        )
    return lines


def table_from_stability() -> list[str]:
    path = DATA / "fixed_threshold_stability_summary.csv"
    if not path.exists():
        return ["Threshold stability summary missing."]
    df = pd.read_csv(path)
    twenty = df[(df["target_fraction"].round(2) == 0.20) & (df["policy"] == "global_threshold:estimated_qjl_fragility")]
    lines = [
        "| Split | Actual corrected | Flip recovery | Mean-KL recovery | Output-MSE recovery |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in twenty.sort_values("split").iterrows():
        lines.append(
            f"| {row['split']} | {row['actual_corrected_fraction']:.3f} | "
            f"{row['relative_flip_reduction']:.3f} | {row['relative_kl_reduction']:.3f} | "
            f"{row['relative_output_mse_reduction']:.3f} |"
        )
    return lines


def table_from_sketchdim() -> list[str]:
    path = DATA / "sketchdim_cost_quality.csv"
    if not path.exists():
        return ["Sketchdim cost-quality summary missing."]
    df = pd.read_csv(path)
    lines = [
        "| Bits | Sketch dim | Cost proxy | Flip | Median KL | p90 KL | Output MSE | q1-q5 gap |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in df.sort_values(["bit_width", "tq_sketch_dim"]).iterrows():
        lines.append(
            f"| {int(row['bit_width'])} | {int(row['tq_sketch_dim'])} | {row['cost_proxy']:.1f} | "
            f"{row['top1_flip_rate']:.4f} | {row['attention_kl_median']:.6g} | "
            f"{row['attention_kl_p90']:.6g} | {row['output_mse']:.6g} | {row['q1_q5_gap']:.4f} |"
        )
    return lines


def write_final_reports(args: argparse.Namespace) -> None:
    # Assemble public report tables.
    settings = [
        "# Final Summary",
        "",
        "## Standard Final Settings",
        "",
        f"- model/config: `{args.config}`",
        f"- prompt file: `{args.prompt_file}`",
        f"- real-model max prompts: `{args.max_prompts}`",
        "- synthetic trials: `1000`",
        f"- seed: `{args.seed}`",
        "- bit widths: `2 3 4 8`",
        "- main quantizer: `turboquant_faithful`",
        "- main score mode: `direct`",
        "- main sketch dimension: `1024`",
        "",
        "## Main Thesis",
        "",
        "Average inner-product preservation is not enough for compressed attention. Remaining failures are local ranking failures governed by quantization noise relative to the top1/top2 attention margin. Estimated QJL fragility gives a deployable gate for selective fallback.",
        "",
        "## 50-Prompt KV Attention",
        "",
        *table_from_kv(),
        "",
        "## 50-Prompt Fixed-Threshold Gating At 20%",
        "",
        *table_from_gating(),
        "",
        "## Threshold Stability",
        "",
        *table_from_stability(),
        "",
        "## Sketch-Dimension Cost/Quality",
        "",
        *table_from_sketchdim(),
        "",
        "## Gate Feasibility Note",
        "",
        "The gate is local after logits and metadata are available: top1/top2 quantized margin, query norm, residual norm, sketch dimension, and threshold. No fused Triton/CUDA attention kernel is implemented in this final suite.",
        "",
        "## Limitations",
        "",
        "- Qwen2.5-0.5B only.",
        "- 50-prompt validation, not a massive benchmark.",
        "- Python-level fallback simulation.",
        "- No fused Triton/CUDA kernel.",
        "- `sketch_dim=1024` has cost overhead.",
        "- No downstream task benchmark yet.",
    ]
    (REPORT / "final_summary.md").write_text("\n".join(settings) + "\n", encoding="utf-8")

    (REPORT / "headline_numbers.md").write_text(
        "\n".join(
            [
                "# Headline Numbers",
                "",
                "This file should contain only final 50-prompt numbers generated under `outputs/final/`.",
                "",
                "## KV Attention",
                "",
                *table_from_kv(),
                "",
                "## Fixed-Threshold Gating At 20%",
                "",
                *table_from_gating(),
                "",
                "## Threshold Stability",
                "",
                *table_from_stability(),
                "",
                "## Sketch-Dimension Cost/Quality",
                "",
                *table_from_sketchdim(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    commands = Path("scripts/run_final_suite.sh")
    (REPORT / "reproducibility.md").write_text(
        "\n".join(
            [
                "# Reproducibility",
                "",
                "- Python command: `python3`",
                "- Model/config: `configs/qwen_0_5b.yaml`",
                "- Prompt file: `prompts/validation_prompts.txt`",
                "- Real prompt count: `50`",
                "- Synthetic trials: `1000`",
                "- Seed: `0`",
                "",
                "## Exact Command",
                "",
                "```bash",
                f"bash {commands}",
                "```",
                "",
                "## Expected Output Folders",
                "",
                "- `outputs/final/data/`",
                "- `outputs/final/figures/`",
                "- `outputs/final/report/`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (REPORT / "limitations.md").write_text(
        "\n".join(
            [
                "# Limitations",
                "",
                "- Qwen2.5-0.5B only.",
                "- 50-prompt validation, not a massive benchmark.",
                "- Python-level fallback simulation.",
                "- No fused Triton/CUDA kernel.",
                "- `sketch_dim=1024` has cost overhead.",
                "- No downstream task benchmark yet.",
                "- Threshold calibration uses a 25/25 prompt split from the same prompt file.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (REPORT / "github_readme_tables.md").write_text(
        "\n".join(
            [
                "# GitHub README Tables",
                "",
                "## Main KV Attention Table",
                "",
                *table_from_kv(),
                "",
                "## Fixed-Threshold Gating Table",
                "",
                *table_from_gating(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    expected = [
        DATA / "kv_attention_summary.csv",
        DATA / "kv_attention_predictor_diagnostics.csv",
        DATA / "fixed_threshold_gating_summary.csv",
        DATA / "fixed_threshold_gating_thresholds.csv",
        DATA / "fixed_threshold_gating_validation.csv",
        DATA / "fixed_threshold_stability_summary.csv",
        DATA / "fixed_threshold_stability_thresholds.csv",
        DATA / "sketchdim_cost_quality.csv",
        DATA / "synthetic_inner_product_summary.csv",
        REPORT / "final_summary.md",
        REPORT / "headline_numbers.md",
        REPORT / "reproducibility.md",
        REPORT / "github_readme_tables.md",
        REPORT / "limitations.md",
    ]
    missing = [str(path.relative_to(ROOT)) for path in expected if not path.exists()]
    checklist = [
        "# Final Artifact Checklist",
        "",
        "## Expected Files",
        "",
    ]
    for path in expected:
        status = "present" if path.exists() else "missing"
        checklist.append(f"- `{path.relative_to(ROOT)}`: {status}")
    checklist.extend(["", "## Missing Files", ""])
    if missing:
        checklist.extend(f"- `{path}`" for path in missing)
    else:
        checklist.append("- none")
    (REPORT / "final_artifact_checklist.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_dirs()
    if not args.skip_kv:
        run_kv(args)
    if not args.skip_gating:
        run_gating(args)
    if not args.skip_stability:
        run_stability(args)
    if not args.skip_sketchdim:
        run_sketchdim(args)
    if not args.skip_synthetic:
        run_synthetic(args)
    write_final_reports(args)
    print(f"\nFinal suite outputs written under {FINAL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
