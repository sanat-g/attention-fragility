#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.experiments import load_prompt_file  # noqa: E402
from src.hooks import QwenQKVExtractor  # noqa: E402
from src.models import load_causal_lm, tokenize_prompt  # noqa: E402
from src.turboquant import (  # noqa: E402
    turboquant_prod_attention_scores,
    turboquant_prod_dequantize,
    turboquant_prod_quantize,
)
from src.utils import ensure_dir, get_device, load_yaml, set_seed, setup_matplotlib_cache  # noqa: E402

setup_matplotlib_cache()
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate margin-gated fallback for faithful TurboQuant KV attention.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen_0_5b.yaml"))
    parser.add_argument("--prompt_file", type=Path, default=Path("prompts/validation_prompts.txt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_prompts", type=int, default=10)
    parser.add_argument("--bit_widths", nargs="+", type=int, default=[2, 3, 4, 8])
    parser.add_argument("--quantizer", choices=["turboquant_faithful"], default="turboquant_faithful")
    parser.add_argument("--quantization_mode", choices=["kv"], default="kv")
    parser.add_argument("--tq_score_mode", choices=["direct"], default="direct")
    parser.add_argument("--tq_sketch_dim", type=int, default=1024)
    parser.add_argument("--fallback_fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.30, 0.40])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/figures/margin_gated_fallback"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int = 5) -> float:
    # Compare top-k routing sets.
    actual_k = min(k, a.numel())
    a_idx = torch.topk(a, actual_k).indices
    b_idx = torch.topk(b, actual_k).indices
    return float((a_idx[:, None] == b_idx[None, :]).any(dim=1).float().mean())


def event_row(
    *,
    prompt_id: int,
    layer: int,
    head: int,
    query_position: int,
    bit_width: int,
    logits: torch.Tensor,
    q_logits: torch.Tensor,
    values: torch.Tensor,
    q_values: torch.Tensor,
    top_k: int,
) -> dict:
    # Store one fallback event.
    probs = F.softmax(logits, dim=-1)
    q_probs = F.softmax(q_logits, dim=-1)
    full_out = probs @ values
    quant_out = q_probs @ q_values
    top2 = torch.topk(logits, k=2)
    margin = top2.values[0] - top2.values[1]
    top1 = int(top2.indices[0])
    q_top1 = int(torch.argmax(q_logits))
    kl = torch.sum(probs * (probs.clamp_min(1e-12).log() - q_probs.clamp_min(1e-12).log()))
    logit_noise = q_logits - logits
    logit_noise_std = torch.std(logit_noise, unbiased=False)
    inverse_margin = 1.0 / (float(margin) + 1e-8)

    return {
        "prompt_id": prompt_id,
        "layer": layer,
        "head": head,
        "query_position": query_position,
        "bit_width": bit_width,
        "attention_margin": float(margin),
        "fragility_score": float(logit_noise_std) * inverse_margin,
        "top1_flip": int(top1 != q_top1),
        "attention_kl": float(kl),
        "topk_overlap": topk_overlap(logits, q_logits, k=top_k),
        "output_mse": float(torch.mean((full_out - quant_out) ** 2)),
    }


@torch.no_grad()
def collect_faithful_kv_events(args: argparse.Namespace) -> pd.DataFrame:
    # Collect faithful KV attention events.
    config = load_yaml(args.config)
    device = get_device(args.device)
    model, tokenizer, loaded_name = load_causal_lm(
        config["model_name"],
        device,
        fallback_model_name=config.get("fallback_model_name"),
    )
    print(f"Loaded {loaded_name} on {device}", flush=True)
    extractor = QwenQKVExtractor(model)
    prompts = load_prompt_file(args.prompt_file)
    if args.max_prompts is not None:
        prompts = prompts[: args.max_prompts]

    rows: list[dict] = []
    top_k = int(config.get("top_k", 5))
    for prompt_id, prompt in enumerate(prompts):
        start = time.time()
        input_ids = tokenize_prompt(tokenizer, prompt, int(config["max_length"]), device)
        if input_ids.shape[1] < 3:
            continue
        print(
            f"Prompt {prompt_id + 1}/{len(prompts)}: {input_ids.shape[1]} tokens, {extractor.n_layers()} layers",
            flush=True,
        )
        position_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
        hidden_states = extractor.hidden_states(input_ids)

        for layer_idx in range(extractor.n_layers()):
            if layer_idx == 0 or (layer_idx + 1) % 6 == 0 or layer_idx + 1 == extractor.n_layers():
                print(f"  layer {layer_idx + 1}/{extractor.n_layers()}", flush=True)
            q, k, v = extractor.qkv_for_layer(hidden_states, layer_idx, position_ids)
            q = q.detach().float().cpu()
            k = k.detach().float().cpu()
            v = v.detach().float().cpu()
            _, n_heads, seq_len, head_dim = q.shape
            scale = math.sqrt(head_dim)

            for head_idx in range(n_heads):
                for query_pos in range(1, seq_len):
                    q_vec = q[0, head_idx, query_pos]
                    keys = k[0, head_idx, : query_pos + 1]
                    values = v[0, head_idx, : query_pos + 1]
                    logits = keys @ q_vec / scale

                    for bit_width in args.bit_widths:
                        seed = args.seed + layer_idx * 100003 + head_idx * 1009 + query_pos
                        k_state = turboquant_prod_quantize(
                            keys,
                            bit_width,
                            seed=seed,
                            sketch_dim=args.tq_sketch_dim,
                        )
                        v_state = turboquant_prod_quantize(
                            values,
                            bit_width,
                            seed=seed + 500000,
                            sketch_dim=args.tq_sketch_dim,
                        )
                        q_logits = turboquant_prod_attention_scores(q_vec, k_state) / scale
                        v_hat = turboquant_prod_dequantize(v_state)
                        rows.append(
                            event_row(
                                prompt_id=prompt_id,
                                layer=layer_idx,
                                head=head_idx,
                                query_position=query_pos,
                                bit_width=bit_width,
                                logits=logits,
                                q_logits=q_logits,
                                values=values,
                                q_values=v_hat,
                                top_k=top_k,
                            )
                        )
        print(f"Finished prompt {prompt_id + 1}/{len(prompts)} in {time.time() - start:.1f}s", flush=True)

    return pd.DataFrame(rows)


def aggregate_metrics(df: pd.DataFrame) -> dict[str, float]:
    # Collapse events into metrics.
    return {
        "sample_count": float(len(df)),
        "top1_flip_rate": float(df["top1_flip"].mean()),
        "attention_kl_mean": float(df["attention_kl"].mean()),
        "attention_kl_median": float(df["attention_kl"].median()),
        "attention_kl_p90": float(df["attention_kl"].quantile(0.90)),
        "topk_overlap": float(df["topk_overlap"].mean()),
        "output_mse": float(df["output_mse"].mean()),
    }


def corrected_view(df: pd.DataFrame, corrected_mask: pd.Series) -> pd.DataFrame:
    # Simulate perfect fallback.
    out = df.copy()
    out.loc[corrected_mask, "top1_flip"] = 0
    out.loc[corrected_mask, "attention_kl"] = 0.0
    out.loc[corrected_mask, "topk_overlap"] = 1.0
    out.loc[corrected_mask, "output_mse"] = 0.0
    return out


def select_mask(group: pd.DataFrame, policy: str, fraction: float, seed: int) -> pd.Series:
    # Select events to correct.
    n = len(group)
    k = int(round(n * fraction))
    mask = pd.Series(False, index=group.index)
    if k <= 0:
        return mask
    if policy == "margin_percentile":
        selected = group.nsmallest(k, "attention_margin").index
    elif policy == "fragility_percentile":
        selected = group.nlargest(k, "fragility_score").index
    elif policy == "random_baseline":
        rng = np.random.default_rng(seed)
        selected = rng.choice(group.index.to_numpy(), size=k, replace=False)
    else:
        raise ValueError(f"Unknown policy: {policy}")
    mask.loc[selected] = True
    return mask


def summarize_fallback(events: pd.DataFrame, fractions: list[float], seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Compare fallback policies.
    policies = ["margin_percentile", "fragility_percentile", "random_baseline"]
    by_bit_rows: list[dict] = []

    baseline_by_bit = {bit: aggregate_metrics(g) for bit, g in events.groupby("bit_width", observed=True)}

    for bit_width, group in events.groupby("bit_width", observed=True):
        base = baseline_by_bit[bit_width]
        for policy, fraction in [("no_fallback", 0.0), ("full_fallback", 1.0)]:
            mask = pd.Series(policy == "full_fallback", index=group.index)
            corrected = corrected_view(group, mask)
            row = {
                "policy": policy,
                "requested_fraction": fraction,
                "corrected_fraction": float(mask.mean()),
                "bit_width": bit_width,
                **aggregate_metrics(corrected),
            }
            add_reductions(row, base)
            by_bit_rows.append(row)

        for policy in policies:
            for fraction in fractions:
                mask = select_mask(group, policy, fraction, seed + int(bit_width * 1000 + fraction * 10000))
                corrected = corrected_view(group, mask)
                row = {
                    "policy": policy,
                    "requested_fraction": fraction,
                    "corrected_fraction": float(mask.mean()),
                    "bit_width": bit_width,
                    **aggregate_metrics(corrected),
                }
                add_reductions(row, base)
                by_bit_rows.append(row)

    by_bit = pd.DataFrame(by_bit_rows)

    overall_rows: list[dict] = []
    base_all = aggregate_metrics(events)
    for policy, fraction in [("no_fallback", 0.0), ("full_fallback", 1.0)]:
        mask = pd.Series(policy == "full_fallback", index=events.index)
        corrected = corrected_view(events, mask)
        row = {
            "policy": policy,
            "requested_fraction": fraction,
            "corrected_fraction": float(mask.mean()),
            "bit_width": "all",
            **aggregate_metrics(corrected),
        }
        add_reductions(row, base_all)
        overall_rows.append(row)

    for policy in policies:
        for fraction in fractions:
            masks = []
            for bit_width, group in events.groupby("bit_width", observed=True):
                masks.append(select_mask(group, policy, fraction, seed + int(bit_width * 1000 + fraction * 10000)))
            mask = pd.concat(masks).sort_index()
            corrected = corrected_view(events, mask)
            row = {
                "policy": policy,
                "requested_fraction": fraction,
                "corrected_fraction": float(mask.mean()),
                "bit_width": "all",
                **aggregate_metrics(corrected),
            }
            add_reductions(row, base_all)
            overall_rows.append(row)

    overall = pd.DataFrame(overall_rows)
    return overall, by_bit


def add_reductions(row: dict, baseline: dict[str, float]) -> None:
    row["relative_flip_reduction"] = safe_relative_reduction(row["top1_flip_rate"], baseline["top1_flip_rate"])
    row["relative_kl_reduction"] = safe_relative_reduction(row["attention_kl_mean"], baseline["attention_kl_mean"])
    row["relative_output_mse_reduction"] = safe_relative_reduction(row["output_mse"], baseline["output_mse"])


def safe_relative_reduction(value: float, baseline: float) -> float:
    if baseline == 0:
        return 0.0
    return float((baseline - value) / baseline)


def save_line_plot(summary: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[summary["policy"].isin(["margin_percentile", "fragility_percentile", "random_baseline"])].copy()
    fig, ax = plt.subplots(figsize=(8, 5))
    for policy, group in plot_df.groupby("policy", observed=True):
        group = group.sort_values("corrected_fraction")
        ax.plot(group["corrected_fraction"], group[metric], marker="o", label=policy)
    ax.set_xlabel("Corrected fraction")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_recovery_plot(summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[summary["policy"].isin(["margin_percentile", "fragility_percentile", "random_baseline"])].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
    for ax, metric, title in zip(
        axes,
        ["relative_flip_reduction", "relative_kl_reduction", "relative_output_mse_reduction"],
        ["Flip recovery", "Mean KL recovery", "Output MSE recovery"],
    ):
        for policy, group in plot_df.groupby("policy", observed=True):
            group = group.sort_values("corrected_fraction")
            ax.plot(group["corrected_fraction"], group[metric], marker="o", label=policy)
        ax.set_title(title)
        ax.set_xlabel("Corrected fraction")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Relative reduction")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_comparison_plot(summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[
        summary["policy"].isin(["margin_percentile", "fragility_percentile", "random_baseline"])
        & np.isclose(summary["requested_fraction"], 0.20)
    ].copy()
    metrics = ["relative_flip_reduction", "relative_kl_reduction", "relative_output_mse_reduction"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(plot_df))
    width = 0.24
    for i, metric in enumerate(metrics):
        ax.bar(x + (i - 1) * width, plot_df[metric], width=width, label=metric.replace("relative_", "").replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["policy"], rotation=20, ha="right")
    ax.set_ylabel("Relative reduction at 20% correction")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, by_bit: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    no_fb = summary[summary["policy"] == "no_fallback"].iloc[0]
    full_fb = summary[summary["policy"] == "full_fallback"].iloc[0]
    twenty = summary[
        summary["policy"].isin(["margin_percentile", "fragility_percentile", "random_baseline"])
        & np.isclose(summary["requested_fraction"], 0.20)
    ].sort_values("relative_kl_reduction", ascending=False)
    best_20 = twenty.iloc[0]
    best_by_bit = (
        by_bit[
            by_bit["policy"].isin(["margin_percentile", "fragility_percentile", "random_baseline"])
            & np.isclose(by_bit["requested_fraction"], 0.20)
        ]
        .sort_values(["bit_width", "relative_kl_reduction"], ascending=[True, False])
        .groupby("bit_width", observed=True)
        .head(1)
    )

    lines = [
        "# Margin-Gated Fallback Report",
        "",
        "This is a Python-level oracle fallback simulation for `turboquant_faithful` KV attention with direct K scoring and `sketch_dim=1024`. Corrected events are replaced with full-precision attention metrics.",
        "",
        "## Baselines",
        "",
        f"- No fallback: flip={no_fb['top1_flip_rate']:.4f}, mean_KL={no_fb['attention_kl_mean']:.6g}, median_KL={no_fb['attention_kl_median']:.6g}, p90_KL={no_fb['attention_kl_p90']:.6g}, output_MSE={no_fb['output_mse']:.6g}.",
        f"- Full fallback upper bound: flip={full_fb['top1_flip_rate']:.4f}, mean_KL={full_fb['attention_kl_mean']:.6g}, output_MSE={full_fb['output_mse']:.6g}.",
        "",
        "## 20% Correction Comparison",
        "",
    ]
    for _, row in twenty.iterrows():
        lines.append(
            f"- `{row['policy']}`: flip={row['top1_flip_rate']:.4f}, median_KL={row['attention_kl_median']:.6g}, "
            f"p90_KL={row['attention_kl_p90']:.6g}, output_MSE={row['output_mse']:.6g}, "
            f"flip_recovery={row['relative_flip_reduction']:.3f}, KL_recovery={row['relative_kl_reduction']:.3f}, "
            f"output_recovery={row['relative_output_mse_reduction']:.3f}."
        )
    lines.extend(
        [
            "",
            "## Main Answers",
            "",
            f"- Best 20% policy by mean-KL recovery: `{best_20['policy']}`.",
            "- Margin/fragility policies beat random if their relative reductions are higher than `random_baseline` at the same corrected fraction.",
            "- The bit widths benefiting most are listed below by best 20% policy.",
            "",
            "## Best 20% Policy By Bit Width",
            "",
        ]
    )
    for _, row in best_by_bit.iterrows():
        lines.append(
            f"- {int(row['bit_width'])}-bit `{row['policy']}`: flip_recovery={row['relative_flip_reduction']:.3f}, "
            f"KL_recovery={row['relative_kl_reduction']:.3f}, output_recovery={row['relative_output_mse_reduction']:.3f}."
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = ensure_dir(args.data_dir)
    figure_dir = ensure_dir(args.figure_dir)
    report_dir = ensure_dir(args.report_dir)

    events = collect_faithful_kv_events(args)
    summary, by_bit = summarize_fallback(events, args.fallback_fractions, args.seed)

    summary_path = data_dir / "margin_gated_fallback_summary.csv"
    by_bit_path = data_dir / "margin_gated_fallback_by_bitwidth.csv"
    summary.to_csv(summary_path, index=False)
    by_bit.to_csv(by_bit_path, index=False)

    save_line_plot(summary, "top1_flip_rate", "Top-1 flip rate", figure_dir / "flip_rate_vs_corrected_fraction.png")
    save_line_plot(summary, "attention_kl_median", "Median attention KL", figure_dir / "median_kl_vs_corrected_fraction.png")
    save_line_plot(summary, "attention_kl_p90", "p90 attention KL", figure_dir / "p90_kl_vs_corrected_fraction.png")
    save_line_plot(summary, "output_mse", "Output MSE", figure_dir / "output_mse_vs_corrected_fraction.png")
    save_recovery_plot(summary, figure_dir / "relative_recovery_vs_corrected_fraction.png")
    save_comparison_plot(summary, figure_dir / "margin_vs_fragility_vs_random_comparison.png")
    report_path = report_dir / "margin_gated_fallback_report.md"
    write_report(summary, by_bit, report_path)

    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote {by_bit_path}")
    print(f"Wrote figures to {figure_dir}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
