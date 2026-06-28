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

from scripts.oracle_fallback import (  # noqa: E402
    add_reductions,
    aggregate_metrics,
    corrected_view,
    safe_relative_reduction,
)
from src.attention_metrics import _auroc, _spearman  # noqa: E402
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
    parser = argparse.ArgumentParser(description="Simulate non-oracle gated fallback for faithful TurboQuant KV attention.")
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
    parser.add_argument("--figure-dir", type=Path, default=Path("outputs/figures/non_oracle_gated_fallback"))
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int = 5) -> float:
    # Compare top-k key overlap.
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
    q_norm: float,
    residual_norm_mean: float,
    sketch_dim: int,
    head_dim: int,
    top_k: int,
) -> dict:
    # Build deployable gate features.
    probs = F.softmax(logits, dim=-1)
    q_probs = F.softmax(q_logits, dim=-1)
    full_out = probs @ values
    quant_out = q_probs @ q_values

    top2 = torch.topk(logits, k=2)
    q_top2 = torch.topk(q_logits, k=2)
    margin = float(top2.values[0] - top2.values[1])
    quantized_margin = float(q_top2.values[0] - q_top2.values[1])
    top1 = int(top2.indices[0])
    q_top1 = int(q_top2.indices[0])

    kl = torch.sum(probs * (probs.clamp_min(1e-12).log() - q_probs.clamp_min(1e-12).log()))
    logit_noise = q_logits - logits
    logit_noise_std = float(torch.std(logit_noise, unbiased=False))

    estimated_noise = (q_norm * residual_norm_mean) / (math.sqrt(sketch_dim) * math.sqrt(head_dim))
    estimated_fragility = estimated_noise / (quantized_margin + 1e-8)
    hybrid_score = estimated_noise * (2.0 ** (-bit_width)) / (quantized_margin + 1e-8)

    return {
        "prompt_id": prompt_id,
        "layer": layer,
        "head": head,
        "query_position": query_position,
        "bit_width": bit_width,
        "attention_margin": margin,
        "quantized_margin": quantized_margin,
        "oracle_fragility_score": logit_noise_std / (margin + 1e-8),
        "oracle_margin_score": -margin,
        "quantized_margin_score": -quantized_margin,
        "estimated_noise": estimated_noise,
        "estimated_fragility_score": estimated_fragility,
        "bitwidth_margin_hybrid_score": hybrid_score,
        "top1_flip": int(top1 != q_top1),
        "attention_kl": float(kl),
        "topk_overlap": topk_overlap(logits, q_logits, k=top_k),
        "output_mse": float(torch.mean((full_out - quant_out) ** 2)),
    }


@torch.no_grad()
def collect_events(args: argparse.Namespace) -> pd.DataFrame:
    # Extract real attention events.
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
                    q_norm = float(torch.linalg.vector_norm(q_vec))

                    for bit_width in args.bit_widths:
                        seed = args.seed + layer_idx * 100003 + head_idx * 1009 + query_pos
                        k_state = turboquant_prod_quantize(keys, bit_width, seed=seed, sketch_dim=args.tq_sketch_dim)
                        v_state = turboquant_prod_quantize(values, bit_width, seed=seed + 500000, sketch_dim=args.tq_sketch_dim)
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
                                q_norm=q_norm,
                                residual_norm_mean=float(k_state.residual_norms.mean()),
                                sketch_dim=args.tq_sketch_dim,
                                head_dim=head_dim,
                                top_k=top_k,
                            )
                        )
        print(f"Finished prompt {prompt_id + 1}/{len(prompts)} in {time.time() - start:.1f}s", flush=True)

    return pd.DataFrame(rows)


POLICY_SCORES = {
    "oracle_fragility_percentile": "oracle_fragility_score",
    "oracle_margin_percentile": "oracle_margin_score",
    "quantized_margin_percentile": "quantized_margin_score",
    "estimated_qjl_variance_percentile": "estimated_fragility_score",
    "bitwidth_margin_hybrid": "bitwidth_margin_hybrid_score",
}


def select_mask(group: pd.DataFrame, policy: str, fraction: float, seed: int) -> pd.Series:
    # Pick rows by gate score.
    n = len(group)
    k = int(round(n * fraction))
    mask = pd.Series(False, index=group.index)
    if k <= 0:
        return mask
    if policy == "random_baseline":
        rng = np.random.default_rng(seed)
        selected = rng.choice(group.index.to_numpy(), size=k, replace=False)
    else:
        selected = group.nlargest(k, POLICY_SCORES[policy]).index
    mask.loc[selected] = True
    return mask


def summarize_fallback(events: pd.DataFrame, fractions: list[float], seed: int) -> pd.DataFrame:
    # Score non-oracle policies.
    policies = list(POLICY_SCORES) + ["random_baseline"]
    rows: list[dict] = []
    base = aggregate_metrics(events)
    for policy, fraction in [("no_fallback", 0.0), ("full_fallback", 1.0)]:
        mask = pd.Series(policy == "full_fallback", index=events.index)
        corrected = corrected_view(events, mask)
        row = {
            "policy": policy,
            "requested_fraction": fraction,
            "corrected_fraction": float(mask.mean()),
            **aggregate_metrics(corrected),
        }
        add_reductions(row, base)
        rows.append(row)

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
                **aggregate_metrics(corrected),
            }
            add_reductions(row, base)
            rows.append(row)
    return pd.DataFrame(rows)


def gate_diagnostics(events: pd.DataFrame) -> pd.DataFrame:
    # Measure gate predictive quality.
    rows = []
    working = events.copy()
    working["high_KL_failure"] = False
    for _, idx in working.groupby("bit_width", observed=True).groups.items():
        threshold = working.loc[idx, "attention_kl"].quantile(0.90)
        working.loc[idx, "high_KL_failure"] = working.loc[idx, "attention_kl"] >= threshold

    for name, score_col in POLICY_SCORES.items():
        rows.append(
            {
                "gate": name,
                "score_column": score_col,
                "auroc_top1_flip": _auroc(working[score_col], working["top1_flip"]),
                "auroc_high_kl": _auroc(working[score_col], working["high_KL_failure"].astype(int)),
                "spearman_attention_kl": _spearman(working[score_col], working["attention_kl"]),
            }
        )
    return pd.DataFrame(rows)


def save_line_plot(summary: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[~summary["policy"].isin(["no_fallback", "full_fallback"])].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    for policy, group in plot_df.groupby("policy", observed=True):
        group = group.sort_values("corrected_fraction")
        ax.plot(group["corrected_fraction"], group[metric], marker="o", label=policy)
    ax.set_xlabel("Corrected fraction")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_gate_auroc_plot(diag: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(diag))
    ax.bar(x - 0.18, diag["auroc_top1_flip"], width=0.36, label="Top1 flip")
    ax.bar(x + 0.18, diag["auroc_high_kl"], width=0.36, label="High KL")
    ax.set_xticks(x)
    ax.set_xticklabels(diag["gate"], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_oracle_comparison(summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = summary[np.isclose(summary["requested_fraction"], 0.20)].copy()
    plot_df = plot_df[~plot_df["policy"].isin(["no_fallback", "full_fallback"])]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(plot_df))
    ax.bar(x - 0.18, plot_df["relative_flip_reduction"], width=0.36, label="Flip recovery")
    ax.bar(x + 0.18, plot_df["relative_kl_reduction"], width=0.36, label="Mean KL recovery")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["policy"], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, diag: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    twenty = summary[np.isclose(summary["requested_fraction"], 0.20)].copy()
    twenty = twenty[~twenty["policy"].isin(["no_fallback", "full_fallback"])].sort_values(
        "relative_kl_reduction",
        ascending=False,
    )
    best_deployable = twenty[
        ~twenty["policy"].isin(["oracle_fragility_percentile", "oracle_margin_percentile"])
    ].iloc[0]
    no_fb = summary[summary["policy"] == "no_fallback"].iloc[0]

    lines = [
        "# Non-Oracle Gated Fallback Report",
        "",
        "This simulates deployable gates for faithful TurboQuant KV attention. Oracle gates are retained as upper bounds; non-oracle gates use quantized logits and TurboQuant residual metadata.",
        "",
        "## Baseline",
        "",
        f"- No fallback: flip={no_fb['top1_flip_rate']:.4f}, mean_KL={no_fb['attention_kl_mean']:.6g}, p90_KL={no_fb['attention_kl_p90']:.6g}, output_MSE={no_fb['output_mse']:.6g}.",
        "",
        "## 20% Correction",
        "",
    ]
    for _, row in twenty.iterrows():
        lines.append(
            f"- `{row['policy']}`: flip={row['top1_flip_rate']:.4f}, mean_KL_recovery={row['relative_kl_reduction']:.3f}, "
            f"flip_recovery={row['relative_flip_reduction']:.3f}, output_recovery={row['relative_output_mse_reduction']:.3f}."
        )
    lines.extend(
        [
            "",
            "## Gate Diagnostics",
            "",
        ]
    )
    for _, row in diag.sort_values("auroc_high_kl", ascending=False).iterrows():
        lines.append(
            f"- `{row['gate']}`: top1_AUROC={row['auroc_top1_flip']:.4f}, "
            f"high_KL_AUROC={row['auroc_high_kl']:.4f}, spearman_KL={row['spearman_attention_kl']:.4f}."
        )
    lines.extend(
        [
            "",
            "## Main Answers",
            "",
            f"- Best deployable 20% gate by mean-KL recovery: `{best_deployable['policy']}`.",
            "- The kernel would need quantized top-2 logits, query norm, TurboQuant residual norm metadata, bit width, and sketch dimension.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = ensure_dir(args.data_dir)
    figure_dir = ensure_dir(args.figure_dir)
    report_dir = ensure_dir(args.report_dir)

    events = collect_events(args)
    summary = summarize_fallback(events, args.fallback_fractions, args.seed)
    diagnostics = gate_diagnostics(events)

    summary_path = data_dir / "non_oracle_gated_fallback_summary.csv"
    diagnostics_path = data_dir / "non_oracle_gated_fallback_gate_diagnostics.csv"
    summary.to_csv(summary_path, index=False)
    diagnostics.to_csv(diagnostics_path, index=False)

    save_line_plot(summary, "top1_flip_rate", "Top-1 flip rate", figure_dir / "flip_rate_vs_corrected_fraction.png")
    save_line_plot(summary, "relative_kl_reduction", "Mean KL recovery", figure_dir / "mean_kl_recovery_vs_corrected_fraction.png")
    save_line_plot(summary, "relative_output_mse_reduction", "Output MSE recovery", figure_dir / "output_mse_recovery_vs_corrected_fraction.png")
    save_gate_auroc_plot(diagnostics, figure_dir / "gate_auroc_comparison.png")
    save_oracle_comparison(summary, figure_dir / "oracle_vs_non_oracle_comparison.png")
    report_path = report_dir / "non_oracle_gated_fallback_report.md"
    write_report(summary, diagnostics, report_path)

    print(summary.to_string(index=False))
    print(f"Wrote {summary_path}")
    print(f"Wrote {diagnostics_path}")
    print(f"Wrote figures to {figure_dir}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
