#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attention_metrics import predictor_diagnostics  # noqa: E402
from src.experiments import load_prompt_file  # noqa: E402
from src.hooks import QwenQKVExtractor  # noqa: E402
from src.models import load_causal_lm, tokenize_prompt  # noqa: E402
from src.turboquant import (  # noqa: E402
    rotated_uniform_quantize,
    turboquant_like_quantize,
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
    parser = argparse.ArgumentParser(description="Evaluate reference-aligned TurboQuant faithful in real attention.")
    parser.add_argument("--config", type=Path, default=Path("configs/qwen_0_5b.yaml"))
    parser.add_argument("--prompt_file", type=Path, default=Path("prompts/validation_prompts.txt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--bit_widths", nargs="+", type=int, default=[2, 3, 4, 8])
    parser.add_argument(
        "--quantization_mode",
        choices=["k_only", "kv"],
        default="k_only",
        help="k_only keeps V full precision; kv quantizes/reconstructs V for the attention output.",
    )
    parser.add_argument(
        "--quantizers",
        nargs="+",
        choices=["rotated_uniform", "turboquant_like", "turboquant_faithful"],
        default=["rotated_uniform", "turboquant_like", "turboquant_faithful"],
    )
    parser.add_argument("--tq_score_mode", choices=["direct"], default="direct")
    parser.add_argument("--tq_sketch_dims", nargs="+", type=int, default=[512, 1024])
    parser.add_argument("--like_alpha", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("outputs/data"))
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--report-dir", type=Path, default=Path("outputs/report"))
    return parser.parse_args()


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int = 5) -> float:
    actual_k = min(k, a.numel())
    a_idx = torch.topk(a, actual_k).indices
    b_idx = torch.topk(b, actual_k).indices
    return float((a_idx[:, None] == b_idx[None, :]).any(dim=1).float().mean())


def attention_entropy(probs: torch.Tensor) -> float:
    return float(-torch.sum(probs * probs.clamp_min(1e-12).log()))


def event_row(
    *,
    prompt_id: int,
    layer: int,
    head: int,
    query_position: int,
    bit_width: int,
    quantizer: str,
    sketch_dim: int | None,
    logits: torch.Tensor,
    q_logits: torch.Tensor,
    values: torch.Tensor,
    q_values: torch.Tensor,
    quantization_mode: str,
    k_quant_mse: float,
    v_quant_mse: float,
    top_k: int,
    q_norm: float,
    head_dim: int,
) -> dict:
    # Score one attention event.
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
    logit_noise_mean_abs = torch.mean(torch.abs(logit_noise))
    inverse_margin = 1.0 / (float(margin) + 1e-8)
    tq_noise_proxy_l2 = (q_norm / math.sqrt(head_dim)) * (2.0 ** (-bit_width))
    tq_noise_proxy_var = (q_norm / math.sqrt(head_dim)) * (4.0 ** (-bit_width / 2.0))

    return {
        "prompt_id": prompt_id,
        "layer": layer,
        "head": head,
        "query_position": query_position,
        "valid_key_count": logits.numel(),
        "bit_width": bit_width,
        "quantization_mode": quantization_mode,
        "quantizer": quantizer,
        "tq_score_mode": "direct" if quantizer == "turboquant_faithful" else "",
        "tq_sketch_dim": sketch_dim,
        "head_dim": head_dim,
        "attention_margin": float(margin),
        "attention_kl": float(kl),
        "top1_flip": int(top1 != q_top1),
        "topk_overlap": topk_overlap(logits, q_logits, k=top_k),
        "attention_output_mse": float(torch.mean((full_out - quant_out) ** 2)),
        "k_quant_mse": k_quant_mse,
        "v_quant_mse": v_quant_mse,
        "full_attention_entropy": attention_entropy(probs),
        "max_attention_prob": float(torch.max(probs)),
        "q_norm": q_norm,
        "observed_logit_noise_std": float(logit_noise_std),
        "observed_logit_noise_mean_abs": float(logit_noise_mean_abs),
        "negative_attention_margin": -float(margin),
        "inverse_margin": inverse_margin,
        "fragility_score": float(logit_noise_std) * inverse_margin,
        "fragility_score_abs": float(logit_noise_mean_abs) * inverse_margin,
        "tq_noise_proxy_l2": tq_noise_proxy_l2,
        "tq_noise_proxy_var": tq_noise_proxy_var,
        "tq_fragility_l2": tq_noise_proxy_l2 * inverse_margin,
        "tq_fragility_var": tq_noise_proxy_var * inverse_margin,
    }


def add_margin_buckets(df: pd.DataFrame) -> pd.DataFrame:
    # Bucket events by margin.
    events = df[["prompt_id", "layer", "head", "query_position", "attention_margin"]].drop_duplicates().copy()
    events["margin_bucket"] = pd.qcut(
        events["attention_margin"].rank(method="first"),
        q=5,
        labels=[f"q{i}" for i in range(1, 6)],
    )
    return df.merge(events, on=["prompt_id", "layer", "head", "query_position", "attention_margin"], how="left")


@torch.no_grad()
def run_attention(args: argparse.Namespace) -> pd.DataFrame:
    # Extract QKV and test quantizers.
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
                        if "rotated_uniform" in args.quantizers:
                            # Baseline rotated reconstruction.
                            k_hat, _ = rotated_uniform_quantize(keys, bit_width, seed=seed)
                            if args.quantization_mode == "kv":
                                v_hat, _ = rotated_uniform_quantize(values, bit_width, seed=seed + 500000)
                            else:
                                v_hat = values
                            rows.append(
                                event_row(
                                    prompt_id=prompt_id,
                                    layer=layer_idx,
                                    head=head_idx,
                                    query_position=query_pos,
                                    bit_width=bit_width,
                                    quantizer="rotated_uniform",
                                    sketch_dim=None,
                                    logits=logits,
                                    q_logits=k_hat @ q_vec / scale,
                                    values=values,
                                    q_values=v_hat,
                                    quantization_mode=args.quantization_mode,
                                    k_quant_mse=float(torch.mean((keys - k_hat) ** 2)),
                                    v_quant_mse=float(torch.mean((values - v_hat) ** 2)),
                                    top_k=top_k,
                                    q_norm=q_norm,
                                    head_dim=head_dim,
                                )
                            )
                        if "turboquant_like" in args.quantizers:
                            # Damped residual baseline.
                            k_hat, _ = turboquant_like_quantize(
                                keys,
                                bit_width,
                                seed=seed,
                                sketch_dim=head_dim,
                                alpha=args.like_alpha,
                            )
                            if args.quantization_mode == "kv":
                                v_hat, _ = turboquant_like_quantize(
                                    values,
                                    bit_width,
                                    seed=seed + 500000,
                                    sketch_dim=head_dim,
                                    alpha=args.like_alpha,
                                )
                            else:
                                v_hat = values
                            rows.append(
                                event_row(
                                    prompt_id=prompt_id,
                                    layer=layer_idx,
                                    head=head_idx,
                                    query_position=query_pos,
                                    bit_width=bit_width,
                                    quantizer="turboquant_like",
                                    sketch_dim=head_dim,
                                    logits=logits,
                                    q_logits=k_hat @ q_vec / scale,
                                    values=values,
                                    q_values=v_hat,
                                    quantization_mode=args.quantization_mode,
                                    k_quant_mse=float(torch.mean((keys - k_hat) ** 2)),
                                    v_quant_mse=float(torch.mean((values - v_hat) ** 2)),
                                    top_k=top_k,
                                    q_norm=q_norm,
                                    head_dim=head_dim,
                                )
                            )
                        if "turboquant_faithful" in args.quantizers:
                            for sketch_dim in args.tq_sketch_dims:
                                # Direct TurboQuant-style scoring.
                                k_state = turboquant_prod_quantize(
                                    keys,
                                    bit_width,
                                    seed=seed,
                                    sketch_dim=sketch_dim,
                                )
                                q_logits = turboquant_prod_attention_scores(q_vec, k_state) / scale
                                k_hat = turboquant_prod_dequantize(k_state)
                                if args.quantization_mode == "kv":
                                    v_state = turboquant_prod_quantize(
                                        values,
                                        bit_width,
                                        seed=seed + 500000,
                                        sketch_dim=sketch_dim,
                                    )
                                    v_hat = turboquant_prod_dequantize(v_state)
                                else:
                                    v_hat = values
                                rows.append(
                                    event_row(
                                        prompt_id=prompt_id,
                                        layer=layer_idx,
                                        head=head_idx,
                                        query_position=query_pos,
                                        bit_width=bit_width,
                                        quantizer="turboquant_faithful",
                                        sketch_dim=sketch_dim,
                                        logits=logits,
                                        q_logits=q_logits,
                                        values=values,
                                        q_values=v_hat,
                                        quantization_mode=args.quantization_mode,
                                        k_quant_mse=float(torch.mean((keys - k_hat) ** 2)),
                                        v_quant_mse=float(torch.mean((values - v_hat) ** 2)),
                                        top_k=top_k,
                                        q_norm=q_norm,
                                        head_dim=head_dim,
                                    )
                                )
        print(f"Finished prompt {prompt_id + 1}/{len(prompts)} in {time.time() - start:.1f}s", flush=True)

    return add_margin_buckets(pd.DataFrame(rows))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    # Aggregate by margin bucket.
    grouped = df.groupby(
        ["quantization_mode", "quantizer", "bit_width", "tq_sketch_dim", "margin_bucket"],
        dropna=False,
        observed=True,
    )
    return grouped.agg(
        sample_count=("attention_kl", "size"),
        flip_rate=("top1_flip", "mean"),
        attention_kl_mean=("attention_kl", "mean"),
        attention_kl_median=("attention_kl", "median"),
        attention_kl_p90=("attention_kl", lambda x: x.quantile(0.90)),
        attention_kl_p95=("attention_kl", lambda x: x.quantile(0.95)),
        topk_overlap_mean=("topk_overlap", "mean"),
        output_mse_mean=("attention_output_mse", "mean"),
        k_quant_mse_mean=("k_quant_mse", "mean"),
        v_quant_mse_mean=("v_quant_mse", "mean"),
        fragility_score_mean=("fragility_score", "mean"),
    ).reset_index()


def summarize_with_effects(summary: pd.DataFrame) -> pd.DataFrame:
    # Add low-vs-high margin gaps.
    keys = ["quantization_mode", "quantizer", "bit_width", "tq_sketch_dim"]
    q = summary[summary["margin_bucket"].astype(str).isin(["q1", "q5"])]
    q1 = q[q["margin_bucket"].astype(str) == "q1"][keys + ["flip_rate"]].rename(
        columns={"flip_rate": "q1_flip_rate"}
    )
    q5 = q[q["margin_bucket"].astype(str) == "q5"][keys + ["flip_rate"]].rename(
        columns={"flip_rate": "q5_flip_rate"}
    )
    out = summary.merge(q1, on=keys, how="left").merge(q5, on=keys, how="left")
    out["q1_q5_flip_gap"] = out["q1_flip_rate"] - out["q5_flip_rate"]
    return out


def predictor_by_quantizer(df: pd.DataFrame) -> pd.DataFrame:
    # Measure fragility predictor quality.
    frames = []
    for (quantizer, sketch_dim), group in df.groupby(["quantizer", "tq_sketch_dim"], dropna=False, observed=True):
        diag = predictor_diagnostics(group)
        diag.insert(0, "quantizer", quantizer)
        diag.insert(1, "tq_sketch_dim", sketch_dim)
        frames.append(diag)
    return pd.concat(frames, ignore_index=True)


def variant_label(row: pd.Series) -> str:
    if row["quantizer"] == "turboquant_faithful":
        return f"faithful_{int(row['tq_sketch_dim'])}"
    return str(row["quantizer"])


def save_bucket_plot(summary: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    # Plot metric across margin buckets.
    ensure_dir(out_path.parent)
    plot_df = summary.copy()
    plot_df["label"] = plot_df.apply(variant_label, axis=1)
    buckets = [f"q{i}" for i in range(1, 6)]
    bit_widths = sorted(plot_df["bit_width"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()
    for ax, bit_width in zip(axes, bit_widths):
        bit_df = plot_df[plot_df["bit_width"] == bit_width]
        for label, subset in bit_df.groupby("label", observed=True):
            subset = subset.copy()
            subset["margin_bucket"] = subset["margin_bucket"].astype(str)
            subset = subset.set_index("margin_bucket").reindex(buckets)
            ax.plot(buckets, subset[metric], marker="o", label=label)
        ax.set_title(f"{bit_width}-bit")
        ax.set_xlabel("Margin bucket")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_overall_plot(summary: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    overall = summary.groupby(["quantizer", "bit_width", "tq_sketch_dim"], dropna=False, observed=True).agg(
        flip_rate=("flip_rate", "mean"),
        attention_kl_median=("attention_kl_median", "mean"),
        output_mse_mean=("output_mse_mean", "mean"),
    ).reset_index()
    overall["label"] = overall.apply(variant_label, axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, (metric, ylabel) in zip(
        axes,
        [
            ("flip_rate", "Flip rate"),
            ("attention_kl_median", "Median KL"),
            ("output_mse_mean", "Output MSE"),
        ],
    ):
        for label, subset in overall.groupby("label", observed=True):
            subset = subset.sort_values("bit_width")
            ax.plot(subset["bit_width"].astype(str), subset[metric], marker="o", label=label)
        ax.set_xlabel("Bit width")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_predictor_plot(diagnostics: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    plot_df = diagnostics[
        (diagnostics["bit_width"].astype(str) == "all") & (diagnostics["predictor"] == "fragility_score")
    ].copy()
    if plot_df.empty:
        return
    plot_df["label"] = plot_df.apply(
        lambda row: f"faithful_{int(row['tq_sketch_dim'])}"
        if row["quantizer"] == "turboquant_faithful"
        else row["quantizer"],
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(plot_df))
    ax.bar([i - 0.18 for i in x], plot_df["auroc_top1_flip"], width=0.36, label="Top1 flip")
    ax.bar([i + 0.18 for i in x], plot_df["auroc_high_kl"], width=0.36, label="High KL")
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["label"], rotation=25, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("AUROC")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(summary: pd.DataFrame, diagnostics: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    overall = summary.groupby(["quantizer", "bit_width", "tq_sketch_dim"], dropna=False, observed=True).agg(
        flip_rate=("flip_rate", "mean"),
        median_kl=("attention_kl_median", "mean"),
        p90_kl=("attention_kl_p90", "mean"),
        output_mse=("output_mse_mean", "mean"),
        k_quant_mse=("k_quant_mse_mean", "mean"),
        v_quant_mse=("v_quant_mse_mean", "mean"),
        topk_overlap=("topk_overlap_mean", "mean"),
        q1_q5_flip_gap=("q1_q5_flip_gap", "mean"),
    ).reset_index()
    overall["label"] = overall.apply(variant_label, axis=1)
    best_faithful = (
        overall[overall["quantizer"] == "turboquant_faithful"]
        .sort_values(["bit_width", "flip_rate"])
        .groupby("bit_width", observed=True)
        .head(1)
    )
    frag = diagnostics[
        (diagnostics["bit_width"].astype(str) == "all") & (diagnostics["predictor"] == "fragility_score")
    ].copy()

    lines = [
        f"# TurboQuant Faithful {str(summary['quantization_mode'].iloc[0]).upper()} Attention Report",
        "",
        "This experiment evaluates reference-aligned TurboQuant faithful in real attention. In `k_only`, values remain full precision. In `kv`, K uses quantized/direct scores and V is reconstructed before the attention output.",
        "",
        "## Main Answers",
        "",
        "- Does faithful TurboQuant improve real attention routing over rotated_uniform? Inspect the overall metrics below; lower flip/KL/output MSE is better.",
        "- Does faithful beat or approach turboquant_like? The best faithful sketch dim per bit width is listed below.",
        "- Does low-margin fragility persist? Yes if q1-q5 flip gaps remain positive.",
        "- Does fragility_score remain predictive? See AUROC values below.",
        "- Proceed to kv mode only if K-only faithful improves routing without unstable KL spikes.",
        "",
        "## Best Faithful Sketch Dim By Bit Width",
        "",
    ]
    for _, row in best_faithful.iterrows():
        lines.append(
            f"- {int(row['bit_width'])}-bit `{row['label']}`: flip={row['flip_rate']:.4f}, "
            f"median_KL={row['median_kl']:.6g}, p90_KL={row['p90_kl']:.6g}, "
            f"topk={row['topk_overlap']:.4f}, output_MSE={row['output_mse']:.6g}, "
            f"K_MSE={row['k_quant_mse']:.6g}, V_MSE={row['v_quant_mse']:.6g}, "
            f"q1-q5 flip gap={row['q1_q5_flip_gap']:.4f}."
        )
    lines.extend(["", "## Overall Metrics", ""])
    for _, row in overall.sort_values(["bit_width", "label"]).iterrows():
        lines.append(
            f"- {int(row['bit_width'])}-bit `{row['label']}`: flip={row['flip_rate']:.4f}, "
            f"median_KL={row['median_kl']:.6g}, p90_KL={row['p90_kl']:.6g}, "
            f"topk={row['topk_overlap']:.4f}, output_MSE={row['output_mse']:.6g}, "
            f"K_MSE={row['k_quant_mse']:.6g}, V_MSE={row['v_quant_mse']:.6g}, "
            f"q1-q5 flip gap={row['q1_q5_flip_gap']:.4f}."
        )
    lines.extend(["", "## Fragility Predictor", ""])
    for _, row in frag.iterrows():
        label = f"faithful_{int(row['tq_sketch_dim'])}" if row["quantizer"] == "turboquant_faithful" else row["quantizer"]
        lines.append(
            f"- `{label}` fragility_score: top1_AUROC={row['auroc_top1_flip']:.4f}, "
            f"high_KL_AUROC={row['auroc_high_kl']:.4f}."
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = ensure_dir(args.data_dir)
    figure_dir = ensure_dir(args.figure_dir or Path(f"outputs/figures/turboquant_faithful_attention_{args.quantization_mode}"))
    report_dir = ensure_dir(args.report_dir)

    events = run_attention(args)
    summary = summarize_with_effects(summarize(events))
    diagnostics = predictor_by_quantizer(events)

    summary_path = data_dir / f"turboquant_faithful_attention_{args.quantization_mode}_summary.csv"
    diag_path = data_dir / f"turboquant_faithful_attention_{args.quantization_mode}_predictor_diagnostics.csv"
    summary.to_csv(summary_path, index=False)
    diagnostics.to_csv(diag_path, index=False)

    save_bucket_plot(summary, "flip_rate", "Flip rate", figure_dir / "flip_rate_vs_margin_bucket_by_quantizer.png")
    save_bucket_plot(
        summary,
        "attention_kl_median",
        "Median attention KL",
        figure_dir / "median_attention_kl_vs_margin_bucket_by_quantizer.png",
    )
    save_bucket_plot(
        summary,
        "attention_kl_p90",
        "p90 attention KL",
        figure_dir / "p90_attention_kl_vs_margin_bucket_by_quantizer.png",
    )
    save_bucket_plot(summary, "topk_overlap_mean", "Top-k overlap", figure_dir / "topk_overlap_vs_margin_bucket_by_quantizer.png")
    save_bucket_plot(summary, "output_mse_mean", "Output MSE", figure_dir / "output_mse_vs_margin_bucket_by_quantizer.png")
    save_overall_plot(summary, figure_dir / "overall_metrics_by_quantizer_bitwidth_sketchdim.png")
    save_predictor_plot(diagnostics, figure_dir / "predictor_auroc_by_quantizer.png")
    report_path = report_dir / f"turboquant_faithful_attention_{args.quantization_mode}_report.md"
    write_report(summary, diagnostics, report_path)

    print(summary.to_string(index=False))
    print(f"Wrote summary to {summary_path}")
    print(f"Wrote predictor diagnostics to {diag_path}")
    print(f"Wrote figures to {figure_dir}")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
