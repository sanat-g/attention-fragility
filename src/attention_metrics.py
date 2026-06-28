from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def causal_logits(q: torch.Tensor, k: torch.Tensor, query_pos: int) -> torch.Tensor:
    """Return causal attention logits for one query position.

    q: [batch, heads, seq, head_dim]
    k: [batch, heads, seq, head_dim]
    output: [batch, heads, query_pos + 1], containing only valid causal keys 0..query_pos.
    """
    head_dim = q.shape[-1]
    return torch.einsum("bhd,bhsd->bhs", q[:, :, query_pos], k[:, :, : query_pos + 1]) / math.sqrt(head_dim)


def attention_output(probs: torch.Tensor, v: torch.Tensor, query_pos: int) -> torch.Tensor:
    """Compute attention output for one query position.

    probs: [batch, heads, query_pos + 1]
    v: [batch, heads, seq, head_dim]
    output: [batch, heads, head_dim]
    """
    return torch.einsum("bhs,bhsd->bhd", probs, v[:, :, : query_pos + 1])


def topk_overlap(a: torch.Tensor, b: torch.Tensor, k: int) -> torch.Tensor:
    """Fractional overlap between top-k index sets along the last dimension."""
    actual_k = min(k, a.shape[-1])
    a_idx = torch.topk(a, k=actual_k, dim=-1).indices
    b_idx = torch.topk(b, k=actual_k, dim=-1).indices
    matches = (a_idx.unsqueeze(-1) == b_idx.unsqueeze(-2)).any(dim=-1).float()
    return matches.mean(dim=-1)


def compute_attention_event_rows(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_quantized: torch.Tensor,
    v_quantized: torch.Tensor,
    k_mse: torch.Tensor,
    v_mse: torch.Tensor,
    *,
    prompt_id: int,
    prompt_category: str = "unknown",
    layer: int,
    bits: int,
    top_k: int,
    quantization_mode: str = "kv",
    quantizer: str = "fake_uniform",
    tq_alpha: float | None = None,
    tq_sketch_dim: int | None = None,
    tq_seed: int | None = None,
) -> list[dict[str, float | int]]:
    """Compute row-level metrics for one layer and bit width.

    One row corresponds to prompt/layer/head/query_position/bit_width.
    Batch is expected to be 1 for the current scripts, but the loop supports
    larger batches.
    """
    rows: list[dict[str, float | int]] = []
    batch_size, n_heads, seq_len, _ = q.shape
    # Start at t=1 so every event has at least two valid causal keys.
    for t in range(1, seq_len):
        logits = causal_logits(q, k, t)
        q_logits = causal_logits(q, k_quantized, t)
        probs = F.softmax(logits, dim=-1)
        q_probs = F.softmax(q_logits, dim=-1)
        full_out = attention_output(probs, v, t)
        quant_out = attention_output(q_probs, v_quantized, t)

        top2 = torch.topk(logits, k=2, dim=-1)
        margin = top2.values[:, :, 0] - top2.values[:, :, 1]
        top1 = top2.indices[:, :, 0]
        q_top1 = torch.argmax(q_logits, dim=-1)
        # KL(full || quantized): full-precision attention is the reference distribution.
        kl = torch.sum(probs * (probs.clamp_min(1e-12).log() - q_probs.clamp_min(1e-12).log()), dim=-1)
        overlap = topk_overlap(logits, q_logits, top_k)
        out_mse = torch.mean((full_out - quant_out) ** 2, dim=-1)
        entropy = -torch.sum(probs * probs.clamp_min(1e-12).log(), dim=-1)
        max_prob = torch.max(probs, dim=-1).values
        q_norm = torch.linalg.vector_norm(q[:, :, t], dim=-1)
        head_dim_value = q.shape[-1]
        tq_noise_proxy_l2 = (q_norm / math.sqrt(head_dim_value)) * (2.0 ** (-bits))
        tq_noise_proxy_var = (q_norm / math.sqrt(head_dim_value)) * (4.0 ** (-bits / 2.0))
        logit_noise = q_logits - logits
        logit_noise_std = torch.std(logit_noise, dim=-1, unbiased=False)
        logit_noise_mean_abs = torch.mean(torch.abs(logit_noise), dim=-1)
        inverse_margin = 1.0 / (margin + 1e-8)
        fragility = logit_noise_std / (margin + 1e-8)
        fragility_abs = logit_noise_mean_abs / (margin + 1e-8)
        tq_fragility_l2 = tq_noise_proxy_l2 / (margin + 1e-8)
        tq_fragility_var = tq_noise_proxy_var / (margin + 1e-8)

        # Aggregate K/V quantization error over keys visible to this query.
        visible_k_mse = k_mse[:, :, : t + 1].mean(dim=-1)
        visible_v_mse = v_mse[:, :, : t + 1].mean(dim=-1)
        top1_flip = top1 != q_top1

        # Move compact [batch, heads] metric tensors to CPU once per query.
        # Calling .cpu() per scalar is extremely slow on MPS/CUDA because it
        # forces a device synchronization for every field of every row.
        cpu_metrics = {
            "attention_margin": margin.detach().cpu().numpy(),
            "attention_kl": kl.detach().cpu().numpy(),
            "top1_flip": top1_flip.detach().cpu().numpy().astype(np.int64),
            "topk_overlap": overlap.detach().cpu().numpy(),
            "attention_output_mse": out_mse.detach().cpu().numpy(),
            "k_quant_mse": visible_k_mse.detach().cpu().numpy(),
            "v_quant_mse": visible_v_mse.detach().cpu().numpy(),
            "full_attention_entropy": entropy.detach().cpu().numpy(),
            "max_attention_prob": max_prob.detach().cpu().numpy(),
            "q_norm": q_norm.detach().cpu().numpy(),
            "tq_noise_proxy_l2": tq_noise_proxy_l2.detach().cpu().numpy(),
            "tq_noise_proxy_var": tq_noise_proxy_var.detach().cpu().numpy(),
            "observed_logit_noise_std": logit_noise_std.detach().cpu().numpy(),
            "observed_logit_noise_mean_abs": logit_noise_mean_abs.detach().cpu().numpy(),
            "negative_attention_margin": (-margin).detach().cpu().numpy(),
            "inverse_margin": inverse_margin.detach().cpu().numpy(),
            "fragility_score": fragility.detach().cpu().numpy(),
            "fragility_score_abs": fragility_abs.detach().cpu().numpy(),
            "tq_fragility_l2": tq_fragility_l2.detach().cpu().numpy(),
            "tq_fragility_var": tq_fragility_var.detach().cpu().numpy(),
        }

        for b in range(batch_size):
            for h in range(n_heads):
                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "prompt_category": prompt_category,
                        "layer": layer,
                        "head": h,
                        "query_position": t,
                        "valid_key_count": t + 1,
                        "bit_width": bits,
                        "quantization_mode": quantization_mode,
                        "quantizer": quantizer,
                        "tq_alpha": tq_alpha,
                        "tq_sketch_dim": tq_sketch_dim,
                        "tq_seed": tq_seed,
                        "head_dim": head_dim_value,
                        "attention_margin": float(cpu_metrics["attention_margin"][b, h]),
                        "attention_kl": float(cpu_metrics["attention_kl"][b, h]),
                        "top1_flip": int(cpu_metrics["top1_flip"][b, h]),
                        "topk_overlap": float(cpu_metrics["topk_overlap"][b, h]),
                        "attention_output_mse": float(cpu_metrics["attention_output_mse"][b, h]),
                        "k_quant_mse": float(cpu_metrics["k_quant_mse"][b, h]),
                        "v_quant_mse": float(cpu_metrics["v_quant_mse"][b, h]),
                        "full_attention_entropy": float(cpu_metrics["full_attention_entropy"][b, h]),
                        "max_attention_prob": float(cpu_metrics["max_attention_prob"][b, h]),
                        "q_norm": float(cpu_metrics["q_norm"][b, h]),
                        "tq_noise_proxy_l2": float(cpu_metrics["tq_noise_proxy_l2"][b, h]),
                        "tq_noise_proxy_var": float(cpu_metrics["tq_noise_proxy_var"][b, h]),
                        "observed_logit_noise_std": float(cpu_metrics["observed_logit_noise_std"][b, h]),
                        "observed_logit_noise_mean_abs": float(
                            cpu_metrics["observed_logit_noise_mean_abs"][b, h]
                        ),
                        "negative_attention_margin": float(cpu_metrics["negative_attention_margin"][b, h]),
                        "inverse_margin": float(cpu_metrics["inverse_margin"][b, h]),
                        "fragility_score": float(cpu_metrics["fragility_score"][b, h]),
                        "fragility_score_abs": float(cpu_metrics["fragility_score_abs"][b, h]),
                        "tq_fragility_l2": float(cpu_metrics["tq_fragility_l2"][b, h]),
                        "tq_fragility_var": float(cpu_metrics["tq_fragility_var"][b, h]),
                    }
                )
    return rows


def add_margin_buckets(df: pd.DataFrame, n_quantiles: int) -> pd.DataFrame:
    """Bucket unique full-precision events by attention-margin quantile."""
    event_cols = ["prompt_id", "layer", "head", "query_position", "attention_margin"]
    base = df[event_cols].drop_duplicates().copy()
    labels = [f"q{i + 1}" for i in range(n_quantiles)]
    base["margin_bucket"] = pd.qcut(
        base["attention_margin"].rank(method="first"),
        q=n_quantiles,
        labels=labels,
    )
    return df.merge(base, on=event_cols, how="left")


def aggregate_by_bucket(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["bit_width", "margin_bucket"], observed=True)
    return grouped.agg(
        n=("attention_kl", "size"),
        margin_mean=("attention_margin", "mean"),
        attention_kl_mean=("attention_kl", "mean"),
        attention_kl_sem=("attention_kl", "sem"),
        attention_kl_median=("attention_kl", "median"),
        flip_rate=("top1_flip", "mean"),
        flip_rate_sem=("top1_flip", "sem"),
        topk_overlap_mean=("topk_overlap", "mean"),
        topk_overlap_sem=("topk_overlap", "sem"),
        attention_output_mse_mean=("attention_output_mse", "mean"),
        attention_output_mse_sem=("attention_output_mse", "sem"),
        k_quant_mse_mean=("k_quant_mse", "mean"),
        v_quant_mse_mean=("v_quant_mse", "mean"),
    ).reset_index()


def aggregate_robust_by_bucket(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["bit_width", "margin_bucket"], observed=True)
    return grouped.agg(
        sample_count=("attention_kl", "size"),
        margin_mean=("attention_margin", "mean"),
        attention_kl_mean=("attention_kl", "mean"),
        attention_kl_median=("attention_kl", "median"),
        attention_kl_p75=("attention_kl", lambda x: x.quantile(0.75)),
        attention_kl_p90=("attention_kl", lambda x: x.quantile(0.90)),
        attention_kl_p95=("attention_kl", lambda x: x.quantile(0.95)),
        attention_kl_p99=("attention_kl", lambda x: x.quantile(0.99)),
        flip_rate=("top1_flip", "mean"),
        topk_overlap_mean=("topk_overlap", "mean"),
        output_mse_mean=("attention_output_mse", "mean"),
    ).reset_index()


def clean_real_events(df: pd.DataFrame) -> pd.DataFrame:
    """Filter row-level results to valid real quantization events.

    Real fake-uniform KV quantization uses positive bit widths. Synthetic/debug
    rows may use bit_width=0 and should not enter real summaries or plots.
    Query position 0 is excluded because it has only one valid causal key, so a
    top-2 attention margin is undefined.
    """
    clean = df.copy()
    clean = clean[clean["bit_width"] > 0]
    clean = clean[clean["query_position"] >= 1]
    if "valid_key_count" in clean.columns:
        clean = clean[clean["valid_key_count"] >= 2]
        bad_counts = clean["valid_key_count"] != clean["query_position"] + 1
        if bad_counts.any():
            raise ValueError("Found rows where valid_key_count != query_position + 1.")
    if clean.empty:
        raise ValueError("No valid real quantization rows remain after cleanup.")
    return clean


def aggregate_mode_comparison(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    if "quantization_mode" not in working.columns:
        working["quantization_mode"] = "kv"
    grouped = working.groupby(["quantization_mode", "bit_width", "margin_bucket"], observed=True)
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


def aggregate_quantizer_comparison(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    if "quantizer" not in working.columns:
        working["quantizer"] = "fake_uniform"
    grouped = working.groupby(["quantizer", "bit_width", "margin_bucket"], observed=True)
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


def sample_counts_by_bit_and_bucket(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["bit_width", "margin_bucket"], observed=True)
        .size()
        .rename("n_rows")
        .reset_index()
    )


def margin_bucket_counts(df: pd.DataFrame) -> pd.DataFrame:
    event_cols = ["prompt_id", "layer", "head", "query_position", "margin_bucket"]
    return (
        df[event_cols]
        .drop_duplicates()
        .groupby("margin_bucket", observed=True)
        .size()
        .rename("n_events")
        .reset_index()
    )


def aggregate_layer_head(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["layer", "head", "bit_width", "margin_bucket"], observed=True)
    return grouped.agg(
        n=("attention_kl", "size"),
        attention_kl_mean=("attention_kl", "mean"),
        flip_rate=("top1_flip", "mean"),
        topk_overlap_mean=("topk_overlap", "mean"),
        attention_output_mse_mean=("attention_output_mse", "mean"),
        margin_mean=("attention_margin", "mean"),
    ).reset_index()


def margin_effect_strength(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in summary.groupby(["bit_width"], observed=True):
        by_bucket = group.set_index(group["margin_bucket"].astype(str))
        if "q1" not in by_bucket.index or "q5" not in by_bucket.index:
            continue
        bit_width = keys[0] if isinstance(keys, tuple) else keys
        rows.append(
            {
                "bit_width": bit_width,
                "effect_flip": by_bucket.loc["q1", "flip_rate"] - by_bucket.loc["q5", "flip_rate"],
                "effect_kl": by_bucket.loc["q1", "attention_kl_mean"] - by_bucket.loc["q5", "attention_kl_mean"],
            }
        )
    return pd.DataFrame(rows)


def layer_head_effect_strength(layer_head_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (layer, head, bit_width), group in layer_head_summary.groupby(["layer", "head", "bit_width"], observed=True):
        by_bucket = group.set_index(group["margin_bucket"].astype(str))
        if "q1" not in by_bucket.index or "q5" not in by_bucket.index:
            continue
        rows.append(
            {
                "layer": layer,
                "head": head,
                "bit_width": bit_width,
                "effect_flip": by_bucket.loc["q1", "flip_rate"] - by_bucket.loc["q5", "flip_rate"],
                "effect_kl": by_bucket.loc["q1", "attention_kl_mean"] - by_bucket.loc["q5", "attention_kl_mean"],
            }
        )
    return pd.DataFrame(rows)


def _auroc(scores: pd.Series, labels: pd.Series) -> float:
    valid = scores.notna() & labels.notna()
    scores = scores[valid]
    labels = labels[valid].astype(int)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = scores.rank(method="average")
    pos_rank_sum = ranks[labels == 1].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _average_precision(scores: pd.Series, labels: pd.Series) -> float:
    valid = scores.notna() & labels.notna()
    scores = scores[valid]
    labels = labels[valid].astype(int)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    order = scores.sort_values(ascending=False).index
    sorted_labels = labels.loc[order].to_numpy()
    true_positives = np.cumsum(sorted_labels)
    ranks = np.arange(1, len(sorted_labels) + 1)
    precision_at_k = true_positives / ranks
    return float((precision_at_k * sorted_labels).sum() / n_pos)


def _spearman(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 2:
        return float("nan")
    if x[valid].nunique() < 2 or y[valid].nunique() < 2:
        return float("nan")
    return float(x[valid].corr(y[valid], method="spearman"))


def add_predictor_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "attention_margin" in out.columns:
        out["negative_attention_margin"] = -out["attention_margin"]
        out["inverse_margin"] = 1.0 / (out["attention_margin"] + 1e-8)
    if "observed_logit_noise_std" in out.columns and "attention_margin" in out.columns:
        out["fragility_score"] = out["observed_logit_noise_std"] / (out["attention_margin"] + 1e-8)
    if "observed_logit_noise_mean_abs" in out.columns and "attention_margin" in out.columns:
        out["fragility_score_abs"] = out["observed_logit_noise_mean_abs"] / (out["attention_margin"] + 1e-8)
    return out


def predictor_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    working = add_predictor_columns(df)
    predictors = [
        "attention_margin",
        "negative_attention_margin",
        "inverse_margin",
        "fragility_score",
        "fragility_score_abs",
        "k_quant_mse",
        "v_quant_mse",
        "full_attention_entropy",
        "max_attention_prob",
        "bit_width",
        "query_position",
        "tq_noise_proxy_l2",
        "tq_noise_proxy_var",
        "tq_fragility_l2",
        "tq_fragility_var",
    ]
    predictors = [predictor for predictor in predictors if predictor in working.columns]
    working["high_KL_failure"] = working.groupby("bit_width", observed=True)["attention_kl"].transform(
        lambda x: x >= x.quantile(0.90)
    )
    rows = []
    for predictor in predictors:
        for bit_width, group in working.groupby("bit_width", observed=True):
            rows.append(
                {
                    "predictor": predictor,
                    "bit_width": bit_width,
                    "n": int(group[predictor].notna().sum()),
                    "auroc_high_kl": _auroc(group[predictor], group["high_KL_failure"]),
                    "auroc_top1_flip": _auroc(group[predictor], group["top1_flip"]),
                    "average_precision_high_kl": _average_precision(group[predictor], group["high_KL_failure"]),
                    "average_precision_top1_flip": _average_precision(group[predictor], group["top1_flip"]),
                    "spearman_attention_kl": _spearman(group[predictor], group["attention_kl"]),
                    "spearman_top1_flip": _spearman(group[predictor], group["top1_flip"]),
                    "high_kl_failure_rate": float(group["high_KL_failure"].mean()),
                    "top1_flip_rate": float(group["top1_flip"].mean()),
                }
            )
        rows.append(
            {
                "predictor": predictor,
                "bit_width": "all",
                "n": int(working[predictor].notna().sum()),
                "auroc_high_kl": _auroc(working[predictor], working["high_KL_failure"]),
                "auroc_top1_flip": _auroc(working[predictor], working["top1_flip"]),
                "average_precision_high_kl": _average_precision(working[predictor], working["high_KL_failure"]),
                "average_precision_top1_flip": _average_precision(working[predictor], working["top1_flip"]),
                "spearman_attention_kl": _spearman(working[predictor], working["attention_kl"]),
                "spearman_top1_flip": _spearman(working[predictor], working["top1_flip"]),
                "high_kl_failure_rate": float(working["high_KL_failure"].mean()),
                "top1_flip_rate": float(working["top1_flip"].mean()),
            }
        )
    return pd.DataFrame(rows)
