from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import torch

from src.attention_metrics import (
    add_margin_buckets,
    aggregate_by_bucket,
    aggregate_layer_head,
    compute_attention_event_rows,
    layer_head_effect_strength,
    margin_bucket_counts,
    margin_effect_strength,
    predictor_diagnostics,
)
from src.hooks import QwenQKVExtractor
from src.models import load_causal_lm, tokenize_prompt
from src.quantization import fake_quantize_symmetric, quantization_mse
from src.turboquant import rotated_uniform_quantize, turboquant_like_quantize


def load_prompt_file(path: str | Path) -> list[str]:
    prompts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            prompts.append(stripped)
    return prompts


def load_prompt_metadata(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def default_metadata_path(prompt_file: str | Path | None) -> Path | None:
    if prompt_file is None:
        return None
    candidate = Path(prompt_file).with_name(Path(prompt_file).stem + "_metadata.csv")
    return candidate if candidate.exists() else None


@torch.no_grad()
def run_real_qkv_experiment(
    config: dict,
    device: torch.device,
    prompt_file: str | Path | None = None,
    quantization_mode: str = "kv",
    quantizer: str = "fake_uniform",
    rotation_seed: int = 0,
    tq_alpha: float = 0.5,
    tq_sketch_dim: int | None = None,
    tq_seed: int = 0,
) -> dict[str, pd.DataFrame]:
    if quantization_mode not in {"k_only", "v_only", "kv"}:
        raise ValueError("quantization_mode must be one of: k_only, v_only, kv")
    if quantizer not in {"fake_uniform", "rotated_uniform", "turboquant_like"}:
        raise ValueError("quantizer must be one of: fake_uniform, rotated_uniform, turboquant_like")
    model, tokenizer, loaded_name = load_causal_lm(
        config["model_name"],
        device,
        fallback_model_name=config.get("fallback_model_name"),
    )
    print(f"Loaded {loaded_name} on {device}")
    extractor = QwenQKVExtractor(model)
    bits_values = list(config["bits"])
    prompts = load_prompt_file(prompt_file) if prompt_file else list(config["prompts"])
    metadata_path = default_metadata_path(prompt_file)
    if metadata_path is not None:
        metadata = load_prompt_metadata(metadata_path).set_index("prompt_id")
    else:
        metadata = pd.DataFrame()
    rows: list[dict[str, float | int]] = []

    total_prompts = len(prompts)
    for prompt_id, prompt in enumerate(prompts):
        prompt_start = time.time()
        input_ids = tokenize_prompt(tokenizer, prompt, int(config["max_length"]), device)
        if input_ids.shape[1] < 3:
            print(f"Skipping prompt {prompt_id}: need at least 3 tokens.")
            continue
        prompt_category = "unknown"
        if not metadata.empty and prompt_id in metadata.index and "prompt_category" in metadata.columns:
            prompt_category = str(metadata.loc[prompt_id, "prompt_category"])
        print(
            f"Prompt {prompt_id + 1}/{total_prompts}: {input_ids.shape[1]} tokens, "
            f"{extractor.n_layers()} layers",
            flush=True,
        )
        position_ids = torch.arange(input_ids.shape[1], device=device).unsqueeze(0)
        hidden_states = extractor.hidden_states(input_ids)

        for layer_idx in range(extractor.n_layers()):
            if layer_idx == 0 or (layer_idx + 1) % 6 == 0 or layer_idx + 1 == extractor.n_layers():
                print(f"  layer {layer_idx + 1}/{extractor.n_layers()}", flush=True)
            q, k, v = extractor.qkv_for_layer(hidden_states, layer_idx, position_ids)
            q = q.float()
            k = k.float()
            v = v.float()
            for bits in bits_values:
                effective_tq_sketch_dim = None
                if quantizer == "turboquant_like":
                    effective_tq_sketch_dim = tq_sketch_dim or k.shape[-1]
                    raw_kq, k_meta = turboquant_like_quantize(
                        k,
                        bits,
                        seed=tq_seed + layer_idx,
                        sketch_dim=tq_sketch_dim,
                        alpha=tq_alpha,
                    )
                    raw_vq, v_meta = turboquant_like_quantize(
                        v,
                        bits,
                        seed=tq_seed + layer_idx,
                        sketch_dim=tq_sketch_dim,
                        alpha=tq_alpha,
                    )
                    raw_k_mse = k_meta["quant_mse"]
                    raw_v_mse = v_meta["quant_mse"]
                elif quantizer == "rotated_uniform":
                    raw_kq, k_meta = rotated_uniform_quantize(k, bits, seed=rotation_seed + layer_idx)
                    raw_vq, v_meta = rotated_uniform_quantize(v, bits, seed=rotation_seed + layer_idx)
                    raw_k_mse = k_meta["quant_mse"]
                    raw_v_mse = v_meta["quant_mse"]
                else:
                    raw_kq = fake_quantize_symmetric(k, bits)
                    raw_vq = fake_quantize_symmetric(v, bits)
                    raw_k_mse = quantization_mse(k, raw_kq)
                    raw_v_mse = quantization_mse(v, raw_vq)
                if quantization_mode == "k_only":
                    kq = raw_kq
                    vq = v
                    k_mse = raw_k_mse
                    v_mse = torch.zeros_like(raw_v_mse)
                elif quantization_mode == "v_only":
                    kq = k
                    vq = raw_vq
                    k_mse = torch.zeros_like(raw_k_mse)
                    v_mse = raw_v_mse
                else:
                    kq = raw_kq
                    vq = raw_vq
                    k_mse = raw_k_mse
                    v_mse = raw_v_mse
                rows.extend(
                    compute_attention_event_rows(
                        q,
                        k,
                        v,
                        kq,
                        vq,
                        k_mse,
                        v_mse,
                        prompt_id=prompt_id,
                        prompt_category=prompt_category,
                        layer=layer_idx,
                        bits=bits,
                        top_k=int(config["top_k"]),
                        quantization_mode=quantization_mode,
                        quantizer=quantizer,
                        tq_alpha=tq_alpha if quantizer == "turboquant_like" else None,
                        tq_sketch_dim=effective_tq_sketch_dim,
                        tq_seed=tq_seed if quantizer == "turboquant_like" else None,
                    )
                )
        elapsed = time.time() - prompt_start
        print(f"Finished prompt {prompt_id + 1}/{total_prompts} in {elapsed:.1f}s", flush=True)

    df = add_margin_buckets(pd.DataFrame(rows), int(config["margin_quantiles"]))
    summary = aggregate_by_bucket(df)
    layer_head_summary = aggregate_layer_head(df)
    return {
        "events": df,
        "summary": summary,
        "margin_bucket_counts": margin_bucket_counts(df),
        "layer_head_summary": layer_head_summary,
        "margin_effect_strength": margin_effect_strength(summary),
        "layer_head_effect_strength": layer_head_effect_strength(layer_head_summary),
        "predictor_diagnostics": predictor_diagnostics(df),
    }
