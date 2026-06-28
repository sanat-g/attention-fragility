# Attention Fragility under TurboQuant-Style KV Compression

This repo is a research artifact about a simple question:

> If a KV-cache quantizer preserves inner products well on average, when does attention still fail?

The main idea is that attention is a ranking problem. A quantized key can have low average error and still change the top attention target when the top two scores are close. We study that failure mode for TurboQuant-style KV compression, then test a selective fallback rule based on a noise-over-margin score.

The core idea is:

```text
attention_margin = top1_logit - top2_logit
estimated_fragility = estimated_noise / quantized_margin
```

When estimated fragility is high, the quantized attention decision is risky. The experiments simulate correcting only those risky events.

## What is in here

```text
src/                 core quantization, attention metrics, model helpers
scripts/             experiment runners
configs/             model config
prompts/             validation prompts
outputs/final/data/  final CSV outputs
outputs/final/figures/ final plots
paper_figures/       cleaned-up figures for writing/slides
```

## Main experiments

The final artifact uses:

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- Real prompt count: `50`
- Synthetic trials: `1000`
- Bit widths: `2, 3, 4, 8`
- Main TurboQuant-style setting: `turboquant_faithful`, direct scoring, `sketch_dim=1024`
- Seed: `0`

The final suite covers:

- Synthetic Q/K inner-product ranking
- Real KV attention with `rotated_uniform`, `turboquant_like`, and `turboquant_faithful`
- Fixed-threshold fragility gating
- Threshold stability across two calibration/validation splits
- Sketch dimension cost-quality comparison

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the final suite

```bash
bash scripts/run_final_suite.sh
```

Or directly:

```bash
python3 scripts/final_suite.py \
  --config configs/qwen_0_5b.yaml \
  --prompt_file prompts/validation_prompts.txt \
  --max_prompts 50 \
  --seed 0 \
  --caffeinate
```

The suite writes results into `outputs/final/`.

## Important files

```text
outputs/final/data/kv_attention_summary.csv
outputs/final/data/kv_attention_predictor_diagnostics.csv
outputs/final/data/fixed_threshold_gating_summary.csv
outputs/final/data/fixed_threshold_gating_thresholds.csv
outputs/final/data/fixed_threshold_stability_summary.csv
outputs/final/data/sketchdim_cost_quality.csv
outputs/final/data/synthetic_inner_product_summary.csv
```

The larger event-level gating file is compressed as:

```text
outputs/final/data/fixed_threshold_gating_validation.csv.gz
```

## Key terms

- `top1_flip_rate`: how often quantization changes the top attention key.
- `attention_kl`: how much the quantized attention distribution differs from full precision.
- `topk_overlap`: overlap between full-precision and quantized top-k keys.
- `output_mse`: MSE of the attention output.
- `estimated_fragility`: deployable risk score using estimated QJL noise divided by quantized margin.

## What this repo does not claim

This repo is not a production TurboQuant implementation, and it does not include a fused Triton or CUDA kernel. The fallback experiments are Python-level simulations. The final results use Qwen2.5-0.5B on 50 validation prompts, so they should be read as a focused research artifact rather than a broad benchmark across models.

The main takeaway is narrower. Even when TurboQuant-style compression preserves inner products well overall, a small number of attention events remain fragile because their score margins are small. These fragile cases are identified much better by a noise-over-margin score than by the margin alone.
