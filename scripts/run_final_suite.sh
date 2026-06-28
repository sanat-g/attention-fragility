#!/usr/bin/env bash
set -euo pipefail

python3 scripts/final_suite.py \
  --config configs/qwen_0_5b.yaml \
  --prompt_file prompts/validation_prompts.txt \
  --max_prompts 50 \
  --seed 0 \
  --caffeinate
