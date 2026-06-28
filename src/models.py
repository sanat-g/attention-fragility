from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_causal_lm(model_name: str, device: torch.device, fallback_model_name: str | None = None):
    """Load a Hugging Face causal LM and tokenizer."""
    last_error: Exception | None = None
    for name in [model_name, fallback_model_name]:
        if not name:
            continue
        try:
            tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, trust_remote_code=True)
            model.to(device)
            model.eval()
            return model, tokenizer, name
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not load model {model_name!r}") from last_error


def tokenize_prompt(tokenizer, prompt: str, max_length: int, device: torch.device) -> torch.Tensor:
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    return encoded["input_ids"].to(device)

