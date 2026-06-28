from __future__ import annotations

import torch


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Match Qwen grouped-query attention K/V heads to query heads.

    input/output shape convention: [batch, kv_heads, seq, head_dim]
    """
    if n_rep == 1:
        return hidden_states
    batch, kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, kv_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, kv_heads * n_rep, seq_len, head_dim)


class CausalLMQKVExtractor:
    """Extract per-layer Q/K/V tensors from Qwen2/Llama-style decoder models.

    Returned tensors use shape [batch, query_heads, seq, head_dim]. K/V are
    repeated when the model uses grouped-query attention, so metric code can
    compare Q @ K.T head by head.
    """

    def __init__(self, model):
        self.model = model
        self.config = model.config
        if not hasattr(model, "model") or not hasattr(model.model, "layers"):
            raise TypeError("Expected a decoder-only model with model.layers.")
        self.model_type = getattr(self.config, "model_type", "")

    @torch.no_grad()
    def hidden_states(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
        outputs = self.model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
        return outputs.hidden_states

    @torch.no_grad()
    def qkv_for_layer(
        self,
        hidden_states: tuple[torch.Tensor, ...],
        layer_idx: int,
        position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.model.model.layers[layer_idx]
        attn = layer.self_attn
        x = layer.input_layernorm(hidden_states[layer_idx])
        batch_size, seq_len, _ = x.shape
        head_dim = getattr(attn, "head_dim", self.config.hidden_size // self.config.num_attention_heads)
        num_heads = self.config.num_attention_heads
        num_kv_heads = getattr(self.config, "num_key_value_heads", num_heads)

        q = attn.q_proj(x).view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        k = attn.k_proj(x).view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        v = attn.v_proj(x).view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)

        cos, sin = self.model.model.rotary_emb(x, position_ids)
        apply_rotary_pos_emb = self._apply_rotary_pos_emb()
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        n_rep = num_heads // num_kv_heads
        k = repeat_kv(k, n_rep)
        v = repeat_kv(v, n_rep)
        return q.contiguous(), k.contiguous(), v.contiguous()

    def _apply_rotary_pos_emb(self):
        if self.model_type in {"qwen2", "qwen2_moe"}:
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

            return apply_rotary_pos_emb
        if self.model_type in {"llama", "mistral", "gemma", "gemma2"}:
            try:
                from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

                return apply_rotary_pos_emb
            except Exception:
                pass
        # SmolLM2 uses a Llama-style architecture in current Transformers builds.
        try:
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

            return apply_rotary_pos_emb
        except Exception as exc:
            raise TypeError(f"No RoPE adapter found for model_type={self.model_type!r}") from exc

    def n_layers(self) -> int:
        return len(self.model.model.layers)


QwenQKVExtractor = CausalLMQKVExtractor
