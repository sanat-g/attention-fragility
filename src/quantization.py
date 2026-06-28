from __future__ import annotations

import torch


def fake_quantize_symmetric(x: torch.Tensor, bits: int, dim: int = -1) -> torch.Tensor:
    """Symmetric uniform fake quantization.

    For Q/K/V tensors shaped [batch, heads, seq, head_dim], dim=-1 gives one
    scale per vector over the head dimension.
    """
    if bits < 2:
        raise ValueError("bits must be >= 2")
    qmax = (2 ** (bits - 1)) - 1
    scale = x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    return q * scale


def quantization_mse(x: torch.Tensor, xq: torch.Tensor, reduce_dim: int = -1) -> torch.Tensor:
    """Mean squared quantization error per vector."""
    return torch.mean((x - xq) ** 2, dim=reduce_dim)

