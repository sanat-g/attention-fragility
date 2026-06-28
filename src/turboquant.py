from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch


_PUBLIC_CODEBOOK_DIR = Path(__file__).resolve().parent / "turboquant_codebooks"


class TurboQuantMSEState(NamedTuple):
    indices: torch.Tensor
    norms: torch.Tensor
    rotation: torch.Tensor | None
    centroids: torch.Tensor
    reconstructed: torch.Tensor
    bits: int
    scalar_mode: str


class TurboQuantProdState(NamedTuple):
    mse_state: TurboQuantMSEState
    signs: torch.Tensor
    residual_norms: torch.Tensor
    sign_matrix: torch.Tensor
    bit_width: int
    mse_bits: int
    scalar_mode: str


def make_random_orthogonal_matrix(
    dim: int,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    generator_device = torch.device(device).type
    if generator_device == "mps":
        generator_device = "cpu"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)
    gaussian = torch.randn(dim, dim, generator=generator, device=generator_device, dtype=torch.float32)
    q, r = torch.linalg.qr(gaussian)
    signs = torch.sign(torch.diag(r)).clamp(min=0) * 2 - 1
    q = q * signs.unsqueeze(0)
    return q.to(device=device, dtype=dtype)


def rotate(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return x @ r


def inverse_rotate(x_rot: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return x_rot @ r.T


def symmetric_uniform_quantize(
    x: torch.Tensor,
    bit_width: int,
    per_vector: bool = True,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | int | str]]:
    if bit_width < 2:
        raise ValueError("bit_width must be >= 2")
    qmax = 2 ** (bit_width - 1) - 1
    if per_vector:
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / qmax
    else:
        scale = x.abs().amax().clamp_min(eps) / qmax
    q = torch.round(x / scale).clamp(-qmax, qmax)
    x_hat = q * scale
    return x_hat, {
        "quantizer": "fake_uniform",
        "bit_width": bit_width,
        "scale": scale,
        "qmax": qmax,
        "quant_mse": torch.mean((x - x_hat) ** 2, dim=-1),
    }


def _standard_normal_pdf(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _standard_normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


@lru_cache(maxsize=16)
def _lloyd_max_standard_normal_codebook_cpu(bit_width: int, iterations: int = 100) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate Lloyd-Max scalar quantizer for N(0, 1).

    TurboQuant precomputes optimal scalar quantizers for the rotated-coordinate
    distribution. The paper does not provide codebook tables, so this research
    prototype solves a standard-normal Lloyd-Max problem numerically and uses it
    as a Gaussian approximation to the high-dimensional rotated-coordinate law.
    """
    if bit_width < 1:
        raise ValueError("bit_width must be >= 1")
    n_levels = 2**bit_width
    normal = torch.distributions.Normal(torch.tensor(0.0), torch.tensor(1.0))
    probs = (torch.arange(n_levels, dtype=torch.float64) + 0.5) / n_levels
    levels = normal.icdf(probs).to(torch.float64)

    for _ in range(iterations):
        finite_bounds = 0.5 * (levels[:-1] + levels[1:])
        bounds = torch.cat(
            [
                torch.tensor([-float("inf")], dtype=torch.float64),
                finite_bounds,
                torch.tensor([float("inf")], dtype=torch.float64),
            ]
        )
        lower = bounds[:-1]
        upper = bounds[1:]
        lower_cdf = torch.where(torch.isneginf(lower), torch.zeros_like(lower), _standard_normal_cdf(lower))
        upper_cdf = torch.where(torch.isposinf(upper), torch.ones_like(upper), _standard_normal_cdf(upper))
        lower_pdf = torch.where(torch.isinf(lower), torch.zeros_like(lower), _standard_normal_pdf(lower))
        upper_pdf = torch.where(torch.isinf(upper), torch.zeros_like(upper), _standard_normal_pdf(upper))
        mass = (upper_cdf - lower_cdf).clamp_min(1e-12)
        levels = (lower_pdf - upper_pdf) / mass

    finite_bounds = 0.5 * (levels[:-1] + levels[1:])
    return levels.to(torch.float32), finite_bounds.to(torch.float32)


def _lloyd_max_standard_normal_codebook(
    bit_width: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    levels, bounds = _lloyd_max_standard_normal_codebook_cpu(bit_width)
    return levels.to(device=device, dtype=dtype), bounds.to(device=device, dtype=dtype)


def _sphere_pdf_grid(dim: int, grid_size: int = 20001) -> tuple[torch.Tensor, torch.Tensor]:
    """Coordinate density grid for a random point on the unit sphere S^{d-1}."""
    if dim < 2:
        raise ValueError("dim must be >= 2")
    # Avoid exactly +/-1 where the density can be singular for dim=2.
    grid = torch.linspace(-1.0 + 1e-6, 1.0 - 1e-6, grid_size, dtype=torch.float64)
    if dim == 2:
        log_pdf = -0.5 * torch.log1p(-grid * grid)
    else:
        log_pdf = ((dim - 3.0) / 2.0) * torch.log1p(-grid * grid)
    pdf = torch.exp(log_pdf - torch.max(log_pdf))
    dx = grid[1] - grid[0]
    pdf = pdf / (pdf.sum() * dx)
    return grid, pdf


@lru_cache(maxsize=64)
def _sphere_lloyd_max_codebook_cpu(
    bit_width: int,
    dim: int,
    iterations: int = 100,
    grid_size: int = 20001,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate Lloyd-Max codebook for rotated unit-sphere coordinates.

    TurboQuant uses Lloyd-Max scalar quantizers for the coordinate distribution
    induced by random rotation. For a unit vector, each rotated coordinate has
    density proportional to (1 - z^2)^((d-3)/2) on [-1, 1].
    """
    if bit_width < 1:
        raise ValueError("bit_width must be >= 1")
    n_levels = 2**bit_width
    grid, pdf = _sphere_pdf_grid(dim, grid_size=grid_size)
    dx = grid[1] - grid[0]
    cdf = torch.cumsum(pdf, dim=0) * dx
    cdf = cdf.clamp(max=1.0)
    probs = (torch.arange(n_levels, dtype=torch.float64) + 0.5) / n_levels
    levels = grid[torch.searchsorted(cdf, probs).clamp(max=grid.numel() - 1)]

    for _ in range(iterations):
        bounds = 0.5 * (levels[:-1] + levels[1:])
        idx = torch.bucketize(grid, bounds)
        new_levels = []
        for i in range(n_levels):
            mask = idx == i
            if not bool(mask.any()):
                new_levels.append(levels[i])
                continue
            mass = (pdf[mask].sum() * dx).clamp_min(1e-18)
            mean = (grid[mask] * pdf[mask]).sum() * dx / mass
            new_levels.append(mean)
        new_levels = torch.stack(new_levels)
        if torch.max(torch.abs(new_levels - levels)) < 1e-10:
            levels = new_levels
            break
        levels = new_levels

    finite_bounds = 0.5 * (levels[:-1] + levels[1:])
    return levels.to(torch.float32), finite_bounds.to(torch.float32)


def _sphere_lloyd_max_codebook(
    bit_width: int,
    dim: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    public = _load_public_sphere_codebook(bit_width, dim, device, dtype)
    if public is not None:
        return public
    levels, bounds = _sphere_lloyd_max_codebook_cpu(bit_width, dim)
    return levels.to(device=device, dtype=dtype), bounds.to(device=device, dtype=dtype)


@lru_cache(maxsize=64)
def _load_public_sphere_codebook_cpu(bit_width: int, dim: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load exact public TurboQuant beta-sphere codebooks if vendored.

    Reference implementation inspected:
    0xSero/turboquant: turboquant/codebook.py and turboquant/codebooks/*.json
    """
    path = _PUBLIC_CODEBOOK_DIR / f"codebook_d{dim}_b{bit_width}.json"
    if not path.exists():
        return None
    with path.open("r") as f:
        codebook = json.load(f)
    centroids = torch.tensor(codebook["centroids"], dtype=torch.float32)
    boundaries = torch.tensor(codebook["boundaries"][1:-1], dtype=torch.float32)
    return centroids, boundaries


def _load_public_sphere_codebook(
    bit_width: int,
    dim: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    loaded = _load_public_sphere_codebook_cpu(bit_width, dim)
    if loaded is None:
        return None
    levels, bounds = loaded
    return levels.to(device=device, dtype=dtype), bounds.to(device=device, dtype=dtype)


def scalar_quantize(
    x: torch.Tensor,
    bit_width: int,
    mode: str = "uniform",
    eps: float = 1e-8,
    distribution_dim: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | int | str]]:
    """Scalar per-coordinate quantization with per-vector scale.

    `sphere_lloyd_max` approximates TurboQuant's rotated-coordinate scalar
    codebooks for unit vectors. `lloyd_max_approx` is an older standard-normal
    approximation kept for ablations.
    """
    if bit_width < 1:
        raise ValueError("bit_width must be >= 1")
    if mode == "uniform":
        if bit_width == 1:
            scale = x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)
            x_hat = torch.sign(x)
            x_hat = torch.where(x_hat == 0, torch.ones_like(x_hat), x_hat) * scale
            return x_hat, {
                "quantizer": "scalar_uniform",
                "bit_width": bit_width,
                "scale": scale,
                "levels": torch.tensor([-1.0, 1.0], device=x.device, dtype=x.dtype),
                "quant_mse": torch.mean((x - x_hat) ** 2, dim=-1),
            }
        n_levels = 2**bit_width
        levels = torch.linspace(-1.0, 1.0, n_levels, device=x.device, dtype=x.dtype)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
        x_norm = (x / scale).clamp(-1.0, 1.0)
        idx = torch.argmin(torch.abs(x_norm.unsqueeze(-1) - levels), dim=-1)
        x_hat = levels[idx] * scale
        return x_hat, {
            "quantizer": "scalar_uniform",
            "bit_width": bit_width,
            "scale": scale,
            "levels": levels,
            "quant_mse": torch.mean((x - x_hat) ** 2, dim=-1),
        }
    if mode == "lloyd_max_approx":
        levels, boundaries = _lloyd_max_standard_normal_codebook(bit_width, x.device, x.dtype)
        scale = torch.std(x, dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
        x_norm = x / scale
        idx = torch.bucketize(x_norm.contiguous(), boundaries)
        x_hat = levels[idx] * scale
        return x_hat, {
            "quantizer": "scalar_lloyd_max_approx",
            "bit_width": bit_width,
            "scale": scale,
            "levels": levels,
            "boundaries": boundaries,
            "quant_mse": torch.mean((x - x_hat) ** 2, dim=-1),
        }
    if mode == "sphere_lloyd_max":
        dim = int(distribution_dim or x.shape[-1])
        levels, boundaries = _sphere_lloyd_max_codebook(bit_width, dim, x.device, x.dtype)
        idx = torch.bucketize(x.contiguous(), boundaries)
        x_hat = levels[idx]
        return x_hat, {
            "quantizer": "scalar_sphere_lloyd_max",
            "bit_width": bit_width,
            "distribution_dim": dim,
            "levels": levels,
            "boundaries": boundaries,
            "quant_mse": torch.mean((x - x_hat) ** 2, dim=-1),
        }
    raise ValueError("mode must be 'uniform', 'lloyd_max_approx', or 'sphere_lloyd_max'")


def scalar_quantize_indices(
    x: torch.Tensor,
    bit_width: int,
    mode: str = "sphere_lloyd_max",
    eps: float = 1e-8,
    distribution_dim: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return scalar quantization indices and reconstruction levels."""
    if bit_width < 1:
        raise ValueError("bit_width must be >= 1")
    if mode == "uniform":
        if bit_width == 1:
            levels = torch.tensor([-1.0, 1.0], device=x.device, dtype=x.dtype)
            indices = (x >= 0).long()
            return indices, levels
        n_levels = 2**bit_width
        levels = torch.linspace(-1.0, 1.0, n_levels, device=x.device, dtype=x.dtype)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
        x_norm = (x / scale).clamp(-1.0, 1.0)
        indices = torch.argmin(torch.abs(x_norm.unsqueeze(-1) - levels), dim=-1)
        # Store scaled levels by returning reconstructed values as the "levels" tensor
        # is not possible for per-vector uniform. Use scalar_quantize for that mode.
        return indices, levels
    if mode == "lloyd_max_approx":
        levels, boundaries = _lloyd_max_standard_normal_codebook(bit_width, x.device, x.dtype)
        scale = torch.std(x, dim=-1, keepdim=True, unbiased=False).clamp_min(eps)
        indices = torch.bucketize((x / scale).contiguous(), boundaries)
        return indices, levels
    if mode == "sphere_lloyd_max":
        dim = int(distribution_dim or x.shape[-1])
        levels, boundaries = _sphere_lloyd_max_codebook(bit_width, dim, x.device, x.dtype)
        indices = torch.bucketize(x.contiguous(), boundaries)
        return indices, levels
    raise ValueError("mode must be 'uniform', 'lloyd_max_approx', or 'sphere_lloyd_max'")


def rotated_uniform_quantize(
    x: torch.Tensor,
    bit_width: int,
    seed: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | int | str]]:
    r = make_random_orthogonal_matrix(x.shape[-1], seed=seed, device=x.device, dtype=x.dtype)
    x_rot = rotate(x, r)
    x_rot_hat, metadata = symmetric_uniform_quantize(x_rot, bit_width, per_vector=True)
    x_hat = inverse_rotate(x_rot_hat, r)
    return x_hat, {
        "quantizer": "rotated_uniform",
        "bit_width": bit_width,
        "rotation_seed": seed,
        "qmax": metadata["qmax"],
        "quant_mse": torch.mean((x - x_hat) ** 2, dim=-1),
    }


def make_random_sign_matrix(
    sketch_dim: int,
    dim: int,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    generator_device = torch.device(device).type
    if generator_device == "mps":
        generator_device = "cpu"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)
    signs = torch.randint(0, 2, (sketch_dim, dim), generator=generator, device=generator_device)
    signs = signs.to(torch.float32) * 2.0 - 1.0
    signs = signs / math.sqrt(sketch_dim)
    return signs.to(device=device, dtype=dtype)


def make_random_gaussian_matrix(
    sketch_dim: int,
    dim: int,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    generator_device = torch.device(device).type
    if generator_device == "mps":
        generator_device = "cpu"
    generator = torch.Generator(device=generator_device)
    generator.manual_seed(seed)
    matrix = torch.randn(sketch_dim, dim, generator=generator, device=generator_device, dtype=torch.float32)
    return matrix.to(device=device, dtype=dtype)


def qjl_sign_sketch(
    residual: torch.Tensor,
    sketch_dim: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    sign_matrix = make_random_sign_matrix(
        sketch_dim,
        residual.shape[-1],
        seed=seed,
        device=residual.device,
        dtype=residual.dtype,
    )
    projected = residual @ sign_matrix.T
    sketch = torch.sign(projected)
    sketch = torch.where(sketch == 0, torch.ones_like(sketch), sketch)
    return sketch, sign_matrix


def qjl_reconstruct(
    sketch: torch.Tensor,
    sign_matrix: torch.Tensor,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    residual_hat = sketch @ sign_matrix
    residual_hat = residual_hat / residual_hat.shape[-1]
    if scale is not None:
        residual_hat = residual_hat * scale
    return residual_hat


def turboquant_like_quantize(
    x: torch.Tensor,
    bit_width: int,
    seed: int = 0,
    sketch_dim: int | None = None,
    residual_scale: str = "norm_match",
    alpha: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float | int | str]]:
    x_mse_hat, _ = rotated_uniform_quantize(x, bit_width, seed=seed)
    residual = x - x_mse_hat
    dim = x.shape[-1]
    if sketch_dim is None:
        sketch_dim = dim
    sketch, sign_matrix = qjl_sign_sketch(residual, sketch_dim=sketch_dim, seed=seed + 17)
    residual_hat = qjl_reconstruct(sketch, sign_matrix)

    residual_norm = torch.linalg.vector_norm(residual, dim=-1, keepdim=True)
    residual_hat_norm = torch.linalg.vector_norm(residual_hat, dim=-1, keepdim=True).clamp_min(1e-8)
    if residual_scale == "norm_match":
        residual_hat = residual_hat * (residual_norm / residual_hat_norm)
    elif residual_scale != "none":
        raise ValueError("residual_scale must be 'norm_match' or 'none'")

    x_hat = x_mse_hat + alpha * residual_hat
    mse_before = torch.mean((x - x_mse_hat) ** 2, dim=-1)
    mse_after = torch.mean((x - x_hat) ** 2, dim=-1)
    return x_hat, {
        "quantizer": "turboquant_like",
        "bit_width": bit_width,
        "sketch_dim": sketch_dim,
        "alpha": alpha,
        "mse_before_residual": mse_before,
        "mse_after_residual": mse_after,
        "quant_mse": mse_after,
        "residual_norm_mean": residual_norm.squeeze(-1).mean(),
        "residual_hat_norm_mean": torch.linalg.vector_norm(residual_hat, dim=-1).mean(),
    }


def qjl_gaussian_sign_sketch(
    residual: torch.Tensor,
    sketch_dim: int,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    sign_matrix = make_random_gaussian_matrix(
        sketch_dim,
        residual.shape[-1],
        seed=seed,
        device=residual.device,
        dtype=residual.dtype,
    )
    projected = residual @ sign_matrix.T
    sketch = torch.sign(projected)
    sketch = torch.where(sketch == 0, torch.ones_like(sketch), sketch)
    return sketch, sign_matrix


def qjl_paper_like_reconstruct(
    sketch: torch.Tensor,
    sign_matrix: torch.Tensor,
    residual_norm: torch.Tensor,
) -> torch.Tensor:
    """QJL-inspired dequantization for a non-unit residual.

    The paper defines QJL^{-1}(z) = sqrt(pi/2) / d * S^T z for unit vectors
    and S_ij ~ N(0, 1). For residual r, sketching r and multiplying by ||r||
    applies the same unit-direction estimator to r / ||r||.
    """
    sketch_dim = sign_matrix.shape[0]
    return math.sqrt(math.pi / 2.0) * residual_norm * (sketch @ sign_matrix) / sketch_dim


def turboquant_mse_quantize(
    x: torch.Tensor,
    bits: int,
    seed: int = 0,
    scalar_mode: str = "sphere_lloyd_max",
    use_rotation: bool = True,
    eps: float = 1e-8,
) -> TurboQuantMSEState:
    """Structured TurboQuant MSE path.

    Reference implementation inspected:
    0xSero/turboquant: turboquant/quantizer.py::TurboQuantMSE
    """
    dim = x.shape[-1]
    norms = torch.linalg.vector_norm(x, dim=-1).clamp_min(eps)
    x_unit = x / norms.unsqueeze(-1)
    rotation = make_random_orthogonal_matrix(dim, seed=seed, device=x.device, dtype=x.dtype) if use_rotation else None
    # Match the public TurboQuant reference convention:
    # rotate_forward(x, Pi) = x @ Pi.T and rotate_backward(y, Pi) = y @ Pi.
    # Keep the generic rotate/inverse_rotate helpers unchanged because
    # rotated_uniform uses their original convention.
    y = x_unit @ rotation.T if rotation is not None else x_unit

    indices, centroids = scalar_quantize_indices(
        y,
        bits,
        mode=scalar_mode,
        eps=eps,
        distribution_dim=dim,
    )
    if scalar_mode == "uniform" and bits > 1:
        # Per-vector uniform is an ablation path. Reconstruct with scalar_quantize
        # because the scale is vector-specific and not represented by centroids.
        y_hat, _ = scalar_quantize(y, bits, mode=scalar_mode, eps=eps, distribution_dim=dim)
    elif scalar_mode == "lloyd_max_approx":
        # Standard-normal ablation has per-vector std scale.
        y_hat, _ = scalar_quantize(y, bits, mode=scalar_mode, eps=eps, distribution_dim=dim)
    else:
        y_hat = centroids[indices]
    x_unit_hat = y_hat @ rotation if rotation is not None else y_hat
    reconstructed = x_unit_hat * norms.unsqueeze(-1)
    return TurboQuantMSEState(
        indices=indices,
        norms=norms,
        rotation=rotation,
        centroids=centroids,
        reconstructed=reconstructed,
        bits=bits,
        scalar_mode=scalar_mode,
    )


def turboquant_mse_dequantize(state: TurboQuantMSEState) -> torch.Tensor:
    return state.reconstructed


def turboquant_prod_quantize(
    x: torch.Tensor,
    bit_width: int,
    seed: int = 0,
    sketch_dim: int | None = None,
    mse_bits: int | None = None,
    scalar_mode: str = "sphere_lloyd_max",
    use_rotation: bool = True,
    eps: float = 1e-8,
) -> TurboQuantProdState:
    """Structured TurboQuant product path for direct inner-product scoring.

    Reference implementation inspected:
    0xSero/turboquant: turboquant/quantizer.py::TurboQuantProd
    """
    if bit_width < 2:
        raise ValueError("bit_width must be >= 2 for TurboQuant product quantization")
    dim = x.shape[-1]
    if mse_bits is None:
        mse_bits = max(bit_width - 1, 1)
    if sketch_dim is None:
        sketch_dim = dim
    mse_state = turboquant_mse_quantize(
        x,
        bits=mse_bits,
        seed=seed,
        scalar_mode=scalar_mode,
        use_rotation=use_rotation,
        eps=eps,
    )
    x_mse = turboquant_mse_dequantize(mse_state)
    residual = x - x_mse
    residual_norms = torch.linalg.vector_norm(residual, dim=-1).clamp_min(eps)
    sign_matrix = make_random_gaussian_matrix(sketch_dim, dim, seed=seed + 1000, device=x.device, dtype=x.dtype)
    projected = residual @ sign_matrix.T
    signs = torch.sign(projected)
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return TurboQuantProdState(
        mse_state=mse_state,
        signs=signs,
        residual_norms=residual_norms,
        sign_matrix=sign_matrix,
        bit_width=bit_width,
        mse_bits=mse_bits,
        scalar_mode=scalar_mode,
    )


def turboquant_prod_dequantize(state: TurboQuantProdState) -> torch.Tensor:
    x_mse = turboquant_mse_dequantize(state.mse_state)
    scale = math.sqrt(math.pi / 2.0) / state.sign_matrix.shape[0]
    x_qjl = (state.signs @ state.sign_matrix) * (scale * state.residual_norms.unsqueeze(-1))
    return x_mse + x_qjl


def turboquant_prod_attention_scores(query: torch.Tensor, state: TurboQuantProdState) -> torch.Tensor:
    """Direct asymmetric TurboQuant inner-product estimator.

    query: [d] or [num_queries, d]
    returns: [num_keys] or [num_queries, num_keys]

    Reference implementation inspected:
    0xSero/turboquant: turboquant/quantizer.py::TurboQuantProd.attention_score
    """
    squeeze = query.ndim == 1
    q = query.unsqueeze(0) if squeeze else query
    x_mse = turboquant_mse_dequantize(state.mse_state)
    scores_mse = q @ x_mse.T
    q_sketched = q @ state.sign_matrix.T
    scores_qjl = q_sketched @ state.signs.T
    scores_qjl = scores_qjl * (math.sqrt(math.pi / 2.0) / state.sign_matrix.shape[0])
    scores_qjl = scores_qjl * state.residual_norms.unsqueeze(0)
    scores = scores_mse + scores_qjl
    return scores.squeeze(0) if squeeze else scores


def turboquant_faithful_quantize(
    x: torch.Tensor,
    bit_width: int,
    seed: int = 0,
    sketch_dim: int | None = None,
    mse_bits: int | None = None,
    scalar_mode: str = "sphere_lloyd_max",
    use_rotation: bool = True,
    residual_scaling: str = "paper_like",
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float | int | str | bool]]:
    """Research implementation of TurboQuant-style product quantization.

    This follows the paper's high-level inner-product path: normalize the vector,
    apply random rotation, scalar MSE quantization at b-1 bits, then a one-bit
    QJL residual. Exact TurboQuant tables are approximated by solving Lloyd-Max
    for the rotated unit-sphere coordinate distribution.
    """
    if bit_width < 2:
        raise ValueError("bit_width must be >= 2 for the inner-product residual path")
    dim = x.shape[-1]
    if mse_bits is None:
        mse_bits = max(bit_width - 1, 1)
    if sketch_dim is None:
        sketch_dim = dim

    x_norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(eps)
    x_unit = x / x_norm

    if use_rotation:
        rotation = make_random_orthogonal_matrix(dim, seed=seed, device=x.device, dtype=x.dtype)
        x_for_mse = rotate(x_unit, rotation)
    else:
        rotation = None
        x_for_mse = x_unit

    x_mse_quant, _ = scalar_quantize(
        x_for_mse,
        mse_bits,
        mode=scalar_mode,
        eps=eps,
        distribution_dim=dim,
    )
    x_mse_unit_hat = inverse_rotate(x_mse_quant, rotation) if rotation is not None else x_mse_quant
    x_mse_hat = x_mse_unit_hat * x_norm
    residual = x - x_mse_hat
    residual_norm = torch.linalg.vector_norm(residual, dim=-1, keepdim=True).clamp_min(eps)
    residual_unit = residual / residual_norm
    sketch, sign_matrix = qjl_gaussian_sign_sketch(residual_unit, sketch_dim=sketch_dim, seed=seed + 101)

    raw_residual_hat = qjl_paper_like_reconstruct(sketch, sign_matrix, residual_norm)
    if residual_scaling == "paper_like":
        residual_hat = raw_residual_hat
    elif residual_scaling == "norm_match":
        raw_norm = torch.linalg.vector_norm(raw_residual_hat, dim=-1, keepdim=True).clamp_min(eps)
        residual_hat = raw_residual_hat * (residual_norm / raw_norm)
    else:
        raise ValueError("residual_scaling must be 'paper_like' or 'norm_match'")

    x_hat = x_mse_hat + residual_hat
    mse_before = torch.mean((x - x_mse_hat) ** 2, dim=-1)
    mse_after = torch.mean((x - x_hat) ** 2, dim=-1)
    return x_hat, {
        "quantizer": "turboquant_faithful",
        "bit_width": bit_width,
        "mse_bits": mse_bits,
        "scalar_mode": scalar_mode,
        "use_rotation": use_rotation,
        "sketch_dim": sketch_dim,
        "residual_scaling": residual_scaling,
        "mse_before_residual": mse_before,
        "mse_after_residual": mse_after,
        "quant_mse": mse_after,
        "residual_norm_mean": residual_norm.squeeze(-1).mean(),
        "residual_hat_norm_mean": torch.linalg.vector_norm(residual_hat, dim=-1).mean(),
    }
