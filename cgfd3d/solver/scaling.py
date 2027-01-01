"""FP16 storage scaling helpers for the 3D low-memory path."""

from __future__ import annotations

import math
from typing import Any

import torch

MAX_WAVE_CMP = 69  # 9 base elastic components + 6 * 10 GMB mechanisms
METRIC_SCALE_ORDER = (
    "jac",
    "xi_x", "xi_y", "xi_z",
    "eta_x", "eta_y", "eta_z",
    "zeta_x", "zeta_y", "zeta_z",
)
METRIC_SCALE_INDEX = {
    name: idx for idx, name in enumerate(METRIC_SCALE_ORDER)
}
MEDIUM_SCALE_ORDER = (
    "rho", "kappa", "lambda", "mu",
    "c11", "c12", "c13", "c14", "c15", "c16",
    "c22", "c23", "c24", "c25", "c26",
    "c33", "c34", "c35", "c36",
    "c44", "c45", "c46",
    "c55", "c56", "c66",
    "Qp", "Qs",
)
MEDIUM_SCALE_FP32_NAMES = ("Ylam", "Ymu", "wl")
METRIC_SCALE_BASE = MAX_WAVE_CMP
MEDIUM_SCALE_BASE = METRIC_SCALE_BASE + len(METRIC_SCALE_ORDER)
SCALE_VECTOR_LEN = MEDIUM_SCALE_BASE + len(MEDIUM_SCALE_ORDER)
WAVE_PEAK_EXPONENT = 14
WAVE_STORAGE_TARGET_EXPONENT = 8


def _to_gpu(value: Any, dtype: torch.dtype,
            device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().to(
            device=device, dtype=dtype, copy=True
        ).contiguous()
    return torch.as_tensor(value, dtype=dtype).to(device=device).contiguous()


def scale_from_max(max_abs: float) -> float:
    """Return a power-of-two scale mapping max_abs to <= 2^14."""
    max_abs = float(max_abs)
    if not math.isfinite(max_abs) or max_abs <= 0.0:
        return 1.0
    return math.ldexp(
        1.0, math.ceil(math.log2(max_abs)) - WAVE_PEAK_EXPONENT
    )


def scale_from_estimate(estimate: float,
                        target_exponent: int = WAVE_STORAGE_TARGET_EXPONENT
                        ) -> float:
    """Return a power-of-two storage scale mapping an amplitude estimate.

    The estimate is intentionally allowed to be approximate: the target
    exponent (default 8, i.e. stored peak around 2^7..2^8) leaves a wide
    overflow/underflow margin in FP16 while keeping full relative precision.
    """
    value = float(estimate)
    if not math.isfinite(value) or value <= 0.0:
        return 1.0
    return math.ldexp(
        1.0, math.ceil(math.log2(value)) - int(target_exponent)
    )


def tensor_scale(tensor: torch.Tensor) -> float:
    if int(tensor.numel()) == 0:
        return 1.0
    cpu = tensor.detach().to(device="cpu", dtype=torch.float32)
    return scale_from_max(float(cpu.abs().amax().item()))


def quantize_half_cpu(tensor: torch.Tensor, scale: float) -> torch.Tensor:
    cpu = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    inv_scale = torch.tensor(1.0 / float(scale), dtype=torch.float32)
    return (cpu * inv_scale).to(torch.float16).contiguous()
