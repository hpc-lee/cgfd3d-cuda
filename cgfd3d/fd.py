"""Finite-difference operator tables (torch tensors)."""

from __future__ import annotations

from typing import Tuple

import torch

_FDC_INDX = (-3, -2, -1, 0, 1, 2, 3)
_FDC_COEF = (
    -0.02084, 0.1667, -0.7709, 0.0, 0.7709, -0.1667, 0.02084
)


def centered_operator() -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the 7-point centered operator used for metric derivatives."""
    return (
        torch.tensor(_FDC_COEF, dtype=torch.float32),
        torch.tensor(_FDC_INDX, dtype=torch.int32),
    )
