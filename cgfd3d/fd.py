"""Finite-difference operator tables and Runge-Kutta coefficients (3D).

The tables reproduce the MacCormack DRP scheme used by the original solver:
eight forward/backward direction pairs, four RK stages, four z-boundary
operator layers, one stencil per spatial dimension.  Index arrays hold the
point offsets relative to the current point; shift arrays convert those
indices into flat array offsets for the x, y and z directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch

KMAX_STENCIL = 5
NUM_RK_STAGES = 4
NUM_RK_PAIRS = 8
NUM_FD_OP = 4
NUM_FDX_OP = NUM_FD_OP
NUM_FDY_OP = NUM_FD_OP
NUM_FDZ_OP = NUM_FD_OP
FDC_LEN = 7
FDC_HALF_LEN = 3
FDC_NGHOSTS = 3
FDX_NGHOSTS = 3
FDY_NGHOSTS = 3
FDZ_NGHOSTS = 3
FDX_MAX_LEN = 5
FDY_MAX_LEN = 5
FDZ_MAX_LEN = 5
FDX_MAX_HALF_LEN = 3
FDY_MAX_HALF_LEN = 3
FDZ_MAX_HALF_LEN = 3
CFL = 1.3

# Operator layers ordered from the free surface (layer 0) inwards to the
# interior DRP stencil (layer 3).  Direction 0 is the left-biased operator
# and direction 1 the right-biased one.
_MAC_ALL_INDX = (
    ((-1, 0, 0, 0, 0), (0, 1, 0, 0, 0)),
    ((-1, 0, 0, 0, 0), (0, 1, 0, 0, 0)),
    ((-2, -1, 0, 0, 0), (0, 1, 2, 0, 0)),
    ((-3, -2, -1, 0, 1), (-1, 0, 1, 2, 3)),
)
_MAC_ALL_COEF = (
    ((-1.0, 1.0, 0.0, 0.0, 0.0), (-1.0, 1.0, 0.0, 0.0, 0.0)),
    ((-1.0, 1.0, 0.0, 0.0, 0.0), (-1.0, 1.0, 0.0, 0.0, 0.0)),
    ((1.0 / 6.0, -8.0 / 6.0, 7.0 / 6.0, 0.0, 0.0),
     (-7.0 / 6.0, 8.0 / 6.0, -1.0 / 6.0, 0.0, 0.0)),
    ((-0.041686285, 0.333411808, -1.250117713, 0.666745142, 0.291647047),
     (-0.291647047, -0.666745142, 1.250117713, -0.333411808, 0.041686285)),
)
_MAC_ALL_TOTAL_LEN = ((2, 2), (2, 2), (3, 3), (5, 5))
_MAC_ALL_HALF_LEN = ((1, 1), (1, 1), (2, 2), (3, 3))
_MAC_ALL_LEFT_LEN = ((1, 0), (1, 0), (2, 0), (3, 1))
_MAC_ALL_RIGHT_LEN = ((0, 1), (0, 1), (0, 2), (1, 3))

_MAC_CENTER_INDX = (
    (-1, 0, 1, 0, 0, 0, 0),
    (-1, 0, 1, 0, 0, 0, 0),
    (-2, -1, 0, 1, -2, 0, 0),
    (-3, -2, -1, 0, 1, 2, 3),
)
_MAC_CENTER_COEF = (
    (-0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0),
    (-0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0),
    (0.08333333, -0.6666666, 0.0, 0.6666666, -0.08333333, 0.0, 0.0),
    (-0.02084, 0.1667, -0.7709, 0.0, 0.7709, -0.1667, 0.02084),
)
_MAC_CENTER_TOTAL_LEN = (3, 3, 5, 7)
_MAC_CENTER_HALF_LEN = (1, 1, 2, 3)

# Direction flags (x, y, z): 0 = backward/left-biased, 1 = forward/right.
# The pair order is the order used by the time loop: ipair = it % 8.
_FD_FLAGS = (
    (0, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
    (0, 0, 1),
    (0, 1, 0),
    (1, 0, 0),
    (1, 0, 1),
    (0, 1, 1),
)

_FDC_INDX = (-3, -2, -1, 0, 1, 2, 3)
_FDC_COEF = (
    -0.02084, 0.1667, -0.7709, 0.0, 0.7709, -0.1667, 0.02084
)

_RK_A = (0.5, 0.5, 1.0)
_RK_B = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
_RK_RHS_TIME = (0.0, 0.5, 0.5, 1.0)


@dataclass
class FdTables:
    rk_a: torch.Tensor
    rk_b: torch.Tensor
    rk_rhs_time: torch.Tensor
    pair_fdx_indx: torch.Tensor
    pair_fdx_coef: torch.Tensor
    pair_fdx_len: torch.Tensor
    pair_fdx_half_len: torch.Tensor
    pair_fdx_left_len: torch.Tensor
    pair_fdx_right_len: torch.Tensor
    pair_fdy_indx: torch.Tensor
    pair_fdy_coef: torch.Tensor
    pair_fdy_len: torch.Tensor
    pair_fdy_half_len: torch.Tensor
    pair_fdy_left_len: torch.Tensor
    pair_fdy_right_len: torch.Tensor
    pair_fdz_indx: torch.Tensor
    pair_fdz_coef: torch.Tensor
    pair_fdz_len: torch.Tensor
    pair_fdz_half_len: torch.Tensor
    pair_fdz_left_len: torch.Tensor
    pair_fdz_right_len: torch.Tensor
    center_indx: torch.Tensor
    center_coef: torch.Tensor
    center_len: torch.Tensor
    center_half_len: torch.Tensor
    fdc_indx: torch.Tensor
    fdc_coef: torch.Tensor
    pair_fdx_shift: Optional[torch.Tensor] = None
    pair_fdy_shift: Optional[torch.Tensor] = None
    pair_fdz_shift: Optional[torch.Tensor] = None
    fdc_len: int = FDC_LEN
    fdc_half_len: int = FDC_HALF_LEN
    fdc_nghosts: int = FDC_NGHOSTS
    num_of_pairs: int = NUM_RK_PAIRS
    num_rk_stages: int = NUM_RK_STAGES
    num_of_fdx_op: int = NUM_FD_OP
    num_of_fdy_op: int = NUM_FD_OP
    num_of_fdz_op: int = NUM_FD_OP
    fdx_max_len: int = FDX_MAX_LEN
    fdy_max_len: int = FDY_MAX_LEN
    fdz_max_len: int = FDZ_MAX_LEN
    fdx_max_half_len: int = FDX_MAX_HALF_LEN
    fdy_max_half_len: int = FDY_MAX_HALF_LEN
    fdz_max_half_len: int = FDZ_MAX_HALF_LEN
    fdx_nghosts: int = FDX_NGHOSTS
    fdy_nghosts: int = FDY_NGHOSTS
    fdz_nghosts: int = FDZ_NGHOSTS
    cfl: float = CFL

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "rk_a": self.rk_a,
            "rk_b": self.rk_b,
            "rk_rhs_time": self.rk_rhs_time,
            "pair_fdx_indx": self.pair_fdx_indx,
            "pair_fdx_coef": self.pair_fdx_coef,
            "pair_fdx_len": self.pair_fdx_len,
            "pair_fdx_half_len": self.pair_fdx_half_len,
            "pair_fdx_left_len": self.pair_fdx_left_len,
            "pair_fdx_right_len": self.pair_fdx_right_len,
            "pair_fdy_indx": self.pair_fdy_indx,
            "pair_fdy_coef": self.pair_fdy_coef,
            "pair_fdy_len": self.pair_fdy_len,
            "pair_fdy_half_len": self.pair_fdy_half_len,
            "pair_fdy_left_len": self.pair_fdy_left_len,
            "pair_fdy_right_len": self.pair_fdy_right_len,
            "pair_fdz_indx": self.pair_fdz_indx,
            "pair_fdz_coef": self.pair_fdz_coef,
            "pair_fdz_len": self.pair_fdz_len,
            "pair_fdz_half_len": self.pair_fdz_half_len,
            "pair_fdz_left_len": self.pair_fdz_left_len,
            "pair_fdz_right_len": self.pair_fdz_right_len,
            "center_indx": self.center_indx,
            "center_coef": self.center_coef,
            "center_len": self.center_len,
            "center_half_len": self.center_half_len,
            "fdc_indx": self.fdc_indx,
            "fdc_coef": self.fdc_coef,
            "fdc_len": self.fdc_len,
            "fdc_half_len": self.fdc_half_len,
            "fdc_nghosts": self.fdc_nghosts,
            "num_of_pairs": self.num_of_pairs,
            "num_rk_stages": self.num_rk_stages,
            "num_of_fdx_op": self.num_of_fdx_op,
            "num_of_fdy_op": self.num_of_fdy_op,
            "num_of_fdz_op": self.num_of_fdz_op,
            "fdx_max_len": self.fdx_max_len,
            "fdy_max_len": self.fdy_max_len,
            "fdz_max_len": self.fdz_max_len,
            "fdx_max_half_len": self.fdx_max_half_len,
            "fdy_max_half_len": self.fdy_max_half_len,
            "fdz_max_half_len": self.fdz_max_half_len,
            "fdx_nghosts": self.fdx_nghosts,
            "fdy_nghosts": self.fdy_nghosts,
            "fdz_nghosts": self.fdz_nghosts,
            "cfl": self.cfl,
        }
        if self.pair_fdx_shift is not None:
            out["pair_fdx_shift"] = self.pair_fdx_shift
        if self.pair_fdy_shift is not None:
            out["pair_fdy_shift"] = self.pair_fdy_shift
        if self.pair_fdz_shift is not None:
            out["pair_fdz_shift"] = self.pair_fdz_shift
        return out


def _build_axis_tables(axis: int):
    shape = (NUM_RK_PAIRS, NUM_RK_STAGES, NUM_FD_OP, KMAX_STENCIL)
    indx = torch.zeros(shape, dtype=torch.int32)
    coef = torch.zeros(shape, dtype=torch.float32)
    length = torch.zeros(
        (NUM_RK_PAIRS, NUM_RK_STAGES, NUM_FD_OP), dtype=torch.int32
    )
    half_len = torch.zeros_like(length)
    left_len = torch.zeros_like(length)
    right_len = torch.zeros_like(length)
    for ipair in range(NUM_RK_PAIRS):
        dir0 = _FD_FLAGS[ipair][axis]
        for istage in range(NUM_RK_STAGES):
            direction = (dir0 + istage) % 2
            for ilay in range(NUM_FD_OP):
                n = _MAC_ALL_TOTAL_LEN[ilay][direction]
                length[ipair, istage, ilay] = n
                half_len[ipair, istage, ilay] = (
                    _MAC_ALL_HALF_LEN[ilay][direction]
                )
                left_len[ipair, istage, ilay] = (
                    _MAC_ALL_LEFT_LEN[ilay][direction]
                )
                right_len[ipair, istage, ilay] = (
                    _MAC_ALL_RIGHT_LEN[ilay][direction]
                )
                for k in range(n):
                    indx[ipair, istage, ilay, k] = (
                        _MAC_ALL_INDX[ilay][direction][k]
                    )
                    coef[ipair, istage, ilay, k] = (
                        _MAC_ALL_COEF[ilay][direction][k]
                    )
    return indx, coef, length, half_len, left_len, right_len


def build_fd_tables(siz_iy: Optional[int] = None,
                    siz_iz: Optional[int] = None) -> FdTables:
    """Build all 3D DRP/MacCormack operator tables and RK coefficients.

    ``siz_iy`` and ``siz_iz`` are the flat-array strides of the y and z
    directions (``nx`` and ``nx * ny``).  When both are supplied, flat
    shift tensors are added for every dimension:
    x uses stride 1, y uses ``siz_iy``, z uses ``siz_iz``.
    """
    fdx = _build_axis_tables(0)
    fdy = _build_axis_tables(1)
    fdz = _build_axis_tables(2)

    center_indx = torch.tensor(_MAC_CENTER_INDX, dtype=torch.int32)
    center_coef = torch.tensor(_MAC_CENTER_COEF, dtype=torch.float32)
    center_len = torch.tensor(_MAC_CENTER_TOTAL_LEN, dtype=torch.int32)
    center_half_len = torch.tensor(_MAC_CENTER_HALF_LEN, dtype=torch.int32)
    last = len(_MAC_CENTER_TOTAL_LEN) - 1
    fdc_len = int(_MAC_CENTER_TOTAL_LEN[last])
    fdc_indx = center_indx[last, :fdc_len].contiguous()
    fdc_coef = center_coef[last, :fdc_len].contiguous()

    pair_fdx_shift = pair_fdy_shift = pair_fdz_shift = None
    if siz_iy is not None:
        pair_fdx_shift = fdx[0].to(torch.int64)
        pair_fdy_shift = fdy[0].to(torch.int64) * int(siz_iy)
        if siz_iz is not None:
            pair_fdz_shift = fdz[0].to(torch.int64) * int(siz_iz)
    elif siz_iz is not None:
        pair_fdx_shift = fdx[0].to(torch.int64)
        pair_fdz_shift = fdz[0].to(torch.int64) * int(siz_iz)

    return FdTables(
        rk_a=torch.tensor(_RK_A, dtype=torch.float32),
        rk_b=torch.tensor(_RK_B, dtype=torch.float32),
        rk_rhs_time=torch.tensor(_RK_RHS_TIME, dtype=torch.float32),
        pair_fdx_indx=fdx[0].contiguous(),
        pair_fdx_coef=fdx[1].contiguous(),
        pair_fdx_len=fdx[2].contiguous(),
        pair_fdx_half_len=fdx[3].contiguous(),
        pair_fdx_left_len=fdx[4].contiguous(),
        pair_fdx_right_len=fdx[5].contiguous(),
        pair_fdy_indx=fdy[0].contiguous(),
        pair_fdy_coef=fdy[1].contiguous(),
        pair_fdy_len=fdy[2].contiguous(),
        pair_fdy_half_len=fdy[3].contiguous(),
        pair_fdy_left_len=fdy[4].contiguous(),
        pair_fdy_right_len=fdy[5].contiguous(),
        pair_fdz_indx=fdz[0].contiguous(),
        pair_fdz_coef=fdz[1].contiguous(),
        pair_fdz_len=fdz[2].contiguous(),
        pair_fdz_half_len=fdz[3].contiguous(),
        pair_fdz_left_len=fdz[4].contiguous(),
        pair_fdz_right_len=fdz[5].contiguous(),
        center_indx=center_indx.contiguous(),
        center_coef=center_coef.contiguous(),
        center_len=center_len.contiguous(),
        center_half_len=center_half_len.contiguous(),
        fdc_indx=fdc_indx,
        fdc_coef=fdc_coef,
        pair_fdx_shift=pair_fdx_shift,
        pair_fdy_shift=pair_fdy_shift,
        pair_fdz_shift=pair_fdz_shift,
    )


def centered_operator() -> Tuple[torch.Tensor, torch.Tensor]:
    """Return the 7-point centered operator used for metric derivatives."""
    return (
        torch.tensor(_FDC_COEF, dtype=torch.float32),
        torch.tensor(_FDC_INDX, dtype=torch.int32),
    )
