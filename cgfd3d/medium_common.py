"""Shared vectorized CPU-PyTorch helpers for 3D medium construction.

This public module provides helpers shared by ``medium.py``,
``medium_grid.py``, ``medium_layer.py`` and preprocessing tools:
coordinate/layout extraction, FP32 arithmetic rounding and scalar operations,
bilinear interpolation, layer-membership searches, Bond stiffness rotation,
and elastic-parameter conversions.

All array operations use FP32 operation ordering.  Expressions mixed with
double literals are evaluated in float64 and rounded to float32 where the
result is stored as a float value.
"""

from __future__ import annotations

import ctypes
import math
from typing import Dict, List, Tuple

import torch

from .numeric import f32

F32 = torch.float32
F64 = torch.float64
FLT_MAX = torch.finfo(torch.float32).max
FLT_EPSILON = torch.finfo(torch.float32).eps


def _f32_t(value) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(dtype=F32)
    return torch.tensor(float(value), dtype=F32)


def f32_mul(a: float, b: float) -> float:
    return float((torch.tensor(float(a), dtype=F32)
                  * torch.tensor(float(b), dtype=F32)).item())


def f32_div(a: float, b: float) -> float:
    return float((torch.tensor(float(a), dtype=F32)
                  / torch.tensor(float(b), dtype=F32)).item())


def f32_add(a: float, b: float) -> float:
    return float((torch.tensor(float(a), dtype=F32)
                  + torch.tensor(float(b), dtype=F32)).item())


def f32_sub(a: float, b: float) -> float:
    return float((torch.tensor(float(a), dtype=F32)
                  - torch.tensor(float(b), dtype=F32)).item())


def inputs_layout(inputs) -> Dict[str, object]:
    """Extract layout and coordinate tensors from Grid-like inputs."""
    ni = int(getattr(inputs, "ni"))
    nj = int(getattr(inputs, "nj", 0))
    nk = int(getattr(inputs, "nk"))
    x = torch.as_tensor(getattr(inputs, "x"), dtype=F32).detach().cpu(
    ).contiguous()
    if x.ndim == 2:
        raise ValueError("2D coordinate tensor is not valid for 3D medium")
    nz, ny, nx = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
    if nj == 0:
        nj = ny - 6
    y = torch.as_tensor(getattr(inputs, "y"), dtype=F32).detach().cpu(
    ).contiguous()
    z = torch.as_tensor(getattr(inputs, "z"), dtype=F32).detach().cpu(
    ).contiguous()
    if y.shape != x.shape or z.shape != x.shape:
        raise ValueError(
            f"coordinate shape mismatch: x={tuple(x.shape)}, "
            f"y={tuple(y.shape)}, z={tuple(z.shape)}"
        )
    return {
        "ni": ni, "nj": nj, "nk": nk,
        "nx": nx, "ny": ny, "nz": nz,
        "x": x, "y": y, "z": z,
    }


def inputs_bounds(inputs, coords: Dict[str, object]):
    """Return full local (including ghosts) x/y bounds as float32."""
    x = coords["x"]
    y = coords["y"]
    xmin = float(getattr(inputs, "xmin", float(x.min())))
    xmax = float(getattr(inputs, "xmax", float(x.max())))
    ymin = float(getattr(inputs, "ymin", float(y.min())))
    ymax = float(getattr(inputs, "ymax", float(y.max())))
    return xmin, xmax, ymin, ymax


def process_coords(inputs, params: Dict) -> Tuple[int, int, int]:
    """Return MPI process coordinates (px, py, pz) for output file names."""
    px = params.get("px")
    py = params.get("py")
    pz = params.get("pz")
    if px is not None and py is not None and pz is not None:
        return int(px), int(py), int(pz)
    topoid = getattr(inputs, "topoid", None)
    if topoid is None:
        topoid = params.get("topoid")
    if topoid is not None and len(topoid) >= 3:
        return int(topoid[0]), int(topoid[1]), int(topoid[2])
    return (
        int(px if px is not None else getattr(inputs, "px", 0)),
        int(py if py is not None else getattr(inputs, "py", 0)),
        int(pz if pz is not None else getattr(inputs, "pz", 0)),
    )


def _libm_float(name: str):
    libm = ctypes.CDLL("libm.so.6")
    fn = getattr(libm, name)
    fn.argtypes = [ctypes.c_float, ctypes.c_float]
    fn.restype = ctypes.c_float
    return fn


_POWF = None


def powf_f32(a: float, b: float) -> float:
    """Bitwise C ``powf(float, float)`` for scalars."""
    global _POWF
    if _POWF is None:
        _POWF = _libm_float("powf")
    return float(f32(_POWF(float(a), float(b))))


def _c_pow_double(a: float, b: float) -> float:
    try:
        return math.pow(a, b)
    except ValueError:
        return float("nan")
    except OverflowError:
        # C pow() returns +/-inf on overflow; sign matters only for negative
        # bases with odd integer exponents, which do not occur for layer
        # depths in practice.
        sign = -1.0 if (a < 0.0 and float(b).is_integer()
                        and int(b) % 2 != 0) else 1.0
        return sign * float("inf")
    except ZeroDivisionError:
        return float("inf")


def pow_double_c(base: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    """Evaluate double ``pow`` with libm semantics for float32 inputs.

    For moderate sizes (the typical medium preprocessing case) Python's
    ``math.pow`` calls glibc double ``pow`` for scalar powers.
    Larger tensors fall back to torch's vectorized float64 power.
    """
    if base.numel() == 0:
        return torch.empty_like(base, dtype=F64)
    n = base.numel()
    if n <= 400000:
        b_list = base.detach().to(F32).reshape(-1).tolist()
        e_list = exp.detach().to(F32).reshape(-1).tolist()
        out = torch.tensor(
            [_c_pow_double(b, e) for b, e in zip(b_list, e_list)],
            dtype=F64,
        )
        return out.reshape(base.shape)
    return torch.pow(base.to(F64), exp.to(F64))


def roundf_tensor(x: torch.Tensor) -> torch.Tensor:
    """C ``roundf`` (half away from zero) for a float32 tensor."""
    y = x.to(F64)
    r = torch.where(
        y >= 0.0,
        torch.floor(y + 0.5),
        torch.ceil(y - 0.5),
    )
    return r.to(F32)


def make_xy_vectors(model: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
    nx = int(model["NX"])
    ny = int(model["NY"])
    minx = float(model["MINX"])
    miny = float(model["MINY"])
    dx = float(model["DX"])
    dy = float(model["DY"])
    minx_t = torch.tensor(minx, dtype=F32)
    miny_t = torch.tensor(miny, dtype=F32)
    dx_t = torch.tensor(dx, dtype=F32)
    dy_t = torch.tensor(dy, dtype=F32)
    # Match MINX + DX * i evaluated in float32.
    xvec = (minx_t + dx_t * torch.arange(nx, dtype=F32)).contiguous()
    yvec = (miny_t + dy_t * torch.arange(ny, dtype=F32)).contiguous()
    return xvec, yvec


def check_mesh_range(x: torch.Tensor, y: torch.Tensor,
                     model: Dict) -> None:
    """Raise if any point lies outside the interface mesh [MINX, MAXX]."""
    minx = float(model["MINX"])
    miny = float(model["MINY"])
    dx = float(model["DX"])
    dy = float(model["DY"])
    nx = int(model["NX"])
    ny = int(model["NY"])
    maxx = f32(f32(f32(float(nx - 1)) * dx) + minx)
    maxy = f32(f32(f32(float(ny - 1)) * dy) + miny)
    bad = (x < minx) | (x > maxx) | (y < miny) | (y > maxy)
    if bool(bad.any()):
        idx = int(torch.nonzero(bad, as_tuple=False)[0, 0].item())
        raise RuntimeError(
            "Error: Grid point = "
            f"({float(x[idx])}, {float(y[idx])}) is out of the INTERFACES "
            f"MESH (x in [{minx}, {maxx}], y in [{miny}, {maxy}]), "
            "please check the interfaces file!"
        )


class _BilinearMeta:
    __slots__ = (
        "ix", "iy", "ixc", "iyc", "ix1", "iy1", "valid", "edge",
        "x_hi_xq", "xq_x_lo", "y_hi_yq", "yq_y_lo", "area",
    )

    def __init__(self, xq, yq, xvec, yvec):
        nx = int(xvec.numel())
        ny = int(yvec.numel())
        x0 = xvec[0]
        y0 = yvec[0]
        dx0 = xvec[1] - xvec[0]
        dy0 = yvec[1] - yvec[0]
        fx = (xq - x0) / dx0
        fy = (yq - y0) / dy0
        ix = torch.trunc(fx).to(torch.int64)
        iy = torch.trunc(fy).to(torch.int64)
        if bool(((ix >= nx) | (iy >= ny)).any()):
            raise RuntimeError(
                "Error: point is out of the INTERFACES MESH range"
            )
        valid = (ix >= 0) & (iy >= 0)
        ixc = ix.clamp(min=0, max=nx - 1)
        iyc = iy.clamp(min=0, max=ny - 1)
        ix1 = (ixc + 1).clamp(max=nx - 1)
        iy1 = (iyc + 1).clamp(max=ny - 1)
        edge = (ix == nx - 1) | (iy == ny - 1)
        x_lo = xvec[ixc]
        x_hi = xvec[ix1]
        y_lo = yvec[iyc]
        y_hi = yvec[iy1]
        area = (x_hi - x_lo) * (y_hi - y_lo)
        self.ix = ix
        self.iy = iy
        self.ixc = ixc
        self.iyc = iyc
        self.ix1 = ix1
        self.iy1 = iy1
        self.valid = valid
        self.edge = edge
        self.x_hi_xq = x_hi - xq
        self.xq_x_lo = xq - x_lo
        self.y_hi_yq = y_hi - yq
        self.yq_y_lo = yq - y_lo
        self.area = area


def make_bilinear_meta(xq: torch.Tensor, yq: torch.Tensor,
                       xvec: torch.Tensor, yvec: torch.Tensor):
    return _BilinearMeta(xq, yq, xvec, yvec)


def bilinear_all(fields: torch.Tensor, meta) -> torch.Tensor:
    """Bilinear interpolation of all rows of ``fields (R, NY, NX)``.

    Returns shape ``(R, P)``.  Edge points (ix==NX-1 or iy==NY-1) take the
    value at (iy, ix) without interpolation.
    """
    v00 = fields[:, meta.iyc, meta.ixc]
    v10 = fields[:, meta.iyc, meta.ix1]
    v01 = fields[:, meta.iy1, meta.ixc]
    v11 = fields[:, meta.iy1, meta.ix1]
    wxh = meta.x_hi_xq[None, :]
    wxl = meta.xq_x_lo[None, :]
    wyh = meta.y_hi_yq[None, :]
    wyl = meta.yq_y_lo[None, :]
    t0 = (v00 * wxh) * wyh
    t1 = (v10 * wxl) * wyh
    t2 = (v01 * wxh) * wyl
    t3 = (v11 * wxl) * wyl
    res = ((((t0 + t1) + t2) + t3) / meta.area[None, :])
    res = torch.where(meta.edge[None, :], v00, res)
    res = torch.where(
        meta.valid[None, :], res, torch.full_like(res, FLT_MAX)
    )
    return res


def bilinear_gather(field: torch.Tensor, row_idx: torch.Tensor,
                    meta) -> torch.Tensor:
    """Bilinear interpolation of ``field (NI, NY, NX)`` at per-point rows."""
    v00 = field[row_idx, meta.iyc, meta.ixc]
    v10 = field[row_idx, meta.iyc, meta.ix1]
    v01 = field[row_idx, meta.iy1, meta.ixc]
    v11 = field[row_idx, meta.iy1, meta.ix1]
    t0 = (v00 * meta.x_hi_xq) * meta.y_hi_yq
    t1 = (v10 * meta.xq_x_lo) * meta.y_hi_yq
    t2 = (v01 * meta.x_hi_xq) * meta.yq_y_lo
    t3 = (v11 * meta.xq_x_lo) * meta.yq_y_lo
    res = ((((t0 + t1) + t2) + t3) / meta.area)
    res = torch.where(meta.edge, v00, res)
    res = torch.where(meta.valid, res, torch.full_like(res, FLT_MAX))
    return res


def find_last_ge(value: torch.Tensor, elems: torch.Tensor) -> torch.Tensor:
    """Vectorized ``findLastGreaterEqualIndex`` over ``elems (R, P)``."""
    rows, p = elems.shape
    mi = torch.full((p,), -1, dtype=torch.int64)
    dist = torch.full((p,), FLT_MAX, dtype=F32)
    active = ~(value > elems[0])
    neg_max = -FLT_MAX
    for i in range(rows):
        xi = elems[i]
        valid = active & (xi != neg_max)
        nd = xi - value
        brk = valid & (nd < 0)
        upd = valid & (~brk) & (nd <= dist)
        if bool(upd.any()):
            mi = torch.where(upd, torch.full_like(mi, i), mi)
            dist = torch.where(upd, nd, dist)
        active = active & ~brk
    return mi


def find_first_ge(value: torch.Tensor, elems: torch.Tensor) -> torch.Tensor:
    """Vectorized ``findFirstGreaterEqualIndex`` over ``elems (R, P)``."""
    rows, p = elems.shape
    idx = torch.full((p,), -1, dtype=torch.int64)
    dist = torch.full((p,), FLT_MAX, dtype=F32)
    done = torch.zeros(p, dtype=torch.bool)
    neg_max = -FLT_MAX
    for i in range(rows):
        xi = elems[i]
        valid = (~done) & (xi != neg_max)
        nd = xi - value
        cond = valid & (nd >= 0) & (nd <= dist)
        exact = cond & (nd.double() <= 1e-6)
        if bool(exact.any()):
            idx = torch.where(exact, torch.full_like(idx, i), idx)
            done = done | exact
        upd = cond & (~exact)
        if bool(upd.any()):
            dist = torch.where(upd, nd, dist)
            idx = torch.where(upd, torch.full_like(idx, i), idx)
    return idx


def gather_rows(elems: torch.Tensor, row_idx: torch.Tensor) -> torch.Tensor:
    """Gather ``elems[row_idx, p]`` for each point column p."""
    r = row_idx.clamp(min=0, max=elems.shape[0] - 1)
    ar = torch.arange(elems.shape[1], dtype=torch.int64)
    return elems[r, ar]


def layer_membership(mi: torch.Tensor,
                     layer_indx: List[int]) -> torch.Tensor:
    out = torch.zeros(mi.shape, dtype=torch.bool)
    for v in layer_indx:
        out |= (mi == int(v))
    return out


def _cos_sin_double(rad: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Double cos/sin matching glibc for float32 radian inputs."""
    if rad.numel() == 0:
        empty = torch.empty(rad.shape, dtype=F64)
        return empty, empty.clone()
    uniq, inv = torch.unique(rad, sorted=True, return_inverse=True)
    if uniq.numel() <= 500000:
        vals = uniq.tolist()
        c = torch.tensor([math.cos(v) for v in vals], dtype=F64)
        s = torch.tensor([math.sin(v) for v in vals], dtype=F64)
        return c[inv], s[inv]
    d = rad.to(F64)
    return torch.cos(d), torch.sin(d)


def _matmul6_exact(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact-order float32 6x6 batched matrix multiply."""
    p = a.shape[0]
    acc = torch.zeros((p, 6, 6), dtype=F32)
    for k in range(6):
        prod = a[:, :, k:k + 1] * b[:, k:k + 1, :]
        acc = acc + prod
    return acc


def bond_transform(cij: Dict[str, torch.Tensor], theta: torch.Tensor,
                   phi: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Bond rotation of a 6x6 stiffness matrix (vectorized float32)."""
    p = theta.numel()
    zeros = torch.zeros(p, dtype=F32)
    c = {name: cij.get(name, zeros) for name in (
        "c11", "c12", "c13", "c14", "c15", "c16",
        "c22", "c23", "c24", "c25", "c26",
        "c33", "c34", "c35", "c36",
        "c44", "c45", "c46",
        "c55", "c56", "c66",
    )}
    theta_rad = (theta.to(F64) * (math.pi / 180.0)).to(F32)
    phi_rad = (phi.to(F64) * (math.pi / 180.0)).to(F32)
    ct, st = _cos_sin_double(theta_rad)
    cp, sp = _cos_sin_double(phi_rad)

    a11 = (ct * sp).to(F32)
    a12 = cp.to(F32)
    a13 = (st * sp).to(F32)
    a21 = (-ct * cp).to(F32)
    a22 = sp.to(F32)
    a23 = (-st * cp).to(F32)
    a31 = (-st).to(F32)
    a32 = zeros
    a33 = ct.to(F32)

    two = torch.tensor(2.0, dtype=F32)
    R_rows = [
        [
            a11 * a11, a12 * a12, a13 * a13,
            (two * a12) * a13, (two * a13) * a11, (two * a11) * a12,
        ],
        [
            a21 * a21, a22 * a22, a23 * a23,
            (two * a22) * a23, (two * a23) * a21, (two * a21) * a22,
        ],
        [
            a31 * a31, a32 * a32, a33 * a33,
            (two * a32) * a33, (two * a33) * a31, (two * a31) * a32,
        ],
        [
            a21 * a31, a22 * a32, a23 * a33,
            a22 * a33 + a23 * a32,
            a21 * a33 + a23 * a31,
            a22 * a31 + a21 * a32,
        ],
        [
            a31 * a11, a32 * a12, a33 * a13,
            a12 * a33 + a13 * a32,
            a13 * a31 + a11 * a33,
            a11 * a31 + a12 * a31,
        ],
        [
            a11 * a21, a12 * a22, a13 * a23,
            a12 * a23 + a13 * a22,
            a13 * a21 + a11 * a23,
            a11 * a22 + a12 * a21,
        ],
    ]
    R = torch.stack(
        [torch.stack(row, dim=-1) for row in R_rows], dim=-2
    )
    C0_rows = [
        [c["c11"], c["c12"], c["c13"], c["c14"], c["c15"], c["c16"]],
        [c["c12"], c["c22"], c["c23"], c["c24"], c["c25"], c["c26"]],
        [c["c13"], c["c23"], c["c33"], c["c34"], c["c35"], c["c36"]],
        [c["c14"], c["c24"], c["c34"], c["c44"], c["c45"], c["c46"]],
        [c["c15"], c["c25"], c["c35"], c["c45"], c["c55"], c["c56"]],
        [c["c16"], c["c26"], c["c36"], c["c46"], c["c56"], c["c66"]],
    ]
    C0 = torch.stack(
        [torch.stack(row, dim=-1) for row in C0_rows], dim=-2
    )
    Ct = _matmul6_exact(_matmul6_exact(R, C0), R.transpose(1, 2).contiguous())
    return {
        "c11": Ct[:, 0, 0], "c12": Ct[:, 0, 1], "c13": Ct[:, 0, 2],
        "c14": Ct[:, 0, 3], "c15": Ct[:, 0, 4], "c16": Ct[:, 0, 5],
        "c22": Ct[:, 1, 1], "c23": Ct[:, 1, 2], "c24": Ct[:, 1, 3],
        "c25": Ct[:, 1, 4], "c26": Ct[:, 1, 5],
        "c33": Ct[:, 2, 2], "c34": Ct[:, 2, 3], "c35": Ct[:, 2, 4],
        "c36": Ct[:, 2, 5],
        "c44": Ct[:, 3, 3], "c45": Ct[:, 3, 4], "c46": Ct[:, 3, 5],
        "c55": Ct[:, 4, 4], "c56": Ct[:, 4, 5],
        "c66": Ct[:, 5, 5],
    }


def para2vti(var: Dict[str, torch.Tensor], media_type: int):
    """Convert VTI parameterization to (c11,c33,c55,c66,c13,rho)."""
    from .io.media import (
        ELASTIC_VTI_CIJ, ELASTIC_VTI_PREM, ELASTIC_VTI_THOMSEN,
    )

    rho = var["rho"]
    if media_type == ELASTIC_VTI_PREM:
        vph, vpv, vsh, vsv, eta = (
            var["vph"], var["vpv"], var["vsh"], var["vsv"], var["eta"],
        )
        c11 = (vph * vph) * rho
        c33 = (vpv * vpv) * rho
        c66 = (vsh * vsh) * rho
        c55 = (vsv * vsv) * rho
        c13 = (
            eta.to(F64) * (c11.to(F64) - 2.0 * c55.to(F64))
        ).to(F32)
        return c11, c33, c55, c66, c13, rho
    if media_type == ELASTIC_VTI_THOMSEN:
        vp0, vs0 = var["vp0"], var["vs0"]
        epsil, delta, gamma = var["epsilon"], var["delta"], var["gamma"]
        c33 = (vp0 * vp0) * rho
        c55 = (vs0 * vs0) * rho
        c66 = (2.0 * gamma.to(F64) * c55.to(F64) + c55.to(F64)).to(F32)
        c11 = (2.0 * epsil.to(F64) * c33.to(F64) + c33.to(F64)).to(F32)
        diff = c33 - c55
        term1 = 2.0 * delta.to(F64) * c33.to(F64) * diff.to(F64)
        term2 = (diff * diff).to(F64)
        c13 = (torch.sqrt(term1 + term2) - c55.to(F64)).to(F32)
        return c11, c33, c55, c66, c13, rho
    if media_type == ELASTIC_VTI_CIJ:
        c11 = var["c11"]
        c33 = var["c33"]
        c55 = var["c55"]
        c66 = var["c66"]
        c13 = var["c13"]
        return c11, c33, c55, c66, c13, rho
    raise RuntimeError("Error: Unknow VTI type, for code check")


def _thomsen_cij(var: Dict[str, torch.Tensor]):
    rho = var["rho"]
    vp0, vs0 = var["vp0"], var["vs0"]
    epsil, delta, gamma = var["epsilon"], var["delta"], var["gamma"]
    c33 = (vp0 * vp0) * rho
    c44 = (vs0 * vs0) * rho
    c66 = (2.0 * gamma.to(F64) * c44.to(F64) + c44.to(F64)).to(F32)
    c11 = (2.0 * epsil.to(F64) * c33.to(F64) + c33.to(F64)).to(F32)
    diff = c33 - c44
    term1 = 2.0 * delta.to(F64) * c33.to(F64) * diff.to(F64)
    term2 = (diff * diff).to(F64)
    c13 = (torch.sqrt(term1 + term2) - c44.to(F64)).to(F32)
    return c11, c13, c33, c44, c66


def para2tti(var: Dict[str, torch.Tensor], media_type: int
             ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Convert TTI/aniso parameterization to 21 cij plus rho."""
    from .io.media import (
        ELASTIC_ANISO_CIJ, ELASTIC_TTI_BOND, ELASTIC_TTI_THOMSEN,
    )

    if media_type == ELASTIC_TTI_THOMSEN:
        c11, c13, c33, c44, c66 = _thomsen_cij(var)
        rho = var["rho"]
        c12 = c11 - (torch.tensor(2.0, dtype=F32) * c66)
        zeros = torch.zeros_like(c11)
        cij = {
            "c11": c11, "c12": c12, "c13": c13, "c14": zeros,
            "c15": zeros, "c16": zeros,
            "c22": c11, "c23": c13, "c24": zeros, "c25": zeros,
            "c26": zeros,
            "c33": c33, "c34": zeros, "c35": zeros, "c36": zeros,
            "c44": c44, "c45": zeros, "c46": zeros,
            "c55": c44, "c56": zeros, "c66": c66,
        }
        out = bond_transform(cij, var["dip"], var["azimuth"])
        return out, rho
    if media_type == ELASTIC_TTI_BOND:
        rho = var["rho"]
        c11 = var["c11"]
        c33 = var["c33"]
        c55 = var["c55"]
        c66 = var["c66"]
        c13 = var["c13"]
        c12 = c11 - (torch.tensor(2.0, dtype=F32) * c66)
        zeros = torch.zeros_like(c11)
        cij = {
            "c11": c11, "c12": c12, "c13": c13, "c14": zeros,
            "c15": zeros, "c16": zeros,
            "c22": c11, "c23": c13, "c24": zeros, "c25": zeros,
            "c26": zeros,
            "c33": c33, "c34": zeros, "c35": zeros, "c36": zeros,
            "c44": c55, "c45": zeros, "c46": zeros,
            "c55": c55, "c56": zeros, "c66": c66,
        }
        out = bond_transform(cij, var["dip"], var["azimuth"])
        return out, rho
    if media_type == ELASTIC_ANISO_CIJ:
        rho = var["rho"]
        out = {name: var[name] for name in (
            "c11", "c12", "c13", "c14", "c15", "c16",
            "c22", "c23", "c24", "c25", "c26",
            "c33", "c34", "c35", "c36",
            "c44", "c45", "c46",
            "c55", "c56", "c66",
        )}
        return out, rho
    raise RuntimeError("Error: Unknow TTI type, for code check")


def seq_add_f32(acc: torch.Tensor, term: torch.Tensor,
                valid: torch.Tensor | None = None) -> torch.Tensor:
    new = acc + term
    if valid is None:
        return new
    return torch.where(valid, new, acc)


def seq_add_double_to_f32(acc: torch.Tensor, term_d: torch.Tensor,
                          valid: torch.Tensor | None = None) -> torch.Tensor:
    new = (acc.to(F64) + term_d).to(F32)
    if valid is None:
        return new
    return torch.where(valid, new, acc)
