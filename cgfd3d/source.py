"""3D source localization, wavelets, and injection arrays in PyTorch."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch

from .grid import Grid
from .locate import _coord_to_local_index
from .numeric import f32

PI = math.pi


@dataclass
class SourceData:
    total_number: int
    max_nt: int
    max_stage: int
    max_ext: int
    force_actived: int
    moment_actived: int
    it_begin: torch.Tensor
    it_end: torch.Tensor
    ext_num: torch.Tensor
    ext_indx: torch.Tensor
    ext_coef: torch.Tensor
    Fx: torch.Tensor
    Fy: torch.Tensor
    Fz: torch.Tensor
    Mxx: torch.Tensor
    Myy: torch.Tensor
    Mzz: torch.Tensor
    Mxy: torch.Tensor
    Mxz: torch.Tensor
    Myz: torch.Tensor
    skipped_source_indices: List[int] = field(default_factory=list)
    si: List[int] = field(default_factory=list)
    sj: List[int] = field(default_factory=list)
    sk: List[int] = field(default_factory=list)
    sx_inc: List[float] = field(default_factory=list)
    sy_inc: List[float] = field(default_factory=list)
    sz_inc: List[float] = field(default_factory=list)
    stf_window_nt: int = 0
    stf_windowed: bool = False
    included_source_indices: List[int] = field(default_factory=list)
    stf_source_indices: Optional[torch.Tensor] = None
    stf_tstart: Optional[torch.Tensor] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_number": self.total_number,
            "max_nt": self.max_nt,
            "stf_window_nt": (
                self.stf_window_nt if self.stf_window_nt > 0
                else self.max_nt
            ),
            "stf_windowed": int(self.stf_windowed),
            "max_stage": self.max_stage,
            "max_ext": self.max_ext,
            "force_actived": self.force_actived,
            "moment_actived": self.moment_actived,
            "it_begin": self.it_begin,
            "it_end": self.it_end,
            "ext_num": self.ext_num,
            "ext_indx": self.ext_indx,
            "ext_coef": self.ext_coef,
            "Fx": self.Fx,
            "Fy": self.Fy,
            "Fz": self.Fz,
            "Mxx": self.Mxx,
            "Myy": self.Myy,
            "Mzz": self.Mzz,
            "Mxy": self.Mxy,
            "Mxz": self.Mxz,
            "Myz": self.Myz,
        }


def _t32(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(dtype=torch.float32)
    return torch.tensor(x, dtype=torch.float32)


def _ricker(t: float, fc: float, t0: float) -> float:
    t = f32(t)
    fc = f32(fc)
    t0 = f32(t0)
    d = f32(t - t0)
    u = f32(d * 2.0 * PI * fc)
    uu = f32(u * u)
    v = (1.0 - uu / 2.0) * math.exp(-uu / 4.0)
    return f32(v)


def _ricker_deriv(t: float, fc: float, t0: float) -> float:
    t = f32(t)
    fc = f32(fc)
    t0 = f32(t0)
    d = f32(t - t0)
    u = f32(d * 2.0 * PI * fc)
    uu = f32(u * u)
    v = (
        u * (-3.0 + 0.5 * u * u) * math.exp(f32(-uu / 4.0)) * PI
        * fc
    )
    return f32(v)


def _sqrtf(x: float) -> float:
    return float(torch.sqrt(_t32(x)).item())


def _gauss(t: float, a: float, t0: float) -> float:
    t32 = _t32(t)
    t0_32 = _t32(t0)
    a32 = _t32(a)
    d = t32 - t0_32
    num = -(d * d) / (a32 * a32)
    e = torch.exp(num.to(torch.float64))
    denom = _t32(_sqrtf(f32(PI))) * a32
    return float((e / denom.to(torch.float64)).to(torch.float32))


def _gauss_deriv(t: float, a: float, t0: float) -> float:
    t32 = _t32(t)
    t0_32 = _t32(t0)
    a32 = _t32(a)
    d = t32 - t0_32
    num = -(d * d) / (a32 * a32)
    e = torch.exp(num.to(torch.float64))
    denom = _t32(_sqrtf(f32(PI))) * a32
    der = _t32(-2.0) * d / (a32 * a32)
    v = (e / denom.to(torch.float64)) * der.to(torch.float64)
    return float(v.to(torch.float32))


def cal_wavelet(t: float, name: str, coefs) -> float:
    if name == "ricker":
        return _ricker(t, float(coefs[0]), float(coefs[1]))
    if name == "gaussian":
        return _gauss(t, float(coefs[0]), float(coefs[1]))
    if name == "ricker_deriv":
        return _ricker_deriv(t, float(coefs[0]), float(coefs[1]))
    if name == "gaussian_deriv":
        return _gauss_deriv(t, float(coefs[0]), float(coefs[1]))
    raise RuntimeError(f"wavelet_name={name} not implemented yet")


def lag_interp_piecewise_1d(t_arr, z_arr, order: int, t_start: float,
                            dt: float, ti: float) -> float:
    """Piecewise Lagrange interpolation of discrete source-time samples."""
    n = len(z_arr)
    t_start = _t32(t_start)
    dt = _t32(dt)
    ti = _t32(ti)
    lower = order // 2 if order % 2 == 0 else int(math.floor(order / 2.0))
    upper = lower if order % 2 == 0 else int(math.floor(order / 2.0)) + 1
    q = (ti - t_start) / dt
    indx = int(float(q) + 0.5)
    if indx > n - 1:
        indx = n - 1
    lx = [_t32(0.0)] * (order + 1)
    li = _t32(0.0)

    def weight(lx_val, i_idx, j_idx):
        t_i = _t32(float(t_arr[i_idx]))
        t_j = _t32(float(t_arr[j_idx]))
        return (lx_val * (ti - t_j)) / (t_i - t_j)

    if indx - lower >= 0 and indx + upper <= n - 1:
        for i in range(indx - lower, indx + upper + 1):
            lx[i - indx + lower] = _t32(1.0)
            for j in range(indx - lower, indx + upper + 1):
                if i == j:
                    continue
                lx[i - indx + lower] = weight(
                    lx[i - indx + lower], i, j
                )
        for i in range(indx - lower, indx + upper + 1):
            li = li + lx[i - indx + lower] * _t32(float(z_arr[i]))
    if indx - lower < 0:
        inc = lower - indx
        hi = indx + upper + inc
        for i in range(0, hi + 1):
            lx[i] = _t32(1.0)
            for j in range(0, hi + 1):
                if i == j:
                    continue
                lx[i] = weight(lx[i], i, j)
        for i in range(0, hi + 1):
            li = li + lx[i] * _t32(float(z_arr[i]))
    if indx + upper > n - 1:
        inc = indx + upper - (n - 1)
        lo = indx - lower - inc
        for i in range(lo, n):
            slot = i - indx + lower + inc
            lx[slot] = _t32(1.0)
            for j in range(lo, n):
                if i == j:
                    continue
                lx[slot] = weight(lx[slot], i, j)
        for i in range(lo, n):
            slot = i - indx + lower + inc
            li = li + lx[slot] * _t32(float(z_arr[i]))
    return float(li)

def _it_begin(wavelet_tstart: float, t0: float, dt: float) -> int:
    q = (_t32(wavelet_tstart) - _t32(t0)) / _t32(dt)
    return int(float(q))


def source_time_range(rec, t0: float, dt: float, max_nt: int):
    """Return the local time-step range ``(it_begin, it_end)`` of a source."""
    wavelet_tstart = float(rec["tstart"])
    it_b = _it_begin(wavelet_tstart, t0, dt)
    return it_b, it_b + int(max_nt) - 1


def source_time_range_at(src_cfg, idx: int, t0: float, dt: float,
                         max_nt: int):
    """Return the time-step range for source ``idx`` without record copy."""
    getter = getattr(src_cfg.sources, "tstart_value", None)
    if callable(getter):
        wavelet_tstart = float(getter(idx))
    else:
        wavelet_tstart = float(src_cfg.sources[idx]["tstart"])
    it_b = _it_begin(wavelet_tstart, t0, dt)
    return it_b, it_b + int(max_nt) - 1


def _angle2moment(strike: float, dip: float, rake: float):
    """Aki-Richards angles to moment tensor (GPU C ``angle2moment``)."""
    strike = f32(strike)
    dip = f32(dip)
    rake = f32(rake)
    dip_pi = f32((dip / 180.0) * PI)
    strike_pi = f32((strike / 180.0) * PI)
    rake_pi = f32((rake / 180.0) * PI)
    sin_dip = math.sin(dip_pi)
    cos_dip = math.cos(dip_pi)
    sin_rake = math.sin(rake_pi)
    cos_rake = math.cos(rake_pi)
    sin_strike = math.sin(strike_pi)
    cos_strike = math.cos(strike_pi)
    sin_2dip = math.sin(2.0 * dip_pi)
    sin_2strike = math.sin(2.0 * strike_pi)
    cos_2dip = math.cos(2.0 * dip_pi)
    cos_2strike = math.cos(2.0 * strike_pi)
    m11 = f32(-(
        sin_dip * cos_rake * sin_2strike
        + sin_2dip * sin_rake * sin_strike * sin_strike
    ))
    m22 = f32(
        sin_dip * cos_rake * sin_2strike
        - sin_2dip * sin_rake * cos_strike * cos_strike
    )
    m33 = f32(-f32(m11 + m22))
    m12 = f32(
        sin_dip * cos_rake * cos_2strike
        + 0.5 * sin_2dip * sin_rake * sin_2strike
    )
    m13 = f32(-(
        cos_dip * cos_rake * cos_strike
        + cos_2dip * sin_rake * sin_strike
    ))
    m23 = f32(-(
        cos_dip * cos_rake * sin_strike
        - cos_2dip * sin_rake * cos_strike
    ))
    # GPU C output order: Mxx, Myy, Mzz, Myz, Mxz, Mxy.
    return (
        m22, m11, m33, f32(-m13), f32(-m23), m12,
    )


def _mu_da_to_moment(strike: float, dip: float, rake: float,
                     mu: float, D: float, A: float):
    """Convert GPU C ``mu * D * A * angle2moment(strike,dip,rake)``."""
    m0 = f32(f32(f32(mu) * f32(D)) * f32(A))
    unit = _angle2moment(strike, dip, rake)
    return tuple(f32(m0 * value) for value in unit)


def _angle_moment_tensors(strike, dip, rake):
    """Vectorized Aki-Richards angles to GPU-C order moment components."""
    deg = PI / 180.0
    dip_pi = dip.to(torch.float32) * deg
    strike_pi = strike.to(torch.float32) * deg
    rake_pi = rake.to(torch.float32) * deg
    sin_dip = torch.sin(dip_pi)
    cos_dip = torch.cos(dip_pi)
    sin_rake = torch.sin(rake_pi)
    cos_rake = torch.cos(rake_pi)
    sin_strike = torch.sin(strike_pi)
    cos_strike = torch.cos(strike_pi)
    sin_2dip = torch.sin(2.0 * dip_pi)
    sin_2strike = torch.sin(2.0 * strike_pi)
    cos_2dip = torch.cos(2.0 * dip_pi)
    cos_2strike = torch.cos(2.0 * strike_pi)
    m11 = -(
        sin_dip * cos_rake * sin_2strike
        + sin_2dip * sin_rake * sin_strike * sin_strike
    )
    m22 = (
        sin_dip * cos_rake * sin_2strike
        - sin_2dip * sin_rake * cos_strike * cos_strike
    )
    m33 = -(m11 + m22)
    m12 = (
        sin_dip * cos_rake * cos_2strike
        + 0.5 * sin_2dip * sin_rake * sin_2strike
    )
    m13 = -(
        cos_dip * cos_rake * cos_strike
        + cos_2dip * sin_rake * sin_strike
    )
    m23 = -(
        cos_dip * cos_rake * sin_strike
        - cos_2dip * sin_rake * cos_strike
    )
    return m22, m11, m33, -m13, -m23, m12


def angle_source_impulse(src_cfg, stf_dt: float, chunk: int = 4096):
    """Estimate force/moment impulse for NetCDF angle-mode sources."""
    table = src_cfg.sources
    getter = getattr(table, "sample_array", None)
    if not callable(getter):
        raise TypeError("angle_source_impulse requires a NetCDF source table")
    force_imp = 0.0
    for key in ("f1", "f2", "f3"):
        arr = getter(key)
        if arr is not None and arr.numel():
            force_imp = max(
                force_imp,
                float(arr.abs().sum(dim=1).max().item()) * float(stf_dt),
            )
    arrays = {
        key: getter(key)
        for key in ("strike", "dip", "rake", "mu", "D", "A")
    }
    if any(arr is None for arr in arrays.values()):
        raise RuntimeError("missing angle source sample arrays")
    if bool((arrays["mu"] < 0.0).any()):
        raise RuntimeError(
            "negative mu in angle source requires elastic model mu; "
            "static FP16 source impulse estimate is unavailable"
        )
    nsrc = int(arrays["strike"].shape[0])
    moment_imp = 0.0
    for start in range(0, nsrc, int(chunk)):
        end = min(nsrc, start + int(chunk))
        unit = _angle_moment_tensors(
            arrays["strike"][start:end],
            arrays["dip"][start:end],
            arrays["rake"][start:end],
        )
        m0 = (
            arrays["mu"][start:end]
            * arrays["D"][start:end]
            * arrays["A"][start:end]
        )
        for value in unit:
            impulse = (m0 * value).abs().sum(dim=1)
            if impulse.numel():
                moment_imp = max(
                    moment_imp,
                    float(impulse.max().item()) * float(stf_dt),
                )
    return force_imp, moment_imp


def _model_mu_at(grid, si, sj, sk, mu3d):
    if mu3d is None:
        raise RuntimeError(
            "negative mu in angle source requires elastic medium mu"
        )
    mu_tensor = torch.as_tensor(mu3d, dtype=torch.float32)
    k_loc = int(sk) - int(getattr(grid, "gk0", 0))
    j_loc = int(sj) - int(getattr(grid, "gj0", 0))
    i_loc = int(si) - int(getattr(grid, "gi0", 0))
    if not (
        0 <= i_loc < mu_tensor.shape[2]
        and 0 <= j_loc < mu_tensor.shape[1]
        and 0 <= k_loc < mu_tensor.shape[0]
    ):
        raise RuntimeError("source node is outside medium mu array")
    return float(mu_tensor[k_loc, j_loc, i_loc].item())


def _angle_moment_sample_lists(rec, model_mu=None):
    strike = rec["strike"].tolist()
    dip = rec["dip"].tolist()
    rake = rec["rake"].tolist()
    mu_vals = rec["mu"].tolist()
    d_vals = rec["D"].tolist()
    a_vals = rec["A"].tolist()
    if any(float(v) < 0.0 for v in mu_vals):
        if model_mu is None:
            raise RuntimeError(
                "negative mu in angle source requires elastic medium mu"
            )
        mu_vals = [
            float(model_mu) if float(v) < 0.0 else v for v in mu_vals
        ]
    out = {key: [] for key in
           ("m11", "m22", "m33", "m12", "m13", "m23")}
    for stk, dp, rk, mu, d_val, a_val in zip(
        strike, dip, rake, mu_vals, d_vals, a_vals
    ):
        mxx, myy, mzz, myz, mxz, mxy = _mu_da_to_moment(
            stk, dp, rk, mu, d_val, a_val
        )
        out["m11"].append(mxx)
        out["m22"].append(myy)
        out["m33"].append(mzz)
        out["m12"].append(mxy)
        out["m13"].append(mxz)
        out["m23"].append(myz)
    return out


def _iter_source_coords(src_cfg):
    getter = getattr(src_cfg.sources, "coordinates", None)
    if callable(getter):
        xs, ys, zs = getter()
        if hasattr(xs, "tolist"):
            xs = xs.tolist()
            ys = ys.tolist()
            zs = zs.tolist()
        for idx in range(len(xs)):
            yield idx, float(xs[idx]), float(ys[idx]), float(zs[idx])
        return
    for idx, rec in enumerate(src_cfg.sources):
        yield idx, float(rec["x"]), float(rec["y"]), float(rec["z"])


def gather_source_claims(parts, nsrc: int) -> Dict[str, List]:
    """Merge per-block source claims into global localization records."""
    si = [0] * nsrc
    sj = [0] * nsrc
    sk = [0] * nsrc
    sx_inc = [0.0] * nsrc
    sy_inc = [0.0] * nsrc
    sz_inc = [0.0] * nsrc
    inside = [0] * nsrc
    for claims in parts:
        for isrc, s_i, s_j, s_k, d_i, d_j, d_k in claims:
            record = (s_i, s_j, s_k, d_i, d_j, d_k)
            if inside[isrc] == 1:
                if (si[isrc], sj[isrc], sk[isrc],
                        sx_inc[isrc], sy_inc[isrc], sz_inc[isrc]) != record:
                    raise RuntimeError(
                        f"source {isrc} claimed by multiple processes with "
                        "inconsistent indices"
                    )
                continue
            si[isrc] = s_i
            sj[isrc] = s_j
            sk[isrc] = s_k
            sx_inc[isrc] = d_i
            sy_inc[isrc] = d_j
            sz_inc[isrc] = d_k
            inside[isrc] = 1
    return {
        "si": si,
        "sj": sj,
        "sk": sk,
        "sx_inc": sx_inc,
        "sy_inc": sy_inc,
        "sz_inc": sz_inc,
        "inside": inside,
    }


def localize_sources_index(src_cfg, global_shape):
    """Locate absolute-index sources arithmetically (no grid needed).

    Returned indices use the global array convention (three ghost layers),
    matching the localization dictionary consumed by
    :func:`build_local_source_data`.
    """
    if int(src_cfg.is_coord) != 0:
        raise ValueError("localize_sources_index requires index sources")
    gn_i, gn_j, gn_k = (
        int(global_shape[0]), int(global_shape[1]), int(global_shape[2])
    )
    ni1 = nj1 = nk1 = 3
    ni2 = ni1 + gn_i - 1
    nj2 = nj1 + gn_j - 1
    nk2 = nk1 + gn_k - 1
    si_all = []
    sj_all = []
    sk_all = []
    sx_inc_all = []
    sy_inc_all = []
    sz_inc_all = []
    inside_all = []
    for _isrc, x, y, z in _iter_source_coords(src_cfg):
        sx = _t32(x)
        sy = _t32(y)
        sz = _t32(z)
        si_p = int(float(sx) + 0.5)
        sj_p = int(float(sy) + 0.5)
        sk_p = int(float(sz) + 0.5)
        sx_inc = float(sx - _t32(si_p))
        sy_inc = float(sy - _t32(sj_p))
        sz_inc = float(sz - _t32(sk_p))
        si = si_p + 3
        sj = sj_p + 3
        sk = sk_p + 3
        si_all.append(si)
        sj_all.append(sj)
        sk_all.append(sk)
        sx_inc_all.append(sx_inc)
        sy_inc_all.append(sy_inc)
        sz_inc_all.append(sz_inc)
        inside_all.append(
            1 if (ni1 <= si <= ni2 and nj1 <= sj <= nj2
                  and nk1 <= sk <= nk2) else 0
        )
    return {
        "si": si_all,
        "sj": sj_all,
        "sk": sk_all,
        "sx_inc": sx_inc_all,
        "sy_inc": sy_inc_all,
        "sz_inc": sz_inc_all,
        "inside": inside_all,
    }


def _localize_sources_local_cpu(grid: Grid, src_cfg):
    gi0 = int(getattr(grid, "gi0", 0))
    gj0 = int(getattr(grid, "gj0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    claims = []
    for isrc, x, y, z in _iter_source_coords(src_cfg):
        sx = _t32(x)
        sy = _t32(y)
        sz = _t32(z)
        (
            inside, si_l, sj_l, sk_l, di, dj, dk, _ci, _cj, _ck,
        ) = _coord_to_local_index(
            grid, float(sx), float(sy), float(sz),
            local_claim=True, canonical_cell=True,
        )
        if not inside or si_l == -1000 or sj_l == -1000 or sk_l == -1000:
            continue
        claims.append((
            isrc, si_l + gi0, sj_l + gj0, sk_l + gk0,
            float(di), float(dj), float(dk),
        ))
    return claims


def localize_sources_local(grid: Grid, src_cfg):
    """Locate physical-coordinate sources on a local block and claim cells.

    Returns tuples ``(source_index, global_si, global_sj, global_sk, sx_inc,
    sy_inc, sz_inc)`` for sources owned by this block.  Boundary points use
    a canonical containing cell, so every point has one unique MPI owner.
    """
    if int(src_cfg.is_coord) == 0:
        raise ValueError("localize_sources_local requires physical sources")
    from . import source_cuda
    if source_cuda.enabled():
        return source_cuda.localize_local(grid, src_cfg)
    return _localize_sources_local_cpu(grid, src_cfg)


def _source_tstart(src_cfg, isrc: int) -> float:
    getter = getattr(src_cfg.sources, "tstart_value", None)
    if callable(getter):
        return float(getter(isrc))
    return float(src_cfg.sources[isrc]["tstart"])


def _fill_source_stf_window(
    grid, src_cfg, included, it_begin, it_end,
    si_local, sj_local, sk_local, t0: float, dt: float,
    rk_rhs_time: torch.Tensor,
    Fx, Fy, Fz, Mxx, Myy, Mzz, Mxy, Mxz, Myz,
    window_start=None, mu3d: Any = None, row_indices=None,
    cap: Optional[int] = None,
) -> int:
    """Fill STF arrays for all included sources.

    With ``window_start is None`` the legacy per-source layout is used
    (slot ``it - it_begin``).  Otherwise the buffer is indexed relative to
    the global simulation-step window ``window_start``.  ``row_indices``
    selects the local source rows written into the compact STF arrays.
    """
    cmp_type = int(src_cfg.cmp_type)
    if cmp_type not in (1, 2):
        raise ValueError(
            "force and moment sources cannot coexist; "
            "source mechanism must be force or moment"
        )
    force_actived = int(cmp_type == 1)
    moment_actived = int(cmp_type == 2)
    mechanism_type = int(getattr(src_cfg, "mechanism_type", 0))
    if cap is None:
        cap = int(Fx.shape[1])
    else:
        cap = int(cap)
    rk_time = rk_rhs_time.to(torch.float32)
    active_count = 0
    if row_indices is None:
        row_indices = range(len(included))
    for out_row, is_local in enumerate(row_indices):
        isrc = included[is_local]
        it_b = int(it_begin[is_local])
        it_e = int(it_end[is_local])
        if window_start is None:
            slot_base = it_b
            it_lo, it_hi = it_b, it_e
        else:
            slot_base = int(window_start)
            it_lo = max(it_b, slot_base)
            it_hi = min(it_e, slot_base + cap - 1)
            if it_lo > it_hi:
                continue
        active_count += 1
        rec = src_cfg.sources[isrc]
        si = int(si_local[is_local])
        sj = int(sj_local[is_local])
        sk = int(sk_local[is_local])
        wavelet_tstart = float(rec["tstart"])
        m_weights = None
        if moment_actived == 1 and src_cfg.stf_given == 0:
            if mechanism_type == 1:
                mu_val = float(rec["mu"])
                if mu_val < 0.0:
                    mu_val = _model_mu_at(grid, si, sj, sk, mu3d)
                mxx_w, myy_w, mzz_w, myz_w, mxz_w, mxy_w = (
                    _mu_da_to_moment(
                        rec["strike"], rec["dip"], rec["rake"],
                        mu_val, rec["D"], rec["A"],
                    )
                )
                m_weights = {
                    "mxx": mxx_w, "myy": myy_w, "mzz": mzz_w,
                    "mxy": mxy_w, "mxz": mxz_w, "myz": myz_w,
                }
            else:
                m_weights = {
                    "mxx": float(rec["mxx"]),
                    "myy": float(rec["myy"]),
                    "mzz": float(rec["mzz"]),
                    "mxy": float(rec["mxy"]),
                    "mxz": float(rec["mxz"]),
                    "myz": float(rec["myz"]),
                }
        t_in = [
            float(_t32(wavelet_tstart)
                  + _t32(it) * _t32(src_cfg.stf_dt))
            for it in range(src_cfg.stf_nt)
        ]
        z_arrays = {}
        if src_cfg.stf_given == 1:
            if force_actived == 1:
                for key in ("f1", "f2", "f3"):
                    z_arrays[key] = rec[key].tolist()
            if moment_actived == 1:
                if mechanism_type == 1:
                    model_mu = None
                    mu_vals = rec["mu"].tolist()
                    if any(float(v) < 0.0 for v in mu_vals):
                        model_mu = _model_mu_at(
                            grid, si, sj, sk, mu3d
                        )
                    moment_lists = _angle_moment_sample_lists(
                        rec, model_mu=model_mu
                    )
                    for key, values in moment_lists.items():
                        z_arrays[key] = values
                else:
                    for key in ("m11", "m22", "m33", "m12", "m13", "m23"):
                        z_arrays[key] = rec[key].tolist()
        t_shift = _t32(wavelet_tstart) - (
            _t32(it_b) * _t32(dt) + _t32(t0)
        )
        for it in range(it_lo, it_hi + 1):
            slot = it - slot_base
            src_it = it - it_b
            for istage in range(4):
                if src_cfg.stf_given == 0:
                    t = _t32(
                        _t32(src_it) * _t32(dt)
                        + rk_time[istage] * _t32(dt)
                        - t_shift
                    )
                    stf_val = cal_wavelet(
                        float(t), rec["wavelet_name"], rec["coefs"]
                    )
                    if force_actived == 1:
                        Fx[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["fx"]))
                        )
                        Fy[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["fy"]))
                        )
                        Fz[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(rec["fz"]))
                        )
                    if moment_actived == 1:
                        Mxx[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(m_weights["mxx"]))
                        )
                        Myy[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(m_weights["myy"]))
                        )
                        Mzz[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(m_weights["mzz"]))
                        )
                        Mxy[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(m_weights["mxy"]))
                        )
                        Mxz[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(m_weights["mxz"]))
                        )
                        Myz[out_row, slot, istage] = _t32(
                            float(_t32(stf_val) * _t32(m_weights["myz"]))
                        )
                else:
                    t = _t32(
                        _t32(it) * _t32(dt)
                        + rk_time[istage] * _t32(dt)
                        - t_shift
                    )
                    ti = float(t)
                    if force_actived == 1:
                        Fx[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["f1"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Fy[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["f2"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Fz[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["f3"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                    if moment_actived == 1:
                        Mxx[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m11"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Myy[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m22"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Mzz[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m33"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Mxy[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m12"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Mxz[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m13"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
                        Myz[out_row, slot, istage] = _t32(
                            lag_interp_piecewise_1d(
                                t_in, z_arrays["m23"], 3,
                                wavelet_tstart,
                                float(_t32(src_cfg.stf_dt)), ti
                            )
                        )
    return active_count


def build_local_source_data(grid, global_shape, locs, src_cfg, t0: float,
                            dt: float, rk_rhs_time: torch.Tensor,
                            npoint_half_ext: int = 3,
                            mu3d: Any = None,
                            stf_window_nt: Any = None) -> SourceData:
    """Build 3D source injection arrays for one local MPI block.

    The footprint is the ``(2*npoint_half_ext+1)^3`` cubic Gaussian stencil;
    every footprint point is injected once by the process owning that grid
    node.  When ``stf_window_nt`` is positive and smaller than the full STF
    duration, only that many simulation steps are materialized in the STF
    arrays; subsequent windows are built by :func:`build_source_stf_window`.
    """
    len_ext = 2 * npoint_half_ext + 1
    max_ext = len_ext * len_ext * len_ext
    in_num_source = src_cfg.in_num_source
    if in_num_source <= 0:
        raise RuntimeError("ERROR: in_num_source <= 0")
    if not isinstance(locs, dict):
        raise TypeError("localized source positions must be a dict")
    si_all = locs["si"]
    sj_all = locs["sj"]
    sk_all = locs["sk"]
    sx_inc_all = locs["sx_inc"]
    sy_inc_all = locs["sy_inc"]
    sz_inc_all = locs["sz_inc"]
    inside_all = locs["inside"]
    for key in ("si", "sj", "sk", "sx_inc", "sy_inc", "sz_inc", "inside"):
        if len(locs[key]) != in_num_source:
            raise RuntimeError("source localization count mismatch")
    global_num_here = sum(1 for v in inside_all if v == 1)
    if global_num_here < 1:
        raise RuntimeError("no source inside calculation area")
    cmp_type = int(src_cfg.cmp_type)
    if cmp_type not in (1, 2):
        raise ValueError(
            "force and moment sources cannot coexist; "
            "source mechanism must be force or moment"
        )
    force_actived = int(cmp_type == 1)
    moment_actived = int(cmp_type == 2)
    if src_cfg.stf_given == 0:
        q = _t32(src_cfg.stf_length) / _t32(dt)
        max_nt = int(float(q.to(torch.float64)) + 0.5)
    else:
        q = (_t32(src_cfg.stf_nt - 1) * _t32(src_cfg.stf_dt)) / _t32(dt)
        max_nt = int(float(q.to(torch.float64)) + 0.5) + 1

    l_i0 = grid.gi0 + grid.ni1
    l_i1 = grid.gi0 + grid.ni2
    l_j0 = grid.gj0 + grid.nj1
    l_j1 = grid.gj0 + grid.nj2
    l_k0 = grid.gk0 + grid.nk1
    l_k1 = grid.gk0 + grid.nk2
    included = []
    for isrc in range(in_num_source):
        if inside_all[isrc] != 1:
            continue
        si = int(si_all[isrc])
        sj = int(sj_all[isrc])
        sk = int(sk_all[isrc])
        if (
            max(si - npoint_half_ext, l_i0)
            <= min(si + npoint_half_ext, l_i1)
            and max(sj - npoint_half_ext, l_j0)
            <= min(sj + npoint_half_ext, l_j1)
            and max(sk - npoint_half_ext, l_k0)
            <= min(sk + npoint_half_ext, l_k1)
        ):
            included.append(isrc)
    num_here = len(included)
    skipped = [i for i in range(in_num_source) if inside_all[i] != 1]

    it_begin = torch.zeros(num_here, dtype=torch.int32)
    it_end = torch.zeros(num_here, dtype=torch.int32)
    ext_num = torch.zeros(num_here, dtype=torch.int32)
    ext_indx = torch.zeros((num_here, max_ext), dtype=torch.int32)
    ext_coef = torch.zeros((num_here, max_ext), dtype=torch.float32)
    si_list = [int(si_all[isrc]) for isrc in included]
    sj_list = [int(sj_all[isrc]) for isrc in included]
    sk_list = [int(sk_all[isrc]) for isrc in included]
    sx_inc_list = [float(sx_inc_all[isrc]) for isrc in included]
    sy_inc_list = [float(sy_inc_all[isrc]) for isrc in included]
    sz_inc_list = [float(sz_inc_all[isrc]) for isrc in included]
    wid_gauss = float(_t32(f32(npoint_half_ext) / f32(2.0)))
    for is_local, isrc in enumerate(included):
        si = si_list[is_local]
        sj = sj_list[is_local]
        sk = sk_list[is_local]
        sx_inc = sx_inc_list[is_local]
        sy_inc = sy_inc_list[is_local]
        sz_inc = sz_inc_list[is_local]
        wavelet_tstart = _source_tstart(src_cfg, isrc)
        it_b = _it_begin(wavelet_tstart, t0, dt)
        it_begin[is_local] = it_b
        it_end[is_local] = it_b + max_nt - 1

        delta = []
        total = _t32(0.0)
        for kk in range(-npoint_half_ext, npoint_half_ext + 1):
            for jj in range(-npoint_half_ext, npoint_half_ext + 1):
                for ii in range(-npoint_half_ext,
                                npoint_half_ext + 1):
                    d1 = _t32(_gauss(
                        float(_t32(ii) - _t32(sx_inc)),
                        wid_gauss, 0.0,
                    ))
                    d2 = _t32(_gauss(
                        float(_t32(jj) - _t32(sy_inc)),
                        wid_gauss, 0.0,
                    ))
                    d3 = _t32(_gauss(
                        float(_t32(kk) - _t32(sz_inc)),
                        wid_gauss, 0.0,
                    ))
                    val = (d1 * d2) * d3
                    delta.append(val)
                    total = total + val
        if float(total) < 1e-20:
            raise RuntimeError("cal_norm_delt is zero")
        delta = [val / total for val in delta]

        iptr_ext = 0
        siz_iy = grid.siz_iy
        siz_iz = grid.siz_iz
        for k in range(sk - npoint_half_ext,
                       sk + npoint_half_ext + 1):
            for j in range(sj - npoint_half_ext,
                           sj + npoint_half_ext + 1):
                for i in range(si - npoint_half_ext,
                               si + npoint_half_ext + 1):
                    if (l_i0 <= i <= l_i1 and l_j0 <= j <= l_j1
                            and l_k0 <= k <= l_k1):
                        i_local = i - grid.gi0
                        j_local = j - grid.gj0
                        k_local = k - grid.gk0
                        iptr_grid = (
                            i_local + j_local * siz_iy
                            + k_local * siz_iz
                        )
                        iptr_coef = (
                            (i - (si - npoint_half_ext))
                            + len_ext * (j - (sj - npoint_half_ext))
                            + len_ext * len_ext
                            * (k - (sk - npoint_half_ext))
                        )
                        ext_indx[is_local, iptr_ext] = iptr_grid
                        ext_coef[is_local, iptr_ext] = delta[iptr_coef]
                        iptr_ext += 1
        ext_num[is_local] = iptr_ext

    requested = 0 if stf_window_nt is None else int(stf_window_nt)
    windowed = requested > 0 and max_nt > requested
    cap = requested if windowed else max_nt
    if windowed:
        # Windowed STF values are built by build_source_stf_window() on
        # demand; only metadata/footprint arrays are retained here.
        Fx = torch.empty(0, dtype=torch.float32)
        Fy = torch.empty(0, dtype=torch.float32)
        Fz = torch.empty(0, dtype=torch.float32)
        Mxx = torch.empty(0, dtype=torch.float32)
        Myy = torch.empty(0, dtype=torch.float32)
        Mzz = torch.empty(0, dtype=torch.float32)
        Mxy = torch.empty(0, dtype=torch.float32)
        Mxz = torch.empty(0, dtype=torch.float32)
        Myz = torch.empty(0, dtype=torch.float32)
    else:
        Fx = torch.zeros((num_here, cap, 4), dtype=torch.float32)
        Fy = torch.zeros_like(Fx)
        Fz = torch.zeros_like(Fx)
        Mxx = torch.zeros_like(Fx)
        Myy = torch.zeros_like(Fx)
        Mzz = torch.zeros_like(Fx)
        Mxy = torch.zeros_like(Fx)
        Mxz = torch.zeros_like(Fx)
        Myz = torch.zeros_like(Fx)
        _fill_source_stf_window(
            grid, src_cfg, included, it_begin, it_end,
            si_list, sj_list, sk_list, t0, dt, rk_rhs_time,
            Fx, Fy, Fz, Mxx, Myy, Mzz, Mxy, Mxz, Myz,
            window_start=None, mu3d=mu3d, cap=cap,
        )

    stf_source_indices = None
    stf_tstart = None
    tstart_getter = getattr(src_cfg.sources, "tstart_array", None)
    if callable(tstart_getter) and included:
        idx_t = torch.tensor(included, dtype=torch.int64)
        stf_source_indices = torch.tensor(
            included, dtype=torch.int32
        ).contiguous()
        stf_tstart = tstart_getter().to(
            dtype=torch.float32
        )[idx_t].contiguous()

    return SourceData(
        total_number=num_here,
        max_nt=max_nt,
        max_stage=4,
        max_ext=max_ext,
        force_actived=force_actived,
        moment_actived=moment_actived,
        it_begin=it_begin,
        it_end=it_end,
        ext_num=ext_num,
        ext_indx=ext_indx.reshape(-1).contiguous(),
        ext_coef=ext_coef.reshape(-1).contiguous(),
        Fx=Fx.reshape(-1).contiguous(),
        Fy=Fy.reshape(-1).contiguous(),
        Fz=Fz.reshape(-1).contiguous(),
        Mxx=Mxx.reshape(-1).contiguous(),
        Myy=Myy.reshape(-1).contiguous(),
        Mzz=Mzz.reshape(-1).contiguous(),
        Mxy=Mxy.reshape(-1).contiguous(),
        Mxz=Mxz.reshape(-1).contiguous(),
        Myz=Myz.reshape(-1).contiguous(),
        skipped_source_indices=skipped,
        si=si_list,
        sj=sj_list,
        sk=sk_list,
        sx_inc=sx_inc_list,
        sy_inc=sy_inc_list,
        sz_inc=sz_inc_list,
        stf_window_nt=cap,
        stf_windowed=windowed,
        included_source_indices=included,
        stf_source_indices=stf_source_indices,
        stf_tstart=stf_tstart,
    )


def _torch_source_window_enabled() -> bool:
    raw = os.environ.get("CGFD3D_SOURCE_WINDOW_TORCH", "1")
    return raw.strip().lower() not in ("0", "off", "false", "no")


def _configure_source_window_threads() -> None:
    raw = os.environ.get("CGFD3D_SOURCE_WINDOW_THREADS", "10")
    text = raw.strip()
    if text == "":
        threads = 10
    else:
        try:
            threads = int(text)
        except ValueError as exc:
            raise ValueError(
                "CGFD3D_SOURCE_WINDOW_THREADS must be a non-negative integer"
            ) from exc
    if threads < 0:
        raise ValueError(
            "CGFD3D_SOURCE_WINDOW_THREADS must be a non-negative integer"
        )
    if threads > 0 and int(torch.get_num_threads()) != threads:
        torch.set_num_threads(threads)


def _torch_angle_moment_order(strike, dip, rake, mu, d_val, area):
    """Vectorized Aki-Richards mu*D*A conversion in output component order."""
    PI_D = math.pi
    dip_pi = (
        (dip.to(torch.float64) / 180.0) * PI_D
    ).to(torch.float32)
    strike_pi = (
        (strike.to(torch.float64) / 180.0) * PI_D
    ).to(torch.float32)
    rake_pi = (
        (rake.to(torch.float64) / 180.0) * PI_D
    ).to(torch.float32)
    sin_dip = torch.sin(dip_pi.to(torch.float64))
    cos_dip = torch.cos(dip_pi.to(torch.float64))
    sin_rake = torch.sin(rake_pi.to(torch.float64))
    cos_rake = torch.cos(rake_pi.to(torch.float64))
    sin_strike = torch.sin(strike_pi.to(torch.float64))
    cos_strike = torch.cos(strike_pi.to(torch.float64))
    sin_2dip = torch.sin(2.0 * dip_pi.to(torch.float64))
    sin_2strike = torch.sin(2.0 * strike_pi.to(torch.float64))
    cos_2dip = torch.cos(2.0 * dip_pi.to(torch.float64))
    cos_2strike = torch.cos(2.0 * strike_pi.to(torch.float64))
    m11 = (-(
        sin_dip * cos_rake * sin_2strike
        + sin_2dip * sin_rake * sin_strike * sin_strike
    )).to(torch.float32)
    m22 = (
        sin_dip * cos_rake * sin_2strike
        - sin_2dip * sin_rake * cos_strike * cos_strike
    ).to(torch.float32)
    m33 = (-(m11 + m22)).to(torch.float32)
    m12 = (
        sin_dip * cos_rake * cos_2strike
        + 0.5 * sin_2dip * sin_rake * sin_2strike
    ).to(torch.float32)
    m13 = (-(
        cos_dip * cos_rake * cos_strike
        + cos_2dip * sin_rake * sin_strike
    )).to(torch.float32)
    m23 = (-(
        cos_dip * cos_rake * sin_strike
        - cos_2dip * sin_rake * cos_strike
    )).to(torch.float32)
    unit = (
        m22, m11, m33,
        (-m13).to(torch.float32), (-m23).to(torch.float32), m12,
    )
    m0 = (mu * d_val).to(torch.float32)
    m0 = (m0 * area).to(torch.float32)
    moms = [m0 * value for value in unit]
    return (moms[0], moms[1], moms[2], moms[5], moms[4], moms[3])


def _build_source_stf_window_torch(
    src_cfg, source_data, active_rows, window_start: int, cap: int,
    t0: float, dt: float, rk_rhs_time: torch.Tensor,
    pin_memory: bool = False,
) -> Optional[Dict[str, Any]]:
    if not _torch_source_window_enabled():
        return None
    if int(src_cfg.stf_given) != 1 or int(src_cfg.cmp_type) != 2:
        return None
    mechanism_type = int(getattr(src_cfg, "mechanism_type", 0))
    if mechanism_type not in (0, 1):
        return None
    if source_data.stf_source_indices is None or source_data.stf_tstart is None:
        return None
    table = src_cfg.sources
    getter = getattr(table, "sample_array", None)
    if not callable(getter):
        return None
    if mechanism_type == 0:
        input_keys = ("m11", "m22", "m33", "m12", "m13", "m23")
    else:
        has_neg = getattr(table, "has_negative_mu", None)
        if callable(has_neg) and bool(has_neg()):
            return None
        input_keys = ("strike", "dip", "rake", "mu", "D", "A")
    inputs = [getter(key) for key in input_keys]
    if any(t is None for t in inputs):
        return None
    nt = int(src_cfg.stf_nt)
    if nt < 4:
        return None
    inputs = [
        t.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for t in inputs
    ]
    if any(int(t.shape[0]) < int(source_data.total_number)
           or int(t.shape[1]) < nt for t in inputs):
        return None
    _configure_source_window_threads()
    input_flats = [t.reshape(-1) for t in inputs]
    nrows = len(active_rows)
    stages = int(source_data.max_stage)
    row_floats = int(cap) * stages
    use_pinned = bool(pin_memory and torch.cuda.is_available())
    out_names = ("Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz")
    outputs = [
        torch.empty(nrows * row_floats, dtype=torch.float32,
                    pin_memory=use_pinned)
        for _ in range(6)
    ]
    active_local = torch.tensor(active_rows, dtype=torch.int64)
    included = source_data.stf_source_indices.to(
        device="cpu", dtype=torch.int64
    ).contiguous()
    active_global = included[active_local]
    it_begin = source_data.it_begin.to(
        device="cpu", dtype=torch.int32
    ).contiguous()
    it_end = source_data.it_end.to(
        device="cpu", dtype=torch.int32
    ).contiguous()
    tstart = source_data.stf_tstart.to(
        device="cpu", dtype=torch.float32
    ).contiguous()
    rk = rk_rhs_time.detach().to(
        device="cpu", dtype=torch.float32
    ).reshape(-1)[:4].to(torch.float32)
    steps = torch.arange(
        window_start, window_start + int(cap), dtype=torch.float32
    )
    dt_t = torch.tensor(float(dt), dtype=torch.float32)
    stf_dt_t = torch.tensor(float(src_cfg.stf_dt), dtype=torch.float32)
    t0_t = torch.tensor(float(t0), dtype=torch.float32)
    ncols = int(cap) * stages
    chunk = 4096 if mechanism_type == 0 else 2048
    for start in range(0, nrows, chunk):
        end = min(nrows, start + chunk)
        m = end - start
        lr = active_local[start:end]
        gids = active_global[start:end]
        ts = tstart[lr]
        itb = it_begin[lr]
        ite = it_end[lr]
        sh = ts - (
            itb.to(torch.float32) * dt_t + t0_t
        )
        t = (
            steps.view(1, int(cap), 1) * dt_t
            + rk.view(1, 1, 4) * dt_t
            - sh.view(m, 1, 1)
        )
        q = (t - ts.view(m, 1, 1)) / stf_dt_t
        idx = torch.trunc(q.to(torch.float64) + 0.5).to(torch.int64)
        idx = torch.clamp(idx, max=nt - 1)
        t_f = t.reshape(m, ncols)
        idx_f = idx.reshape(m, ncols)
        cond_int = (idx_f >= 1) & (idx_f + 2 <= nt - 1)
        cond_left = idx_f < 1
        k_list = []
        nodes = []
        for d in range(4):
            k_int = idx_f - 1 + d
            k_left = torch.full_like(idx_f, d)
            k_right = torch.full_like(idx_f, nt - 4 + d)
            k_d = torch.where(
                cond_int, k_int,
                torch.where(cond_left, k_left, k_right),
            ).to(torch.int64)
            k_list.append(k_d)
            nodes.append(
                ts.view(m, 1)
                + k_d.to(torch.float32) * stf_dt_t
            )
        weights = []
        for d in range(4):
            lx = torch.ones_like(t_f)
            for j in range(4):
                if j == d:
                    continue
                lx = (lx * (t_f - nodes[j])) / (nodes[d] - nodes[j])
            weights.append(lx)
        active_mask = (
            (steps.view(1, int(cap), 1) >= itb.view(m, 1, 1).to(torch.float32))
            & (steps.view(1, int(cap), 1) <= ite.view(m, 1, 1).to(torch.float32))
        ).expand(m, int(cap), stages).reshape(m, ncols)
        base = gids.view(m, 1) * nt
        out_lo = start * row_floats
        out_hi = end * row_floats
        if mechanism_type == 0:
            for c in range(6):
                acc = None
                flat = input_flats[c]
                for d in range(4):
                    inds = (base + k_list[d]).reshape(-1)
                    vals = torch.take(flat, inds).view(m, ncols)
                    term = weights[d] * vals
                    acc = term if acc is None else acc + term
                acc = torch.where(
                    active_mask, acc, torch.zeros_like(acc)
                )
                outputs[c][out_lo:out_hi] = acc.reshape(-1)
        else:
            accs = [None] * 6
            for d in range(4):
                inds = (base + k_list[d]).reshape(-1)
                angle_vals = [
                    torch.take(flat, inds).view(m, ncols)
                    for flat in input_flats
                ]
                moments = _torch_angle_moment_order(*angle_vals)
                wd = weights[d]
                for c in range(6):
                    term = wd * moments[c]
                    accs[c] = term if d == 0 else accs[c] + term
            for c in range(6):
                acc = torch.where(
                    active_mask, accs[c], torch.zeros_like(accs[c])
                )
                outputs[c][out_lo:out_hi] = acc.reshape(-1)
    out: Dict[str, Any] = {"active_rows": list(active_rows)}
    for name, tensor in zip(out_names, outputs):
        out[name] = tensor
    return out


def build_source_stf_window(src_cfg, source_data, grid, t0: float,
                            dt: float, rk_rhs_time: torch.Tensor,
                            window_start: int,
                            mu3d: Any = None,
                            pin_memory: bool = False) -> Optional[Dict[str, Any]]:
    """Build one compact global-time STF window for a windowed plan.

    Only local sources whose ``[it_begin, it_end]`` intersects the window are
    included.  ``active_rows`` lists their row indices in the full local
    source ordering; component arrays have shape
    ``(len(active_rows), window_nt, 4)`` flattened.
    """
    if not source_data.stf_windowed:
        raise ValueError("source data is not windowed")
    cap = int(source_data.stf_window_nt)
    window_start = int(window_start)
    window_end = window_start + cap - 1
    num_here = int(source_data.total_number)
    active_rows = [
        row for row in range(num_here)
        if max(int(source_data.it_begin[row]), window_start)
        <= min(int(source_data.it_end[row]), window_end)
    ]
    if not active_rows:
        return None
    torch_out = _build_source_stf_window_torch(
        src_cfg, source_data, active_rows, window_start, cap,
        t0, dt, rk_rhs_time, pin_memory=pin_memory,
    )
    if torch_out is not None:
        return torch_out
    nrows = len(active_rows)
    force_active = int(source_data.force_actived) == 1
    moment_active = int(source_data.moment_actived) == 1
    empty = lambda: torch.empty(0, dtype=torch.float32)
    if force_active:
        Fx = torch.zeros((nrows, cap, 4), dtype=torch.float32)
        Fy = torch.zeros_like(Fx)
        Fz = torch.zeros_like(Fx)
    else:
        Fx = Fy = Fz = empty()
    if moment_active:
        Mxx = torch.zeros((nrows, cap, 4), dtype=torch.float32)
        Myy = torch.zeros_like(Mxx)
        Mzz = torch.zeros_like(Mxx)
        Mxy = torch.zeros_like(Mxx)
        Mxz = torch.zeros_like(Mxx)
        Myz = torch.zeros_like(Mxx)
    else:
        Mxx = Myy = Mzz = Mxy = Mxz = Myz = empty()
    _fill_source_stf_window(
        grid, src_cfg, source_data.included_source_indices,
        source_data.it_begin, source_data.it_end,
        source_data.si, source_data.sj, source_data.sk,
        t0, dt, rk_rhs_time,
        Fx, Fy, Fz, Mxx, Myy, Mzz, Mxy, Mxz, Myz,
        window_start=window_start, mu3d=mu3d,
        row_indices=active_rows, cap=cap,
    )
    out: Dict[str, Any] = {"active_rows": active_rows}
    if force_active:
        out.update({
            "Fx": Fx.reshape(-1).contiguous(),
            "Fy": Fy.reshape(-1).contiguous(),
            "Fz": Fz.reshape(-1).contiguous(),
        })
    if moment_active:
        out.update({
            "Mxx": Mxx.reshape(-1).contiguous(),
            "Myy": Myy.reshape(-1).contiguous(),
            "Mzz": Mzz.reshape(-1).contiguous(),
            "Mxy": Mxy.reshape(-1).contiguous(),
            "Mxz": Mxz.reshape(-1).contiguous(),
            "Myz": Myz.reshape(-1).contiguous(),
        })
    return out
