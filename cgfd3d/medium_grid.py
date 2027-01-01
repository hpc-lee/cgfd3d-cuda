"""Vectorized CPU PyTorch implementation of 3D grid-media discretization.

The regular-grid reader (``cgfd3d.io.media.read_grid_media_file``) has
already selected the interface mesh covering the local calculation grid.
This module performs the pointwise bilinear interpolation (``loc``) and the
boundary-cell submesh arithmetic/harmonic averaging (``har``/``ari``) with
FP32 operation ordering.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Tuple

import torch

from .medium_common import (
    F32,
    F64,
    FLT_EPSILON,
    FLT_MAX,
    bilinear_all,
    bilinear_gather,
    check_mesh_range,
    find_last_ge,
    inputs_bounds,
    inputs_layout,
    layer_membership,
    make_bilinear_meta,
    make_xy_vectors,
    para2tti,
    para2vti,
    seq_add_double_to_f32,
    seq_add_f32,
)
from .io.media import (
    ACOUSTIC_ISOTROPIC,
    ANISO_COMPONENT_NAMES,
    ELASTIC_ANISO_CIJ,
    ELASTIC_ISOTROPIC,
    ELASTIC_TTI_BOND,
    ELASTIC_TTI_THOMSEN,
    ELASTIC_VTI_CIJ,
    ELASTIC_VTI_PREM,
    ELASTIC_VTI_THOMSEN,
    MEDIA_FIELDS,
    ONE_COMPONENT,
    read_grid_media_file,
)

NG_SUB = 8
_NSG = (NG_SUB + 1) ** 3
_MIXED_ELEMENT_BUDGET = 1_000_000

_VTI_TYPES = (ELASTIC_VTI_PREM, ELASTIC_VTI_THOMSEN, ELASTIC_VTI_CIJ)
_TTI_TYPES = (ELASTIC_TTI_THOMSEN, ELASTIC_TTI_BOND, ELASTIC_ANISO_CIJ)


from . import medium_cuda


def _model_setup(model: Dict[str, Any]):
    mt = int(model["media_type_code"])
    props = list(MEDIA_FIELDS[mt])
    fields: Dict[str, torch.Tensor] = {}
    for name in ["elevation"] + props:
        if name not in model["fields"]:
            raise RuntimeError("missing grid media field: " + name)
        fields[name] = model["fields"][name].detach().to(
            dtype=F32
        ).cpu().contiguous()
    xvec, yvec = make_xy_vectors(model)
    return mt, props, fields, xvec, yvec


def _layer_indices(model: Dict[str, Any]) -> List[int]:
    ngz = [int(v) for v in model["NGz"]]
    out = []
    cum = 0
    for i in range(int(model["NL"]) - 1):
        cum += ngz[i]
        out.append(cum)
    return out


def _check_kind_mt(kind: int, mt: int, fn: str) -> None:
    ok = False
    if kind == 0:
        ok = mt == ONE_COMPONENT
        wanted = "one_component"
    elif kind == 1:
        ok = mt == ACOUSTIC_ISOTROPIC
        wanted = "acoustic_isotropic"
    elif kind == 2:
        ok = mt == ELASTIC_ISOTROPIC
        wanted = "elastic_isotropic"
    elif kind == 3:
        ok = mt in _VTI_TYPES
        wanted = "elastic_vti_prem, elastic_vti_thomsen or elastic_vti_cij"
    elif kind == 4:
        ok = mt in (ELASTIC_ISOTROPIC,) + _VTI_TYPES + _TTI_TYPES
        wanted = "isotropic, VTI, TTI or anisotropic cij"
    else:
        raise RuntimeError(f"unsupported medium kind: {kind}")
    if not ok:
        raise RuntimeError(
            f"Error: media_type is not supported by {fn} "
            f"(expected {wanted})"
        )


def _half_grid_curv(x: torch.Tensor, y: torch.Tensor,
                    z: torch.Tensor):
    """GenerateHalfGrid for GRID_CURV: 8-corner average in exact order."""
    def corner_sum(g: torch.Tensor) -> torch.Tensor:
        t = g[:-1, :-1, :-1] + g[:-1, :-1, 1:]
        t = t + g[:-1, 1:, 1:]
        t = t + g[:-1, 1:, :-1]
        t = t + g[1:, :-1, :-1]
        t = t + g[1:, :-1, 1:]
        t = t + g[1:, 1:, 1:]
        t = t + g[1:, 1:, :-1]
        return t

    nz, ny, nx = x.shape
    hx = x.clone()
    hy = y.clone()
    hz = z.clone()
    if nz > 1 and ny > 1 and nx > 1:
        hx[:-1, :-1, :-1] = (corner_sum(x).to(F64) / 8.0).to(F32)
        hy[:-1, :-1, :-1] = (corner_sum(y).to(F64) / 8.0).to(F32)
        hz[:-1, :-1, :-1] = (corner_sum(z).to(F64) / 8.0).to(F32)
    return hx, hy, hz


def _mark_layers_curv(hx, hy, hz, model, fields, xvec, yvec) -> torch.Tensor:
    nl = int(model["NL"])
    ngz = [int(v) for v in model["NGz"]]
    rows = []
    cum = 0
    for li in range(nl):
        rows.append(cum)
        cum += ngz[li]
    row_idx = torch.tensor(rows, dtype=torch.int64)
    elev_fields = fields["elevation"][row_idx].contiguous()
    flat_x = hx.reshape(-1)
    flat_y = hy.reshape(-1)
    flat_z = hz.reshape(-1)
    total = flat_x.numel()
    out = torch.empty(total, dtype=torch.int64)
    chunk = max(1024, min(65536, 1_000_000 // max(nl, 1)))
    for start in range(0, total, chunk):
        end = min(total, start + chunk)
        meta = make_bilinear_meta(
            flat_x[start:end], flat_y[start:end], xvec, yvec
        )
        elev = bilinear_all(elev_fields, meta)
        mi = find_last_ge(flat_z[start:end], elev)
        above = mi == -1
        if bool(above.any()):
            mi2 = find_last_ge(elev[0], elev)
            mi = torch.where(above, mi2, mi)
        out[start:end] = mi
    return out.reshape(hz.shape[0], hz.shape[1], hz.shape[2])


def _eval_grid_points(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                      model: Dict[str, Any]) -> Tuple[
                          Dict[str, torch.Tensor], torch.Tensor,
                          torch.Tensor, torch.Tensor]:
    """Evaluate raw grid-medium properties at 1D coordinates."""
    mt, props, fields, xvec, yvec = _model_setup(model)
    ni = int(model["NI"])
    layer_indx = _layer_indices(model)
    p_total = x.numel()
    raw = {name: torch.empty(p_total, dtype=F32) for name in props}
    mi_orig = torch.empty(p_total, dtype=torch.int64)
    middle_out = torch.empty(p_total, dtype=torch.bool)
    on_out = torch.empty(p_total, dtype=torch.bool)
    elev_field = fields["elevation"]
    chunk = max(
        1024, min(65536, 1_000_000 // max(ni, len(props), 1))
    )
    for start in range(0, p_total, chunk):
        end = min(p_total, start + chunk)
        xq = x[start:end].to(F32)
        yq = y[start:end].to(F32)
        zq = z[start:end].to(F32)
        check_mesh_range(xq, yq, model)
        meta = make_bilinear_meta(xq, yq, xvec, yvec)
        elev = bilinear_all(elev_field, meta)
        mi = find_last_ge(zq, elev)
        above = mi == -1
        last = mi == (ni - 1)
        middle = (~above) & (~last)
        ar = torch.arange(end - start, dtype=torch.int64)
        mi_c = mi.clamp(min=0, max=ni - 1)
        e_m = elev[mi_c, ar]
        dis_r = torch.full((end - start,), 0.5, dtype=F32)
        if ni > 1:
            mi_mid = mi.clamp(min=0, max=ni - 2)
            e_mid = elev[mi_mid, ar]
            e_mid1 = elev[mi_mid + 1, ar]
            diff = e_mid1 - e_mid
            cond = middle & (diff.abs().to(F64) > 1e-6)
            safe_diff = torch.where(cond, diff, torch.ones_like(diff))
            ratio = (zq - e_mid) / safe_diff
            dis_r = torch.where(cond, ratio, dis_r)
        member = layer_membership(mi, layer_indx)
        close_m = (e_m - zq).abs() < FLT_EPSILON
        on_boundary = middle & (mi > 0) & member & close_m
        work_mi = torch.where(on_boundary, mi - 1, mi)
        dis_r = torch.where(
            on_boundary, torch.full_like(dis_r, 0.5), dis_r
        )
        if ni > 1:
            mi2 = find_last_ge(elev[0], elev)
        else:
            mi2 = torch.zeros_like(mi)
        special = torch.where(above, mi2, mi).clamp(min=0, max=ni - 1)
        r0 = work_mi.clamp(min=0, max=ni - 1)
        r1 = (work_mi + 1).clamp(min=0, max=ni - 1)
        for name in props:
            field = fields[name]
            v0 = bilinear_gather(field, r0, meta)
            v1 = bilinear_gather(field, r1, meta)
            vm = v0 + (v1 - v0) * dis_r
            vs = bilinear_gather(field, special, meta)
            raw[name][start:end] = torch.where(middle, vm, vs)
        on_inter = (mi >= 0) & member & close_m
        mi_orig[start:end] = mi
        middle_out[start:end] = middle
        on_out[start:end] = on_inter
    if mt == ELASTIC_ISOTROPIC:
        vp = raw["vp"].to(F64)
        vs = raw["vs"].to(F64)
        bad = middle_out & (vp <= math.sqrt(2.0) * vs)
        if bool(bad.any()):
            raise RuntimeError(
                "Error: vp must larger than sqrt(2)*vs! "
                "please check the md3grd file!"
            )
    return raw, mi_orig, middle_out, on_out


def _loc_convert(kind: int, mt: int,
                 raw: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if kind == 0:
        return {"var": raw["var"]}
    if kind == 1:
        rho = raw["rho"]
        vp = raw["vp"]
        kappa = (vp * vp) * rho
        return {"rho": rho, "kappa": kappa}
    if kind == 2:
        rho = raw["rho"]
        vp = raw["vp"]
        vs = raw["vs"]
        mu = (vs * vs) * rho
        vp2rho = (vp * vp) * rho
        lam = (vp2rho.to(F64) - 2.0 * mu.to(F64)).to(F32)
        return {"rho": rho, "lambda": lam, "mu": mu}
    if kind == 3:
        c11, c33, c55, c66, c13, rho = para2vti(raw, mt)
        return {
            "rho": rho, "c11": c11, "c13": c13,
            "c33": c33, "c55": c55, "c66": c66,
        }
    if kind == 4:
        rho = raw["rho"]
        zeros = torch.zeros_like(rho)
        if mt == ELASTIC_ISOTROPIC:
            vp = raw["vp"]
            vs = raw["vs"]
            mu = (vs * vs) * rho
            vp2rho = (vp * vp) * rho
            lam = (vp2rho.to(F64) - 2.0 * mu.to(F64)).to(F32)
            c11 = (lam.to(F64) + 2.0 * mu.to(F64)).to(F32)
            return {
                "rho": rho, "c11": c11, "c12": lam, "c13": lam,
                "c14": zeros, "c15": zeros, "c16": zeros,
                "c22": c11, "c23": lam, "c24": zeros, "c25": zeros,
                "c26": zeros,
                "c33": c11, "c34": zeros, "c35": zeros, "c36": zeros,
                "c44": mu, "c45": zeros, "c46": zeros,
                "c55": mu, "c56": zeros, "c66": mu,
            }
        if mt in _VTI_TYPES:
            c11, c33, c55, c66, c13, rho = para2vti(raw, mt)
            c12 = (c11.to(F64) - 2.0 * c66.to(F64)).to(F32)
            zeros = torch.zeros_like(rho)
            return {
                "rho": rho, "c11": c11, "c12": c12, "c13": c13,
                "c14": zeros, "c15": zeros, "c16": zeros,
                "c22": c11, "c23": c13, "c24": zeros, "c25": zeros,
                "c26": zeros,
                "c33": c33, "c34": zeros, "c35": zeros, "c36": zeros,
                "c44": c55, "c45": zeros, "c46": zeros,
                "c55": c55, "c56": zeros, "c66": c66,
            }
        cij, rho = para2tti(raw, mt)
        out = {"rho": rho}
        out.update(cij)
        return out
    raise RuntimeError(f"unsupported medium kind: {kind}")


def _grid_ari_divides_float(kind: int) -> bool:
    return kind in (0, 1, 2, 3, 4)


def _iso_post_aniso(rho, lam, mu):
    zeros = torch.zeros_like(rho)
    c11 = (lam.to(F64) + 2.0 * mu.to(F64)).to(F32)
    return {
        "rho": rho, "c11": c11, "c12": lam, "c13": lam,
        "c14": zeros, "c15": zeros, "c16": zeros,
        "c22": c11, "c23": lam, "c24": zeros, "c25": zeros,
        "c26": zeros,
        "c33": c11, "c34": zeros, "c35": zeros, "c36": zeros,
        "c44": mu, "c45": zeros, "c46": zeros,
        "c55": mu, "c56": zeros, "c66": mu,
    }


def _vti_post_aniso(rho, c11, c13, c33, c55, c66):
    zeros = torch.zeros_like(rho)
    c12 = (c11.to(F64) - 2.0 * c66.to(F64)).to(F32)
    return {
        "rho": rho, "c11": c11, "c12": c12, "c13": c13,
        "c14": zeros, "c15": zeros, "c16": zeros,
        "c22": c11, "c23": c13, "c24": zeros, "c25": zeros,
        "c26": zeros,
        "c33": c33, "c34": zeros, "c35": zeros, "c36": zeros,
        "c44": c55, "c45": zeros, "c46": zeros,
        "c55": c55, "c56": zeros, "c66": c66,
    }


def _grid_average_mixed(kind: int, mt: int, method: str,
                        raw_sub: Dict[str, torch.Tensor],
                        on_sub: torch.Tensor, ncell: int
                        ) -> Dict[str, torch.Tensor]:
    """Average mixed cells from flattened raw subgrid properties."""
    avg_kind = kind
    post = None
    if kind == 4 and mt == ELASTIC_ISOTROPIC:
        avg_kind = 2
        post = "iso"
    elif kind == 4 and mt in _VTI_TYPES:
        avg_kind = 3
        post = "vti"
    conv_flat = _loc_convert(avg_kind, mt, raw_sub)
    conv = {k: v.reshape(ncell, _NSG) for k, v in conv_flat.items()}
    if on_sub is not None:
        on = on_sub.reshape(ncell, _NSG)
        valid = ~on
        num_dis = (_NSG - on.sum(dim=1)).to(F64)
        num_dis_f = num_dis.to(F32)
    else:
        valid = None
        num_dis = torch.full((ncell,), float(_NSG), dtype=F64)
        num_dis_f = torch.full((ncell,), float(_NSG), dtype=F32)

    def _t(x, t):
        return x[:, t]

    def _v(t):
        return valid[:, t] if valid is not None else None

    def _finish(out):
        if post == "iso":
            return _iso_post_aniso(
                out["rho"], out["lambda"], out["mu"]
            )
        if post == "vti":
            return _vti_post_aniso(
                out["rho"], out["c11"], out["c13"], out["c33"],
                out["c55"], out["c66"],
            )
        return out

    if avg_kind == 0:
        var = conv["var"]
        if method == "ari":
            acc = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                acc = seq_add_f32(acc, _t(var, t), _v(t))
            return {"var": acc / num_dis_f}
        acc = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            term = 1.0 / _t(var, t).to(F64)
            acc = seq_add_double_to_f32(acc, term, _v(t))
        return {"var": ((num_dis * 1.0) / acc.to(F64)).to(F32)}

    if avg_kind == 1:
        rho = conv["rho"]
        prod = conv["kappa"]  # vp*vp*rho
        if method == "ari":
            ari_rho = torch.zeros(ncell, dtype=F32)
            ari_k = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                v = _v(t)
                ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
                ari_k = seq_add_f32(ari_k, _t(prod, t), v)
            return {"rho": ari_rho / num_dis_f, "kappa": ari_k / num_dis_f}
        ari_rho = torch.zeros(ncell, dtype=F32)
        har_k = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            v = _v(t)
            ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
            term = 1.0 / _t(prod, t).to(F64)
            har_k = seq_add_double_to_f32(har_k, term, v)
        rho_out = ari_rho / num_dis_f
        kappa_out = ((1.0 * num_dis) / har_k.to(F64)).to(F32)
        return {"rho": rho_out, "kappa": kappa_out}

    if avg_kind == 2:
        rho = conv["rho"]
        lam = conv["lambda"]
        mu = conv["mu"]
        if method == "ari":
            ari_rho = torch.zeros(ncell, dtype=F32)
            ari_lam = torch.zeros(ncell, dtype=F32)
            ari_mu = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                v = _v(t)
                ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
                ari_lam = seq_add_f32(ari_lam, _t(lam, t), v)
                ari_mu = seq_add_f32(ari_mu, _t(mu, t), v)
            den = num_dis * 1.0
            return _finish({
                "rho": (ari_rho.to(F64) / den).to(F32),
                "lambda": (ari_lam.to(F64) / den).to(F32),
                "mu": (ari_mu.to(F64) / den).to(F32),
            })
        ari_rho = torch.zeros(ncell, dtype=F32)
        har_k = torch.zeros(ncell, dtype=F32)
        har_mu = torch.zeros(ncell, dtype=F32)
        two_thirds = 2.0 / 3.0
        for t in range(_NSG):
            v = _v(t)
            lt = _t(lam, t)
            mt_ = _t(mu, t)
            ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
            term_k = 1.0 / (
                lt.to(F64) + two_thirds * mt_.to(F64)
            )
            har_k = seq_add_double_to_f32(har_k, term_k, v)
            term_mu = 1.0 / mt_.to(F64)
            har_mu = seq_add_double_to_f32(har_mu, term_mu, v)
        har_mu = ((1.0 * num_dis) / har_mu.to(F64)).to(F32)
        har_k = ((1.0 * num_dis) / har_k.to(F64)).to(F32)
        ari_rho = ari_rho / num_dis_f
        lam_out = (har_k.to(F64) - two_thirds * har_mu.to(F64)).to(F32)
        return _finish({"rho": ari_rho, "lambda": lam_out, "mu": har_mu})

    if avg_kind == 3:
        names = ["c11", "c13", "c33", "c55", "c66"]
        rho = conv["rho"]
        if method == "ari":
            acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
            ari_rho = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                v = _v(t)
                ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
                for n in names:
                    acc[n] = seq_add_f32(acc[n], _t(conv[n], t), v)
            out = {n: acc[n] / num_dis_f for n in names}
            out["rho"] = ari_rho / num_dis_f
            return _finish(out)
        acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
        ari_rho = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            v = _v(t)
            ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
            for n in names:
                term = 1.0 / _t(conv[n], t).to(F64)
                acc[n] = seq_add_double_to_f32(acc[n], term, v)
        out = {}
        for n in names:
            out[n] = ((1.0 * num_dis) / acc[n].to(F64)).to(F32)
        out["rho"] = ari_rho / num_dis_f
        return _finish(out)

    if avg_kind == 4:
        names = [n for n in ANISO_COMPONENT_NAMES if n != "rho"]
        rho = conv["rho"]
        if method == "ari":
            acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
            ari_rho = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                v = _v(t)
                ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
                for n in names:
                    acc[n] = seq_add_f32(acc[n], _t(conv[n], t), v)
            out = {n: acc[n] / num_dis_f for n in names}
            out["rho"] = ari_rho / num_dis_f
            return out
        acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
        ari_rho = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            v = _v(t)
            ari_rho = seq_add_f32(ari_rho, _t(rho, t), v)
            for n in names:
                term = 1.0 / _t(conv[n], t).to(F64)
                acc[n] = seq_add_double_to_f32(acc[n], term, v)
        out = {}
        for n in names:
            out[n] = ((1.0 * num_dis) / acc[n].to(F64)).to(F32)
        out["rho"] = ari_rho / num_dis_f
        return out
    raise RuntimeError(f"unsupported medium kind: {kind}")


def _subgrid_indices():
    ar = torch.arange(NG_SUB + 1, dtype=F32)
    i_idx = ar.repeat((NG_SUB + 1) ** 2)
    j_idx = ar.repeat_interleave(NG_SUB + 1).repeat(NG_SUB + 1)
    k_idx = ar.repeat_interleave((NG_SUB + 1) ** 2)
    return i_idx, j_idx, k_idx


def _make_subgrid(hx, hy, hz, k_idx, j_idx, i_idx, nx):
    sx = nx * hy.shape[1]
    hx_f = hx.reshape(-1)
    hy_f = hy.reshape(-1)
    hz_f = hz.reshape(-1)
    base = i_idx + j_idx * nx + k_idx * sx
    idx_list = [
        base - 1 - nx - sx, base - nx - sx, base - sx, base - 1 - sx,
        base - 1 - nx, base - nx, base, base - 1,
    ]
    mv = []
    for idx in idx_list:
        mv.append(torch.stack([hx_f[idx], hy_f[idx], hz_f[idx]], dim=-1))
    # mv[k] has shape (C, 3)
    v0, v1, v2, v3, v4, v5, v6, v7 = [m.unsqueeze(1) for m in mv]
    ii, jj, kk = _subgrid_indices()
    ii = ii.reshape(1, _NSG, 1)
    jj = jj.reshape(1, _NSG, 1)
    kk = kk.reshape(1, _NSG, 1)
    lx00 = v0 + ((v1 - v0) / 8.0) * ii
    lx10 = v3 + ((v2 - v3) / 8.0) * ii
    lx01 = v4 + ((v5 - v4) / 8.0) * ii
    lx11 = v7 + ((v6 - v7) / 8.0) * ii
    lxy0 = lx00 + ((lx10 - lx00) / 8.0) * jj
    lxy1 = lx01 + ((lx11 - lx01) / 8.0) * jj
    sub = lxy0 + ((lxy1 - lxy0) / 8.0) * kk
    return sub  # (C, 729, 3)


def _mixed_cells_from_mater(mater: torch.Tensor, nx: int):
    nz, ny, _ = mater.shape
    if nz < 3 or ny < 3 or nx < 3:
        empty = torch.zeros(0, dtype=torch.int64)
        return empty, empty, empty
    v0 = mater[:-2, :-2, :-2]
    v1 = mater[:-2, :-2, 1:-1]
    v2 = mater[:-2, 1:-1, 1:-1]
    v3 = mater[:-2, 1:-1, :-2]
    v4 = mater[1:-1, :-2, :-2]
    v5 = mater[1:-1, :-2, 1:-1]
    v6 = mater[1:-1, 1:-1, 1:-1]
    v7 = mater[1:-1, 1:-1, :-2]
    corners = torch.stack([v0, v1, v2, v3, v4, v5, v6, v7], dim=-1)
    any_neg = (corners == -1).any(dim=-1)
    mn = corners.min(dim=-1).values
    mx = corners.max(dim=-1).values
    mixed = (~any_neg) & (mn != mx)
    kd, jd, id_ = torch.nonzero(mixed, as_tuple=True)
    # slice index (kd,jd,id) corresponds to center (kd+1,jd+1,id+1)
    return kd + 1, jd + 1, id_ + 1


def evaluate_grid(inputs, model: Dict[str, Any], kind: int,
                  method: str = "loc") -> Dict[str, torch.Tensor]:
    """Discretize a 3D regular-grid medium model onto the grid."""
    fn = {
        0: "media_grid2model_onecmp()",
        1: "media_grid2model_ac_iso()",
        2: "media_grid2model_el_iso()",
        3: "media_grid2model_el_vti()",
        4: "media_grid2model_el_aniso()",
    }.get(int(kind), "media_grid2model")
    mt, props, fields, xvec, yvec = _model_setup(model)
    _check_kind_mt(int(kind), mt, fn)
    method = str(method)
    if method == "tti":
        raise RuntimeError("Error: equivalent method 'tti' is not supported")
    if method not in ("loc", "har", "ari"):
        raise RuntimeError(
            "Error: Wrong parametrized method " + method
        )
    if method != "loc" and int(model["NL"]) < 2:
        warnings.warn(
            f"There is {int(model['NL'])} layer, can not apply equivalent "
            "medium method, the loc method is applied.",
            RuntimeWarning, stacklevel=2,
        )
        method = "loc"
    coords = inputs_layout(inputs)
    nz, ny, nx = coords["nz"], coords["ny"], coords["nx"]
    if medium_cuda.enabled(nz * ny * nx) and int(model["NL"]) <= 64:
        return medium_cuda.evaluate_grid(
            inputs, model, int(kind), method, coords, mt, props, fields
        )
    x = coords["x"]
    y = coords["y"]
    z = coords["z"]
    raw, _mi, _mid, on_inter = _eval_grid_points(
        x.reshape(-1), y.reshape(-1), z.reshape(-1), model
    )
    comps_flat = _loc_convert(int(kind), mt, raw)
    if method == "loc":
        return {
            name: val.reshape(nz, ny, nx).contiguous()
            for name, val in comps_flat.items()
        }
    if int(model["NL"]) < 2:
        warnings.warn(
            f"There is {int(model['NL'])} layer, can not apply equivalent "
            "medium method, the loc method is applied.",
            RuntimeWarning, stacklevel=2,
        )
        return {
            name: val.reshape(nz, ny, nx).contiguous()
            for name, val in comps_flat.items()
        }

    hx, hy, hz = _half_grid_curv(x, y, z)
    mater = _mark_layers_curv(hx, hy, hz, model, fields, xvec, yvec)
    k_idx, j_idx, i_idx = _mixed_cells_from_mater(mater, nx)
    ncells = int(k_idx.numel())
    out = {
        name: val.reshape(nz, ny, nx).clone()
        for name, val in comps_flat.items()
    }
    if ncells == 0:
        return {k: v.contiguous() for k, v in out.items()}

    sx = nx * ny
    cell_flat = i_idx + j_idx * nx + k_idx * sx
    budget = max(1, _MIXED_ELEMENT_BUDGET // (_NSG * max(len(props), 1)))
    for start in range(0, ncells, budget):
        end = min(ncells, start + budget)
        ck = k_idx[start:end]
        cj = j_idx[start:end]
        ci = i_idx[start:end]
        sub = _make_subgrid(hx, hy, hz, ck, cj, ci, nx)
        sub_x = sub[:, :, 0].reshape(-1)
        sub_y = sub[:, :, 1].reshape(-1)
        sub_z = sub[:, :, 2].reshape(-1)
        raw_sub, _mi_s, _mid_s, on_sub = _eval_grid_points(
            sub_x, sub_y, sub_z, model
        )
        vals = _grid_average_mixed(
            int(kind), mt, method, raw_sub, on_sub, end - start
        )
        idx = cell_flat[start:end]
        for name, val in vals.items():
            out[name].reshape(-1)[idx] = val
    return {k: v.contiguous() for k, v in out.items()}


def evaluate_grid_one_component(inputs, model: Dict[str, Any],
                                method: str = "loc") -> torch.Tensor:
    comps = evaluate_grid(inputs, model, 0, method)
    return comps["var"]


def build_grid_components(inputs, params: Dict[str, Any]
                          ) -> Dict[str, torch.Tensor]:
    """Build grid-medium components for the requested medium kind."""
    kind = int(params.get("kind", params.get("medium_kind", 0)))
    if kind == 5:
        # Viscoelastic main model is elastic isotropic; GMB/Graves Q
        # handling is orchestrated by cgfd3d.medium.build_medium.
        eval_kind = 2
    else:
        eval_kind = kind
    if "grid_model" in params:
        model = params["grid_model"]
    else:
        if "grid_file" not in params:
            raise RuntimeError(
                "medium.input 'grid' requires grid_model or grid_file"
            )
        coords = inputs_layout(inputs)
        xmin, xmax, ymin, ymax = inputs_bounds(inputs, coords)
        model = read_grid_media_file(
            str(params["grid_file"]), xmin, xmax, ymin, ymax
        )
    method = str(
        params.get("equivalent_method", params.get("average_method", "loc"))
    )
    return evaluate_grid(inputs, model, eval_kind, method)
