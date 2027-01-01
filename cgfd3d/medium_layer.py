"""Vectorized CPU PyTorch implementation of 3D layered-media discretization.

The ``.md3lay`` reader has already loaded the uniform interface mesh and the
base/gradient/power property curves.  This module evaluates the analytical
layer profiles (``loc``) and the submesh cell averaging (``har``/``ari``)
with FP32/double operation ordering.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch

from .medium_common import (
    F32,
    F64,
    FLT_EPSILON,
    bilinear_all,
    bilinear_gather,
    check_mesh_range,
    find_first_ge,
    find_last_ge,
    gather_rows,
    inputs_bounds,
    inputs_layout,
    make_bilinear_meta,
    make_xy_vectors,
    pow_double_c,
    seq_add_double_to_f32,
    seq_add_f32,
)
from . import medium_grid as mg
from .io.media import (
    ANISO_COMPONENT_NAMES,
    ELASTIC_ISOTROPIC,
    MEDIA_FIELDS,
    read_layer_media_file,
)

_NSG = mg._NSG


from . import medium_cuda


def _model_setup(model: Dict[str, Any]):
    mt = int(model["media_type_code"])
    props = list(MEDIA_FIELDS[mt])
    row_fields = ["elevation"]
    for name in props:
        row_fields.extend([name, name + "_grad", name + "_pow"])
    fields: Dict[str, torch.Tensor] = {}
    for name in row_fields:
        if name not in model["fields"]:
            raise RuntimeError("missing layer media field: " + name)
        fields[name] = model["fields"][name].detach().to(
            dtype=F32
        ).cpu().contiguous()
    xvec, yvec = make_xy_vectors(model)
    return mt, props, fields, xvec, yvec


def _eval_layer_points(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                       model: Dict[str, Any]) -> Tuple[
                           Dict[str, torch.Tensor], torch.Tensor,
                           torch.Tensor, torch.Tensor]:
    mt, props, fields, xvec, yvec = _model_setup(model)
    ni = int(model["NI"])
    p_total = x.numel()
    raw = {name: torch.empty(p_total, dtype=F32) for name in props}
    mi_orig = torch.empty(p_total, dtype=torch.int64)
    below_out = torch.empty(p_total, dtype=torch.bool)
    on_out = torch.empty(p_total, dtype=torch.bool)
    elev_field = fields["elevation"]
    chunk = max(
        1024, min(65536, 1_000_000 // max(ni, len(props) * 3, 1))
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
        below = ~above
        mi_c = mi.clamp(min=0, max=ni - 1)
        ar = torch.arange(end - start, dtype=torch.int64)
        e_m = elev[mi_c, ar]
        dz = e_m - zq
        if ni > 1:
            mi2 = find_last_ge(elev[0], elev)
        else:
            mi2 = torch.zeros_like(mi)
        mi2_c = mi2.clamp(min=0, max=ni - 1)
        dz_safe = torch.where(below, dz, torch.zeros_like(dz))
        for name in props:
            base_b = bilinear_gather(fields[name], mi_c, meta)
            base_a = bilinear_gather(fields[name], mi2_c, meta)
            grad = bilinear_gather(fields[name + "_grad"], mi_c, meta)
            pwr = bilinear_gather(fields[name + "_pow"], mi_c, meta)
            pwr_safe = torch.where(below, pwr, torch.zeros_like(pwr))
            p = pow_double_c(dz_safe, pwr_safe)
            below_val = (
                base_b.to(F64) + p * grad.to(F64)
            ).to(F32)
            raw[name][start:end] = torch.where(above, base_a, below_val)

        if mt == ELASTIC_ISOTROPIC:
            vp = raw["vp"][start:end].to(F64)
            vs = raw["vs"][start:end].to(F64)
            bad = below & (vp <= vs * math.sqrt(2.0))
            if bool(bad.any()):
                raise RuntimeError(
                    "Error: vp must larger than sqrt(2)*vs! "
                    "please check the input md3lay file!"
                )

        # Near-interface averaging triggers for |dz| < 1.0 model length unit.
        close_m = (e_m - zq).abs() < 1.0
        avg0 = below & (dz.abs() < 1.0)
        if bool(avg0.any()):
            first = find_first_ge(zq, elev)
            new_mi = first - 1
            valid_new = avg0 & (new_mi >= 0)
            if bool(valid_new.any()):
                nm_c = new_mi.clamp(min=0, max=ni - 1)
                e_new = elev[nm_c, ar]
                dz2 = e_new - zq
                dz2_safe = torch.where(
                    valid_new, dz2, torch.zeros_like(dz2)
                )
                for name in props:
                    base_n = bilinear_gather(fields[name], nm_c, meta)
                    grad_n = bilinear_gather(
                        fields[name + "_grad"], nm_c, meta
                    )
                    pwr_n = bilinear_gather(
                        fields[name + "_pow"], nm_c, meta
                    )
                    pwr_safe = torch.where(
                        valid_new, pwr_n, torch.zeros_like(pwr_n)
                    )
                    p = pow_double_c(dz2_safe, pwr_safe)
                    top = (
                        base_n.to(F64) + p * grad_n.to(F64)
                    ).to(F32)
                    cur = raw[name][start:end]
                    avg_val = (
                        (cur + top).to(F64) / 2.0
                    ).to(F32)
                    raw[name][start:end] = torch.where(
                        valid_new, avg_val, cur
                    )
        on_inter = below & close_m
        mi_orig[start:end] = mi
        below_out[start:end] = below
        on_out[start:end] = on_inter
    return raw, mi_orig, below_out, on_out


def _mark_interfaces_curv(hx, hy, hz, model, fields, xvec, yvec
                          ) -> torch.Tensor:
    ni = int(model["NI"])
    elev_fields = fields["elevation"]
    flat_x = hx.reshape(-1)
    flat_y = hy.reshape(-1)
    flat_z = hz.reshape(-1)
    total = flat_x.numel()
    out = torch.empty(total, dtype=torch.int64)
    chunk = max(1024, min(65536, 1_000_000 // max(ni, 1)))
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


def _layer_average_mixed(kind: int, mt: int, method: str,
                         raw_sub: Dict[str, torch.Tensor],
                         ncell: int) -> Dict[str, torch.Tensor]:
    """Average mixed cells for layer media (all 729 subpoints included)."""
    avg_kind = kind
    post = None
    if kind == 4 and mt == ELASTIC_ISOTROPIC:
        avg_kind = 2
        post = "iso"
    elif kind == 4 and mt in mg._VTI_TYPES:
        avg_kind = 3
        post = "vti"
    conv_flat = mg._loc_convert(avg_kind, mt, raw_sub)
    conv = {k: v.reshape(ncell, _NSG) for k, v in conv_flat.items()}
    nsg_f = torch.full((ncell,), float(_NSG), dtype=F32)
    nsg_d = torch.full((ncell,), float(_NSG), dtype=F64)

    def _t(x, t):
        return x[:, t]

    def _finish(out):
        if post == "iso":
            return mg._iso_post_aniso(
                out["rho"], out["lambda"], out["mu"]
            )
        if post == "vti":
            return mg._vti_post_aniso(
                out["rho"], out["c11"], out["c13"], out["c33"],
                out["c55"], out["c66"],
            )
        return out

    if avg_kind == 0:
        var = conv["var"]
        if method == "ari":
            acc = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                acc = seq_add_f32(acc, _t(var, t))
            return {"var": (acc.to(F64) / (nsg_d * 1.0)).to(F32)}
        acc = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            acc = seq_add_double_to_f32(acc, 1.0 / _t(var, t).to(F64))
        return {"var": ((nsg_d * 1.0) / acc.to(F64)).to(F32)}

    if avg_kind == 1:
        rho = conv["rho"]
        prod = conv["kappa"]
        if method == "ari":
            ari_rho = torch.zeros(ncell, dtype=F32)
            ari_k = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                ari_rho = seq_add_f32(ari_rho, _t(rho, t))
                ari_k = seq_add_f32(ari_k, _t(prod, t))
            return {
                "rho": (ari_rho.to(F64) / (nsg_d * 1.0)).to(F32),
                "kappa": (ari_k.to(F64) / (nsg_d * 1.0)).to(F32),
            }
        ari_rho = torch.zeros(ncell, dtype=F32)
        har_k = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            ari_rho = seq_add_f32(ari_rho, _t(rho, t))
            har_k = seq_add_double_to_f32(
                har_k, 1.0 / _t(prod, t).to(F64)
            )
        rho_out = (ari_rho.to(F64) / (nsg_d * 1.0)).to(F32)
        k_out = ((1.0 * nsg_d) / har_k.to(F64)).to(F32)
        return {"rho": rho_out, "kappa": k_out}

    if avg_kind == 2:
        rho = conv["rho"]
        lam = conv["lambda"]
        mu = conv["mu"]
        two_thirds = 2.0 / 3.0
        if method == "ari":
            ari_rho = torch.zeros(ncell, dtype=F32)
            ari_lam = torch.zeros(ncell, dtype=F32)
            ari_mu = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                ari_rho = seq_add_f32(ari_rho, _t(rho, t))
                ari_lam = seq_add_f32(ari_lam, _t(lam, t))
                ari_mu = seq_add_f32(ari_mu, _t(mu, t))
            den = nsg_d * 1.0
            return _finish({
                "rho": (ari_rho.to(F64) / den).to(F32),
                "lambda": (ari_lam.to(F64) / den).to(F32),
                "mu": (ari_mu.to(F64) / den).to(F32),
            })
        ari_rho = torch.zeros(ncell, dtype=F32)
        har_k = torch.zeros(ncell, dtype=F32)
        har_mu = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            lt = _t(lam, t)
            mt_ = _t(mu, t)
            ari_rho = seq_add_f32(ari_rho, _t(rho, t))
            har_k = seq_add_double_to_f32(
                har_k, 1.0 / (lt.to(F64) + two_thirds * mt_.to(F64))
            )
            har_mu = seq_add_double_to_f32(har_mu, 1.0 / mt_.to(F64))
        har_mu = ((nsg_d * 1.0) / har_mu.to(F64)).to(F32)
        har_k = ((nsg_d * 1.0) / har_k.to(F64)).to(F32)
        ari_rho = (ari_rho.to(F64) / (nsg_d * 1.0)).to(F32)
        lam_out = (har_k.to(F64) - two_thirds * har_mu.to(F64)).to(F32)
        return _finish({"rho": ari_rho, "lambda": lam_out, "mu": har_mu})

    if avg_kind == 3:
        names = ["c11", "c13", "c33", "c55", "c66"]
        rho = conv["rho"]
        if method == "ari":
            acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
            ari_rho = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                ari_rho = seq_add_f32(ari_rho, _t(rho, t))
                for n in names:
                    acc[n] = seq_add_f32(acc[n], _t(conv[n], t))
            out = {n: acc[n] / nsg_f for n in names}
            out["rho"] = ari_rho / nsg_f
            return _finish(out)
        acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
        ari_rho = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            ari_rho = seq_add_f32(ari_rho, _t(rho, t))
            for n in names:
                acc[n] = seq_add_double_to_f32(
                    acc[n], 1.0 / _t(conv[n], t).to(F64)
                )
        out = {
            n: ((1.0 * nsg_d) / acc[n].to(F64)).to(F32) for n in names
        }
        out["rho"] = ari_rho / nsg_f
        return _finish(out)

    if avg_kind == 4:
        names = [n for n in ANISO_COMPONENT_NAMES if n != "rho"]
        rho = conv["rho"]
        if method == "ari":
            acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
            ari_rho = torch.zeros(ncell, dtype=F32)
            for t in range(_NSG):
                ari_rho = seq_add_f32(ari_rho, _t(rho, t))
                for n in names:
                    acc[n] = seq_add_f32(acc[n], _t(conv[n], t))
            out = {n: acc[n] / nsg_f for n in names}
            out["rho"] = ari_rho / nsg_f
            return out
        acc = {n: torch.zeros(ncell, dtype=F32) for n in names}
        ari_rho = torch.zeros(ncell, dtype=F32)
        for t in range(_NSG):
            ari_rho = seq_add_f32(ari_rho, _t(rho, t))
            for n in names:
                acc[n] = seq_add_double_to_f32(
                    acc[n], 1.0 / _t(conv[n], t).to(F64)
                )
        out = {
            n: ((1.0 * nsg_d) / acc[n].to(F64)).to(F32) for n in names
        }
        out["rho"] = ari_rho / nsg_f
        return out
    raise RuntimeError(f"unsupported medium kind: {kind}")


def evaluate_layer(inputs, model: Dict[str, Any], kind: int,
                   method: str = "loc") -> Dict[str, torch.Tensor]:
    """Discretize a 3D layered medium model onto the grid."""
    fn = {
        0: "media_layer2model_onecmp()",
        1: "media_layer2model_ac_iso()",
        2: "media_layer2model_el_iso()",
        3: "media_layer2model_el_vti()",
        4: "media_layer2model_el_aniso()",
    }.get(int(kind), "media_layer2model")
    mt, props, fields, xvec, yvec = _model_setup(model)
    mg._check_kind_mt(int(kind), mt, fn)
    method = str(method)
    if method == "tti":
        raise RuntimeError("Error: equivalent method 'tti' is not supported")
    if method not in ("loc", "har", "ari"):
        raise RuntimeError("Error: Wrong parametrized method " + method)
    coords = inputs_layout(inputs)
    nz, ny, nx = coords["nz"], coords["ny"], coords["nx"]
    if medium_cuda.enabled(nz * ny * nx):
        return medium_cuda.evaluate_layer(
            inputs, model, int(kind), method, coords, mt, props, fields
        )
    x = coords["x"]
    y = coords["y"]
    z = coords["z"]
    raw, _mi, _below, _on = _eval_layer_points(
        x.reshape(-1), y.reshape(-1), z.reshape(-1), model
    )
    comps_flat = mg._loc_convert(int(kind), mt, raw)
    if method == "loc":
        return {
            name: val.reshape(nz, ny, nx).contiguous()
            for name, val in comps_flat.items()
        }

    hx, hy, hz = mg._half_grid_curv(x, y, z)
    mater = _mark_interfaces_curv(hx, hy, hz, model, fields, xvec, yvec)
    k_idx, j_idx, i_idx = mg._mixed_cells_from_mater(mater, nx)
    ncells = int(k_idx.numel())
    out = {
        name: val.reshape(nz, ny, nx).clone()
        for name, val in comps_flat.items()
    }
    if ncells == 0:
        return {k: v.contiguous() for k, v in out.items()}

    sx = nx * ny
    cell_flat = i_idx + j_idx * nx + k_idx * sx
    nfields = 1 + 3 * len(props)
    budget = max(
        1, mg._MIXED_ELEMENT_BUDGET // (_NSG * max(nfields, 1))
    )
    for start in range(0, ncells, budget):
        end = min(ncells, start + budget)
        ck = k_idx[start:end]
        cj = j_idx[start:end]
        ci = i_idx[start:end]
        sub = mg._make_subgrid(hx, hy, hz, ck, cj, ci, nx)
        sub_x = sub[:, :, 0].reshape(-1)
        sub_y = sub[:, :, 1].reshape(-1)
        sub_z = sub[:, :, 2].reshape(-1)
        raw_sub, _mi_s, _b_s, _on_s = _eval_layer_points(
            sub_x, sub_y, sub_z, model
        )
        vals = _layer_average_mixed(
            int(kind), mt, method, raw_sub, end - start
        )
        idx = cell_flat[start:end]
        for name, val in vals.items():
            out[name].reshape(-1)[idx] = val
    return {k: v.contiguous() for k, v in out.items()}


def evaluate_layer_one_component(inputs, model: Dict[str, Any],
                                 method: str = "loc") -> torch.Tensor:
    return evaluate_layer(inputs, model, 0, method)["var"]


def build_layer_components(inputs, params: Dict[str, Any]
                           ) -> Dict[str, torch.Tensor]:
    kind = int(params.get("kind", params.get("medium_kind", 0)))
    eval_kind = 2 if kind == 5 else kind
    if "layer_model" in params:
        model = params["layer_model"]
    else:
        if "layer_file" not in params:
            raise RuntimeError(
                "medium.input 'layer' requires layer_model or layer_file"
            )
        model = read_layer_media_file(str(params["layer_file"]))
    method = str(
        params.get("equivalent_method", params.get("average_method", "loc"))
    )
    return evaluate_layer(inputs, model, eval_kind, method)
