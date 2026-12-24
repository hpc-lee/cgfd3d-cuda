"""CPU PyTorch 3D medium construction and medium-container operations.

Supports ``code``, ``import``, ``grid`` (``.md3grd``) and ``layer``
(``.md3lay``) inputs, the ``loc``/``har``/``ari`` equivalent-medium methods,
acoustic/isotropic/VTI/anisotropic media (including TTI Bond rotation), and
viscoelastic isotropic media with Graves or GMB Q definitions.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import torch

from ._medium_common import (
    F32,
    F64,
    FLT_MAX,
    f32_add,
    f32_div,
    f32_mul,
    inputs_bounds,
    inputs_layout,
    powf_f32,
    process_coords,
    roundf_tensor,
)
from .numeric import f32
from .io import media as media_io
from .io.media import (
    ANISO_COMPONENT_NAMES,
    ELASTIC_ISOTROPIC,
    MEDIA_FIELDS,
    ONE_COMPONENT,
    medium_component_names,
    read_grid_media_file,
    read_layer_media_file,
    read_media_file,
)
from . import medium_grid
from . import medium_layer

_NGHOSTS = 3


class Medium:
    """CPU torch medium container with the ``md_t`` component layout."""

    def __init__(self, kind: int, ni: int, nj: int, nk: int,
                 nx: int, ny: int, nz: int,
                 components: Dict[str, torch.Tensor],
                 component_order: List[str] | None = None,
                 visco_kind: int = 0, nmaxwell: int = 0,
                 wl: torch.Tensor | None = None):
        self._kind = int(kind)
        self.visco_kind = int(visco_kind)
        self.nmaxwell = int(nmaxwell)
        self.ni, self.nj, self.nk = int(ni), int(nj), int(nk)
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.siz_iy = self.nx
        self.siz_iz = self.nx * self.ny
        self.siz_icmp = self.nx * self.ny * self.nz
        if component_order is None:
            component_order = medium_component_names(
                self._kind, self.visco_kind, self.nmaxwell
            )
        self._field_names = list(component_order)
        shape = (self.nz, self.ny, self.nx)
        self.components: Dict[str, torch.Tensor] = {}
        for name in self._field_names:
            if name not in components:
                raise RuntimeError("missing medium component: " + name)
            t = torch.as_tensor(components[name]).detach().to(
                device=torch.device("cpu"), dtype=torch.float32
            )
            if tuple(t.shape) != shape:
                raise RuntimeError(
                    f"medium component {name} shape {tuple(t.shape)} does "
                    f"not match {shape}"
                )
            self.components[name] = t.contiguous()
        if self._kind == 5 and self.visco_kind == 2:
            if wl is None:
                wl = components.get("wl")
            if wl is None:
                raise RuntimeError("missing GMB component: wl")
            wl_t = torch.as_tensor(wl, dtype=torch.float32).detach().cpu()
            wl_t = wl_t.reshape(-1).contiguous()
            if int(wl_t.numel()) != self.nmaxwell:
                raise RuntimeError(
                    f"GMB wl length {wl_t.numel()} does not match "
                    f"nmaxwell={self.nmaxwell}"
                )
            self.components["wl"] = wl_t
        self.rho_is_slow = False
        self.visco_Qs_freq = 0.0
        self.visco_GMB_freq = 0.0
        self.visco_GMB_fmin = 0.0
        self.visco_GMB_fmax = 0.0

    @property
    def kind(self) -> int:
        return self._kind

    @property
    def wl(self) -> torch.Tensor | None:
        return self.components.get("wl")

    def component_names(self) -> List[str]:
        return list(self._field_names)

    def raw_component(self, name: str) -> torch.Tensor:
        if name not in self.components:
            raise RuntimeError("unknown medium component: " + name)
        return self.components[name]

    def row_component(self, name: str, k: int, j: int,
                      i1: int, i2: int) -> torch.Tensor:
        if name not in self.components:
            raise RuntimeError("unknown medium component: " + name)
        if (k < 0 or k >= self.nz or j < 0 or j >= self.ny
                or i1 < 0 or i2 > self.nx or i2 < i1):
            raise RuntimeError("medium row slice out of range")
        return self.components[name][k, j, i1:i2].contiguous().clone()

    def export_component(self, name: str) -> torch.Tensor:
        if name not in self._field_names:
            raise RuntimeError("unknown medium component: " + name)
        return self.components[name][
            _NGHOSTS:self.nz - _NGHOSTS,
            _NGHOSTS:self.ny - _NGHOSTS,
            _NGHOSTS:self.nx - _NGHOSTS,
        ].contiguous()

    def export(self) -> Dict[str, torch.Tensor]:
        return {
            name: self.export_component(name)
            for name in self._field_names
        }

    def rho_to_slow(self) -> None:
        if self.rho_is_slow:
            return
        rho = self.components["rho"]
        rho_d = rho.to(F64)
        inv = (torch.tensor(1.0, dtype=F64) / rho_d).to(F32)
        out = torch.where(
            rho_d > 1e-10, inv, torch.zeros_like(rho)
        ).contiguous()
        self.components["rho"] = out
        self.rho_is_slow = True

    def prepare_for_time_stepping(self) -> None:
        self.rho_to_slow()

    def estimate_dtmax(self, inputs, cfl: float = 1.3) -> Dict[str, Any]:
        return _estimate_dtmax(self, inputs, float(cfl))


# ---------------------------------------------------------------------------
# code input
# ---------------------------------------------------------------------------

def _full_const(value: float, shape) -> torch.Tensor:
    return torch.full(shape, float(value), dtype=F32)


def _el_iso_constants():
    vp = 3000.0
    vs = 2000.0
    rho = 1500.0
    mu = f32_mul(f32_mul(vs, vs), rho)
    vp2rho = f32_mul(f32_mul(vp, vp), rho)
    lam = f32(float(vp2rho) - 2.0 * float(mu))
    return rho, lam, mu


def _vti_constants():
    rho = f32(1500.0)
    c11 = f32(25.2 * 1e9)
    c13 = f32(10.9620 * 1e9)
    c33 = f32(18.0 * 1e9)
    c55 = f32(5.12 * 1e9)
    c66 = f32(7.1680 * 1e9)
    return rho, c11, c13, c33, c55, c66


def build_code_components(kind: int, visco_kind: int,
                          shape) -> Tuple[Dict[str, torch.Tensor],
                                          Dict[str, Any]]:
    """Build constant medium component tensors for the built-in ``code`` input."""
    visco_meta: Dict[str, Any] = {}
    if kind == 1:
        rho = f32(1500.0)
        vp = f32(3000.0)
        kappa = f32_mul(f32_mul(vp, vp), rho)
        return {
            "rho": _full_const(rho, shape),
            "kappa": _full_const(kappa, shape),
        }, visco_meta
    if kind == 2:
        rho, lam, mu = _el_iso_constants()
        return {
            "rho": _full_const(rho, shape),
            "lambda": _full_const(lam, shape),
            "mu": _full_const(mu, shape),
        }, visco_meta
    if kind == 3:
        rho, c11, c13, c33, c55, c66 = _vti_constants()
        return {
            "rho": _full_const(rho, shape),
            "c11": _full_const(c11, shape),
            "c13": _full_const(c13, shape),
            "c33": _full_const(c33, shape),
            "c55": _full_const(c55, shape),
            "c66": _full_const(c66, shape),
        }, visco_meta
    if kind == 4:
        rho, c11, c13, c33, c55, c66 = _vti_constants()
        c12 = f32(float(c11) - 2.0 * float(c66))
        comps = {
            "rho": _full_const(rho, shape),
            "c11": _full_const(c11, shape),
            "c12": _full_const(c12, shape),
            "c13": _full_const(c13, shape),
            "c14": _full_const(0.0, shape),
            "c15": _full_const(0.0, shape),
            "c16": _full_const(0.0, shape),
            "c22": _full_const(c11, shape),
            "c23": _full_const(c13, shape),
            "c24": _full_const(0.0, shape),
            "c25": _full_const(0.0, shape),
            "c26": _full_const(0.0, shape),
            "c33": _full_const(c33, shape),
            "c34": _full_const(0.0, shape),
            "c35": _full_const(0.0, shape),
            "c36": _full_const(0.0, shape),
            "c44": _full_const(c55, shape),
            "c45": _full_const(0.0, shape),
            "c46": _full_const(0.0, shape),
            "c55": _full_const(c55, shape),
            "c56": _full_const(0.0, shape),
            "c66": _full_const(c66, shape),
        }
        return comps, visco_meta
    if kind == 5:
        if visco_kind == 2:
            rho, lam, mu = _el_iso_constants()
            return {
                "rho": _full_const(rho, shape),
                "lambda": _full_const(lam, shape),
                "mu": _full_const(mu, shape),
                "Qp": _full_const(80.0, shape),
                "Qs": _full_const(40.0, shape),
            }, visco_meta
        if visco_kind == 1:
            rho, lam, mu = _el_iso_constants()
            return {
                "rho": _full_const(rho, shape),
                "lambda": _full_const(lam, shape),
                "mu": _full_const(mu, shape),
                "Qs": _full_const(20.0, shape),
            }, visco_meta
        raise RuntimeError("unsupported viscoelastic kind: " + str(visco_kind))
    raise RuntimeError("unsupported medium kind: " + str(kind))


# ---------------------------------------------------------------------------
# viscoelastic GMB calibration
# ---------------------------------------------------------------------------

def _visco_ls_scalar(gp, d):
    """Exact float32 fallback of md_visco_LS/md_visco_LS_mat_inv."""
    import numpy as np
    m, n = gp.shape
    matrix = np.zeros((n, n), dtype=np.float32)
    trans = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        for j in range(m):
            trans[i, j] = gp[j, i]
    for i in range(n):
        for j in range(n):
            acc = np.float32(0.0)
            for k in range(m):
                acc = np.float32(acc + np.float32(trans[i, k]
                                                   * gp[k, j]))
            matrix[i, j] = acc
    inver = np.eye(n, dtype=np.float32)
    d32 = np.float32(d)
    j = 0
    for k in range(n):
        if matrix[k, k] == 0:
            for jj in range(k + 1, n):
                j = jj
                if matrix[j, k] != 0:
                    break
            if j == n:
                raise RuntimeError(
                    "Error: Matrix is not inversible(Cal of visco coef)"
                )
            for i in range(n):
                tmp = matrix[k, i]
                matrix[k, i] = matrix[j, i]
                matrix[j, i] = tmp
                tmp = inver[k, i]
                inver[k, i] = inver[j, i]
                inver[j, i] = tmp
        tmp = matrix[k, k]
        for jj in range(n):
            matrix[k, jj] = np.float32(matrix[k, jj] / tmp)
            inver[k, jj] = np.float32(inver[k, jj] / tmp)
        for i in range(n):
            tmp = matrix[i, k]
            for jj in range(n):
                if i == k:
                    break
                matrix[i, jj] = np.float32(
                    matrix[i, jj] - np.float32(matrix[k, jj] * tmp)
                )
                inver[i, jj] = np.float32(
                    inver[i, jj] - np.float32(inver[k, jj] * tmp)
                )
    multi = np.zeros((n, m), dtype=np.float32)
    for i in range(n):
        for jj in range(m):
            acc = np.float32(0.0)
            for k in range(n):
                acc = np.float32(acc + np.float32(inver[i, k]
                                                   * trans[k, jj]))
            multi[i, jj] = acc
    out = np.zeros((n,), dtype=np.float32)
    for i in range(n):
        s = np.float32(0.0)
        for jj in range(m):
            s = np.float32(s + np.float32(multi[i, jj] * d32))
        out[i] = s
    return out


def _visco_ls_batch(gp: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Vectorized float32 md_visco_LS over unique Q values."""
    u, m, n = gp.shape
    gp_d = gp.detach().cpu().contiguous()
    d_d = d.detach().cpu().to(F32).contiguous()
    if u == 0:
        return torch.zeros((0, n), dtype=F32)
    trans = gp_d.transpose(1, 2).contiguous()
    matrix = torch.zeros((u, n, n), dtype=F32)
    for i in range(n):
        for j in range(n):
            acc = torch.zeros(u, dtype=F32)
            for k in range(m):
                acc = acc + trans[:, i, k] * gp_d[:, k, j]
            matrix[:, i, j] = acc
    inver = torch.eye(n, dtype=F32).unsqueeze(0).expand(
        u, n, n
    ).clone()
    fallback = False
    for k in range(n):
        diag = matrix[:, k, k].clone()
        if bool((diag == 0).any()):
            fallback = True
            break
        for j in range(n):
            matrix[:, k, j] = matrix[:, k, j] / diag
            inver[:, k, j] = inver[:, k, j] / diag
        for i in range(n):
            if i == k:
                continue
            tmp = matrix[:, i, k].clone()
            for j in range(n):
                matrix[:, i, j] = (
                    matrix[:, i, j] - matrix[:, k, j] * tmp
                )
                inver[:, i, j] = (
                    inver[:, i, j] - inver[:, k, j] * tmp
                )
    if fallback:
        out = torch.empty((u, n), dtype=F32)
        gp_np = gp_d.numpy()
        d_np = d_d.numpy()
        for row in range(u):
            out[row] = torch.from_numpy(
                _visco_ls_scalar(gp_np[row], float(d_np[row]))
            )
        return out.contiguous()
    multi = torch.zeros((u, n, m), dtype=F32)
    for i in range(n):
        for j in range(m):
            acc = torch.zeros(u, dtype=F32)
            for k in range(n):
                acc = acc + inver[:, i, k] * trans[:, k, j]
            multi[:, i, j] = acc
    out = torch.zeros((u, n), dtype=F32)
    for i in range(n):
        acc = torch.zeros(u, dtype=F32)
        for j in range(m):
            acc = acc + multi[:, i, j] * d_d
        out[:, i] = acc
    return out.contiguous()


def _gmb_gp_matrix(d_unique: torch.Tensor, wl: torch.Tensor,
                   wk: torch.Tensor) -> torch.Tensor:
    """GP/GS matrix (U, kmax, nmaxwell) in float32, computed in double."""
    wl_f = wl.to(F32)
    wk_f = wk.to(F32)
    n = wl_f.numel()
    m = wk_f.numel()
    u = d_unique.numel()
    wl_d = wl_f.to(F64)
    wk_d = wk_f.to(F64)
    term_d = (wk_f[:, None] * wl_f[None, :]).to(F64)  # float mul then wid
    wl2_d = wl_d * wl_d
    wk2_d = wk_d * wk_d
    d_d = d_unique.to(F64)
    num = term_d[None, :, :] + (
        wl2_d[None, None, :] * d_d[:, None, None]
    )
    den = wk2_d[None, :, None] + wl2_d[None, None, :]
    return (num / den).to(F32)


def _gmb_calibrate(comps: Dict[str, torch.Tensor], nmaxwell: int,
                   refer_freq: float, min_freq: float, max_freq: float,
                   shape) -> Dict[str, Any]:
    """Compute GMB relaxation weights and relaxed moduli.

    Returns new lambda/mu tensors plus Ylam/Ymu lists and wl.
    """
    n = int(nmaxwell)
    if n < 1:
        raise ValueError("GMB number_of_maxwell must be > 0")
    freq = float(refer_freq)
    fmin = float(min_freq)
    fmax = float(max_freq)
    freq_f = media_io.f32(freq)
    fmin_f = media_io.f32(fmin)
    fmax_f = media_io.f32(fmax)
    kmax = 2 * n - 1
    wr = media_io.f32(2.0 * math.pi * freq_f)
    wmin = media_io.f32(2.0 * math.pi * fmin_f)
    wmax = media_io.f32(2.0 * math.pi * fmax_f)
    wratio = f32_div(wmax, wmin)
    wk_vals = []
    for k in range(kmax):
        if kmax > 1:
            exp_f = f32_div(float(k), float(kmax - 1))
        else:
            exp_f = float("nan")
        wk_vals.append(f32_mul(wmin, powf_f32(wratio, exp_f)))
    wk = torch.tensor(wk_vals, dtype=F32)
    wl_vals = [wk_vals[2 * i] for i in range(n)]
    wl = torch.tensor(wl_vals, dtype=F32)

    lam = comps["lambda"].reshape(-1).to(F32)
    mu = comps["mu"].reshape(-1).to(F32)
    Qp = comps["Qp"].reshape(-1).to(F32)
    Qs = comps["Qs"].reshape(-1).to(F32)
    one = torch.tensor(1.0, dtype=F32)
    two = torch.tensor(2.0, dtype=F32)

    qp1 = one / roundf_tensor(Qp)
    qs1 = one / roundf_tensor(Qs)
    up, inv_p = torch.unique(qp1, sorted=True, return_inverse=True)
    us, inv_s = torch.unique(qs1, sorted=True, return_inverse=True)
    gp_p = _gmb_gp_matrix(up, wl, wk)
    gp_s = _gmb_gp_matrix(us, wl, wk)
    yp = _visco_ls_batch(gp_p, up)
    ys = _visco_ls_batch(gp_s, us)
    yp_pts = yp[inv_p]  # (P, n)
    ys_pts = ys[inv_s]
    npts = qp1.numel()

    # Relative frequency denominator terms: pow(wr/wl, 2) is evaluated in
    # double precision (pow(float, int) promoted via libm).
    ratio_f = [f32_div(wr, float(wl_vals[i])) for i in range(n)]
    denom_d = [
        1.0 + float(ratio_f[i]) * float(ratio_f[i]) for i in range(n)
    ]
    wr_t = torch.tensor(wr, dtype=F32)
    wl_t = [torch.tensor(wl_vals[i], dtype=F32) for i in range(n)]

    theta1_p = torch.zeros(npts, dtype=F32)
    theta2_p = torch.zeros(npts, dtype=F32)
    for i in range(n):
        term = yp_pts[:, i].to(F64) / denom_d[i]
        theta1_p = (theta1_p.to(F64) + term).to(F32)
        num = (yp_pts[:, i] * wr_t) / wl_t[i]
        term2 = num.to(F64) / denom_d[i]
        theta2_p = (theta2_p.to(F64) + term2).to(F32)
    theta1_p = one - theta1_p
    theta2_p = theta2_p
    r2_d = (
        theta1_p.to(F64) * theta1_p.to(F64)
        + theta2_p.to(F64) * theta2_p.to(F64)
    )
    r_d = torch.sqrt(r2_d)
    r_p = r_d.to(F32)
    r_p_d = r_p.to(F64)
    den_k_d = 2.0 * (r_p_d * r_p_d)
    lam2mu = lam + two * mu
    num_k = lam2mu * (r_p + theta1_p)
    kappa = (num_k.to(F64) / den_k_d).to(F32)

    theta1_s = torch.zeros(npts, dtype=F32)
    theta2_s = torch.zeros(npts, dtype=F32)
    for i in range(n):
        term = ys_pts[:, i].to(F64) / denom_d[i]
        theta1_s = (theta1_s.to(F64) + term).to(F32)
        num = (ys_pts[:, i] * wr_t) / wl_t[i]
        term2 = num.to(F64) / denom_d[i]
        theta2_s = (theta2_s.to(F64) + term2).to(F32)
    theta1_s = one - theta1_s
    r2s_d = (
        theta1_s.to(F64) * theta1_s.to(F64)
        + theta2_s.to(F64) * theta2_s.to(F64)
    )
    rs_d = torch.sqrt(r2s_d)
    rs_p = rs_d.to(F32)
    rs_p_d = rs_p.to(F64)
    den_mu_d = 2.0 * (rs_p_d * rs_p_d)
    num_mu = mu * (rs_p + theta1_s)
    mu_new = (num_mu.to(F64) / den_mu_d).to(F32)
    lam_new = kappa - two * mu_new
    ratio_lam = (mu_new + mu_new) / lam_new
    one_plus = one + ratio_lam
    ylam_list = []
    ymu_list = []
    for i in range(n):
        yl = one_plus * yp_pts[:, i] - ratio_lam * ys_pts[:, i]
        ylam_list.append(yl.reshape(shape).contiguous())
        ymu_list.append(ys_pts[:, i].reshape(shape).contiguous())
    return {
        "lambda": lam_new.reshape(shape).contiguous(),
        "mu": mu_new.reshape(shape).contiguous(),
        "Ylam": ylam_list,
        "Ymu": ymu_list,
        "wl": wl,
        "wr": wr,
        "wmin": wmin,
        "wmax": wmax,
    }


def apply_gmb(md_components: Dict[str, torch.Tensor],
              nmaxwell: int, refer_freq: float, min_freq: float,
              max_freq: float, shape) -> Dict[str, torch.Tensor]:
    """Calibrate GMB weights and relaxed moduli and add Ylam/Ymu/wl fields."""
    res = _gmb_calibrate(
        md_components, nmaxwell, refer_freq, min_freq, max_freq, shape
    )
    out = dict(md_components)
    out["lambda"] = res["lambda"]
    out["mu"] = res["mu"]
    for i in range(int(nmaxwell)):
        out[f"Ylam{i + 1}"] = res["Ylam"][i]
        out[f"Ymu{i + 1}"] = res["Ymu"][i]
    out["wl"] = res["wl"]
    return out


# ---------------------------------------------------------------------------
# import input
# ---------------------------------------------------------------------------

def _mirror_copy(arr: torch.Tensor, ni: int, nj: int, nk: int) -> None:
    """Sequential mirror-copy symmetry fill for all six sides."""
    ni1 = nj1 = nk1 = _NGHOSTS
    ni2 = ni1 + ni - 1
    nj2 = nj1 + nj - 1
    nk2 = nk1 + nk - 1
    nz, ny, nx = arr.shape
    # x low
    src = torch.tensor([2 * ni1 - i for i in range(ni1)], dtype=torch.int64)
    arr[:, :, 0:ni1] = arr[:, :, src]
    # x high
    src = torch.tensor(
        [2 * ni2 - i for i in range(ni2 + 1, nx)], dtype=torch.int64
    )
    arr[:, :, ni2 + 1:] = arr[:, :, src]
    # y low
    src = torch.tensor([2 * nj1 - j for j in range(nj1)], dtype=torch.int64)
    arr[:, 0:nj1, :] = arr[:, src, :]
    # y high
    src = torch.tensor(
        [2 * nj2 - j for j in range(nj2 + 1, ny)], dtype=torch.int64
    )
    arr[:, nj2 + 1:, :] = arr[:, src, :]
    # z low
    src = torch.tensor([2 * nk1 - k for k in range(nk1)], dtype=torch.int64)
    arr[0:nk1, :, :] = arr[src, :, :]
    # z high
    src = torch.tensor(
        [2 * nk2 - k for k in range(nk2 + 1, nz)], dtype=torch.int64
    )
    arr[nk2 + 1:, :, :] = arr[src, :, :]


def _pad_imported(phys: torch.Tensor, ni: int, nj: int, nk: int) -> torch.Tensor:
    nz, ny, nx = nk + 2 * _NGHOSTS, nj + 2 * _NGHOSTS, ni + 2 * _NGHOSTS
    arr = torch.zeros((nz, ny, nx), dtype=F32)
    arr[
        _NGHOSTS:_NGHOSTS + nk,
        _NGHOSTS:_NGHOSTS + nj,
        _NGHOSTS:_NGHOSTS + ni,
    ] = phys.to(F32)
    _mirror_copy(arr, ni, nj, nk)
    return arr


def _build_import_components(inputs, params: Dict[str, Any], kind: int,
                             visco_kind: int, nmaxwell: int,
                             shape) -> Dict[str, torch.Tensor]:
    coords = inputs_layout(inputs)
    ni, nj, nk = coords["ni"], coords["nj"], coords["nk"]
    names = medium_component_names(kind, visco_kind, nmaxwell)
    phys_shape = (nk, nj, ni)
    full_shape = shape
    if "components" in params:
        raw = params["components"]
        comps: Dict[str, torch.Tensor] = {}
        for name in names:
            if name not in raw:
                raise RuntimeError(
                    "missing imported medium component: " + name
                )
            t = torch.as_tensor(raw[name]).detach().to(F32)
            if tuple(t.shape) == phys_shape:
                comps[name] = _pad_imported(t, ni, nj, nk)
            elif tuple(t.shape) == full_shape:
                comps[name] = t.contiguous()
            else:
                raise RuntimeError(
                    f"imported medium component shape mismatch: {name}"
                )
    else:
        directory = params.get(
            "directory", params.get("media_directory", "")
        )
        if not directory:
            raise RuntimeError(
                "medium.input 'import' requires a media directory"
            )
        px, py, pz = process_coords(inputs, params)
        phys = read_media_file(
            str(directory), names, ni, nj, nk, px=px, py=py, pz=pz
        )
        comps = {
            name: _pad_imported(phys[name], ni, nj, nk)
            for name in names
        }
    halo = params.get("halo_exchange")
    if callable(halo):
        halo(inputs, comps)
    return comps


# ---------------------------------------------------------------------------
# grid / layer input
# ---------------------------------------------------------------------------

def _resolve_visco(params: Dict[str, Any], kind: int) -> Dict[str, Any]:
    if kind != 5:
        return {
            "visco_kind": 0, "nmaxwell": 0, "Qs_freq": 0.0,
            "refer_freq": 0.0, "min_freq": 0.0, "max_freq": 0.0,
        }
    cfg = params.get("viscoelastic")
    vk = params.get("visco_kind")
    vt = params.get("visco_type")
    nmaxwell = params.get("nmaxwell")
    if nmaxwell is None:
        nmaxwell = params.get("number_of_maxwell")
    qs_freq = params.get("Qs_freq")
    refer = params.get("refer_freq", params.get("reference_frequency"))
    fmin = params.get("min_freq", params.get("min_frequency"))
    fmax = params.get("max_freq", params.get("max_frequency"))
    if cfg is not None:
        if not isinstance(cfg, dict):
            def _get(name, default=None):
                return getattr(cfg, name, default)
            cfg_type = _get("type")
            cfg_kind = _get("kind")
            cfg_n = _get("number_of_maxwell")
            cfg_qs = _get("Qs_freq")
            cfg_ref = _get("reference_frequency")
            cfg_min = _get("min_frequency")
            cfg_max = _get("max_frequency")
        else:
            cfg_type = cfg.get("type")
            cfg_kind = cfg.get("kind")
            cfg_n = cfg.get("number_of_maxwell")
            cfg_qs = cfg.get("Qs_freq")
            cfg_ref = cfg.get("reference_frequency")
            cfg_min = cfg.get("min_frequency")
            cfg_max = cfg.get("max_frequency")
        if vt is None:
            vt = cfg_type
        if vk is None:
            vk = cfg_kind
        if nmaxwell is None:
            nmaxwell = cfg_n
        if qs_freq is None:
            qs_freq = cfg_qs
        if refer is None:
            refer = cfg_ref
        if fmin is None:
            fmin = cfg_min
        if fmax is None:
            fmax = cfg_max
    if vk is None and vt is not None:
        key = str(vt).lower()
        if key in ("graves", "graves_qs", "graves-qs"):
            vk = 1
        elif key == "gmb":
            vk = 2
    if vk is None:
        raise RuntimeError("viscoelastic kind is required for kind 5")
    vk = int(vk)
    if vk not in (1, 2):
        raise RuntimeError(f"unsupported viscoelastic kind: {vk}")
    nmaxwell = int(nmaxwell if nmaxwell is not None else 0)
    if vk == 2 and nmaxwell < 1:
        raise RuntimeError("GMB number_of_maxwell must be > 0")
    return {
        "visco_kind": vk,
        "nmaxwell": nmaxwell,
        "Qs_freq": float(qs_freq if qs_freq is not None else 0.0),
        "refer_freq": float(refer if refer is not None else 0.0),
        "min_freq": float(fmin if fmin is not None else 0.0),
        "max_freq": float(fmax if fmax is not None else 0.0),
        "visco_config_present": True,
    }


def _path_from_params(params: Dict[str, Any], *keys):
    for key in keys:
        if key in params and params[key]:
            return str(params[key])
    return None


def _grid_model_from_params(inputs, params: Dict[str, Any],
                            model_key: str, file_key: str,
                            fallback_keys=()):
    if model_key in params:
        return params[model_key]
    path = _path_from_params(params, file_key, *fallback_keys)
    if path is None:
        return None
    coords = inputs_layout(inputs)
    xmin, xmax, ymin, ymax = inputs_bounds(inputs, coords)
    return read_grid_media_file(path, xmin, xmax, ymin, ymax)


def _layer_model_from_params(params: Dict[str, Any], model_key: str,
                             file_key: str, fallback_keys=()):
    if model_key in params:
        return params[model_key]
    path = _path_from_params(params, file_key, *fallback_keys)
    if path is None:
        return None
    return read_layer_media_file(path)


def _build_grid_components_visco(inputs, params: Dict[str, Any],
                                 visco: Dict[str, Any], shape):
    kind = 5
    method = str(
        params.get("equivalent_method", params.get("average_method", "loc"))
    )
    main = _grid_model_from_params(
        inputs, params, "grid_model", "grid_file", ("main_file",)
    )
    if main is None:
        raise RuntimeError("medium.input 'grid' requires grid_file")
    comps = medium_grid.evaluate_grid(inputs, main, 2, method)
    if visco["visco_kind"] == 2:
        qp_model = _grid_model_from_params(
            inputs, params, "qp_model", "qp_file",
            ("Qp", "Qp_input_file"),
        )
        qs_model = _grid_model_from_params(
            inputs, params, "qs_model", "qs_file",
            ("Qs", "Qs_input_file"),
        )
        if qp_model is None or qs_model is None:
            raise RuntimeError(
                "GMB grid medium requires Qp and Qs input files"
            )
        comps["Qp"] = medium_grid.evaluate_grid_one_component(
            inputs, qp_model, method
        )
        comps["Qs"] = medium_grid.evaluate_grid_one_component(
            inputs, qs_model, method
        )
        comps = apply_gmb(
            comps, visco["nmaxwell"], visco["refer_freq"],
            visco["min_freq"], visco["max_freq"], shape,
        )
    else:
        qs_model = _grid_model_from_params(
            inputs, params, "qs_model", "qs_file",
            ("Qs", "Qs_input_file"),
        )
        if qs_model is None:
            raise RuntimeError(
                "viscoelastic grid medium requires a Qs input file"
            )
        comps["Qs"] = medium_grid.evaluate_grid_one_component(
            inputs, qs_model, method
        )
    return comps


def _build_layer_components_visco(inputs, params: Dict[str, Any],
                                  visco: Dict[str, Any], shape):
    method = str(
        params.get("equivalent_method", params.get("average_method", "loc"))
    )
    main = _layer_model_from_params(
        params, "layer_model", "layer_file", ("main_file",)
    )
    if main is None:
        raise RuntimeError("medium.input 'layer' requires layer_file")
    comps = medium_layer.evaluate_layer(inputs, main, 2, method)
    if visco["visco_kind"] == 2:
        qp_model = _layer_model_from_params(
            params, "qp_model", "qp_file", ("Qp", "Qp_input_file")
        )
        qs_model = _layer_model_from_params(
            params, "qs_model", "qs_file", ("Qs", "Qs_input_file")
        )
        if qp_model is None or qs_model is None:
            raise RuntimeError(
                "GMB layer medium requires Qp and Qs input files"
            )
        comps["Qp"] = medium_layer.evaluate_layer_one_component(
            inputs, qp_model, method
        )
        comps["Qs"] = medium_layer.evaluate_layer_one_component(
            inputs, qs_model, method
        )
        comps = apply_gmb(
            comps, visco["nmaxwell"], visco["refer_freq"],
            visco["min_freq"], visco["max_freq"], shape,
        )
    else:
        qs_model = _layer_model_from_params(
            params, "qs_model", "qs_file", ("Qs", "Qs_input_file")
        )
        if qs_model is None:
            raise RuntimeError(
                "viscoelastic layer medium requires a Qs input file"
            )
        comps["Qs"] = medium_layer.evaluate_layer_one_component(
            inputs, qs_model, method
        )
    return comps


def _build_visco_metadata(md: Medium, visco: Dict[str, Any]) -> None:
    md.visco_Qs_freq = float(visco.get("Qs_freq", 0.0))
    md.visco_GMB_freq = float(visco.get("refer_freq", 0.0))
    md.visco_GMB_fmin = float(visco.get("min_freq", 0.0))
    md.visco_GMB_fmax = float(visco.get("max_freq", 0.0))


# ---------------------------------------------------------------------------
# public builder
# ---------------------------------------------------------------------------

def build_medium(inputs, params: Dict[str, Any]) -> Medium:
    """Build a 3D medium from solver-setup style ``params``."""
    kind = int(params.get("kind", params.get("medium_kind", 0)))
    if kind not in (1, 2, 3, 4, 5):
        raise RuntimeError("unsupported medium kind: " + str(kind))
    visco = _resolve_visco(params, kind)
    way = str(params.get("input", params.get("input_way", "")))
    if way == "infile_grid":
        way = "grid"
    elif way == "infile_layer":
        way = "layer"
    coords = inputs_layout(inputs)
    ni, nj, nk = coords["ni"], coords["nj"], coords["nk"]
    nx, ny, nz = coords["nx"], coords["ny"], coords["nz"]
    shape = (nz, ny, nx)

    if way == "code":
        comps, _meta = build_code_components(
            kind, visco["visco_kind"], shape
        )
        if kind == 5 and visco["visco_kind"] == 2:
            comps = apply_gmb(
                comps, visco["nmaxwell"], visco["refer_freq"],
                visco["min_freq"], visco["max_freq"], shape,
            )
    elif way == "import":
        comps = _build_import_components(
            inputs, params, kind, visco["visco_kind"],
            visco["nmaxwell"], shape,
        )
        if kind == 5 and visco["visco_kind"] == 2:
            # GMB calibration is applied after medium import as well.
            comps = apply_gmb(
                comps, visco["nmaxwell"], visco["refer_freq"],
                visco["min_freq"], visco["max_freq"], shape,
            )
    elif way == "grid":
        if kind == 5:
            comps = _build_grid_components_visco(
                inputs, params, visco, shape
            )
        else:
            model = _grid_model_from_params(
                inputs, params, "grid_model", "grid_file"
            )
            if model is None:
                raise RuntimeError(
                    "medium.input 'grid' requires grid_file"
                )
            method = str(params.get(
                "equivalent_method",
                params.get("average_method", "loc"),
            ))
            comps = medium_grid.evaluate_grid(
                inputs, model, kind, method
            )
    elif way == "layer":
        if kind == 5:
            comps = _build_layer_components_visco(
                inputs, params, visco, shape
            )
        else:
            model = _layer_model_from_params(
                params, "layer_model", "layer_file"
            )
            if model is None:
                raise RuntimeError(
                    "medium.input 'layer' requires layer_file"
                )
            method = str(params.get(
                "equivalent_method",
                params.get("average_method", "loc"),
            ))
            comps = medium_layer.evaluate_layer(
                inputs, model, kind, method
            )
    else:
        raise RuntimeError("Unsupported medium input: " + way)

    order = medium_component_names(
        kind, visco["visco_kind"], visco["nmaxwell"]
    )
    wl = comps.get("wl") if kind == 5 and visco["visco_kind"] == 2 else None
    md = Medium(
        kind, ni, nj, nk, nx, ny, nz, comps,
        component_order=order,
        visco_kind=visco["visco_kind"],
        nmaxwell=visco["nmaxwell"],
        wl=wl,
    )
    if kind == 5:
        _build_visco_metadata(md, visco)
    return md


# ---------------------------------------------------------------------------
# dt estimate
# ---------------------------------------------------------------------------

def _dot3(a0, a1, a2, b0, b1, b2):
    acc = torch.zeros_like(a0)
    acc = acc + a0 * b0
    acc = acc + a1 * b1
    acc = acc + a2 * b2
    return acc


def _dist_point_plane(x0, y0, z0, x1, y1, z1, x2, y2, z2, x3, y3, z3):
    x12x = x2 - x1
    x12y = y2 - y1
    x12z = z2 - z1
    x13x = x3 - x1
    x13y = y3 - y1
    x13z = z3 - z1
    px = x12y * x13z - x12z * x13y
    py = x12z * x13x - x12x * x13z
    pz = x12x * x13y - x12y * x13x
    d = _dot3(px, py, pz, x1, y1, z1)
    d0 = _dot3(px, py, pz, x0, y0, z0)
    L = (d0 - d).abs()
    den = _dot3(px, py, pz, px, py, pz)
    return L / torch.sqrt(den)


def _estimate_dtmax(md: Medium, inputs, cfl: float) -> Dict[str, Any]:
    coords = inputs_layout(inputs)
    x, y, z = coords["x"], coords["y"], coords["z"]
    ni, nj, nk = coords["ni"], coords["nj"], coords["nk"]
    ni1 = int(getattr(inputs, "ni1", _NGHOSTS))
    nj1 = int(getattr(inputs, "nj1", _NGHOSTS))
    nk1 = int(getattr(inputs, "nk1", _NGHOSTS))
    ni2 = int(getattr(inputs, "ni2", ni1 + ni - 1))
    nj2 = int(getattr(inputs, "nj2", nj1 + nj - 1))
    nk2 = int(getattr(inputs, "nk2", nk1 + nk - 1))
    gi0 = int(getattr(inputs, "gi0", 0))
    gj0 = int(getattr(inputs, "gj0", 0))
    gk0 = int(getattr(inputs, "gk0", 0))
    global_ni = int(getattr(inputs, "global_ni", ni))
    global_nj = int(getattr(inputs, "global_nj", nj))
    global_nk = int(getattr(inputs, "global_nk", nk))
    # The loop uses i < ni2, j < nj2, k < nk2 (global array indices),
    # excluding the final physical node of each axis.  A local
    # block on a process-grid split must include its own last interior node
    # so the union over ranks covers every global node except the domain's
    # last one.
    end_i = ni2 if gi0 + ni >= global_ni else ni2 + 1
    end_j = nj2 if gj0 + nj >= global_nj else nj2 + 1
    end_k = nk2 if gk0 + nk >= global_nk else nk2 + 1
    sl = (
        slice(nk1, end_k),
        slice(nj1, end_j),
        slice(ni1, end_i),
    )
    xs = x[sl].to(F32)
    ys = y[sl].to(F32)
    zs = z[sl].to(F32)
    rho = md.raw_component("rho")[sl].to(F32)
    kind = md.kind
    if xs.numel() == 0:
        return {"dtmax": 1.0e10, "Vp": 0.0, "L": 0.0,
                "i": 0, "j": 0, "k": 0}
    if kind == 1:
        kappa = md.raw_component("kappa")[sl]
        vp = torch.sqrt(kappa / rho)
    elif kind == 2:
        lam = md.raw_component("lambda")[sl].to(F64)
        mu = md.raw_component("mu")[sl].to(F64)
        vp = torch.sqrt(
            (lam + 2.0 * mu) / rho.to(F64)
        ).to(F32)
    elif kind == 3:
        c33 = md.raw_component("c33")[sl]
        c11 = md.raw_component("c11")[sl]
        vpv = torch.sqrt(c33 / rho)
        vph = torch.sqrt(c11 / rho)
        vp = torch.where(vph > vpv, vph, vpv)
    elif kind == 4:
        c11 = md.raw_component("c11")[sl]
        vp = torch.sqrt(c11 / rho)
    elif kind == 5:
        lam = md.raw_component("lambda")[sl].to(F64)
        mu = md.raw_component("mu")[sl].to(F64)
        vp = torch.sqrt(
            (lam + 2.0 * mu) / rho.to(F64)
        ).to(F32)
        if md.visco_kind == 2 and md.nmaxwell > 0:
            ylam = [
                md.raw_component(f"Ylam{i + 1}")[sl].to(F32)
                for i in range(md.nmaxwell)
            ]
            ymu = [
                md.raw_component(f"Ymu{i + 1}")[sl].to(F32)
                for i in range(md.nmaxwell)
            ]
            ymax = ylam[0]
            for i in range(md.nmaxwell):
                ymax = torch.where(ymax > ylam[i], ymax, ylam[i])
                ymax = torch.where(ymax > ymu[i], ymax, ymu[i])
            sy = torch.tensor(float(md.nmaxwell), dtype=F32) * ymax
            sq = torch.sqrt(sy)
            v_vis = (vp.to(F64) * (1.0 + sq.to(F64))).to(F32)
            vp = torch.where(v_vis > vp, v_vis, vp)
    else:
        raise RuntimeError("unsupported medium kind for dt estimate")

    cfl_t = torch.tensor(cfl, dtype=F32)
    dtle = torch.full_like(xs, 1.0e20)
    for kk in (-1, 1):
        for jj in (-1, 1):
            for ii in (-1, 1):
                i_sl = (slice(nk1, end_k), slice(nj1, end_j),
                        slice(ni1 - ii, end_i - ii))
                j_sl = (slice(nk1, end_k), slice(nj1 - jj, end_j - jj),
                        slice(ni1, end_i))
                k_sl = (slice(nk1 - kk, end_k - kk),
                        slice(nj1, end_j), slice(ni1, end_i))
                x1, y1, z1 = x[i_sl], y[i_sl], z[i_sl]
                x2, y2, z2 = x[j_sl], y[j_sl], z[j_sl]
                x3, y3, z3 = x[k_sl], y[k_sl], z[k_sl]
                L = _dist_point_plane(
                    xs, ys, zs,
                    x1, y1, z1, x2, y2, z2, x3, y3, z3,
                )
                dtle = torch.where(L < dtle, L, dtle)
    dt_point = (cfl_t / vp) * dtle
    flat = dt_point.reshape(-1)
    minval = flat.min()
    if not bool(minval < torch.tensor(1.0e10, dtype=F32)):
        return {"dtmax": 1.0e10, "Vp": 0.0, "L": 0.0,
                "i": 0, "j": 0, "k": 0}
    matches = torch.nonzero(flat == minval, as_tuple=False)
    idx = int(matches[0, 0].item())
    nk_s, nj_s, ni_s = xs.shape
    ki = idx // (nj_s * ni_s)
    rem = idx % (nj_s * ni_s)
    ji = rem // ni_s
    ii = rem % ni_s
    return {
        "dtmax": float(minval.item()),
        "Vp": float(vp.reshape(-1)[idx].item()),
        "L": float(dtle.reshape(-1)[idx].item()),
        "i": int(ni1 + ii),
        "j": int(nj1 + ji),
        "k": int(nk1 + ki),
    }
