"""Python boundary coefficient preparation for 3D runs.

Six faces are handled independently: x_left/x_right, y_front/y_back and
z_bottom/z_top.  The CFSPML profiles (A, B, D), CFSPML/ABLEXP geometry
lengths, ABLEXP masks and free-surface conversion matrices are one-time
setup data computed with the same FP32 arithmetic order as the original
solver (``bdry_t.cu``, ``gd_t.cu`` and the free-surface helpers).

Free surface: only the top (``z_top``) face is supported.  With a free top,
the traction-image (timg) treatment uses no extra mask; the velocity
gradient conversion matrices ``matVx2Vz2`` / ``matVy2Vz2`` and the
viscoelastic frame matrix ``matD`` are stored in flat ``nx * ny * 9``
arrays indexed by ``((j * nx) + i) * 9`` with ``k = nk2``.
"""

from __future__ import annotations

import ctypes
import math
from typing import Any, Dict

import numpy as np
import torch

from .fd import centered_operator
from .numeric import f32, f32_add, f32_div, f32_mul, f32_sub

_SIDE_NAMES = (
    ("x_left", "x_right"),
    ("y_front", "y_back"),
    ("z_bottom", "z_top"),
)


def _side(boundary_params, idim, iside):
    d = boundary_params[_SIDE_NAMES[idim][iside]]
    return (
        int(d.get("pml", 0)),
        int(d.get("ablexp", 0)),
        int(d.get("free_surf", 0)),
        int(d.get("num_layers", 0)),
        f32(d.get("alpha_max", 0.0)),
        f32(d.get("beta_max", 0.0)),
        f32(d.get("ref_vel", 0.0)),
    )


def _slice64(arr, k1, k2, j1, j2, i1, i2):
    """Return a (k, j, i) sub-volume as contiguous float64 NumPy array."""
    if isinstance(arr, torch.Tensor):
        sub = arr[k1:k2 + 1, j1:j2 + 1, i1:i2 + 1]
        return sub.detach().cpu().to(torch.float64).contiguous().numpy()
    sub = np.asarray(arr, dtype=np.float64)[
        k1:k2 + 1, j1:j2 + 1, i1:i2 + 1
    ]
    return np.ascontiguousarray(sub)


def _geom_len_sum(xs, ys, zs, ni1, ni2, nj1, nj2, nk1, nk2, idim):
    """Sum Euclidean segment lengths in the exact original loop order."""
    if ni2 < ni1 or nj2 < nj1 or nk2 < nk1:
        return 0.0, 0
    dxs = _slice64(xs, nk1, nk2, nj1, nj2, ni1, ni2)
    dys = _slice64(ys, nk1, nk2, nj1, nj2, ni1, ni2)
    dzs = _slice64(zs, nk1, nk2, nj1, nj2, ni1, ni2)
    if idim == 0:
        # k outer, j middle, i segment inner
        ax, ay, az = dxs, dys, dzs
        axis = 2
    elif idim == 1:
        # k outer, i middle, j segment inner
        ax = np.transpose(dxs, (0, 2, 1))
        ay = np.transpose(dys, (0, 2, 1))
        az = np.transpose(dzs, (0, 2, 1))
        axis = 2
    else:
        # j outer, i middle, k segment inner
        ax = np.transpose(dxs, (1, 2, 0))
        ay = np.transpose(dys, (1, 2, 0))
        az = np.transpose(dzs, (1, 2, 0))
        axis = 2
    if ax.shape[axis] < 2:
        return 0.0, 0
    ddx = ax.take(range(1, ax.shape[axis]), axis=axis) - \
        ax.take(range(0, ax.shape[axis] - 1), axis=axis)
    ddy = ay.take(range(1, ay.shape[axis]), axis=axis) - \
        ay.take(range(0, ay.shape[axis] - 1), axis=axis)
    ddz = az.take(range(1, az.shape[axis]), axis=axis) - \
        az.take(range(0, az.shape[axis] - 1), axis=axis)
    seg = np.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
    flat = seg.reshape(-1, order="C")
    if flat.size == 0:
        return 0.0, 0
    total = float(np.add.accumulate(flat)[-1])
    return total, int(flat.size)


def _geom_len(xs, ys, zs, ni1, ni2, nj1, nj2, nk1, nk2, idim, active,
              parallel):
    L = 0.0
    num = 0
    if active and ni2 >= ni1 and nj2 >= nj1 and nk2 >= nk1:
        L, num = _geom_len_sum(
            xs, ys, zs, ni1, ni2, nj1, nj2, nk1, nk2, idim
        )
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        from mpi4py import MPI
        L = float(parallel.comm.allreduce(float(L), op=MPI.SUM))
        num = int(parallel.comm.allreduce(int(num), op=MPI.SUM))
    if num > 0:
        dh = f32(L / float(num))
        if idim == 0:
            span = ni2 - ni1
        elif idim == 1:
            span = nj2 - nj1
        else:
            span = nk2 - nk1
        L0 = f32_mul(dh, float(span))
    else:
        dh = 0.0
        L0 = 0.0
    return L0, dh


def _pml_R(num_lay):
    val = math.pow(
        10.0,
        -((math.log10(float(num_lay)) - 1.0) / math.log10(2.0) + 4.0),
    )
    return f32(val)


def _pml_dmax(L, Vp, Rpp):
    conspd = f32(2.0)
    log_rpp = float(_LOGF(Rpp))
    val = (
        -float(Vp) / (2.0 * float(L)) * log_rpp
        * (float(conspd) + 1.0)
    )
    return f32(val)


def _pml_d(x, L, dmax):
    if x < 0.0:
        return 0.0
    ratio = f32_div(x, L)
    power = float(_POWF(ratio, 2.0))
    return f32_mul(float(dmax), power)


def _pml_a(x, L, amax):
    if x < 0.0:
        return 0.0
    ratio = f32_div(x, L)
    power = float(_POWF(ratio, 1.0))
    val = float(amax) * (1.0 - power)
    return f32(val)


def _pml_b(x, L, bmax):
    if x < 0.0:
        return 1.0
    ratio = f32_div(x, L)
    power = float(_POWF(ratio, 2.0))
    val = 1.0 + (float(bmax) - 1.0) * power
    return f32(val)


def _libm_float_functions():
    libm = ctypes.CDLL("libm.so.6")
    powf = libm.powf
    powf.argtypes = [ctypes.c_float, ctypes.c_float]
    powf.restype = ctypes.c_float
    expf = libm.expf
    expf.argtypes = [ctypes.c_float]
    expf.restype = ctypes.c_float
    logf = libm.logf
    logf.argtypes = [ctypes.c_float]
    logf.restype = ctypes.c_float
    return powf, expf, logf


_POWF, _EXPF, _LOGF = _libm_float_functions()


def _ablexp_alpha(vel, dt, num_lay, dh):
    length = f32_mul(float(num_lay), dh)
    num_step = int(f32_div(f32_div(length, vel), dt))
    total = f32(0.0)
    for n in range(num_step):
        base = f32_div(f32_mul(f32_mul(float(n), dt), vel), length)
        term = float(_POWF(base, 2.0))
        total = f32_add(total, term)
    if total == 0.0:
        return f32(float("inf"))
    return f32(0.6 / float(total))


def _ablexp_masks(indices, vel, dt, num_lay, dh):
    alpha = _ablexp_alpha(vel, dt, num_lay, dh)
    vals = []
    for i in indices:
        ratio = f32_div(float(int(i)), float(int(num_lay)))
        power = float(_POWF(ratio, 2.0))
        arg = f32_mul(-alpha, power)
        vals.append(float(_EXPF(arg)))
    return torch.tensor(vals, dtype=torch.float32)


def _np32(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(torch.float32).numpy()
    return np.asarray(value, dtype=np.float32)


def _plane(inputs, name, k, j1, j2, i1, i2):
    return _np32(getattr(inputs, name)[k, j1:j2 + 1, i1:i2 + 1])


def _medium_plane(md, name, k, j1, j2, i1, i2):
    arr = md.raw_component(name)
    return _np32(arr[k, j1:j2 + 1, i1:i2 + 1])


def _invert3x3(a):
    inv = [[None] * 3 for _ in range(3)]
    inv[0][0] = a[1][1] * a[2][2] - a[2][1] * a[1][2]
    inv[0][1] = a[2][1] * a[0][2] - a[0][1] * a[2][2]
    inv[0][2] = a[0][1] * a[1][2] - a[0][2] * a[1][1]
    inv[1][0] = a[1][2] * a[2][0] - a[1][0] * a[2][2]
    inv[1][1] = a[0][0] * a[2][2] - a[2][0] * a[0][2]
    inv[1][2] = a[1][0] * a[0][2] - a[0][0] * a[1][2]
    inv[2][0] = a[1][0] * a[2][1] - a[1][1] * a[2][0]
    inv[2][1] = a[2][0] * a[0][1] - a[0][0] * a[2][1]
    inv[2][2] = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    det = (
        inv[0][0].astype(np.float64) * a[0][0].astype(np.float64)
        + inv[0][1].astype(np.float64) * a[1][0].astype(np.float64)
        + inv[0][2].astype(np.float64) * a[2][0].astype(np.float64)
    )
    det = 1.0 / det
    out = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            out[i][j] = (inv[i][j].astype(np.float64) * det).astype(
                np.float32
            )
    return out


def _matmul3x3(a, b):
    out = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            val = np.zeros_like(a[0][0], dtype=np.float32)
            for k in range(3):
                val = val + a[i][k] * b[k][j]
            out[i][j] = val
    return out


def _iso_abc(m, lam, mu):
    """A, B, C matrices for isotropic elastic/viscoelastic media."""
    xix, xiy, xiz = m["xi_x"], m["xi_y"], m["xi_z"]
    etx, ety, etz = m["eta_x"], m["eta_y"], m["eta_z"]
    ztx, zty, ztz = m["zeta_x"], m["zeta_y"], m["zeta_z"]
    lam2mu = lam + f32(2.0) * mu

    a = [[None] * 3 for _ in range(3)]
    a[0][0] = (lam2mu * ztx) * ztx + mu * (zty * zty + ztz * ztz)
    a[0][1] = (lam * ztx) * zty + (mu * zty) * ztx
    a[0][2] = (lam * ztx) * ztz + (mu * ztz) * ztx
    a[1][0] = (lam * zty) * ztx + (mu * ztx) * zty
    a[1][1] = (lam2mu * zty) * zty + mu * (ztx * ztx + ztz * ztz)
    a[1][2] = (lam * zty) * ztz + (mu * ztz) * zty
    a[2][0] = (lam * ztz) * ztx + (mu * ztx) * ztz
    a[2][1] = (lam * ztz) * zty + (mu * zty) * ztz
    a[2][2] = (lam2mu * ztz) * ztz + mu * (ztx * ztx + zty * zty)

    b = [[None] * 3 for _ in range(3)]
    b[0][0] = (-lam2mu * ztx) * xix - mu * (zty * xiy + ztz * xiz)
    b[0][1] = (-lam * ztx) * xiy - (mu * zty) * xix
    b[0][2] = (-lam * ztx) * xiz - (mu * ztz) * xix
    b[1][0] = (-lam * zty) * xix - (mu * ztx) * xiy
    b[1][1] = (-lam2mu * zty) * xiy - mu * (ztx * xix + ztz * xiz)
    b[1][2] = (-lam * zty) * xiz - (mu * ztz) * xiy
    b[2][0] = (-lam * ztz) * xix - (mu * ztx) * xiz
    b[2][1] = (-lam * ztz) * xiy - (mu * zty) * xiz
    b[2][2] = (-lam2mu * ztz) * xiz - mu * (ztx * xix + zty * xiy)

    c = [[None] * 3 for _ in range(3)]
    c[0][0] = (-lam2mu * ztx) * etx - mu * (zty * ety + ztz * etz)
    c[0][1] = (-lam * ztx) * ety - (mu * zty) * etx
    c[0][2] = (-lam * ztx) * etz - (mu * ztz) * etx
    c[1][0] = (-lam * zty) * etx - (mu * ztx) * ety
    c[1][1] = (-lam2mu * zty) * ety - mu * (ztx * etx + ztz * etz)
    c[1][2] = (-lam * zty) * etz - (mu * ztz) * ety
    c[2][0] = (-lam * ztz) * etx - (mu * ztx) * etz
    c[2][1] = (-lam * ztz) * ety - (mu * zty) * etz
    c[2][2] = (-lam2mu * ztz) * etz - mu * (ztx * etx + zty * ety)

    ainv = _invert3x3(a)
    return ainv, _matmul3x3(ainv, b), _matmul3x3(ainv, c)


def _vti_abc(comps, m):
    xix, xiy, xiz = m["xi_x"], m["xi_y"], m["xi_z"]
    etx, ety, etz = m["eta_x"], m["eta_y"], m["eta_z"]
    ztx, zty, ztz = m["zeta_x"], m["zeta_y"], m["zeta_z"]
    c11 = comps["c11"]
    c13 = comps["c13"]
    c33 = comps["c33"]
    c55 = comps["c55"]
    c66 = comps["c66"]
    c12 = (c11.astype(np.float64) - 2.0 * c66.astype(np.float64)).astype(
        np.float32
    )

    a = [[None] * 3 for _ in range(3)]
    a[0][0] = (c11 * ztx) * ztx + (c66 * zty) * zty + (c55 * ztz) * ztz
    a[0][1] = (c12 * zty) * ztx + (c66 * ztx) * zty
    a[0][2] = (c13 * ztz) * ztx + (c55 * ztx) * ztz
    a[1][0] = (c66 * zty) * ztx + (c12 * ztx) * zty
    a[1][1] = (c66 * ztx) * ztx + (c11 * zty) * zty + (c55 * ztz) * ztz
    a[1][2] = (c13 * ztz) * zty + (c55 * zty) * ztz
    a[2][0] = (c55 * ztz) * ztx + (c13 * ztx) * ztz
    a[2][1] = (c55 * ztz) * zty + (c13 * zty) * ztz
    a[2][2] = (c55 * ztx) * ztx + (c55 * zty) * zty + (c33 * ztz) * ztz

    b = [[None] * 3 for _ in range(3)]
    b[0][0] = (c11 * xix) * ztx + (c66 * xiy) * zty + (c55 * xiz) * ztz
    b[0][1] = (c12 * xiy) * ztx + (c66 * xix) * zty
    b[0][2] = (c13 * xiz) * ztx + (c55 * xix) * ztz
    b[1][0] = (c66 * xiy) * ztx + (c12 * xix) * zty
    b[1][1] = (c66 * xix) * ztx + (c11 * xiy) * zty + (c55 * xiz) * ztz
    b[1][2] = (c13 * xiz) * zty + (c55 * xiy) * ztz
    b[2][0] = (c55 * xiz) * ztx + (c13 * xix) * ztz
    b[2][1] = (c55 * xiz) * zty + (c13 * xiy) * ztz
    b[2][2] = (c55 * xix) * ztx + (c55 * xiy) * zty + (c33 * xiz) * ztz

    c = [[None] * 3 for _ in range(3)]
    c[0][0] = (c11 * etx) * ztx + (c66 * ety) * zty + (c55 * etz) * ztz
    c[0][1] = (c12 * ety) * ztx + (c66 * etx) * zty
    c[0][2] = (c13 * etz) * ztx + (c55 * etx) * ztz
    c[1][0] = (c66 * ety) * ztx + (c12 * etx) * zty
    c[1][1] = (c66 * etx) * ztx + (c11 * ety) * zty + (c55 * etz) * ztz
    c[1][2] = (c13 * etz) * zty + (c55 * ety) * ztz
    c[2][0] = (c55 * etz) * ztx + (c13 * etx) * ztz
    c[2][1] = (c55 * etz) * zty + (c13 * ety) * ztz
    c[2][2] = (c55 * etx) * ztx + (c55 * ety) * zty + (c33 * etz) * ztz

    ainv = _invert3x3(a)
    ab = _matmul3x3(ainv, b)
    ac = _matmul3x3(ainv, c)
    return (
        [[-ab[i][j] for j in range(3)] for i in range(3)],
        [[-ac[i][j] for j in range(3)] for i in range(3)],
    )


_ANISO_ENTRY_COEFFS = (
    (("c11", "c16", "c15"), ("c16", "c66", "c56"),
     ("c15", "c56", "c55")),
    (("c16", "c12", "c14"), ("c66", "c26", "c46"),
     ("c56", "c25", "c45")),
    (("c15", "c14", "c13"), ("c56", "c46", "c36"),
     ("c55", "c45", "c35")),
    (("c16", "c66", "c56"), ("c12", "c26", "c25"),
     ("c14", "c46", "c45")),
    (("c66", "c26", "c46"), ("c26", "c22", "c24"),
     ("c46", "c24", "c44")),
    (("c56", "c46", "c36"), ("c25", "c24", "c23"),
     ("c45", "c44", "c34")),
    (("c15", "c56", "c55"), ("c14", "c46", "c45"),
     ("c13", "c36", "c35")),
    (("c56", "c25", "c45"), ("c46", "c24", "c44"),
     ("c36", "c23", "c34")),
    (("c55", "c45", "c35"), ("c45", "c44", "c34"),
     ("c35", "c34", "c33")),
)


def _aniso_matrix(c, u, z):
    """Build one 3x3 matrix from Voigt components and metric vectors."""
    u0, u1, u2 = u
    z0, z1, z2 = z
    out = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            groups = _ANISO_ENTRY_COEFFS[i * 3 + j]
            terms = []
            for q, (na, nb, nc) in enumerate(groups):
                grp = (c[na] * u0 + c[nb] * u1) + c[nc] * u2
                terms.append(grp * (z0, z1, z2)[q])
            out[i][j] = (terms[0] + terms[1]) + terms[2]
    return out


def _aniso_abc(md, m):
    c = {name: md[name] for name in (
        "c11", "c12", "c13", "c14", "c15", "c16",
        "c22", "c23", "c24", "c25", "c26",
        "c33", "c34", "c35", "c36",
        "c44", "c45", "c46",
        "c55", "c56", "c66",
    )}
    xi = (m["xi_x"], m["xi_y"], m["xi_z"])
    eta = (m["eta_x"], m["eta_y"], m["eta_z"])
    zeta = (m["zeta_x"], m["zeta_y"], m["zeta_z"])
    a = _aniso_matrix(c, zeta, zeta)
    b = _aniso_matrix(c, xi, zeta)
    d = _aniso_matrix(c, eta, zeta)
    ainv = _invert3x3(a)
    ab = _matmul3x3(ainv, b)
    ad = _matmul3x3(ainv, d)
    return (
        [[-ab[i][j] for j in range(3)] for i in range(3)],
        [[-ad[i][j] for j in range(3)] for i in range(3)],
    )


def _visco_d_matrix(inputs, m, nk2, nj1, nj2, ni1, ni2):
    coef, indx = centered_operator()
    coef = [float(v) for v in coef.tolist()]
    indx = [int(v) for v in indx.tolist()]
    nj = nj2 - nj1 + 1
    ni = ni2 - ni1 + 1
    x_et = None
    y_et = None
    z_et = None
    for n, off in enumerate(indx):
        j0 = nj1 + off
        j1 = nj2 + off + 1
        xv = _np32(inputs.x[nk2, j0:j1, ni1:ni2 + 1])
        yv = _np32(inputs.y[nk2, j0:j1, ni1:ni2 + 1])
        zv = _np32(inputs.z[nk2, j0:j1, ni1:ni2 + 1])
        term_x = xv * coef[n]
        term_y = yv * coef[n]
        term_z = zv * coef[n]
        if n == 0:
            x_et, y_et, z_et = term_x, term_y, term_z
        else:
            x_et = x_et + term_x
            y_et = y_et + term_y
            z_et = z_et + term_z
    x_et = np.asarray(x_et, dtype=np.float32)
    y_et = np.asarray(y_et, dtype=np.float32)
    z_et = np.asarray(z_et, dtype=np.float32)
    rad = (x_et * x_et + y_et * y_et) + z_et * z_et
    e_n = (1.0 / np.sqrt(rad).astype(np.float64)).astype(np.float32)
    e31, e32, e33 = m["zeta_x"], m["zeta_y"], m["zeta_z"]
    rad_m = (e31 * e31 + e32 * e32) + e33 * e33
    e_m = (1.0 / np.sqrt(rad_m).astype(np.float64)).astype(np.float32)
    e_nm = e_n * e_m

    d = [[None] * 3 for _ in range(3)]
    d[0][0] = (y_et * e33 - z_et * e32) * e_nm
    d[0][1] = (z_et * e31 - x_et * e33) * e_nm
    d[0][2] = (x_et * e32 - y_et * e31) * e_nm
    d[1][0] = x_et * e_n
    d[1][1] = y_et * e_n
    d[1][2] = z_et * e_n
    d[2][0] = e31 * e_m
    d[2][1] = e32 * e_m
    d[2][2] = e33 * e_m
    return d


def _flatten_top_matrices(mats, nx, ny, nj1, nj2, ni1, ni2):
    out = torch.zeros(nx * ny * 9, dtype=torch.float32)
    if mats is None:
        return out
    stacked = np.stack(
        [np.ascontiguousarray(mats[i][j]) for i in range(3)
         for j in range(3)], axis=-1
    )
    view = out.numpy().reshape(ny, nx, 9)
    view[nj1:nj2 + 1, ni1:ni2 + 1, :] = stacked
    return out


def _free_surface_matrices(inputs, md, nx, ny, ni1, ni2, nj1, nj2, nk2):
    """Return (matVx2Vz2, matVy2Vz2, matD) or None if not needed."""
    kind = int(getattr(md, "kind", 0))
    if kind == 1:  # acoustic: no conversion matrices
        return None
    names = set(md.component_names())
    m = {}
    for name in ("xi_x", "xi_y", "xi_z", "eta_x", "eta_y", "eta_z",
                 "zeta_x", "zeta_y", "zeta_z"):
        m[name] = _plane(inputs, name, nk2, nj1, nj2, ni1, ni2)

    if kind == 2:  # elastic isotropic
        lam = _medium_plane(md, "lambda", nk2, nj1, nj2, ni1, ni2)
        mu = _medium_plane(md, "mu", nk2, nj1, nj2, ni1, ni2)
        _, ab, ac = _iso_abc(m, lam, mu)
        return ab, ac, None
    if kind == 3:  # elastic VTI
        comps = {
            name: _medium_plane(md, name, nk2, nj1, nj2, ni1, ni2)
            for name in ("c11", "c13", "c33", "c55", "c66")
        }
        ab, ac = _vti_abc(comps, m)
        return ab, ac, None
    if kind == 4:  # elastic anisotropic
        comps = {
            name: _medium_plane(md, name, nk2, nj1, nj2, ni1, ni2)
            for name in names if name.startswith("c") and len(name) == 3
        }
        ab, ac = _aniso_abc(comps, m)
        return ab, ac, None
    if kind == 5:  # viscoelastic isotropic
        if int(getattr(md, "visco_kind", 0)) != 2:
            return None
        lam = _medium_plane(md, "lambda", nk2, nj1, nj2, ni1, ni2)
        mu = _medium_plane(md, "mu", nk2, nj1, nj2, ni1, ni2)
        _, ab, ac = _iso_abc(m, lam, mu)
        dmat = _visco_d_matrix(inputs, m, nk2, nj1, nj2, ni1, ni2)
        return ab, ac, dmat
    return None


def prepare_boundary(boundary_params: Dict[str, Any], inputs, md, dt: float,
                     parallel=None):
    """Compute all 3D boundary coefficient arrays for one simulation."""
    if hasattr(boundary_params, "to_dict"):
        boundary_params = boundary_params.to_dict()
    dt = f32(dt)

    sides = {}
    is_enable_free = 0
    is_enable_ablexp = 0
    for idim in range(3):
        for iside in range(2):
            pml, ablexp, free, num_layers, amax, bmax, ref_vel = _side(
                boundary_params, idim, iside
            )
            sides[(idim, iside)] = (
                pml, ablexp, free, num_layers, amax, bmax, ref_vel
            )
            if free == 1:
                is_enable_free = 1
            if ablexp == 1:
                is_enable_ablexp = 1

    xs = inputs.x
    ys = inputs.y
    zs = inputs.z
    ni1, ni2 = int(inputs.ni1), int(inputs.ni2)
    nj1, nj2 = int(inputs.nj1), int(inputs.nj2)
    nk1, nk2 = int(inputs.nk1), int(inputs.nk2)
    nx, ny, nz = int(inputs.nx), int(inputs.ny), int(inputs.nz)
    ni, nj, nk = int(inputs.ni), int(inputs.nj), int(inputs.nk)

    use_mpi = parallel is not None and int(getattr(parallel, "size", 1)) > 1

    # ---- CFSPML bounds, geometry and profiles ----------------------------
    pml_bounds = [[None, None] for _ in range(3)]
    for idim in range(3):
        for iside in range(2):
            num_layers = sides[(idim, iside)][3]
            p_ni1, p_ni2 = ni1, ni2
            p_nj1, p_nj2 = nj1, nj2
            p_nk1, p_nk2 = nk1, nk2
            if idim == 0 and iside == 0:
                p_ni2 = p_ni1 + num_layers
            elif idim == 0 and iside == 1:
                p_ni1 = p_ni2 - num_layers
            elif idim == 1 and iside == 0:
                p_nj2 = p_nj1 + num_layers
            elif idim == 1 and iside == 1:
                p_nj1 = p_nj2 - num_layers
            elif idim == 2 and iside == 0:
                p_nk2 = p_nk1 + num_layers
            elif idim == 2 and iside == 1:
                p_nk1 = p_nk2 - num_layers
            pml_bounds[idim][iside] = (
                p_ni1, p_ni2, p_nj1, p_nj2, p_nk1, p_nk2
            )

    pml_geom = [[None, None] for _ in range(3)]
    if use_mpi:
        # All ranks enter the collectives in the same order, including
        # inactive sides.
        for idim in range(3):
            for iside in range(2):
                b = pml_bounds[idim][iside]
                active = sides[(idim, iside)][0] == 1
                pml_geom[idim][iside] = _geom_len(
                    xs, ys, zs, b[0], b[1], b[2], b[3], b[4], b[5],
                    idim, active, parallel,
                )

    pml_data = [[None, None] for _ in range(3)]
    for idim in range(3):
        for iside in range(2):
            pml, ablexp, free, num_layers, amax, bmax, ref_vel = sides[
                (idim, iside)
            ]
            b = pml_bounds[idim][iside]
            a_t = torch.zeros(0, dtype=torch.float32)
            b_t = torch.zeros(0, dtype=torch.float32)
            d_t = torch.zeros(0, dtype=torch.float32)
            if pml == 1:
                npoints = num_layers + 1
                if use_mpi:
                    L0, dh = pml_geom[idim][iside]
                else:
                    L0, dh = _geom_len(
                        xs, ys, zs, b[0], b[1], b[2], b[3], b[4], b[5],
                        idim, True, parallel,
                    )
                num_lay = f32(float(npoints - 1))
                Rpp = _pml_R(num_lay)
                dmax = _pml_dmax(L0, ref_vel, Rpp)
                a_list = [0.0] * npoints
                b_list = [0.0] * npoints
                d_list = [0.0] * npoints
                for n in range(npoints):
                    L = f32_mul(float(n), dh)
                    idx = npoints - 1 - n if iside == 0 else n
                    d_list[idx] = _pml_d(L, L0, dmax)
                    a_list[idx] = _pml_a(L, L0, amax)
                    b_list[idx] = _pml_b(L, L0, bmax)
                    d_list[idx] = f32_div(d_list[idx], b_list[idx])
                    a_list[idx] = f32_add(a_list[idx], d_list[idx])
                    b_list[idx] = f32(1.0 / float(b_list[idx]))
                a_t = torch.tensor(a_list, dtype=torch.float32)
                b_t = torch.tensor(b_list, dtype=torch.float32)
                d_t = torch.tensor(d_list, dtype=torch.float32)
            pml_data[idim][iside] = {
                "is_pml": int(pml),
                "num_layers": int(num_layers),
                "ni1": int(b[0]), "ni2": int(b[1]),
                "nj1": int(b[2]), "nj2": int(b[3]),
                "nk1": int(b[4]), "nk2": int(b[5]),
                "A": a_t.contiguous(),
                "B": b_t.contiguous(),
                "D": d_t.contiguous(),
            }

    # ---- ABLEXP blocks and masks -----------------------------------------
    nlay_x0 = int(sides[(0, 0)][3])
    nlay_x1 = int(sides[(0, 1)][3])
    nlay_y0 = int(sides[(1, 0)][3])
    nlay_y1 = int(sides[(1, 1)][3])
    nlay_z0 = int(sides[(2, 0)][3])
    nlay_z1 = int(sides[(2, 1)][3])
    ni_x = nlay_x0 + nlay_x1
    nj_y = nlay_y0 + nlay_y1

    blk = [None] * 6
    blk[0] = {
        "ni": nlay_x0, "ni1": ni1, "ni2": ni1 + nlay_x0 - 1,
        "nj": nj, "nj1": nj1, "nj2": nj1 + nj - 1,
        "nk": nk, "nk1": nk1, "nk2": nk1 + nk - 1,
    }
    blk[1] = {
        "ni": nlay_x1, "ni1": ni2 - nlay_x1 + 1,
        "ni2": ni2,
        "nj": nj, "nj1": nj1, "nj2": nj1 + nj - 1,
        "nk": nk, "nk1": nk1, "nk2": nk1 + nk - 1,
    }
    blk[2] = {
        "ni": ni - ni_x, "ni1": ni1 + nlay_x0,
        "ni2": ni1 + nlay_x0 + (ni - ni_x) - 1,
        "nj": nlay_y0, "nj1": nj1, "nj2": nj1 + nlay_y0 - 1,
        "nk": nk, "nk1": nk1, "nk2": nk1 + nk - 1,
    }
    blk[3] = {
        "ni": ni - ni_x, "ni1": ni1 + nlay_x0,
        "ni2": ni1 + nlay_x0 + (ni - ni_x) - 1,
        "nj": nlay_y1, "nj1": nj2 - nlay_y1 + 1, "nj2": nj2,
        "nk": nk, "nk1": nk1, "nk2": nk1 + nk - 1,
    }
    blk[4] = {
        "ni": ni - ni_x, "ni1": ni1 + nlay_x0,
        "ni2": ni1 + nlay_x0 + (ni - ni_x) - 1,
        "nj": nj - nj_y, "nj1": nj1 + nlay_y0,
        "nj2": nj1 + nlay_y0 + (nj - nj_y) - 1,
        "nk": nlay_z0, "nk1": nk1, "nk2": nk1 + nlay_z0 - 1,
    }
    blk[5] = {
        "ni": ni - ni_x, "ni1": ni1 + nlay_x0,
        "ni2": ni1 + nlay_x0 + (ni - ni_x) - 1,
        "nj": nj - nj_y, "nj1": nj1 + nlay_y0,
        "nj2": nj1 + nlay_y0 + (nj - nj_y) - 1,
        "nk": nlay_z1, "nk1": nk2 - nlay_z1 + 1, "nk2": nk2,
    }
    for n in range(6):
        blk[n]["enable"] = 1 if (
            blk[n]["ni"] > 0 and blk[n]["nj"] > 0 and blk[n]["nk"] > 0
        ) else 0

    abl_dh = [0.0] * 6
    if use_mpi:
        for n in range(6):
            idim = 0 if n < 2 else 1 if n < 4 else 2
            d = blk[n]
            _, dh = _geom_len(
                xs, ys, zs, d["ni1"], d["ni2"], d["nj1"], d["nj2"],
                d["nk1"], d["nk2"], idim, d["enable"] == 1, parallel,
            )
            abl_dh[n] = dh

    ex = torch.ones(nx, dtype=torch.float32)
    ey = torch.ones(ny, dtype=torch.float32)
    ez = torch.ones(nz, dtype=torch.float32)
    if is_enable_ablexp == 1:
        for n in range(6):
            if blk[n]["enable"] != 1:
                continue
            idim = 0 if n < 2 else 1 if n < 4 else 2
            d = blk[n]
            if use_mpi:
                dh = abl_dh[n]
            else:
                _, dh = _geom_len(
                    xs, ys, zs, d["ni1"], d["ni2"], d["nj1"], d["nj2"],
                    d["nk1"], d["nk2"], idim, True, None,
                )
            side = n % 2
            if idim == 0:
                nlay = d["ni"]
                start, end = d["ni1"], d["ni2"]
                if side == 0:
                    indices = [nlay - (i - start) for i in range(start, end + 1)]
                else:
                    indices = [i - start + 1 for i in range(start, end + 1)]
                ex[start:end + 1] = _ablexp_masks(
                    indices, sides[(0, side)][6], dt, nlay, dh
                )
            elif idim == 1:
                nlay = d["nj"]
                start, end = d["nj1"], d["nj2"]
                if side == 0:
                    indices = [nlay - (j - start) for j in range(start, end + 1)]
                else:
                    indices = [j - start + 1 for j in range(start, end + 1)]
                ey[start:end + 1] = _ablexp_masks(
                    indices, sides[(1, side)][6], dt, nlay, dh
                )
            else:
                nlay = d["nk"]
                start, end = d["nk1"], d["nk2"]
                if side == 0:
                    indices = [nlay - (k - start) for k in range(start, end + 1)]
                else:
                    indices = [k - start + 1 for k in range(start, end + 1)]
                ez[start:end + 1] = _ablexp_masks(
                    indices, sides[(2, side)][6], dt, nlay, dh
                )

    # ---- free surface top / timg matrices --------------------------------
    free_sides = [[0, 0], [0, 0], [0, 0]]
    for idim in range(3):
        for iside in range(2):
            free_sides[idim][iside] = int(sides[(idim, iside)][2])
    timg = 1 if free_sides[2][1] == 1 else 0

    if is_enable_free == 1:
        mat_vx2vz = torch.zeros(nx * ny * 9, dtype=torch.float32)
        mat_vy2vz = torch.zeros(nx * ny * 9, dtype=torch.float32)
        mat_d = torch.zeros(nx * ny * 9, dtype=torch.float32)
        if timg == 1:
            mats = _free_surface_matrices(
                inputs, md, nx, ny, ni1, ni2, nj1, nj2, nk2
            )
            if mats is not None:
                ab, ac, dmat = mats
                mat_vx2vz = _flatten_top_matrices(
                    ab, nx, ny, nj1, nj2, ni1, ni2
                )
                mat_vy2vz = _flatten_top_matrices(
                    ac, nx, ny, nj1, nj2, ni1, ni2
                )
                if dmat is not None:
                    mat_d = _flatten_top_matrices(
                        dmat, nx, ny, nj1, nj2, ni1, ni2
                    )
    else:
        mat_vx2vz = torch.zeros(0, dtype=torch.float32)
        mat_vy2vz = torch.zeros(0, dtype=torch.float32)
        mat_d = torch.zeros(0, dtype=torch.float32)

    return {
        "pml": pml_data,
        "blk": blk,
        "ablexp_Ex": ex.contiguous(),
        "ablexp_Ey": ey.contiguous(),
        "ablexp_Ez": ez.contiguous(),
        "is_enable_ablexp": int(is_enable_ablexp),
        "is_enable_free": int(is_enable_free),
        "free_sides": free_sides,
        "timg": int(timg),
        "matVx2Vz2": mat_vx2vz.contiguous(),
        "matVy2Vz2": mat_vy2vz.contiguous(),
        "matD": mat_d.contiguous(),
    }
