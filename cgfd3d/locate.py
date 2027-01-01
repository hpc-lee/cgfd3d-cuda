"""Coordinate localization, depth conversion, and station resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import torch

from .numeric import f32

if TYPE_CHECKING:
    from .grid import Grid

_NGHOSTS = 3
_TILE_COUNT = 4
_SAMPLE_POINTS = 100


def _f32_t(value) -> torch.Tensor:
    return torch.tensor(f32(value), dtype=torch.float32)


def _is_inner(grid: Grid, i: int, j: int, k: int) -> bool:
    return (
        grid.ni1 <= i <= grid.ni2
        and grid.nj1 <= j <= grid.nj2
        and grid.nk1 <= k <= grid.nk2
    )


def _tile_ranges(n_phys: int, start_phys: int):
    avg = n_phys // _TILE_COUNT
    left = n_phys % _TILE_COUNT
    starts = []
    ends = []
    for tile in range(_TILE_COUNT):
        start = start_phys if tile == 0 else ends[tile - 1] + 1
        end = start + avg - 1 + (1 if tile < left else 0)
        starts.append(start)
        ends.append(end)
    return starts, ends


def _ensure_cell_bounds(grid: Grid) -> Dict[str, object]:
    """Build and cache per-cell AABBs and 4x4x4 tile ranges/bounds."""
    cache = getattr(grid, "_locate_cache", None)
    if cache is not None:
        return cache

    nz, ny, nx = grid.nz, grid.ny, grid.nx
    ck, cj, ci = nz - 1, ny - 1, nx - 1
    if ck <= 0 or cj <= 0 or ci <= 0:
        raise ValueError("grid is too small for cell localization")

    xmin = grid.x[:ck, :cj, :ci].clone()
    xmax = xmin.clone()
    ymin = grid.y[:ck, :cj, :ci].clone()
    ymax = ymin.clone()
    zmin = grid.z[:ck, :cj, :ci].clone()
    zmax = zmin.clone()
    for n3 in range(2):
        for n2 in range(2):
            for n1 in range(2):
                if n3 == 0 and n2 == 0 and n1 == 0:
                    continue
                sl = (
                    slice(n3, n3 + ck),
                    slice(n2, n2 + cj),
                    slice(n1, n1 + ci),
                )
                cx = grid.x[sl]
                cy = grid.y[sl]
                cz = grid.z[sl]
                xmin = torch.minimum(xmin, cx)
                xmax = torch.maximum(xmax, cx)
                ymin = torch.minimum(ymin, cy)
                ymax = torch.maximum(ymax, cy)
                zmin = torch.minimum(zmin, cz)
                zmax = torch.maximum(zmax, cz)

    i_starts, i_ends = _tile_ranges(grid.ni, grid.ni1)
    j_starts, j_ends = _tile_ranges(grid.nj, grid.nj1)
    k_starts, k_ends = _tile_ranges(grid.nk, grid.nk1)
    tile_xmin = np.full((4, 4, 4), 1.0e26, dtype=np.float32)
    tile_xmax = np.full((4, 4, 4), -1.0e26, dtype=np.float32)
    tile_ymin = np.full((4, 4, 4), 1.0e26, dtype=np.float32)
    tile_ymax = np.full((4, 4, 4), -1.0e26, dtype=np.float32)
    tile_zmin = np.full((4, 4, 4), 1.0e26, dtype=np.float32)
    tile_zmax = np.full((4, 4, 4), -1.0e26, dtype=np.float32)
    for kt in range(4):
        k0, k1 = k_starts[kt], k_ends[kt]
        for jt in range(4):
            j0, j1 = j_starts[jt], j_ends[jt]
            for it in range(4):
                i0, i1 = i_starts[it], i_ends[it]
                if k0 > k1 or j0 > j1 or i0 > i1:
                    continue
                sl = (
                    slice(k0, k1 + 1),
                    slice(j0, j1 + 1),
                    slice(i0, i1 + 1),
                )
                tile_xmin[kt, jt, it] = float(xmin[sl].min())
                tile_xmax[kt, jt, it] = float(xmax[sl].max())
                tile_ymin[kt, jt, it] = float(ymin[sl].min())
                tile_ymax[kt, jt, it] = float(ymax[sl].max())
                tile_zmin[kt, jt, it] = float(zmin[sl].min())
                tile_zmax[kt, jt, it] = float(zmax[sl].max())

    cache = {
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax,
        "zmin": zmin,
        "zmax": zmax,
        "i_starts": i_starts,
        "i_ends": i_ends,
        "j_starts": j_starts,
        "j_ends": j_ends,
        "k_starts": k_starts,
        "k_ends": k_ends,
        "tile_xmin": tile_xmin,
        "tile_xmax": tile_xmax,
        "tile_ymin": tile_ymin,
        "tile_ymax": tile_ymax,
        "tile_zmin": tile_zmin,
        "tile_zmax": tile_zmax,
    }
    grid._locate_cache = cache
    return cache


def _dot3(a, b) -> np.float32:
    result = np.float32(0.0)
    for i in range(3):
        result = np.float32(result + np.float32(a[i] * b[i]))
    return result


def _cross3(a, b):
    return (
        np.float32(np.float32(a[1] * b[2]) - np.float32(a[2] * b[1])),
        np.float32(np.float32(a[2] * b[0]) - np.float32(a[0] * b[2])),
        np.float32(np.float32(a[0] * b[1]) - np.float32(a[1] * b[0])),
    )


# Ten tetrahedra used by CGFD3D to cover a possibly non-planar
# hexahedral cell.  Each entry is (a, b, c, d) into the 8 cell corners.
_HEX_TETS = (
    (0, 1, 2, 4),
    (2, 4, 6, 7),
    (1, 2, 3, 7),
    (1, 4, 5, 7),
    (1, 2, 4, 7),
    (0, 4, 5, 6),
    (0, 2, 3, 6),
    (3, 5, 6, 7),
    (0, 1, 3, 5),
    (0, 3, 5, 6),
)


_HEX_FACES = (
    (0, 1, 3, 2),  # k low
    (4, 5, 7, 6),  # k high
    (0, 1, 5, 4),  # j low
    (2, 3, 7, 6),  # j high
    (0, 2, 6, 4),  # i low
    (1, 3, 7, 5),  # i high
)


def _cross3_f64(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3_f64(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _is_point_in_planar_hexahedron(
    px: float, py: float, pz: float,
    vx, vy, vz,
) -> Optional[bool]:
    """Exact convex planar-faced hexahedron half-space test in FP64.

    Returns True/False when all six quadrilateral faces are planar (within
    tolerance) and the cell is convex; returns None so the caller can fall
    back to the ten-tetrahedron test for non-planar or non-convex cells.
    """
    verts = [
        (float(vx[i]), float(vy[i]), float(vz[i]))
        for i in range(8)
    ]
    cx = sum(v[0] for v in verts) / 8.0
    cy = sum(v[1] for v in verts) / 8.0
    cz = sum(v[2] for v in verts) / 8.0
    center = (cx, cy, cz)
    xmin = min(v[0] for v in verts)
    xmax = max(v[0] for v in verts)
    ymin = min(v[1] for v in verts)
    ymax = max(v[1] for v in verts)
    zmin = min(v[2] for v in verts)
    zmax = max(v[2] for v in verts)
    cell_scale = np.sqrt(
        (xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2
    )
    if cell_scale <= 1.0e-20:
        return None

    planes = []
    for face in _HEX_FACES:
        pts = [verts[idx] for idx in face]
        fx = sum(v[0] for v in pts) / 4.0
        fy = sum(v[1] for v in pts) / 4.0
        fz = sum(v[2] for v in pts) / 4.0
        fcenter = (fx, fy, fz)
        normal = [0.0, 0.0, 0.0]
        for q in range(4):
            a = (
                pts[q][0] - fx,
                pts[q][1] - fy,
                pts[q][2] - fz,
            )
            b = (
                pts[(q + 1) % 4][0] - fx,
                pts[(q + 1) % 4][1] - fy,
                pts[(q + 1) % 4][2] - fz,
            )
            c = _cross3_f64(a, b)
            normal[0] += c[0]
            normal[1] += c[1]
            normal[2] += c[2]
        nlen = np.sqrt(_dot3_f64(normal, normal))
        if nlen <= 1.0e-20:
            return None
        unit = (normal[0] / nlen, normal[1] / nlen, normal[2] / nlen)
        dev = 0.0
        edge_scale = 0.0
        for q in range(4):
            qv = (
                pts[q][0] - fx,
                pts[q][1] - fy,
                pts[q][2] - fz,
            )
            dev = max(dev, abs(_dot3_f64(unit, qv)))
            nxt = pts[(q + 1) % 4]
            edge_scale = max(
                edge_scale,
                np.sqrt(
                    (nxt[0] - pts[q][0]) ** 2
                    + (nxt[1] - pts[q][1]) ** 2
                    + (nxt[2] - pts[q][2]) ** 2
                ),
            )
        if edge_scale <= 1.0e-20:
            return None
        if dev > 1.0e-5 * edge_scale:
            return None
        if _dot3_f64(
            unit, (fx - cx, fy - cy, fz - cz)
        ) < 0.0:
            unit = (-unit[0], -unit[1], -unit[2])
        planes.append((unit, fcenter))

    # Convexity check: every cell corner must be on the inner side of every
    # outward-oriented face plane.
    conv_tol = 1.0e-5 * cell_scale
    for unit, fcenter in planes:
        for vtx in verts:
            d = _dot3_f64(
                unit, (vtx[0] - fcenter[0],
                       vtx[1] - fcenter[1],
                       vtx[2] - fcenter[2])
            )
            if d > conv_tol:
                return None

    point = (float(px), float(py), float(pz))
    pt_tol = 1.0e-6 * cell_scale
    for unit, fcenter in planes:
        d = _dot3_f64(
            unit, (point[0] - fcenter[0],
                   point[1] - fcenter[1],
                   point[2] - fcenter[2])
        )
        if d > pt_tol:
            return False
    return True


def _is_point_in_hexahedron_10tet(
    px: np.float32, py: np.float32, pz: np.float32,
    vx, vy, vz,
) -> bool:
    for a, b, c, d in _HEX_TETS:
        ax, ay, az = vx[a], vy[a], vz[a]
        e1 = (
            np.float32(vx[b] - ax),
            np.float32(vy[b] - ay),
            np.float32(vz[b] - az),
        )
        e2 = (
            np.float32(vx[c] - ax),
            np.float32(vy[c] - ay),
            np.float32(vz[c] - az),
        )
        e3 = (
            np.float32(vx[d] - ax),
            np.float32(vy[d] - ay),
            np.float32(vz[d] - az),
        )
        det = _dot3(e1, _cross3(e2, e3))
        if abs(float(det)) <= 1.0e-20:
            continue
        ep = (
            np.float32(px - ax),
            np.float32(py - ay),
            np.float32(pz - az),
        )
        u = np.float32(_dot3(ep, _cross3(e2, e3)) / det)
        v = np.float32(_dot3(e1, _cross3(ep, e3)) / det)
        w = np.float32(_dot3(e1, _cross3(e2, ep)) / det)
        l0 = np.float32(np.float32(1.0) - u - v - w)
        tol = np.float32(-1.0e-6)
        if u >= tol and v >= tol and w >= tol and l0 >= tol:
            return True
    return False


def _is_point_in_hexahedron(
    px: np.float32, py: np.float32, pz: np.float32,
    vx, vy, vz,
) -> bool:
    """Inclusive point-in-hexahedron test.

    Planar convex quadrilateral-faced cells use an exact FP64 six-face
    half-space test.  Non-planar or non-convex cells fall back to the
    CGFD3D ten-tetrahedron barycentric test.
    """
    planar = _is_point_in_planar_hexahedron(
        float(px), float(py), float(pz), vx, vy, vz
    )
    if planar is not None:
        return planar
    return _is_point_in_hexahedron_10tet(px, py, pz, vx, vy, vz)


def _is_point_in_quad(
    px: np.float32, py: np.float32, vertx, verty,
) -> bool:
    vx = (
        vertx[0], vertx[1], vertx[3], vertx[2],
    )
    vy = (
        verty[0], verty[1], verty[3], verty[2],
    )
    for i in range(4):
        j = 0 if i == 3 else i + 1
        ex = np.float32(vx[j] - vx[i])
        ey = np.float32(vy[j] - vy[i])
        pxv = np.float32(px - vx[i])
        pyv = np.float32(py - vy[i])
        sign = np.float32(
            np.float32(ex * pyv) - np.float32(ey * pxv)
        )
        length = np.sqrt(
            np.float32(np.float32(ex * ex) + np.float32(ey * ey))
        )
        sign = np.float32(sign / length)
        if float(sign) < -1e-6:
            return False
    return True


def _rdinterp_2d(
    sx: np.float32, sy: np.float32,
    points_x, points_y, points_v,
) -> np.float32:
    weights = [np.float32(0.0)] * 4
    total_weight = np.float32(0.0)
    at_point = -1
    for i in range(4):
        dx = np.float32(sx - points_x[i])
        dy = np.float32(sy - points_y[i])
        dist = np.sqrt(
            np.float32(np.float32(dx * dx) + np.float32(dy * dy))
        )
        if dist < np.float32(1e-9):
            at_point = i
        else:
            weights[i] = np.float32(np.float32(1.0) / dist)
            total_weight = np.float32(total_weight + weights[i])
    if at_point >= 0:
        return points_v[at_point]
    if total_weight == np.float32(0.0):
        return np.float32(0.0)
    val = np.float32(0.0)
    inv_total = np.float32(np.float32(1.0) / total_weight)
    for i in range(4):
        weights[i] = np.float32(weights[i] * inv_total)
        val = np.float32(
            val + np.float32(weights[i] * points_v[i])
        )
    return val


def _coord2shift_sample(
    sx: torch.Tensor, sy: torch.Tensor, sz: torch.Tensor,
    points_x: torch.Tensor, points_y: torch.Tensor,
    points_z: torch.Tensor,
) -> Tuple[float, float, float]:
    n = _SAMPLE_POINTS
    denom = torch.tensor(float(n), dtype=torch.float32)
    idx = torch.arange(n + 1, dtype=torch.float32)
    lx1 = idx / denom
    lx0 = torch.tensor(1.0, dtype=torch.float32) - lx1
    ly1 = idx / denom
    ly0 = torch.tensor(1.0, dtype=torch.float32) - ly1
    lz1 = idx / denom
    lz0 = torch.tensor(1.0, dtype=torch.float32) - lz1

    lx_axis = (lx0, lx1)
    ly_axis = (ly0, ly1)
    lz_axis = (lz0, lz1)
    x_pt = torch.zeros((n + 1, n + 1, n + 1), dtype=torch.float32)
    y_pt = torch.zeros_like(x_pt)
    z_pt = torch.zeros_like(x_pt)
    for kk in range(2):
        lz = lz_axis[kk][:, None, None]
        for jj in range(2):
            ly = ly_axis[jj][None, :, None]
            for ii in range(2):
                lx = lx_axis[ii][None, None, :]
                idx_cube = ii + jj * 2 + kk * 4
                weight = (lx * ly) * lz
                # Contract each weight*point accumulation as an FMA to
                # match the GPU kernel's single rounding.
                x_pt = (
                    weight.to(torch.float64)
                    * points_x[idx_cube].to(torch.float64)
                    + x_pt.to(torch.float64)
                ).to(torch.float32)
                y_pt = (
                    weight.to(torch.float64)
                    * points_y[idx_cube].to(torch.float64)
                    + y_pt.to(torch.float64)
                ).to(torch.float32)
                z_pt = (
                    weight.to(torch.float64)
                    * points_z[idx_cube].to(torch.float64)
                    + z_pt.to(torch.float64)
                ).to(torch.float32)

    dx = sx - x_pt
    dy = sy - y_pt
    dz = sz - z_pt
    dist2 = dx * dx
    dist2 = dist2 + dy * dy
    dist2 = dist2 + dz * dz
    dist = torch.sqrt(dist2)
    flat = int(torch.argmin(dist))
    min_n1 = flat % (n + 1)
    rem = flat // (n + 1)
    min_n2 = rem % (n + 1)
    min_n3 = rem // (n + 1)
    denom_s = torch.tensor(float(n), dtype=torch.float32)
    si = float(torch.tensor(min_n1, dtype=torch.float32) / denom_s)
    sj = float(torch.tensor(min_n2, dtype=torch.float32) / denom_s)
    sk = float(torch.tensor(min_n3, dtype=torch.float32) / denom_s)
    return si, sj, sk


def _cell_corners(grid: Grid, i: int, j: int, k: int):
    px = np.empty(8, dtype=np.float32)
    py = np.empty(8, dtype=np.float32)
    pz = np.empty(8, dtype=np.float32)
    x = grid.x
    y = grid.y
    z = grid.z
    for n3 in range(2):
        for n2 in range(2):
            for n1 in range(2):
                idx = n1 + n2 * 2 + n3 * 4
                px[idx] = float(x[k + n3, j + n2, i + n1])
                py[idx] = float(y[k + n3, j + n2, i + n1])
                pz[idx] = float(z[k + n3, j + n2, i + n1])
    return px, py, pz


def _fallback_local_index(grid: Grid, sx_f: float, sy_f: float, sz_f: float,
                          sx_t, sy_t, sz_t):
    """Nearest-node fallback for points exactly on a local block boundary.

    The tiled convex-hexahedron search only covers physical cells of the
    block.  A point lying exactly on the block's lower-left node is a corner
    of cells whose lower corner may be in the ghost layer on every axis, so
    those cells are not visited by the tiled traversal.  For local blocks we
    look up the nearest node, inspect its adjacent cells and fall back to the
    node itself when the point is an exact node coordinate.
    """
    dx = grid.x - sx_f
    dy = grid.y - sy_f
    dz = grid.z - sz_f
    dist2 = (dx * dx + dy * dy) + dz * dz
    flat = int(torch.argmin(dist2))
    nx, ny = int(grid.nx), int(grid.ny)
    ki = flat // (ny * nx)
    rem = flat % (ny * nx)
    ji = rem // nx
    ii = rem % nx
    for ck in (ki - 1, ki):
        if ck < 0 or ck >= grid.nz - 1:
            continue
        for cj in (ji - 1, ji):
            if cj < 0 or cj >= grid.ny - 1:
                continue
            for ci in (ii - 1, ii):
                if ci < 0 or ci >= grid.nx - 1:
                    continue
                px, py, pz = _cell_corners(grid, ci, cj, ck)
                if not _is_point_in_hexahedron(
                    np.float32(sx_f), np.float32(sy_f), np.float32(sz_f),
                    px, py, pz,
                ):
                    continue
                px_t = torch.from_numpy(px)
                py_t = torch.from_numpy(py)
                pz_t = torch.from_numpy(pz)
                si_inc, sj_inc, sk_inc = _coord2shift_sample(
                    sx_t, sy_t, sz_t, px_t, py_t, pz_t
                )
                si, sj, sk = ci, cj, ck
                if si_inc > 0.5:
                    si += 1
                    si_inc = f32(si_inc - 1.0)
                if sj_inc > 0.5:
                    sj += 1
                    sj_inc = f32(sj_inc - 1.0)
                if sk_inc > 0.5:
                    sk += 1
                    sk_inc = f32(sk_inc - 1.0)
                return 1, si, sj, sk, si_inc, sj_inc, sk_inc
    return 1, ii, ji, ki, 0.0, 0.0, 0.0


_OUTSIDE_RESULT = (0, -1000, -1000, -1000, 0.0, 0.0, 0.0, -1000, -1000, -1000)


def _cell_global_valid(grid: Grid, ci: int, cj: int, ck: int) -> bool:
    """True if (ci,cj,ck) is a physical cell lower-left index globally.

    Local grid/cell indices include the three ghost layers.  Global cell
    lower-left physical indices range from 0 to global_n - 2.
    """
    gi = int(getattr(grid, "gi0", 0)) + ci - int(grid.ni1)
    gj = int(getattr(grid, "gj0", 0)) + cj - int(grid.nj1)
    gk = int(getattr(grid, "gk0", 0)) + ck - int(grid.nk1)
    return (
        0 <= gi <= int(grid.global_ni) - 2
        and 0 <= gj <= int(grid.global_nj) - 2
        and 0 <= gk <= int(grid.global_nk) - 2
    )


def _cell_owned_by_rank(grid: Grid, ci: int, cj: int, ck: int) -> bool:
    """Cell ownership: its lower-left node must belong to this rank block."""
    return (
        int(grid.ni1) <= ci <= int(grid.ni2)
        and int(grid.nj1) <= cj <= int(grid.nj2)
        and int(grid.nk1) <= ck <= int(grid.nk2)
    )


def _coord_to_local_index(
    grid: Grid, sx: float, sy: float, sz: float,
    local_claim: bool = False, canonical_cell: bool = False,
):
    """Internal coordinate locator returning the actual containing cell.

    Returns ``(inside, i, j, k, di, dj, dk, ci, cj, ck)``.  Here
    ``(i,j,k)`` is the local-array index of the nearest node, ``(ci,cj,ck)``
    is the local-array lower-left index of the containing cell and
    ``(di,dj,dk)`` is the nearest-node fractional offset.

    When ``canonical_cell`` is True, boundary points that belong to several
    cells are assigned to the lexicographically largest globally-valid
    containing cell.  A rank only returns such a cell when that canonical
    cell is owned by it, which gives a unique MPI owner for every point.
    """
    gi0 = int(getattr(grid, "gi0", 0))
    gj0 = int(getattr(grid, "gj0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    full_grid = (
        gi0 == 0 and gj0 == 0 and gk0 == 0
        and grid.ni == grid.global_ni
        and grid.nj == grid.global_nj
        and grid.nk == grid.global_nk
    )
    sx_f = f32(sx)
    sy_f = f32(sy)
    sz_f = f32(sz)
    if (
        sx_f < grid.xmin or sx_f > grid.xmax
        or sy_f < grid.ymin or sy_f > grid.ymax
        or sz_f < grid.zmin or sz_f > grid.zmax
    ):
        return _OUTSIDE_RESULT

    cache = _ensure_cell_bounds(grid)
    i_starts = cache["i_starts"]
    i_ends = cache["i_ends"]
    j_starts = cache["j_starts"]
    j_ends = cache["j_ends"]
    k_starts = cache["k_starts"]
    k_ends = cache["k_ends"]
    tile_xmin = cache["tile_xmin"]
    tile_xmax = cache["tile_xmax"]
    tile_ymin = cache["tile_ymin"]
    tile_ymax = cache["tile_ymax"]
    tile_zmin = cache["tile_zmin"]
    tile_zmax = cache["tile_zmax"]
    cell_xmin = cache["xmin"]
    cell_xmax = cache["xmax"]
    cell_ymin = cache["ymin"]
    cell_ymax = cache["ymax"]
    cell_zmin = cache["zmin"]
    cell_zmax = cache["zmax"]

    px_np = np.float32(sx_f)
    py_np = np.float32(sy_f)
    pz_np = np.float32(sz_f)
    sx_t = torch.tensor(sx_f, dtype=torch.float32)
    sy_t = torch.tensor(sy_f, dtype=torch.float32)
    sz_t = torch.tensor(sz_f, dtype=torch.float32)

    for kt in range(4):
        for jt in range(4):
            for it in range(4):
                txmin = float(tile_xmin[kt, jt, it])
                txmax = float(tile_xmax[kt, jt, it])
                tymin = float(tile_ymin[kt, jt, it])
                tymax = float(tile_ymax[kt, jt, it])
                tzmin = float(tile_zmin[kt, jt, it])
                tzmax = float(tile_zmax[kt, jt, it])
                if (
                    sx_f < txmin or sx_f > txmax
                    or sy_f < tymin or sy_f > tymax
                    or sz_f < tzmin or sz_f > tzmax
                ):
                    continue
                k0, k1 = k_starts[kt], k_ends[kt]
                j0, j1 = j_starts[jt], j_ends[jt]
                i0, i1 = i_starts[it], i_ends[it]
                if k0 > k1 or j0 > j1 or i0 > i1:
                    continue
                sl = (
                    slice(k0, k1 + 1),
                    slice(j0, j1 + 1),
                    slice(i0, i1 + 1),
                )
                mask = (
                    (cell_xmin[sl] <= sx_f) & (sx_f <= cell_xmax[sl])
                    & (cell_ymin[sl] <= sy_f) & (sy_f <= cell_ymax[sl])
                    & (cell_zmin[sl] <= sz_f) & (sz_f <= cell_zmax[sl])
                )
                candidates = torch.nonzero(mask, as_tuple=False)
                for cand in candidates:
                    dk_c = int(cand[0])
                    dj_c = int(cand[1])
                    di_c = int(cand[2])
                    k = k0 + dk_c
                    j = j0 + dj_c
                    i = i0 + di_c
                    px, py, pz = _cell_corners(grid, i, j, k)
                    if not _is_point_in_hexahedron(
                        px_np, py_np, pz_np, px, py, pz
                    ):
                        continue
                    if canonical_cell:
                        if not _cell_global_valid(grid, i, j, k):
                            continue
                        best_i, best_j, best_k = i, j, k
                        best_x, best_y, best_z = px, py, pz
                        # Any adjacent cell containing the point differs by
                        # at most +1 in lower-left index; pick the largest
                        # globally valid containing cell.
                        for dk2 in (0, 1):
                            for dj2 in (0, 1):
                                for di2 in (0, 1):
                                    if dk2 == 0 and dj2 == 0 and di2 == 0:
                                        continue
                                    ci2 = i + di2
                                    cj2 = j + dj2
                                    ck2 = k + dk2
                                    if not (
                                        0 <= ci2 < grid.nx - 1
                                        and 0 <= cj2 < grid.ny - 1
                                        and 0 <= ck2 < grid.nz - 1
                                    ):
                                        continue
                                    if not _cell_global_valid(
                                        grid, ci2, cj2, ck2
                                    ):
                                        continue
                                    if (ci2, cj2, ck2) <= (
                                        best_i, best_j, best_k
                                    ):
                                        continue
                                    cx, cy, cz = _cell_corners(
                                        grid, ci2, cj2, ck2
                                    )
                                    if not _is_point_in_hexahedron(
                                        px_np, py_np, pz_np,
                                        cx, cy, cz,
                                    ):
                                        continue
                                    best_i, best_j, best_k = ci2, cj2, ck2
                                    best_x, best_y, best_z = cx, cy, cz
                        if not _cell_owned_by_rank(
                            grid, best_i, best_j, best_k
                        ):
                            return _OUTSIDE_RESULT
                        i, j, k = best_i, best_j, best_k
                        px, py, pz = best_x, best_y, best_z
                    px_t = torch.from_numpy(px)
                    py_t = torch.from_numpy(py)
                    pz_t = torch.from_numpy(pz)
                    si_inc, sj_inc, sk_inc = _coord2shift_sample(
                        sx_t, sy_t, sz_t, px_t, py_t, pz_t
                    )
                    si, sj, sk = i, j, k
                    if si_inc > 0.5:
                        si += 1
                        si_inc = f32(si_inc - 1.0)
                    if sj_inc > 0.5:
                        sj += 1
                        sj_inc = f32(sj_inc - 1.0)
                    if sk_inc > 0.5:
                        sk += 1
                        sk_inc = f32(sk_inc - 1.0)
                    return (
                        1, si, sj, sk, si_inc, sj_inc, sk_inc,
                        i, j, k,
                    )
    if local_claim and not full_grid and not canonical_cell:
        r = _fallback_local_index(
            grid, sx_f, sy_f, sz_f, sx_t, sy_t, sz_t
        )
        return r + (-1000, -1000, -1000)
    return _OUTSIDE_RESULT


def coord_to_local_index(
    grid: Grid, sx: float, sy: float, sz: float,
    local_claim: bool = False,
) -> Tuple[int, int, int, int, float, float, float]:
    """Locate a point in a cell of a given grid block.

    Returns ``(inside, i, j, k, di, dj, dk)`` where ``i/j/k`` are local-array
    indices (including the three ghost layers) of the nearest grid node and
    ``di/dj/dk`` are fractional offsets in ``(-0.5, 0.5]`` relative to that
    node.  The search uses a 4x4x4 tile traversal and the CGFD3D
    ten-tetrahedron hexahedron test.  On a local block (``local_claim=True``)
    a nearest-node fallback handles points exactly on a block boundary node.
    """
    r = _coord_to_local_index(
        grid, sx, sy, sz, local_claim=local_claim, canonical_cell=False
    )
    return r[:7]

def depth_to_axis_values(
    grid: Grid, sx: float, sy: float, depth: float,
) -> float:
    """Convert a depth below the top surface to an absolute physical z.

    The top physical layer (``k = nk2``) is searched for the containing
    quadrilateral, and the surface elevation is interpolated from its four
    corners.  Returns ``1e10`` when the horizontal point is outside the grid.
    """
    sx_f = f32(sx)
    sy_f = f32(sy)
    depth_f = f32(depth)
    if (
        sx_f < grid.xmin or sx_f > grid.xmax
        or sy_f < grid.ymin or sy_f > grid.ymax
    ):
        return float(f32(1.0e10))

    cache = _ensure_cell_bounds(grid)
    i_starts = cache["i_starts"]
    i_ends = cache["i_ends"]
    j_starts = cache["j_starts"]
    j_ends = cache["j_ends"]
    k_ends = cache["k_ends"]
    tile_xmin = cache["tile_xmin"]
    tile_xmax = cache["tile_xmax"]
    tile_ymin = cache["tile_ymin"]
    tile_ymax = cache["tile_ymax"]
    cell_xmin = cache["xmin"]
    cell_xmax = cache["xmax"]
    cell_ymin = cache["ymin"]
    cell_ymax = cache["ymax"]

    kt = 3
    k = k_ends[kt]
    if k < 0 or k > grid.nz - 1:
        return float(f32(1.0e10))
    px_np = np.float32(sx_f)
    py_np = np.float32(sy_f)
    for jt in range(4):
        for it in range(4):
            if (
                sx_f < float(tile_xmin[kt, jt, it])
                or sx_f > float(tile_xmax[kt, jt, it])
                or sy_f < float(tile_ymin[kt, jt, it])
                or sy_f > float(tile_ymax[kt, jt, it])
            ):
                continue
            j0, j1 = j_starts[jt], j_ends[jt]
            i0, i1 = i_starts[it], i_ends[it]
            if j0 > j1 or i0 > i1:
                continue
            for j in range(j0, j1 + 1):
                for i in range(i0, i1 + 1):
                    if k < 0 or k >= cell_xmin.shape[0]:
                        continue
                    if (
                        sx_f < float(cell_xmin[k, j, i])
                        or sx_f > float(cell_xmax[k, j, i])
                        or sy_f < float(cell_ymin[k, j, i])
                        or sy_f > float(cell_ymax[k, j, i])
                    ):
                        continue
                    vx = np.empty(4, dtype=np.float32)
                    vy = np.empty(4, dtype=np.float32)
                    vz = np.empty(4, dtype=np.float32)
                    for n2 in range(2):
                        for n1 in range(2):
                            idx = n1 + n2 * 2
                            vx[idx] = float(grid.x[k, j + n2, i + n1])
                            vy[idx] = float(grid.y[k, j + n2, i + n1])
                            vz[idx] = float(grid.z[k, j + n2, i + n1])
                    if not _is_point_in_quad(px_np, py_np, vx, vy):
                        continue
                    ztopo = _rdinterp_2d(px_np, py_np, vx, vy, vz)
                    return float(f32(np.float32(ztopo) - np.float32(depth_f)))
    return float(f32(1.0e10))


def _cell_fraction(node_idx: int, cell_idx: int, offset: float) -> float:
    if node_idx == cell_idx:
        return float(offset)
    # The nearest node is the upper node of the cell when sampled offset > 0.5.
    return float(f32(np.float32(1.0) + np.float32(offset)))


def resolve_stations(
    grid: Grid, stations, local_claim: bool = False, global_shape=None,
) -> Dict[str, object]:
    """Resolve station records to grid nodes and interpolation weights.

    Station records carry ``name``, ``x``, ``y``, ``z`` and ``is_coord``
    (1 for absolute physical coordinates, 0 for absolute global grid
    indices).  Physical points use the same canonical-cell rank ownership
    and index conversion as physical sources (CUDA when available, CPU
    fallback otherwise); the returned ``i/j/k`` are the containing cell's
    lower-left global array indices and ``di/dj/dk`` are fractions in [0,1].
    Index points are expanded by the three ghost layers.
    """
    del global_shape
    gi0 = int(getattr(grid, "gi0", 0))
    gj0 = int(getattr(grid, "gj0", 0))
    gk0 = int(getattr(grid, "gk0", 0))

    physical_pos = [
        idx for idx, st in enumerate(stations)
        if int(st["is_coord"]) == 1
    ]
    cuda_phys = None
    if physical_pos:
        from . import source_cuda
        if source_cuda.enabled():
            cuda_phys = source_cuda.localize_points(
                grid,
                [float(stations[i]["x"]) for i in physical_pos],
                [float(stations[i]["y"]) for i in physical_pos],
                [float(stations[i]["z"]) for i in physical_pos],
            )
    phys_slot = {idx: slot for slot, idx in enumerate(physical_pos)}

    located = []
    skipped = []
    for idx, st in enumerate(stations):
        rx = _f32_t(st["x"])
        ry = _f32_t(st["y"])
        rz = _f32_t(st["z"])
        is_coord = int(st["is_coord"])

        if is_coord == 0:
            # Extract the integer part and fraction in physical index
            # space before adding the ghost offset, using FP32 arithmetic.
            ix_p = int(float(rx))
            iy_p = int(float(ry))
            iz_p = int(float(rz))
            rx_inc = rx - _f32_t(ix_p)
            ry_inc = ry - _f32_t(iy_p)
            rz_inc = rz - _f32_t(iz_p)
            ix = ix_p + int(grid.fdx_nghosts)
            iy = iy_p + int(grid.fdy_nghosts)
            iz = iz_p + int(grid.fdz_nghosts)
            if local_claim:
                local_ix = ix - gi0
                local_iy = iy - gj0
                local_iz = iz - gk0
                if not _is_inner(grid, local_ix, local_iy, local_iz):
                    skipped.append(st["name"])
                    continue
                located.append({
                    "name": st["name"],
                    "x": float(grid.x[local_iz, local_iy, local_ix]),
                    "y": float(grid.y[local_iz, local_iy, local_ix]),
                    "z": float(grid.z[local_iz, local_iy, local_ix]),
                    "di": float(rx_inc),
                    "dj": float(ry_inc),
                    "dk": float(rz_inc),
                    "i": int(ix),
                    "j": int(iy),
                    "k": int(iz),
                })
                continue
            if not _is_inner(grid, ix, iy, iz):
                skipped.append(st["name"])
                continue
            located.append({
                "name": st["name"],
                "x": float(grid.x[iz, iy, ix]),
                "y": float(grid.y[iz, iy, ix]),
                "z": float(grid.z[iz, iy, ix]),
                "di": float(rx_inc),
                "dj": float(ry_inc),
                "dk": float(rz_inc),
                "i": int(ix),
                "j": int(iy),
                "k": int(iz),
            })
            continue

        if cuda_phys is not None:
            slot = phys_slot[idx]
            if not cuda_phys["inside"][slot]:
                skipped.append(st["name"])
                continue
            node_i = int(cuda_phys["si"][slot])
            node_j = int(cuda_phys["sj"][slot])
            node_k = int(cuda_phys["sk"][slot])
            off_i = float(cuda_phys["di"][slot])
            off_j = float(cuda_phys["dj"][slot])
            off_k = float(cuda_phys["dk"][slot])
            cell_i = int(cuda_phys["ci"][slot])
            cell_j = int(cuda_phys["cj"][slot])
            cell_k = int(cuda_phys["ck"][slot])
        else:
            (
                inside, node_i, node_j, node_k,
                off_i, off_j, off_k, cell_i, cell_j, cell_k,
            ) = _coord_to_local_index(
                grid, float(rx), float(ry), float(rz),
                local_claim=local_claim, canonical_cell=True,
            )
            if not inside or node_i == -1000:
                skipped.append(st["name"])
                continue
        if not _is_inner(grid, cell_i, cell_j, cell_k):
            skipped.append(st["name"])
            continue
        frac_i = _cell_fraction(node_i, cell_i, off_i)
        frac_j = _cell_fraction(node_j, cell_j, off_j)
        frac_k = _cell_fraction(node_k, cell_k, off_k)
        located.append({
            "name": st["name"],
            "x": float(rx),
            "y": float(ry),
            "z": float(rz),
            "di": frac_i,
            "dj": frac_j,
            "dk": frac_k,
            "i": cell_i + gi0,
            "j": cell_j + gj0,
            "k": cell_k + gk0,
        })
    return {"stations": located, "skipped": skipped}
