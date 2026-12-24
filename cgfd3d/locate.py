"""Coordinate localization, depth conversion, and station resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Tuple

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


def _is_point_in_hexahedron(
    px: np.float32, py: np.float32, pz: np.float32,
    vx, vy, vz,
) -> bool:
    point = (px, py, pz)
    faces = (
        (1, 3, 2),
        (5, 7, 6),
        (1, 0, 4),
        (3, 2, 6),
        (1, 3, 7),
        (0, 2, 6),
    )
    sum1 = np.float32(0.0)
    sum2 = np.float32(0.0)
    for face in faces:
        p0 = (vx[face[0]], vy[face[0]], vz[face[0]])
        p1 = (vx[face[1]], vy[face[1]], vz[face[1]])
        p2 = (vx[face[2]], vy[face[2]], vz[face[2]])
        a_vec = (
            np.float32(p1[0] - p0[0]),
            np.float32(p1[1] - p0[1]),
            np.float32(p1[2] - p0[2]),
        )
        b_vec = (
            np.float32(p2[0] - p0[0]),
            np.float32(p2[1] - p0[1]),
            np.float32(p2[2] - p0[2]),
        )
        normal = _cross3(a_vec, b_vec)
        length = np.sqrt(_dot3(normal, normal))
        unit = (
            np.float32(normal[0] / length),
            np.float32(normal[1] / length),
            np.float32(normal[2] / length),
        )
        p2f = (
            np.float32(p0[0] - point[0]),
            np.float32(p0[1] - point[1]),
            np.float32(p0[2] - point[2]),
        )
        sign = _dot3(p2f, unit)
        sum1 = np.float32(sum1 + sign)
        sum2 = np.float32(sum2 + np.abs(sign))
    with np.errstate(divide="ignore", invalid="ignore"):
        dif = np.abs(
            np.float32(np.float32(np.abs(sum1) - sum2) / sum2)
        )
    if float(dif) < 1e-7:
        return False
    return True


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
                # The original GPU kernel contracts each weight*point
                # accumulation as an FMA; emulate that single rounding.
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


def coord_to_local_index(
    grid: Grid, sx: float, sy: float, sz: float,
    local_claim: bool = False,
) -> Tuple[int, int, int, int, float, float, float]:
    """Locate a point in a cell of a given grid block.

    Returns ``(inside, i, j, k, di, dj, dk)`` where ``i/j/k`` are local-array
    indices (including the three ghost layers) of the nearest grid node and
    ``di/dj/dk`` are fractional offsets in ``(-0.5, 0.5]`` relative to that
    node.  The search follows the original 4x4x4 tile traversal and convex
    hexahedron test.  On a local block (``local_claim=True``) a nearest-node
    fallback handles points exactly on a block boundary node.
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
        return 0, -1000, -1000, -1000, 0.0, 0.0, 0.0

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
                    return 1, si, sj, sk, si_inc, sj_inc, sk_inc
    if local_claim and not full_grid:
        return _fallback_local_index(
            grid, sx_f, sy_f, sz_f, sx_t, sy_t, sz_t
        )
    return 0, -1000, -1000, -1000, 0.0, 0.0, 0.0


def depth_to_axis_values(
    grid: Grid, sx: float, sy: float, depth: float,
) -> float:
    """Convert a depth below the top surface to an absolute physical z.

    The top physical layer (``k = nk2``) is searched for the containing
    quadrilateral, and the surface elevation is interpolated from its four
    corners.  Returns ``1e10`` when the horizontal point is outside the grid,
    matching the original convention.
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


def resolve_stations(
    grid: Grid, stations, local_claim: bool = False, global_shape=None,
) -> Dict[str, object]:
    """Resolve station records to grid nodes and interpolation weights.

    Station records carry ``name``, ``x``, ``y``, ``z``, ``is_coord`` (1 for
    physical coordinates, 0 for global grid indices), and an optional
    ``is_depth`` flag.  Physical points use the original nearest-node cell
    search; negative fractional offsets are shifted to the containing cell's
    lower-left node.  Index points are expanded by the three ghost layers.
    """
    del global_shape
    located = []
    skipped = []
    gi0 = int(getattr(grid, "gi0", 0))
    gj0 = int(getattr(grid, "gj0", 0))
    gk0 = int(getattr(grid, "gk0", 0))
    for st in stations:
        rx = _f32_t(st["x"])
        ry = _f32_t(st["y"])
        rz = _f32_t(st["z"])
        is_coord = int(st["is_coord"])
        is_depth = int(st.get("is_depth", 0))
        rx_inc = _f32_t(0.0)
        ry_inc = _f32_t(0.0)
        rz_inc = _f32_t(0.0)
        if is_coord == 1 and is_depth == 1:
            z_abs = depth_to_axis_values(
                grid, float(rx), float(ry), float(rz)
            )
            rz = _f32_t(z_abs)
        if is_coord == 0:
            if is_depth == 1:
                gnk2 = float(gk0 + grid.nk - 1)
                rz = _f32_t(f32(gnk2 - float(rz)))
            # Extract the integer part and fraction in physical index
            # space before adding the ghost offset, matching the original
            # FP32 station kernel.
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
        else:
            _, ix, iy, iz, rxi, ryi, rzi = coord_to_local_index(
                grid, float(rx), float(ry), float(rz),
                local_claim=local_claim,
            )
            rx_inc = _f32_t(rxi)
            ry_inc = _f32_t(ryi)
            rz_inc = _f32_t(rzi)
            if float(rx_inc) < 0.0:
                rx_inc = _f32_t(1.0) + rx_inc
                ix -= 1
            if float(ry_inc) < 0.0:
                ry_inc = _f32_t(1.0) + ry_inc
                iy -= 1
            if float(rz_inc) < 0.0:
                rz_inc = _f32_t(1.0) + rz_inc
                iz -= 1
        if not _is_inner(grid, ix, iy, iz):
            skipped.append(st["name"])
            continue
        if is_coord == 0:
            rx = grid.x[iz, iy, ix]
            ry = grid.y[iz, iy, ix]
            rz = grid.z[iz, iy, ix]
            out_i, out_j, out_k = int(ix), int(iy), int(iz)
        else:
            out_i = int(ix) + (gi0 if local_claim else 0)
            out_j = int(iy) + (gj0 if local_claim else 0)
            out_k = int(iz) + (gk0 if local_claim else 0)
        located.append({
            "name": st["name"],
            "x": float(rx),
            "y": float(ry),
            "z": float(rz),
            "di": float(rx_inc),
            "dj": float(ry_inc),
            "dk": float(rz_inc),
            "i": out_i,
            "j": out_j,
            "k": out_k,
        })
    return {"stations": located, "skipped": skipped}
