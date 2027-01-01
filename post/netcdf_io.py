"""NetCDF readers for 3-D coordinate, metric, medium, snapshot and station output.

All 3-D volume variables have dimensions ``(k, j, i)`` (x fastest); snapshot
files add a leading ``time`` dimension (``time, k, j, i``).  ``subs/subc/subt``
arguments are one-based starts, counts (``-1`` selects all remaining samples)
and strides in ``(i, j, k)`` order, matching the configuration axis order.
"""

from __future__ import annotations

import glob
import os
from typing import Tuple

import numpy as np
import torch
from netCDF4 import Dataset

from cgfd3d.config import load_config
from ._shared import axis_bounds, axis_slice


def _open_check(fname: str, func_name: str) -> Dataset:
    if not os.path.exists(fname):
        raise FileNotFoundError(f"{func_name}: file {fname} does not exist")
    ds = Dataset(fname, "r")
    ds.set_auto_mask(False)
    return ds


def open_netcdf(fname: str, func_name: str) -> Dataset:
    """Open an existing NetCDF file with a consistent missing-file error."""
    return _open_check(fname, func_name)


def _dims_ijk(ds: Dataset) -> Tuple[int, int, int]:
    return (
        len(ds.dimensions["i"]),
        len(ds.dimensions["j"]),
        len(ds.dimensions["k"]),
    )


def _read_volume(ds: Dataset, varnm: str, subs, subc, subt, func_name: str):
    ni, nj, nk = _dims_ijk(ds)
    si, ni_sel = _axis_i(ni, subs[0], subc[0], subt[0])
    sj, nj_sel = _axis_i(nj, subs[1], subc[1], subt[1])
    sk, nk_sel = _axis_i(nk, subs[2], subc[2], subt[2])
    if varnm not in ds.variables:
        raise ValueError(
            f"{func_name}: variable {varnm!r} not found; available: "
            + ", ".join(sorted(ds.variables))
        )
    value = ds.variables[varnm][sk, sj, si]
    return torch.as_tensor(value, dtype=torch.float32), (nk_sel, nj_sel, ni_sel)


def _axis_i(length: int, sub: int, cnt: int, step: int):
    return axis_slice(length, sub, cnt, step, "i/j/k")


def _shard_files(output_dir: str, prefix: str, func_name: str):
    pattern = os.path.join(output_dir, f"{prefix}_px*_py*_pz*.nc")
    files = sorted(glob.glob(pattern))
    if not files and prefix == "coord":
        legacy = os.path.join(output_dir, "coord.nc")
        if os.path.exists(legacy):
            files = [legacy]
    if not files:
        raise FileNotFoundError(
            f"{func_name}: no {prefix} files in {output_dir}"
        )
    return files


def _shard_layout(ds: Dataset, fname: str, func_name: str):
    ni = len(ds.dimensions["i"])
    nj = len(ds.dimensions["j"])
    nk = len(ds.dimensions["k"])
    if "global_index_of_first_physical_points" in ds.ncattrs():
        start = [int(v) for v in
                 ds.getncattr("global_index_of_first_physical_points")]
    else:
        start = [0, 0, 0]
    if "count_of_physical_points" in ds.ncattrs():
        count = [int(v) for v in
                 ds.getncattr("count_of_physical_points")]
    else:
        count = [ni, nj, nk]
    if len(start) != 3 or len(count) != 3:
        raise ValueError(
            f"{func_name}: invalid shard attributes in {fname}"
        )
    if count != [ni, nj, nk]:
        raise ValueError(
            f"{func_name}: shard count {count} does not match dimensions "
            f"{[ni, nj, nk]} in {fname}"
        )
    return start, count


def _gather_shards(output_dir: str, prefix: str, names, subs, subc, subt,
                   func_name: str):
    files = _shard_files(output_dir, prefix, func_name)
    layouts = []
    global_i = global_j = global_k = 0
    for fname in files:
        with Dataset(fname, "r") as ds:
            ds.set_auto_mask(False)
            start, count = _shard_layout(ds, fname, func_name)
        layouts.append((fname, start, count))
        global_i = max(global_i, start[0] + count[0])
        global_j = max(global_j, start[1] + count[1])
        global_k = max(global_k, start[2] + count[2])
    if global_i <= 0 or global_j <= 0 or global_k <= 0:
        raise ValueError(f"{func_name}: invalid global shard shape")
    i_start, i_stop, i_step = axis_bounds(
        global_i, subs[0], subc[0], subt[0], "i"
    )
    j_start, j_stop, j_step = axis_bounds(
        global_j, subs[1], subc[1], subt[1], "j"
    )
    k_start, k_stop, k_step = axis_bounds(
        global_k, subs[2], subc[2], subt[2], "k"
    )
    sel_i = np.arange(i_start, i_stop, i_step, dtype=np.int64)
    sel_j = np.arange(j_start, j_stop, j_step, dtype=np.int64)
    sel_k = np.arange(k_start, k_stop, k_step, dtype=np.int64)
    out_pos = {
        name: {
            "i": {int(g): pos for pos, g in enumerate(sel_i)},
            "j": {int(g): pos for pos, g in enumerate(sel_j)},
            "k": {int(g): pos for pos, g in enumerate(sel_k)},
        }
        for name in names
    }
    arrays = {
        name: np.zeros(
            (len(sel_k), len(sel_j), len(sel_i)), dtype=np.float32
        )
        for name in names
    }
    for fname, start, count in layouts:
        gi0, gj0, gk0 = start
        ni, nj, nk = count
        si = sel_i[(sel_i >= gi0) & (sel_i < gi0 + ni)]
        sj = sel_j[(sel_j >= gj0) & (sel_j < gj0 + nj)]
        sk = sel_k[(sel_k >= gk0) & (sel_k < gk0 + nk)]
        if si.size == 0 or sj.size == 0 or sk.size == 0:
            continue
        li = si - gi0
        lj = sj - gj0
        lk = sk - gk0
        box = (
            slice(int(lk.min()), int(lk.max()) + 1),
            slice(int(lj.min()), int(lj.max()) + 1),
            slice(int(li.min()), int(li.max()) + 1),
        )
        with Dataset(fname, "r") as ds:
            ds.set_auto_mask(False)
            for name in names:
                if name not in ds.variables:
                    raise ValueError(
                        f"{func_name}: variable {name!r} not found in "
                        f"{fname}; available: "
                        + ", ".join(sorted(ds.variables))
                    )
                arr = np.asarray(
                    ds.variables[name][box], dtype=np.float32
                )
                sub = arr[
                    np.ix_(
                        lk - int(lk.min()),
                        lj - int(lj.min()),
                        li - int(li.min()),
                    )
                ]
                pos_i = [out_pos[name]["i"][int(g)] for g in si]
                pos_j = [out_pos[name]["j"][int(g)] for g in sj]
                pos_k = [out_pos[name]["k"][int(g)] for g in sk]
                arrays[name][np.ix_(pos_k, pos_j, pos_i)] = sub
    return {
        name: torch.from_numpy(arrays[name]).contiguous()
        for name in names
    }


def gather_coord(output_dir: str, subs=(1, 1, 1), subc=(-1, -1, -1),
                 subt=(1, 1, 1)):
    """Read x, y, z coordinate sub-volumes of shape ``(kc, jc, ic)``."""
    result = _gather_shards(
        output_dir, "coord", ("x", "y", "z"), subs, subc, subt,
        "gather_coord",
    )
    return result["x"], result["y"], result["z"]


def gather_metric(output_dir: str, varnm: str, subs=(1, 1, 1),
                  subc=(-1, -1, -1), subt=(1, 1, 1)):
    """Read a metric component from ``metric_px*_py*_pz*.nc`` shards."""
    return _gather_shards(
        output_dir, "metric", (varnm,), subs, subc, subt, "gather_metric",
    )[varnm]


def gather_media(output_dir: str, varnm: str, subs=(1, 1, 1),
                 subc=(-1, -1, -1), subt=(1, 1, 1)):
    """Read a medium component from ``media_px*_py*_pz*.nc`` shards."""
    return _gather_shards(
        output_dir, "media", (varnm,), subs, subc, subt, "gather_media",
    )[varnm]


def gather_snap(parfnm: str, output_dir: str, nlayer: int, varnm: str,
                subs=(1, 1, 1), subc=(-1, -1, -1), subt=(1, 1, 1),
                snap_id: int = 1):
    """Read one snapshot frame, returning ``(v, t)`` with ``v`` shape ``(k,j,i)``.

    Stored layers ``1..N`` are post-step frames starting at ``t0 + dt``; layer
    ``0`` returns zeros at ``t0``.
    """
    cfg = load_config(parfnm)
    if snap_id < 1 or snap_id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {snap_id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[snap_id - 1]
    snap_name = snap.name or "volume_vel"
    fname = os.path.join(output_dir, f"{snap_name}.nc")
    if not os.path.exists(fname):
        raise FileNotFoundError(f"gather_snap: file {fname} does not exist")
    with Dataset(fname, "r") as ds:
        ds.set_auto_mask(False)
        ni = len(ds.dimensions["i"])
        nj = len(ds.dimensions["j"])
        nk = len(ds.dimensions["k"])
        si, ni_sel = _axis_i(ni, subs[0], subc[0], subt[0])
        sj, nj_sel = _axis_i(nj, subs[1], subc[1], subt[1])
        sk, nk_sel = _axis_i(nk, subs[2], subc[2], subt[2])
        if nlayer < 0:
            raise ValueError(f"snapshot layer must be >= 0, got {nlayer}")
        if nlayer == 0:
            t = float(cfg.time.start)
            return (
                torch.zeros((nk_sel, nj_sel, ni_sel), dtype=torch.float32),
                t,
            )
        ntime = len(ds.dimensions["time"])
        if nlayer - 1 >= ntime:
            raise ValueError(
                f"{nlayer}th layer is beyond current time dim ({ntime}) in "
                f"{fname}"
            )
        if varnm not in ds.variables:
            raise ValueError(
                f"gather_snap: variable {varnm!r} not found in {fname}; "
                "available: " + ", ".join(sorted(ds.variables))
            )
        v = torch.as_tensor(
            ds.variables[varnm][nlayer - 1, sk, sj, si],
            dtype=torch.float32,
        )
        t = float(ds.variables["time"][nlayer - 1])
    return v, t


def gather_pgvad(output_dir: str, varnm: str = "PGV", px: int = 0,
                 py: int = 0, pz: int = 0, physical_only: bool = True):
    """Read a 2-D PGV/PGA/PGD variable from ``PG_V_A_D_px*_py*_pz*.nc``.

    When ``physical_only`` is true the three ghost rows/columns on each side
    are removed using the global start/count attributes.
    """
    fname = os.path.join(
        output_dir, f"PG_V_A_D_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )
    with _open_check(fname, "gather_pgvad") as ds:
        if varnm not in ds.variables:
            raise ValueError(
                f"gather_pgvad: variable {varnm!r} not found in {fname}"
            )
        arr = torch.as_tensor(ds.variables[varnm][:], dtype=torch.float32)
        if not physical_only:
            return arr
        gstart = list(ds.getncattr("global_index_of_first_physical_points"))
        counts = list(ds.getncattr("count_index_of_physical_points"))
        ni, nj = int(counts[0]), int(counts[1])
        gi0, gj0 = int(gstart[0]), int(gstart[1])
        return arr[
            3 + gj0:3 + gj0 + nj, 3 + gi0:3 + gi0 + ni
        ].contiguous()
