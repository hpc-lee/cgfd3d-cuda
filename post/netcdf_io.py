"""NetCDF readers for 3-D coordinate, metric, medium, snapshot and station output.

All 3-D volume variables have dimensions ``(k, j, i)`` (x fastest); snapshot
files add a leading ``time`` dimension (``time, k, j, i``).  ``subs/subc/subt``
arguments are one-based starts, counts (``-1`` selects all remaining samples)
and strides in ``(i, j, k)`` order, matching the configuration axis order.
"""

from __future__ import annotations

import os
from typing import Tuple

import torch
from netCDF4 import Dataset

from cgfd3d.config import load_config
from ._shared import axis_slice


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


def gather_coord(output_dir: str, subs=(1, 1, 1), subc=(-1, -1, -1),
                 subt=(1, 1, 1)):
    """Read x, y, z coordinate sub-volumes of shape ``(kc, jc, ic)``."""
    fname = os.path.join(output_dir, "coord_px0_py0_pz0.nc")
    with _open_check(fname, "gather_coord") as ds:
        x, shape = _read_volume(ds, "x", subs, subc, subt, "gather_coord")
        y, _ = _read_volume(ds, "y", subs, subc, subt, "gather_coord")
        z, _ = _read_volume(ds, "z", subs, subc, subt, "gather_coord")
    return x, y, z


def gather_metric(output_dir: str, varnm: str, subs=(1, 1, 1),
                  subc=(-1, -1, -1), subt=(1, 1, 1)):
    """Read a metric component from ``metric_px0_py0_pz0.nc``."""
    fname = os.path.join(output_dir, "metric_px0_py0_pz0.nc")
    with _open_check(fname, "gather_metric") as ds:
        value, _ = _read_volume(
            ds, varnm, subs, subc, subt, "gather_metric"
        )
    return value


def gather_media(output_dir: str, varnm: str, subs=(1, 1, 1),
                 subc=(-1, -1, -1), subt=(1, 1, 1)):
    """Read a medium component from ``media_px0_py0_pz0.nc``."""
    fname = os.path.join(output_dir, "media_px0_py0_pz0.nc")
    with _open_check(fname, "gather_media") as ds:
        value, _ = _read_volume(
            ds, varnm, subs, subc, subt, "gather_media"
        )
    return value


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


def gather_slice(parfnm: str, output_dir: str, nlayer: int, varnm: str,
                 axis: str, index: int, snap_id: int = 1):
    """Extract a physical-index slice from a snapshot volume.

    ``axis`` is ``"x"``, ``"y"`` or ``"z"`` and ``index`` is the 0-based
    global grid index along that axis.  Returns ``(v, c1, c2, t)`` where
    ``c1, c2`` are the in-plane physical coordinates matching the original
    plotting convention: x-slice -> (y, z), y-slice -> (x, z), z-slice ->
    (x, y).
    """
    cfg = load_config(parfnm)
    if snap_id < 1 or snap_id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {snap_id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[snap_id - 1]
    axis = str(axis).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
    if nlayer < 0:
        raise ValueError(f"snapshot layer must be >= 0, got {nlayer}")
    start = snap.start
    count = snap.count
    inc = snap.increment
    glob = [
        [start[d] + n * inc[d] for n in range(count[d])]
        for d in range(3)
    ]
    axis_pos = {"x": 0, "y": 1, "z": 2}[axis]
    if index not in glob[axis_pos]:
        raise ValueError(
            f"index {index} is not part of snapshot {snap_id} along {axis}"
        )
    plane_pos = glob[axis_pos].index(index)
    fname = os.path.join(output_dir, f"{snap.name or 'volume_vel'}.nc")
    coord_name = os.path.join(output_dir, "coord_px0_py0_pz0.nc")
    with Dataset(fname, "r") as ds, Dataset(coord_name, "r") as cds:
        ds.set_auto_mask(False)
        cds.set_auto_mask(False)
        ntime = len(ds.dimensions["time"])
        if nlayer == 0:
            t = float(cfg.time.start)
            v_full = None
            v_shape = (
                len(glob[2]), len(glob[1]), len(glob[0])
            )
        else:
            if nlayer - 1 >= ntime:
                raise ValueError(
                    f"{nlayer}th layer is beyond current time dim ({ntime}) "
                    f"in {fname}"
                )
            if varnm not in ds.variables:
                raise ValueError(
                    f"gather_slice: variable {varnm!r} not found in {fname}"
                )
            v_full = torch.as_tensor(
                ds.variables[varnm][nlayer - 1], dtype=torch.float32
            )
            t = float(ds.variables["time"][nlayer - 1])
            v_shape = tuple(v_full.shape)
        ik = torch.tensor(glob[2], dtype=torch.long)
        jj = torch.tensor(glob[1], dtype=torch.long)
        ii = torch.tensor(glob[0], dtype=torch.long)
        if v_full is not None:
            sub = v_full.index_select(0, ik).index_select(1, jj)
            sub = sub.index_select(2, ii)
        else:
            sub = None
        def coord(name):
            arr = torch.as_tensor(cds.variables[name][:], dtype=torch.float32)
            arr = arr.index_select(0, ik).index_select(1, jj)
            return arr.index_select(2, ii)
        x = coord("x")
        y = coord("y")
        z = coord("z")
        if axis == "x":
            v = sub[:, :, plane_pos] if sub is not None else torch.zeros(
                (v_shape[0], v_shape[1]), dtype=torch.float32
            )
            c1 = y[:, :, plane_pos]
            c2 = z[:, :, plane_pos]
        elif axis == "y":
            v = sub[:, plane_pos, :] if sub is not None else torch.zeros(
                (v_shape[0], v_shape[2]), dtype=torch.float32
            )
            c1 = x[:, plane_pos, :]
            c2 = z[:, plane_pos, :]
        else:
            v = sub[plane_pos, :, :] if sub is not None else torch.zeros(
                (v_shape[1], v_shape[2]), dtype=torch.float32
            )
            c1 = x[plane_pos, :, :]
            c2 = y[plane_pos, :, :]
    return v.contiguous(), c1.contiguous(), c2.contiguous(), t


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
