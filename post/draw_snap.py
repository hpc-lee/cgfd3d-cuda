"""Plot snapshot frames and optionally save an animated GIF."""

from __future__ import annotations

import io
import os

import matplotlib.pyplot as plt
from netCDF4 import Dataset
from PIL import Image

from cgfd3d.config import load_config
from ._shared import resolve_index, select_plane, to_plot_array
from .netcdf_io import gather_coord, gather_snap


def _slice_frame(v, slice_axis: str, slice_index: int):
    nk, nj, ni = v.shape
    if slice_axis == "z":
        return v[resolve_index(nk, slice_index, "slice k index"), :, :]
    if slice_axis == "y":
        return v[:, resolve_index(nj, slice_index, "slice j index"), :]
    return v[:, :, resolve_index(ni, slice_index, "slice i index")]


def draw_snap(parfnm: str, output_dir: str, id: int = 1,
              varnm: str = "Vx", ns: int = 1, ne: int | None = None,
              nt: int = 1, subs=(1, 1, 1), subc=(-1, -1, -1),
              subt=(1, 1, 1), scl_caxis=None, flag_km: int = 1,
              flag_print: int = 0, savegif: int = 1, scl_daspect=(1, 1, 1),
              clrmp: str = "jet", taut: float = 0.5, save_dir: str = ".",
              show: bool = False, slice_axis: str = "z",
              slice_index: int = -1):
    cfg = load_config(parfnm)
    if nt <= 0:
        raise ValueError(f"nt must be > 0, got {nt}")
    if ns < 0:
        raise ValueError(f"ns must be >= 0, got {ns}")
    if id < 1 or id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[id - 1]
    snap_name = snap.name or "volume_vel"
    fname = os.path.join(output_dir, f"{snap_name}.nc")
    with Dataset(fname, "r") as ds:
        ntime = len(ds.dimensions["time"])
    if ne is None:
        ne = ntime
    if ne < ns:
        raise ValueError(f"invalid frame range ns={ns}, ne={ne}")

    x, y, z = gather_coord(output_dir, subs, subc, subt)
    _, c1, c2, names = select_plane(x, x, y, z, slice_axis, slice_index)
    if flag_km:
        c1 = c1 / 1e3
        c2 = c2 / 1e3
        unit = "km"
    else:
        unit = "m"

    if savegif or flag_print:
        os.makedirs(save_dir, exist_ok=True)
    filename1 = os.path.join(save_dir, f"{varnm}.gif")
    frames = []
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    cbar = None
    a1, a2 = to_plot_array(c1), to_plot_array(c2)

    for nlayer in range(ns, ne + 1, nt):
        v, t = gather_snap(
            parfnm, output_dir, nlayer, varnm, subs, subc, subt, snap_id=id
        )
        plane = _slice_frame(v, slice_axis, slice_index)
        ax.clear()
        if scl_caxis is not None:
            mesh = ax.pcolormesh(
                a1, a2, to_plot_array(plane), shading="gouraud", cmap=clrmp,
                vmin=scl_caxis[0], vmax=scl_caxis[1],
            )
        else:
            mesh = ax.pcolormesh(
                a1, a2, to_plot_array(plane), shading="gouraud", cmap=clrmp
            )
        ax.set_xlabel(f"{names[0].upper()} axis ({unit})")
        ax.set_ylabel(f"{names[1].upper()} axis ({unit})")
        if scl_daspect is not None and scl_daspect[0] == scl_daspect[1]:
            ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Snapshot of {varnm} at {t:7.3f}s")
        if cbar is None:
            cbar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        else:
            cbar.update_normal(mesh)
        fig.canvas.draw()
        if savegif:
            buf = io.BytesIO()
            fig.savefig(buf, format="png")
            buf.seek(0)
            frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
        if flag_print == 1:
            fnm_out = os.path.join(save_dir, f"{varnm}_ndim_{nlayer:05d}.png")
            fig.savefig(fnm_out, dpi=100)

    if savegif and frames:
        frames[0].save(
            filename1, save_all=True, append_images=frames[1:],
            duration=int(taut * 1000), loop=0,
        )
    if show:
        plt.show()
    return fig, ax, frames
