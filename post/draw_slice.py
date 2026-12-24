"""Plot slices extracted from 3-D snapshot volumes."""

from __future__ import annotations

import io
import os

import matplotlib.pyplot as plt
from netCDF4 import Dataset
from PIL import Image

from cgfd3d.config import load_config
from ._shared import to_plot_array
from .netcdf_io import gather_slice


def draw_slice(parfnm: str, output_dir: str, id: int = 1,
               varnm: str = "Vx", axis: str = "z", index: int | None = None,
               ns: int = 1, ne: int | None = None, nt: int = 1,
               flag_km: int = 1, flag_print: int = 0, flag_title: int = 1,
               scl_daspect=None, clrmp: str = "jet", scl_caxis=None,
               savegif: int = 0, taut: float = 0.5, save_dir: str = ".",
               output_path: str | None = None, show: bool = False):
    cfg = load_config(parfnm)
    if id < 1 or id > len(cfg.snapshots):
        raise ValueError(
            f"snapshot id {id} out of range 1..{len(cfg.snapshots)}"
        )
    snap = cfg.snapshots[id - 1]
    axis = str(axis).lower()
    if axis not in ("x", "y", "z"):
        raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
    dim = {"x": 0, "y": 1, "z": 2}[axis]
    if index is None:
        if axis == "z":
            index = snap.start[2] + (snap.count[2] - 1) * snap.increment[2]
        else:
            index = snap.start[dim] + (snap.count[dim] // 2) * snap.increment[dim]
    fname = os.path.join(output_dir, f"{snap.name or 'volume_vel'}.nc")
    with Dataset(fname, "r") as ds:
        ntime = len(ds.dimensions["time"])
    if ne is None:
        ne = ntime
    if nt <= 0 or ns < 0 or ne < ns:
        raise ValueError(f"invalid frame range ns={ns}, ne={ne}, nt={nt}")

    labels = {
        "x": ("y", "z"),
        "y": ("x", "z"),
        "z": ("x", "y"),
    }[axis]
    if savegif or flag_print:
        os.makedirs(save_dir, exist_ok=True)
    frames = []
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    cbar = None
    for nlayer in range(ns, ne + 1, nt):
        v, c1, c2, t = gather_slice(
            parfnm, output_dir, nlayer, varnm, axis, int(index), snap_id=id
        )
        if flag_km:
            xp, yp = c1 / 1e3, c2 / 1e3
            unit = "km"
        else:
            xp, yp = c1, c2
            unit = "m"
        ax.clear()
        a1, a2, av = to_plot_array(xp), to_plot_array(yp), to_plot_array(v)
        if scl_caxis is not None:
            mesh = ax.pcolormesh(
                a1, a2, av, shading="auto", cmap=clrmp,
                vmin=scl_caxis[0], vmax=scl_caxis[1],
            )
        else:
            mesh = ax.pcolormesh(a1, a2, av, shading="auto", cmap=clrmp)
        ax.set_xlabel(f"{labels[0].upper()} axis ({unit})")
        ax.set_ylabel(f"{labels[1].upper()} axis ({unit})")
        if scl_daspect is not None and scl_daspect[0] == scl_daspect[1]:
            ax.set_aspect("equal", adjustable="box")
        if flag_title:
            ax.set_title(
                f"{axis.upper()}={int(index)} slice of {varnm} at {t:7.3f}s"
            )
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
        if flag_print:
            fnm_out = output_path or os.path.join(
                save_dir, f"{varnm}_slice_{axis}_{nlayer:05d}.png"
            )
            fig.savefig(fnm_out, dpi=100)
    if savegif and frames:
        out_gif = output_path or os.path.join(
            save_dir, f"{varnm}_slice_{axis}.gif"
        )
        frames[0].save(
            out_gif, save_all=True, append_images=frames[1:],
            duration=int(taut * 1000), loop=0,
        )
    if show:
        plt.show()
    return fig, ax, frames
