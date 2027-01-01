#!/usr/bin/env python3
"""Plot the final Vx snapshot of the preprocess example on the free surface."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from netCDF4 import Dataset

from cgfd3d.config import load_config
from post import gather_coord, gather_snap
from post._shared import select_plane, to_plot_array


def main() -> None:
    cfg_path = REPO_ROOT / "preprocess" / "config.json"
    cfg = load_config(str(cfg_path))
    out_dir = REPO_ROOT / cfg.output.directory
    snap = cfg.snapshots[0]
    snap_name = snap.name
    with Dataset(out_dir / f"{snap_name}.nc", "r") as ds:
        nframes = len(ds.dimensions["time"])
    x, y, z = gather_coord(
        str(out_dir),
        subs=tuple(int(v) + 1 for v in snap.start),
        subc=tuple(int(v) for v in snap.count),
        subt=tuple(int(v) for v in snap.increment),
    )
    v, t = gather_snap(
        str(cfg_path), str(out_dir), nframes, "Vx", snap_id=1
    )
    v2, c1, c2, names = select_plane(v, x, y, z, "z", -1)
    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    mesh = ax.pcolormesh(
        to_plot_array(c1), to_plot_array(c2), to_plot_array(v2),
        shading="auto", cmap="seismic",
    )
    ax.set_xlabel(f"{names[0].upper()} (m)")
    ax.set_ylabel(f"{names[1].upper()} (m)")
    ax.set_title(f"Vx on free surface at t = {t:.3f} s")
    ax.set_aspect("equal", adjustable="box")
    fig.colorbar(mesh, ax=ax, label="Vx")
    out_path = HERE / "example_figure.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
