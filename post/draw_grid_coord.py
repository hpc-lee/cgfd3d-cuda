"""Plot grid coordinate lines on a selected plane of the 3-D grid."""

from __future__ import annotations

import matplotlib.pyplot as plt

from ._shared import select_plane, to_plot_array
from .netcdf_io import gather_coord


def draw_grid_coord(output_dir: str, subs=(1, 1, 1), subc=(-1, -1, -1),
                    subt=(1, 1, 1), flag_km: int = 0, flag_print: int = 0,
                    flag_title: int = 0, output_path: str | None = None,
                    show: bool = False, slice_axis: str = "z",
                    slice_index: int = -1):
    x, y, z = gather_coord(output_dir, subs, subc, subt)
    _, c1, c2, names = select_plane(x, x, y, z, slice_axis, slice_index)

    if flag_km:
        c1 = c1 / 1e3
        c2 = c2 / 1e3
        unit = "km"
    else:
        unit = "m"

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    a1 = to_plot_array(c1)
    a2 = to_plot_array(c2)
    ax.plot(a1, a2, "r-")
    ax.plot(a1.T, a2.T, "r-")
    ax.set_xlabel(f"{names[0].upper()} axis ({unit})", fontsize=10)
    ax.set_ylabel(f"{names[1].upper()} axis ({unit})", fontsize=10)
    ax.set_aspect("equal", adjustable="box")
    ax.autoscale(enable=True, tight=True)
    if flag_title:
        ax.set_title(f"{slice_axis.upper()}-slice grid")
    if flag_print:
        fig.savefig(
            output_path or "grid_model4.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    if show:
        plt.show()
    return fig, ax
