"""Plot grid metric fields exported by cgfd3d."""

from __future__ import annotations

import matplotlib.pyplot as plt

from ._shared import colormap as _colormap
from ._shared import select_plane, to_plot_array
from .netcdf_io import gather_coord, gather_metric


def draw_metric(output_dir: str, subs=(1, 1, 1), subc=(-1, -1, -1),
                subt=(1, 1, 1), varnm: str = "jac", flag_km: int = 1,
                flag_print: int = 0, flag_clb: int = 1, flag_title: int = 1,
                scl_daspect=(1, 1, 1), clrmp: str = "parula",
                scl_caxis=None, output_path: str | None = None,
                show: bool = False, slice_axis: str = "z",
                slice_index: int = -1):
    x, y, z = gather_coord(output_dir, subs, subc, subt)
    v = gather_metric(output_dir, varnm, subs, subc, subt)
    _, c1, c2, names = select_plane(x, x, y, z, slice_axis, slice_index)
    # select_plane is coordinate-driven; slice the metric with matching index.
    from ._shared import resolve_index

    nk, nj, ni = v.shape
    if slice_axis == "z":
        k = resolve_index(nk, slice_index, "slice k index")
        vp = v[k, :, :]
    elif slice_axis == "y":
        j = resolve_index(nj, slice_index, "slice j index")
        vp = v[:, j, :]
    else:
        i = resolve_index(ni, slice_index, "slice i index")
        vp = v[:, :, i]

    if flag_km:
        c1 = c1 / 1e3
        c2 = c2 / 1e3
        unit = "km"
    else:
        unit = "m"

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    a1, a2, av = to_plot_array(c1), to_plot_array(c2), to_plot_array(vp)
    if scl_caxis is not None:
        mesh = ax.pcolormesh(
            a1, a2, av, shading="auto", cmap=_colormap(clrmp),
            vmin=scl_caxis[0], vmax=scl_caxis[1],
        )
    else:
        mesh = ax.pcolormesh(a1, a2, av, shading="auto", cmap=_colormap(clrmp))
    ax.set_xlabel(f"{names[0].upper()} axis ({unit})")
    ax.set_ylabel(f"{names[1].upper()} axis ({unit})")
    if scl_daspect is not None and scl_daspect[0] == scl_daspect[1]:
        ax.set_aspect("equal", adjustable="box")
    ax.autoscale(enable=True, tight=True)
    if flag_title:
        ax.set_title(varnm)
    if flag_clb:
        fig.colorbar(mesh, ax=ax)
    if flag_print:
        fig.set_size_inches(500 / 72, 500 / 72)
        fig.savefig(output_path or f"{varnm}.png", dpi=100)
    if show:
        plt.show()
    return fig, ax
