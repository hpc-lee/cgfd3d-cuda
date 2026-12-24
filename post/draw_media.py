"""Plot medium properties exported by cgfd3d on a selected plane."""

from __future__ import annotations

import matplotlib.pyplot as plt

from ._shared import colormap as _colormap
from ._shared import resolve_index, select_plane, to_plot_array
from .netcdf_io import gather_coord, gather_media


def _slice_var(v, slice_axis: str, slice_index: int):
    nk, nj, ni = v.shape
    if slice_axis == "z":
        return v[resolve_index(nk, slice_index, "slice k index"), :, :]
    if slice_axis == "y":
        return v[:, resolve_index(nj, slice_index, "slice j index"), :]
    return v[:, :, resolve_index(ni, slice_index, "slice i index")]


def draw_media(output_dir: str, subs=(1, 1, 1), subc=(-1, -1, -1),
               subt=(1, 1, 1), media_type: str = "elastic_iso",
               varnm: str = "Vs", flag_km: int = 1, flag_print: int = 0,
               flag_clb: int = 1, flag_title: int = 1,
               scl_daspect=(1, 1, 1), clrmp: str = "parula",
               scl_caxis=None, output_path: str | None = None,
               show: bool = False, slice_axis: str = "z",
               slice_index: int = -1):
    x, y, z = gather_coord(output_dir, subs, subc, subt)
    _, cc1, cc2, names = select_plane(x, x, y, z, slice_axis, slice_index)

    def get(name: str):
        return _slice_var(
            gather_media(output_dir, name, subs, subc, subt),
            slice_axis, slice_index,
        )

    mt = str(media_type).lower()
    if varnm == "Vp":
        rho = get("rho")
        if mt in ("ac_iso", "acoustic_iso", "acoustic_isotropic"):
            kappa = get("kappa")
            v = (kappa / rho) ** 0.5 / 1e3
        elif mt in ("el_iso", "elastic_iso", "elastic_isotropic"):
            mu = get("mu")
            lam = get("lambda")
            v = ((lam + 2.0 * mu) / rho) ** 0.5 / 1e3
        else:
            try:
                c33 = get("c33")
                v = (c33 / rho) ** 0.5 / 1e3
            except (ValueError, KeyError):
                mu = get("mu")
                lam = get("lambda")
                v = ((lam + 2.0 * mu) / rho) ** 0.5 / 1e3
    elif varnm == "Vs":
        rho = get("rho")
        try:
            mu = get("mu")
            v = (mu / rho) ** 0.5 / 1e3
        except (ValueError, KeyError):
            c55 = get("c55")
            v = (c55 / rho) ** 0.5 / 1e3
    elif varnm == "rho":
        v = get("rho") / 1e3
    else:
        v = get(varnm)

    if flag_km:
        cc1 = cc1 / 1e3
        cc2 = cc2 / 1e3
        unit = "km"
    else:
        unit = "m"

    fig, ax = plt.subplots()
    fig.patch.set_facecolor("white")
    a1, a2, av = to_plot_array(cc1), to_plot_array(cc2), to_plot_array(v)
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
