"""Generate an elastic-isotropic layered grid medium (``.md3grd``).

Generates the elastic-isotropic layered grid model from the 3-D MATLAB
script ``gen_eliso_grid.m``.  Running the script writes
``topolay_el_iso.md3grd`` next to it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from preprocess.prep_medium.media_io import export_md3grd
from preprocess.prep_medium.model_common import (
    build_layered_grid_rows, make_grid_model, xy_grid,
)


def build_model(nx: int = 126, ny: int = 106, x0: float = -300.0,
                y0: float = -300.0, dx: float = 100.0,
                dy: float = 100.0, ngz=(11, 21, 101),
                dz: float = 100.0) -> dict:
    x2d, y2d, x1d, y1d = xy_grid(nx, ny, x0, y0, dx, dy)
    length_x = float(nx) * dx
    length_y = float(ny) * dy
    elev0 = torch.zeros_like(x2d)
    elev1 = (
        torch.cos(3.0 * x2d / length_x * 2.0 * torch.pi)
        * torch.cos(3.0 * y2d / length_y * 2.0 * torch.pi)
        * 5.0 * dx - 2000.0
    )
    elev2 = torch.full_like(x2d, -5000.0)
    elev_boundaries = [elev0, elev1, elev2]
    vp = [1500.0, 3000.0, 5000.0]
    vs = [1000.0, 1500.0, 2500.0]
    den = [1000.0, 2000.0, 3000.0]
    layer_props = [
        {"rho": den[i], "vp": vp[i], "vs": vs[i]} for i in range(3)
    ]
    elevation, props = build_layered_grid_rows(
        elev_boundaries, ngz, layer_props, bottom_dz=dz
    )
    # Apply the vertical velocity profiles from the MATLAB example.  The
    # layer-1 Vs gradient is 10 m/s per row instead of 20 so every interior
    # row of the default table satisfies vp > sqrt(2) * vs.
    k0 = 0
    for ilay, npts in enumerate(ngz):
        for ipt in range(int(npts)):
            row = k0 + ipt
            if ilay == 0:
                props["vp"][row] = vp[ilay] + (ipt + 1) * 10.0
                props["vs"][row] = vs[ilay] + (ipt + 1) * 10.0
            elif ilay == 1:
                props["vp"][row] = vp[ilay] - (ipt + 1) * 10.0
                props["vs"][row] = vs[ilay] - (ipt + 1) * 10.0
            else:
                props["vp"][row] = vp[ilay]
                props["vs"][row] = vs[ilay]
            props["rho"][row] = den[ilay]
        k0 += int(npts)
    model = make_grid_model(
        "elastic_isotropic", ngz, elevation, props,
        nx, ny, x0, y0, dx, dy,
    )
    return model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", default=str(here / "topolay_el_iso.md3grd"))
    parser.add_argument("--nx", type=int, default=126)
    parser.add_argument("--ny", type=int, default=106)
    parser.add_argument("--ngz", type=int, nargs=3, default=[11, 21, 101])
    args = parser.parse_args(argv)
    model = build_model(args.nx, args.ny, ngz=tuple(args.ngz))
    export_md3grd(args.output, model)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
