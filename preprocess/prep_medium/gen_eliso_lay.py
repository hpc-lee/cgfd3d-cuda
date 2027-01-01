"""Generate an elastic-isotropic layered basin model (``.md3lay``).

Generates the elastic-isotropic layered basin model from the 3-D MATLAB
script ``gen_eliso_lay.m``.  Running the script writes
``basin_el_iso.md3lay`` next to it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.media_io import export_md3lay
from preprocess.prep_medium.model_common import (
    DEFAULT_DX, DEFAULT_DY, DEFAULT_NX, DEFAULT_NY, DEFAULT_X0, DEFAULT_Y0,
    basin_elevations, make_layer_model, xy_grid,
)


def build_model(nx: int = DEFAULT_NX, ny: int = DEFAULT_NY,
                x0: float = DEFAULT_X0, y0: float = DEFAULT_Y0,
                dx: float = DEFAULT_DX, dy: float = DEFAULT_DY) -> dict:
    x2d, y2d, x1d, y1d = xy_grid(nx, ny, x0, y0, dx, dy)
    elevs = basin_elevations(x2d, y2d, x1d, y1d, dx)
    vp = [1500.0, 3000.0, 5000.0, 8000.0]
    vp_grad = [0.2, 0.0, 0.0, 0.0]
    vp_pow = [1.0, 1.0, 1.0, 1.0]
    vs = [1000.0, 1500.0, 2500.0, 3000.0]
    # Keep the shear gradient below the compressional one so the basin layer
    # satisfies the elastic stability requirement vp > sqrt(2)*vs.
    vs_grad = [0.1, 0.0, 0.0, 0.0]
    vs_pow = [1.0, 1.0, 1.0, 1.0]
    den = [1000.0, 2000.0, 3000.0, 3500.0]
    den_grad = [0.2, 0.0, 0.0, 0.0]
    den_pow = [1.0, 1.0, 1.0, 1.0]

    # Basal velocity perturbation in the second layer.
    length_x = float(nx) * dx
    length_y = float(ny) * dy
    perturb = (
        torch_cos(4 * x2d / length_x * 2.0 * 3.141592653589793)
        * torch_cos(3 * y2d / length_y * 2.0 * 3.141592653589793)
        * 0.2 + 1.0
    )
    layers = []
    for ilay in range(4):
        scale = perturb if ilay == 1 else 1.0
        layers.append({
            "rho": (den[ilay] * scale, den_grad[ilay], den_pow[ilay]),
            "vp": (vp[ilay] * scale, vp_grad[ilay], vp_pow[ilay]),
            "vs": (vs[ilay] * scale, vs_grad[ilay], vs_pow[ilay]),
        })
    model = make_layer_model("elastic_isotropic", elevs, layers)
    model.update({"nx": int(nx), "ny": int(ny),
                  "x0": float(x0), "y0": float(y0),
                  "dx": float(dx), "dy": float(dy)})
    return model


def torch_cos(x):
    import torch
    return torch.cos(x.to(torch.float64))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", default=str(here / "basin_el_iso.md3lay"))
    parser.add_argument("--nx", type=int, default=DEFAULT_NX)
    parser.add_argument("--ny", type=int, default=DEFAULT_NY)
    parser.add_argument("--x0", type=float, default=DEFAULT_X0)
    parser.add_argument("--y0", type=float, default=DEFAULT_Y0)
    parser.add_argument("--dx", type=float, default=DEFAULT_DX)
    parser.add_argument("--dy", type=float, default=DEFAULT_DY)
    args = parser.parse_args(argv)
    model = build_model(args.nx, args.ny, args.x0, args.y0, args.dx, args.dy)
    export_md3lay(args.output, model)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
