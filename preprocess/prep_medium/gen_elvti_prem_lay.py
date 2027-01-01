"""Generate a VTI-PREM layered basin model (``.md3lay``)."""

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
    vs = [1000.0, 1500.0, 2500.0, 3000.0]
    den = [1000.0, 2000.0, 3000.0, 3500.0]
    layers = []
    for i in range(4):
        layers.append({
            "rho": (den[i], 0.0, 1.0),
            "vph": (vp[i] * 1.05, 0.0, 1.0),
            "vpv": (vp[i], 0.0, 1.0),
            "vsh": (vs[i] * 1.10, 0.0, 1.0),
            "vsv": (vs[i], 0.0, 1.0),
            "eta": (1.0, 0.0, 1.0),
        })
    model = make_layer_model("elastic_vti_prem", elevs, layers)
    model.update({"nx": int(nx), "ny": int(ny),
                  "x0": float(x0), "y0": float(y0),
                  "dx": float(dx), "dy": float(dy)})
    return model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument(
        "--output", default=str(here / "basin_el_vti_prem.md3lay")
    )
    parser.add_argument("--nx", type=int, default=DEFAULT_NX)
    parser.add_argument("--ny", type=int, default=DEFAULT_NY)
    args = parser.parse_args(argv)
    model = build_model(args.nx, args.ny)
    export_md3lay(args.output, model)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
