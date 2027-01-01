"""Generate a 3-D anisotropic (21-component CIJ) layered basin model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from cgfd3d.io.media import ANISO_COMPONENT_NAMES
from preprocess.prep_medium.media_io import export_md3lay
from preprocess.prep_medium.model_common import (
    DEFAULT_DX, DEFAULT_DY, DEFAULT_NX, DEFAULT_NY, DEFAULT_X0, DEFAULT_Y0,
    basin_elevations, make_layer_model, xy_grid,
)


def _vti_tensor(c11: float, c13: float, c33: float, c55: float,
                c66: float) -> dict:
    zero = 0.0
    return {
        "c11": c11, "c12": c11 - 2.0 * c66, "c13": c13,
        "c14": zero, "c15": zero, "c16": zero,
        "c22": c11, "c23": c13, "c24": zero, "c25": zero, "c26": zero,
        "c33": c33, "c34": zero, "c35": zero, "c36": zero,
        "c44": c55, "c45": zero, "c46": zero,
        "c55": c55, "c56": zero, "c66": c66,
    }


def build_model(nx: int = DEFAULT_NX, ny: int = DEFAULT_NY,
                x0: float = DEFAULT_X0, y0: float = DEFAULT_Y0,
                dx: float = DEFAULT_DX, dy: float = DEFAULT_DY) -> dict:
    x2d, y2d, x1d, y1d = xy_grid(nx, ny, x0, y0, dx, dy)
    elevs = basin_elevations(x2d, y2d, x1d, y1d, dx)
    den = [1000.0, 1500.0, 1200.0, 1000.0]
    base = _vti_tensor(25.2e9, 10.9620e9, 18.0e9, 5.12e9, 7.168e9)
    scales = [1.0, 2.0, 1.5, 1.0]
    layers = []
    for i in range(4):
        layer = {"rho": (den[i], 0.0, 1.0)}
        for name in ANISO_COMPONENT_NAMES[1:]:
            layer[name] = (base[name] * scales[i], 0.0, 0.0)
        layers.append(layer)
    # Ensure exactly one triple per supported property.
    layers = [
        {name: layer[name] for name in ANISO_COMPONENT_NAMES}
        for layer in layers
    ]
    model = make_layer_model("elastic_aniso_cij", elevs, layers)
    model.update({"nx": int(nx), "ny": int(ny),
                  "x0": float(x0), "y0": float(y0),
                  "dx": float(dx), "dy": float(dy)})
    return model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", default=str(here / "basin_el_aniso.md3lay"))
    parser.add_argument("--nx", type=int, default=DEFAULT_NX)
    parser.add_argument("--ny", type=int, default=DEFAULT_NY)
    args = parser.parse_args(argv)
    model = build_model(args.nx, args.ny)
    export_md3lay(args.output, model)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
