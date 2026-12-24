"""Generate a one-component layered model (``.md3lay``).

Python translation of the original 3-D MATLAB ``gen_1cmp_lay.m`` (modified Can4
model): four flat-left interfaces with a smooth taper toward x = 10 km.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from preprocess.prep_medium.media_io import export_md3lay
from preprocess.prep_medium.model_common import make_layer_model, xy_grid


def build_model(nx: int = 101, ny: int = 101,
                x0: float = -2500.0, y0: float = -2500.0,
                dx: float = 500.0, dy: float = 500.0) -> dict:
    x2d, y2d, x1d, y1d = xy_grid(nx, ny, x0, y0, dx, dy)
    heights = [0.0, -173.0 * 3.0, -725.0 * 3.0, -1156.0 * 3.0]
    rho = [1000.0]
    vp = [1500.0]
    vs = [1000.0]
    for _ in range(1, 4):
        rho.append(rho[-1] * 1.5)
        vp.append(vp[-1] * 1.5)
        vs.append(vs[-1] * 1.5)
    taper = torch.clamp((10000.0 - x2d) / 5000.0, max=1.0)
    elevs = []
    for h in heights:
        e = h * taper
        e = torch.where(e > 0.0, torch.zeros_like(e), e)
        elevs.append(e)
    layers = [
        {"var": (rho[i], 0.0, 1.0)}
        for i in range(4)
    ]
    # The one-component example exports rho, Vp and Vs as three files; keep
    # the density file as the default and let the caller reuse the geometry.
    model = make_layer_model("one_component", elevs, layers)
    model.update({"nx": int(nx), "ny": int(ny),
                  "x0": float(x0), "y0": float(y0),
                  "dx": float(dx), "dy": float(dy)})
    return model, {"rho": rho, "vp": vp, "vs": vs}


def build_component_model(name: str, values, nx: int, ny: int,
                          x0: float, y0: float, dx: float, dy: float) -> dict:
    x2d, y2d, x1d, y1d = xy_grid(nx, ny, x0, y0, dx, dy)
    heights = [0.0, -173.0 * 3.0, -725.0 * 3.0, -1156.0 * 3.0]
    taper = torch.clamp((10000.0 - x2d) / 5000.0, max=1.0)
    elevs = []
    for h in heights:
        e = h * taper
        e = torch.where(e > 0.0, torch.zeros_like(e), e)
        elevs.append(e)
    layers = [{"var": (values[i], 0.0, 1.0)} for i in range(4)]
    model = make_layer_model("one_component", elevs, layers)
    model.update({"nx": int(nx), "ny": int(ny),
                  "x0": float(x0), "y0": float(y0),
                  "dx": float(dx), "dy": float(dy)})
    return model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output", default=str(here / "can4_rho.md3lay"))
    parser.add_argument("--nx", type=int, default=101)
    parser.add_argument("--ny", type=int, default=101)
    args = parser.parse_args(argv)
    _, values = build_model(args.nx, args.ny)
    model = build_component_model(
        "rho", values["rho"], args.nx, args.ny, -2500.0, -2500.0, 500.0, 500.0
    )
    export_md3lay(args.output, model)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
