"""Generate a multi-layer curvilinear grid from a random free surface.

Generates a multi-layer curvilinear grid following the 3-D MATLAB script
``gen_multi_lay.m``.  The script writes ``random_topo.gdlay``, interpolates
the full grid and writes
``coord_px0_py0_pz0.nc`` plus a plot ``grid_multi_lay.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_grid.gdlay_io import (
    build_gdlay_model,
    gdlay_export,
    plot_grid,
    random_topography,
    write_coord_from_gdlay,
)

NGHOST = 3
NX = 126
NY = 106
X0 = 0.0
Y0 = 0.0
DX = 100.0
DY = 100.0
NUM_OF_CELL_PER_LAYER = [43, 10, 10]
DZ_IS_EQUAL_OF_LAYER = [1, 0, 1]
AVG_DZ_OF_LAYER = [100.0, 75.0, 50.0]
SMOOTH_LENGTH = [20, 5, 1, 1]
TOPO_FILTER_WIDTH = 10.0
TOPO_SCALE = 1.0e3


def build_model(nx: int = NX, ny: int = NY, dx: float = DX, dy: float = DY,
                x0: float = X0, y0: float = Y0, seed: int = 0,
                ncell=(43, 10, 10), avg_dz=(100.0, 75.0, 50.0),
                smooth_length=(20, 5, 1, 1),
                filter_width: float = TOPO_FILTER_WIDTH,
                topo_scale: float = TOPO_SCALE) -> dict:
    free_topo = random_topography(
        nx, ny, filter_width=filter_width, scale=topo_scale, seed=seed
    )
    ncell = tuple(ncell)
    avg_dz = tuple(avg_dz)
    if len(avg_dz) != len(ncell):
        avg_dz = tuple([100.0] * len(ncell))
    return build_gdlay_model(
        nx, ny, dx, dy, x0, y0,
        num_of_cell_per_layer=ncell,
        avg_dz_of_layer=avg_dz,
        smooth_length=smooth_length,
        free_topo=free_topo,
        dz_is_equal_of_layer=DZ_IS_EQUAL_OF_LAYER[:len(ncell)],
        nghost=NGHOST,
    )


def write_outputs(gd: dict, output_dir: str, plot_path: str | None = None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gdlay_path = out / "random_topo.gdlay"
    gdlay_export(
        str(gdlay_path), gd["x3d"], gd["y3d"], gd["z3d"],
        gd["num_of_cell_per_layer"], gd["dz_is_equal_of_layer"],
    )
    x, y, z = write_coord_from_gdlay(gd, str(out))
    if plot_path is None:
        plot_path = str(out / "grid_multi_lay.png")
    plot_grid(x, y, z, plot_path, "Multi-layer curvilinear grid")
    return str(gdlay_path), str(out / "coord_px0_py0_pz0.nc"), plot_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--output-dir", default=str(here))
    parser.add_argument("--nx", type=int, default=NX)
    parser.add_argument("--ny", type=int, default=NY)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topo-scale", type=float, default=TOPO_SCALE)
    parser.add_argument(
        "--cells", type=int, nargs="+", default=NUM_OF_CELL_PER_LAYER,
        help="cells per layer (default: 43 10 10)",
    )
    args = parser.parse_args(argv)
    if len(args.cells) < 1:
        parser.error("--cells needs at least one layer")
    smooth_length = tuple(SMOOTH_LENGTH[:len(args.cells) + 1])
    if len(smooth_length) < len(args.cells) + 1:
        smooth_length = smooth_length + (1,) * (
            len(args.cells) + 1 - len(smooth_length)
        )
    gd = build_model(
        args.nx, args.ny, seed=args.seed, topo_scale=args.topo_scale,
        ncell=tuple(args.cells), smooth_length=smooth_length,
    )
    gdlay_path, coord_path, plot_path = write_outputs(gd, args.output_dir)
    print(f"wrote {gdlay_path}")
    print(f"wrote {coord_path}: nx={gd['nx']}, ny={gd['ny']}, "
          f"nz={sum(gd['num_of_cell_per_layer']) + 1}")
    print(f"wrote {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
