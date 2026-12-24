#!/usr/bin/env python3
"""Generate b03 inputs: imported curvilinear grid with CFSPML."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from preprocess.prep_grid.gdlay_io import write_coord_from_gdlay
from preprocess.prep_grid.gen_multi_lay import build_model
from benchmark.cases._shared import prepare_common_inputs

HERE = Path(__file__).resolve().parent


def main() -> None:
    inputs = HERE / "inputs"
    grid_dir = inputs / "grid"
    grid_dir.mkdir(parents=True, exist_ok=True)
    # Gentle three-layer curvilinear mesh covering the physical domain
    # x in [0, 1100], y in [0, 900], z in [-800, ~0].
    gd = build_model(
        nx=12, ny=10, dx=100.0, dy=100.0, x0=300.0, y0=300.0,
        seed=1, ncell=(3, 3, 2), avg_dz=(100.0, 100.0, 100.0),
        smooth_length=(2, 1, 1, 1), filter_width=2.0, topo_scale=20.0,
    )
    write_coord_from_gdlay(gd, str(grid_dir))
    prepare_common_inputs(
        str(inputs), "evt_b03",
        {"x": 500.0, "y": 450.0, "z": -400.0},
        [
            {"name": "s1", "x": 600.0, "y": 450.0, "z": -400.0},
            {"name": "s2", "x": 500.0, "y": 550.0, "z": -500.0},
            {"name": "s3", "x": 400.0, "y": 450.0, "z": -300.0},
        ],
    )
    print(f"prepared b03 inputs in {inputs} (grid shape "
          f"{gd['nx']}x{gd['ny']}x{sum(gd['num_of_cell_per_layer']) + 1})")


if __name__ == "__main__":
    main()
