#!/usr/bin/env python3
"""Generate b05 inputs: layered basin medium for loc/har/ari variants."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.cases._shared import prepare_common_inputs
from preprocess.prep_medium.gen_eliso_lay import build_model
from preprocess.prep_medium.media_io import export_md3lay

HERE = Path(__file__).resolve().parent


def main() -> None:
    inputs = HERE / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    model = build_model()
    export_md3lay(str(inputs / "basin_el_iso.md3lay"), model)
    prepare_common_inputs(
        str(inputs), "evt_b05",
        {"x": 4600.0, "y": 4450.0, "z": -1400.0},
        [
            {"name": "s1", "x": 4700.0, "y": 4450.0, "z": -1380.0},
            {"name": "s2", "x": 4600.0, "y": 4550.0, "z": -1430.0},
            {"name": "s3", "x": 4500.0, "y": 4450.0, "z": -1470.0},
        ],
    )
    print(f"prepared b05 inputs in {inputs}")


if __name__ == "__main__":
    main()
