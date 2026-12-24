#!/usr/bin/env python3
"""Generate b01 inputs: Cartesian CFSPML elastic-isotropic analytic moment."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.cases._shared import prepare_common_inputs

HERE = Path(__file__).resolve().parent


def main() -> None:
    inputs = HERE / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    prepare_common_inputs(
        str(inputs), "evt_b01",
        {"x": 550.0, "y": 450.0, "z": -400.0},
        [
            {"name": "s1", "x": 645.0, "y": 455.0, "z": -395.0},
            {"name": "s2", "x": 550.0, "y": 550.0, "z": -500.0},
            {"name": "s3", "x": 455.0, "y": 445.0, "z": -305.0},
        ],
    )
    print(f"prepared b01 inputs in {inputs}")


if __name__ == "__main__":
    main()
