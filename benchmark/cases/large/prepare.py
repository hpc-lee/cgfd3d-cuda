#!/usr/bin/env python3
"""Generate large performance-case inputs: 300x200x200 CFSPML elastic model."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.cases._shared import station_file, write_json

HERE = Path(__file__).resolve().parent


def main() -> None:
    inputs = HERE / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    source = {
        "event": "evt_large",
        "coordinate_type": "physical",
        "mechanism": "moment",
        "stf": {"type": "analytic", "length": 1.2},
        "sources": [{
            "x": 15000.0, "y": 10000.0, "z": -10000.0,
            "tstart": 0.0,
            "wavelet": {
                "type": "ricker",
                "coefficients": [1.0, 0.4],
            },
            "moment": {
                "xx": 1.0e14, "yy": 2.0e14, "zz": 3.0e14,
                "xy": 4.0e13, "xz": 5.0e13, "yz": 6.0e13,
            },
        }],
    }
    write_json(str(inputs / "source.json"), source)
    write_json(str(inputs / "station.json"), station_file([
        {"name": "s1", "x": 16000.0, "y": 10000.0, "z": -50.0},
        {"name": "s2", "x": 14000.0, "y": 10000.0, "z": -50.0},
        {"name": "s3", "x": 15000.0, "y": 11000.0, "z": -100.0},
    ]))
    print(f"prepared large inputs in {inputs}")


if __name__ == "__main__":
    main()
