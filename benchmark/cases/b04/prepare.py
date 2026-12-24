#!/usr/bin/env python3
"""Generate b04 inputs: force+moment source with discrete STF samples."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.cases._shared import station_file, write_json
from preprocess.prep_source.wavelets import evaluate

HERE = Path(__file__).resolve().parent


def main() -> None:
    inputs = HERE / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    dt = 0.001
    nt = 21
    t = np.arange(nt, dtype=np.float64) * dt
    stf = evaluate("ricker", t, [8.0, 0.012])
    force_weights = {"x": 1.0e12, "y": 2.0e12, "z": 3.0e12}
    moment_weights = {
        "xx": 1.0e10, "yy": 2.0e10, "zz": 3.0e10,
        "xy": 4.0e9, "xz": 5.0e9, "yz": 6.0e9,
    }
    samples = {}
    for name, weight in force_weights.items():
        samples[f"force_{name}"] = [float(weight * v) for v in stf]
    for name, weight in moment_weights.items():
        samples[f"moment_{name}"] = [float(weight * v) for v in stf]
    source = {
        "event": "evt_b04",
        "coordinate_type": "physical",
        "mechanism": "both",
        "stf": {"type": "discrete", "dt": dt, "nt": nt},
        "sources": [{
            "x": 550.0, "y": 450.0, "z": -400.0,
            "tstart": 0.0,
            "samples": samples,
        }],
    }
    write_json(str(inputs / "source.json"), source)
    write_json(str(inputs / "station.json"), station_file([
        {"name": "s1", "x": 645.0, "y": 455.0, "z": -395.0},
        {"name": "s2", "x": 550.0, "y": 550.0, "z": -500.0},
        {"name": "s3", "x": 455.0, "y": 445.0, "z": -305.0},
    ]))
    print(f"prepared b04 inputs in {inputs}")


if __name__ == "__main__":
    main()
