"""Shared builders for benchmark case preparation scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]


def write_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def analytic_moment_source(event: str, x: float, y: float, z: float,
                           length: float = 0.03, fc: float = 8.0,
                           t0: float = 0.012) -> Dict[str, Any]:
    return {
        "event": event,
        "coordinate_type": "physical",
        "mechanism": "moment",
        "stf": {"type": "analytic", "length": float(length)},
        "sources": [{
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "tstart": 0.0,
            "wavelet": {
                "type": "ricker",
                "coefficients": [float(fc), float(t0)],
            },
            "moment": {
                "xx": 1.0e10, "yy": 2.0e10, "zz": 3.0e10,
                "xy": 4.0e9, "xz": 5.0e9, "yz": 6.0e9,
            },
        }],
    }


def station_file(stations: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"coordinate_type": "physical", "stations": stations}


def pml_side(layers: int = 2, alpha: float = 3.0, beta: float = 2.5,
             ref_vel: float = 5000.0) -> Dict[str, Any]:
    return {
        "type": "cfspml",
        "number_of_layers": layers,
        "alpha_max": alpha,
        "beta_max": beta,
        "ref_vel": ref_vel,
    }


def ablexp_side(layers: int = 2, ref_vel: float = 3000.0) -> Dict[str, Any]:
    return {
        "type": "ablexp",
        "number_of_layers": layers,
        "ref_vel": ref_vel,
    }


def cfspml_boundaries(layers: int = 2, ref_vel: float = 5000.0):
    side = pml_side(layers=layers, ref_vel=ref_vel)
    return {
        "x_left": dict(side), "x_right": dict(side),
        "y_front": dict(side), "y_back": dict(side),
        "z_bottom": dict(side), "z_top": {"type": "free"},
    }


def ablexp_boundaries(layers: int = 2, ref_vel: float = 3000.0):
    side = ablexp_side(layers=layers, ref_vel=ref_vel)
    return {
        "x_left": dict(side), "x_right": dict(side),
        "y_front": dict(side), "y_back": dict(side),
        "z_bottom": dict(side), "z_top": {"type": "free"},
    }


def prepare_common_inputs(inputs_dir: str, event: str,
                          source_params: Dict[str, Any],
                          stations: List[Dict[str, Any]]) -> None:
    write_json(
        str(Path(inputs_dir) / "source.json"),
        analytic_moment_source(event, **source_params),
    )
    write_json(
        str(Path(inputs_dir) / "station.json"),
        station_file(stations),
    )
