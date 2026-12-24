"""Generate a 3-D source JSON file with discrete source-time-function samples.

Generates a source JSON file following the 3-D MATLAB script
``gen_src_stfvalue.m``.  Samples for each source are evaluated from the
selected wavelet and written into the ``stf``/``samples`` arrays of the JSON
format read by ``cgfd3d.io.source``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_source.source_io import write_source_json, write_src_text
from preprocess.prep_source.wavelets import evaluate

# Editable source parameters (SI units; physical x/y/z coordinates).
EVENT = "event_example_discrete"
NUMBER_OF_SOURCE = 1
STF_DT = 0.001
STF_NT = 21
COORDINATE_TYPE = "physical"
MECHANISM = "moment"          # "force", "moment" or "both"

X_COORD = [4600.0]
Y_COORD = [4900.0]
Z_COORD = [-500.0]
T_START = [0.0]

WAVELET_NAME = ["ricker"]
WAVELET_COEFFICIENTS = [[5.0, 0.03]]

FORCE_WEIGHTS = [[0.0, 0.0, 0.0]]
MOMENT_WEIGHTS = [[1.0e10, 1.0e10, 1.0e10, 0.0, 0.0, 0.0]]


def build_source() -> dict:
    """Build the source dictionary in the cgfd3d JSON input schema."""
    t = np.arange(STF_NT, dtype=np.float64) * STF_DT
    sources = []
    for i in range(NUMBER_OF_SOURCE):
        stf = evaluate(
            WAVELET_NAME[i], t, WAVELET_COEFFICIENTS[i]
        )
        entry = {
            "x": float(X_COORD[i]),
            "y": float(Y_COORD[i]),
            "z": float(Z_COORD[i]),
            "tstart": float(T_START[i]),
            "samples": {},
        }
        if MECHANISM in ("force", "both"):
            weights = FORCE_WEIGHTS[i]
            for axis, weight in zip(("x", "y", "z"), weights):
                entry["samples"][f"force_{axis}"] = [
                    float(v) for v in (weight * stf)
                ]
        if MECHANISM in ("moment", "both"):
            weights = MOMENT_WEIGHTS[i]
            for comp, weight in zip(("xx", "yy", "zz", "xy", "xz", "yz"),
                                    weights):
                entry["samples"][f"moment_{comp}"] = [
                    float(v) for v in (weight * stf)
                ]
        sources.append(entry)
    return {
        "event": EVENT,
        "coordinate_type": COORDINATE_TYPE,
        "mechanism": MECHANISM,
        "stf": {"type": "discrete", "dt": float(STF_DT), "nt": int(STF_NT)},
        "sources": sources,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument(
        "--output", default=str(here.parent / "source_discrete.json"),
        help="output source JSON path",
    )
    parser.add_argument(
        "--src-output", default="",
        help="optional ASCII .src output path",
    )
    args = parser.parse_args(argv)
    data = build_source()
    write_source_json(args.output, data)
    print(f"wrote {args.output}")
    if args.src_output:
        write_src_text(args.src_output, data)
        print(f"wrote {args.src_output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
