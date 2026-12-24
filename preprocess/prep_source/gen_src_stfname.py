"""Generate a 3-D source JSON file using analytic wavelet names.

Python translation of the original 3-D MATLAB ``gen_src_stfname.m``.  The editable
source parameters below describe sources with physical coordinates including
``y``; running the script writes ``preprocess/source.json``.  Use
``--src-output`` to also export the original ASCII ``.src`` layout.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_source.source_io import write_source_json, write_src_text

# Editable source parameters (SI units; physical x/y/z coordinates).
EVENT = "event_example"
NUMBER_OF_SOURCE = 1
STF_LENGTH = 0.1
COORDINATE_TYPE = "physical"
MECHANISM = "moment"          # "force", "moment" or "both"

X_COORD = [4600.0]
Y_COORD = [4900.0]
Z_COORD = [-500.0]
T_START = [0.0]

WAVELET_NAME = ["ricker"]
WAVELET_COEFFICIENTS = [[5.0, 0.03]]

FORCE_X = [0.0]
FORCE_Y = [0.0]
FORCE_Z = [0.0]

MOMENT_XX = [1.0e10]
MOMENT_YY = [1.0e10]
MOMENT_ZZ = [1.0e10]
MOMENT_XY = [0.0]
MOMENT_XZ = [0.0]
MOMENT_YZ = [0.0]


def build_source() -> dict:
    """Build the source dictionary in the cgfd3d JSON input schema."""
    sources = []
    for i in range(NUMBER_OF_SOURCE):
        entry = {
            "x": float(X_COORD[i]),
            "y": float(Y_COORD[i]),
            "z": float(Z_COORD[i]),
            "tstart": float(T_START[i]),
            "wavelet": {
                "type": WAVELET_NAME[i],
                "coefficients": list(WAVELET_COEFFICIENTS[i]),
            },
        }
        if MECHANISM in ("force", "both"):
            entry["force"] = {
                "x": float(FORCE_X[i]),
                "y": float(FORCE_Y[i]),
                "z": float(FORCE_Z[i]),
            }
        if MECHANISM in ("moment", "both"):
            entry["moment"] = {
                "xx": float(MOMENT_XX[i]),
                "yy": float(MOMENT_YY[i]),
                "zz": float(MOMENT_ZZ[i]),
                "xy": float(MOMENT_XY[i]),
                "xz": float(MOMENT_XZ[i]),
                "yz": float(MOMENT_YZ[i]),
            }
        sources.append(entry)
    return {
        "event": EVENT,
        "coordinate_type": COORDINATE_TYPE,
        "mechanism": MECHANISM,
        "stf": {"type": "analytic", "length": float(STF_LENGTH)},
        "sources": sources,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument(
        "--output", default=str(here.parent / "source.json"),
        help="output source JSON path (default: preprocess/source.json)",
    )
    parser.add_argument(
        "--src-output", default="",
        help="optional original-format .src output path",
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
