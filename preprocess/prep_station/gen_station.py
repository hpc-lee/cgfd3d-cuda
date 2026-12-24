"""Generate the 3-D station JSON input file.

Station positions are set inside this script (physical x/y/z coordinates).
Running the script writes ``preprocess/station.json`` matching the schema
read by :mod:`cgfd3d.io.station`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

# Default layout near the free surface of the preprocess example grid.
STATION_Y = 4900.0
STATION_Z = -100.0
STATION_X_START = 4300.0
STATION_X_STEP = 150.0
STATION_X_COUNT = 5
NAME_PREFIX = "recv"


def build_stations() -> dict:
    stations = []
    for idx in range(STATION_X_COUNT):
        stations.append({
            "name": f"{NAME_PREFIX}{idx + 1:02d}",
            "x": STATION_X_START + idx * STATION_X_STEP,
            "y": STATION_Y,
            "z": STATION_Z,
        })
    return {"coordinate_type": "physical", "stations": stations}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the 3-D station JSON input file"
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "station.json"),
        help="output station JSON path (default: preprocess/station.json)",
    )
    args = parser.parse_args(argv)
    data = build_stations()
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
