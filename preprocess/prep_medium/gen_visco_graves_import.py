"""Generate a Graves-Q viscoelastic import medium block and viscoelastic config.

The written ``media_px0_py0_pz0.nc`` contains ``rho, lambda, mu, Qs`` and a
matching ``viscoelastic`` configuration dictionary is returned (and optionally
saved as JSON).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.import_models import (
    visco_graves_components, write_import_components,
)


def write_media(output_dir: str, nx: int, ny: int, nz: int,
                rho: float = 1600.0, vp: float = 2800.0, vs: float = 1700.0,
                qs: float = 20.0, qs_freq: float = 2.0):
    shape = (int(nz), int(ny), int(nx))
    comps, names = visco_graves_components(
        shape, rho=rho, vp=vp, vs=vs, qs=qs
    )
    path = write_import_components(output_dir, comps, names, nx, ny, nz)
    visco = {"type": "graves", "Qs_freq": float(qs_freq)}
    return path, visco


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=9)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--qs", type=float, default=20.0)
    parser.add_argument("--qs-freq", type=float, default=2.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    path, visco = write_media(
        args.output_dir, args.nx, args.ny, args.nz,
        qs=args.qs, qs_freq=args.qs_freq,
    )
    print(f"wrote {path}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(visco, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
