"""Generate a GMB viscoelastic import medium block and its viscoelastic config.

The written ``media_px0_py0_pz0.nc`` contains ``rho, lambda, mu, Qp, Qs`` and
the ``Ylam*``/``Ymu*`` relaxation weights.  Matching ``viscoelastic``
configuration values are returned (and optionally saved to JSON).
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
    visco_gmb_components, write_import_components,
)


def write_media(output_dir: str, nx: int, ny: int, nz: int,
                rho: float = 1600.0, vp: float = 2800.0,
                vs: float = 1700.0, qp: float = 80.0, qs: float = 40.0,
                nmaxwell: int = 2, qs_freq: float = 1.0,
                reference_frequency: float = 5.0,
                min_frequency: float = 1.0, max_frequency: float = 15.0):
    shape = (int(nz), int(ny), int(nx))
    comps, names = visco_gmb_components(
        shape, rho=rho, vp=vp, vs=vs, qp=qp, qs=qs, nmaxwell=nmaxwell,
        reference_frequency=reference_frequency,
        min_frequency=min_frequency, max_frequency=max_frequency,
    )
    path = write_import_components(output_dir, comps, names, nx, ny, nz)
    visco = {
        "type": "gmb",
        "Qs_freq": float(qs_freq),
        "number_of_maxwell": int(nmaxwell),
        "reference_frequency": float(reference_frequency),
        "min_frequency": float(min_frequency),
        "max_frequency": float(max_frequency),
    }
    return path, visco


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=9)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--qp", type=float, default=80.0)
    parser.add_argument("--qs", type=float, default=40.0)
    parser.add_argument("--qs-freq", type=float, default=1.0)
    parser.add_argument("--number-of-maxwell", type=int, default=2)
    parser.add_argument("--reference-frequency", type=float, default=5.0)
    parser.add_argument("--min-frequency", type=float, default=1.0)
    parser.add_argument("--max-frequency", type=float, default=15.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    path, visco = write_media(
        args.output_dir, args.nx, args.ny, args.nz,
        qp=args.qp, qs=args.qs, qs_freq=args.qs_freq,
        nmaxwell=args.number_of_maxwell,
        reference_frequency=args.reference_frequency,
        min_frequency=args.min_frequency,
        max_frequency=args.max_frequency,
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
