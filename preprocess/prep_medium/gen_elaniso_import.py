"""Generate a rotated anisotropic (TII) import medium block."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.import_models import (
    aniso_components, write_import_components,
)


def write_media(output_dir: str, nx: int, ny: int, nz: int,
                dip: float = 20.0, azimuth: float = 30.0) -> str:
    shape = (int(nz), int(ny), int(nx))
    comps, names = aniso_components(
        shape, dip=dip, azimuth=azimuth
    )
    return write_import_components(output_dir, comps, names, nx, ny, nz)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=9)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--dip", type=float, default=20.0)
    parser.add_argument("--azimuth", type=float, default=30.0)
    args = parser.parse_args(argv)
    out = write_media(args.output_dir, args.nx, args.ny, args.nz,
                      dip=args.dip, azimuth=args.azimuth)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
