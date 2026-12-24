"""Generate an acoustic-isotropic import medium block (``media_px0_py0_pz0.nc``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.import_models import (
    acoustic_components, write_import_components,
)


def write_media(output_dir: str, nx: int, ny: int, nz: int,
                rho: float = 1600.0, vp: float = 2800.0) -> str:
    shape = (int(nz), int(ny), int(nx))
    comps, names = acoustic_components(shape, rho=rho, vp=vp)
    return write_import_components(output_dir, comps, names, nx, ny, nz)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=9)
    parser.add_argument("--nz", type=int, default=8)
    parser.add_argument("--rho", type=float, default=1600.0)
    parser.add_argument("--vp", type=float, default=2800.0)
    args = parser.parse_args(argv)
    out = write_media(args.output_dir, args.nx, args.ny, args.nz,
                      rho=args.rho, vp=args.vp)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
