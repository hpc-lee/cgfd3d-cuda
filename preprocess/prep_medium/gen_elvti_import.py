"""Generate a VTI import medium block with ``c11``, ``c13``, ``c33``, ``c55``, ``c66``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from preprocess.prep_medium.import_models import (
    vti_components, write_import_components,
)


def write_media(output_dir: str, nx: int, ny: int, nz: int,
                rho: float = 1700.0, c11: float = 27.72e9,
                c13: float = 12.05e9, c33: float = 19.8e9,
                c55: float = 5.63e9, c66: float = 7.88e9) -> str:
    shape = (int(nz), int(ny), int(nx))
    comps, names = vti_components(
        shape, rho=rho, c11=c11, c13=c13, c33=c33, c55=c55, c66=c66
    )
    return write_import_components(output_dir, comps, names, nx, ny, nz)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx", type=int, default=10)
    parser.add_argument("--ny", type=int, default=9)
    parser.add_argument("--nz", type=int, default=8)
    args = parser.parse_args(argv)
    out = write_media(args.output_dir, args.nx, args.ny, args.nz)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
