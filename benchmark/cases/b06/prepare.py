#!/usr/bin/env python3
"""Generate b06 inputs: import media for acoustic/VTI/aniso/GMB/Graves."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.cases._shared import prepare_common_inputs
from preprocess.prep_medium.gen_aciso_import import write_media as ac_media
from preprocess.prep_medium.gen_elvti_import import write_media as vti_media
from preprocess.prep_medium.gen_elaniso_import import write_media as aniso_media
from preprocess.prep_medium.gen_visco_gmb_import import write_media as gmb_media
from preprocess.prep_medium.gen_visco_graves_import import (
    write_media as graves_media,
)

HERE = Path(__file__).resolve().parent
NX, NY, NZ = 10, 9, 8


def main() -> None:
    inputs = HERE / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    ac_media(str(inputs / "media_acoustic"), NX, NY, NZ)
    vti_media(str(inputs / "media_vti"), NX, NY, NZ)
    aniso_media(str(inputs / "media_aniso"), NX, NY, NZ)
    gmb_media(str(inputs / "media_gmb"), NX, NY, NZ)
    graves_media(str(inputs / "media_graves"), NX, NY, NZ)
    prepare_common_inputs(
        str(inputs), "evt_b06",
        {"x": 450.0, "y": 400.0, "z": -350.0},
        [
            {"name": "s1", "x": 550.0, "y": 400.0, "z": -350.0},
            {"name": "s2", "x": 450.0, "y": 500.0, "z": -450.0},
            {"name": "s3", "x": 350.0, "y": 400.0, "z": -250.0},
        ],
    )
    print(f"prepared b06 media inputs in {inputs}")


if __name__ == "__main__":
    main()
