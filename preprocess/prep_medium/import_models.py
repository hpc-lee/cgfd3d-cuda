"""Build constant 3-D medium components for ``medium.input == "import"``.

The helper functions return ``(components, names)`` dictionaries matching the
NetCDF layout written to ``media_px0_py0_pz0.nc`` and read by both the Python
solver and the original 3-D program.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from cgfd3d._medium_common import bond_transform
from cgfd3d.io.media import (
    ANISO_COMPONENT_NAMES,
    medium_component_names,
    write_media_file,
)
from cgfd3d.medium import _apply_gmb, _build_code_components
from cgfd3d.numeric import f32

F32 = torch.float32


def _full(shape, value: float) -> torch.Tensor:
    return torch.full(shape, float(value), dtype=F32)


def acoustic_components(shape, rho: float = 1600.0, vp: float = 2800.0):
    rho_f = torch.tensor(f32(rho), dtype=F32)
    kappa = torch.tensor(f32(vp), dtype=F32)
    kappa = kappa * kappa * rho_f
    comps = {"rho": _full(shape, float(rho_f)),
             "kappa": _full(shape, float(kappa))}
    return comps, medium_component_names(1)


def elastic_iso_components(shape, rho: float = 1600.0, vp: float = 2800.0,
                           vs: float = 1700.0):
    rho_f = torch.tensor(f32(rho), dtype=F32)
    vs_f = torch.tensor(f32(vs), dtype=F32)
    mu = vs_f * vs_f * rho_f
    vp_f = torch.tensor(f32(vp), dtype=F32)
    lam = vp_f * vp_f * rho_f - 2.0 * mu
    comps = {
        "rho": _full(shape, float(rho_f)),
        "lambda": _full(shape, float(lam)),
        "mu": _full(shape, float(mu)),
    }
    return comps, medium_component_names(2)


def vti_components(shape, rho: float = 1700.0,
                   c11: float = 27.72e9, c13: float = 12.05e9,
                   c33: float = 19.8e9, c55: float = 5.63e9,
                   c66: float = 7.88e9):
    comps = {
        "rho": _full(shape, rho),
        "c11": _full(shape, c11),
        "c13": _full(shape, c13),
        "c33": _full(shape, c33),
        "c55": _full(shape, c55),
        "c66": _full(shape, c66),
    }
    return comps, medium_component_names(3)


def aniso_components(shape, rho: float = 1700.0,
                     c11: float = 27.72e9, c13: float = 12.05e9,
                     c33: float = 19.8e9, c55: float = 5.63e9,
                     c66: float = 7.88e9, dip: float = 20.0,
                     azimuth: float = 30.0):
    """Build a TTI medium by rotating a VTI stiffness tensor.

    The rotation uses the solver's Bond-transform helper so the written
    anisotropic stiffness matches the layered TTI implementation.
    """
    nz, ny, nx = shape
    c12 = f32(float(torch.tensor(f32(c11), dtype=F32))
              - 2.0 * float(torch.tensor(f32(c66), dtype=F32)))
    zero = _full(shape, 0.0)
    base = {
        "rho": _full(shape, rho),
        "c11": _full(shape, c11),
        "c12": _full(shape, c12),
        "c13": _full(shape, c13),
        "c14": zero, "c15": zero, "c16": zero,
        "c22": _full(shape, c11),
        "c23": _full(shape, c13),
        "c24": zero, "c25": zero, "c26": zero,
        "c33": _full(shape, c33),
        "c34": zero, "c35": zero, "c36": zero,
        "c44": _full(shape, c55),
        "c45": zero, "c46": zero,
        "c55": _full(shape, c55),
        "c56": zero,
        "c66": _full(shape, c66),
    }
    npts = nz * ny * nx
    flat = {k: v.reshape(-1) for k, v in base.items()}
    rot = bond_transform(
        flat,
        torch.full((npts,), f32(dip)),
        torch.full((npts,), f32(azimuth)),
    )
    comps = {"rho": base["rho"]}
    for name in ANISO_COMPONENT_NAMES:
        if name == "rho":
            continue
        comps[name] = rot[name].reshape(shape).contiguous()
    return comps, list(ANISO_COMPONENT_NAMES)


def visco_graves_components(shape, rho: float = 1600.0, vp: float = 2800.0,
                            vs: float = 1700.0, qs: float = 20.0):
    comps, _ = elastic_iso_components(shape, rho, vp, vs)
    comps["Qs"] = _full(shape, qs)
    return comps, medium_component_names(5, 1, 0)


def visco_gmb_components(shape, rho: float = 1600.0, vp: float = 2800.0,
                         vs: float = 1700.0, qp: float = 80.0,
                         qs: float = 40.0, nmaxwell: int = 2,
                         reference_frequency: float = 1.0,
                         min_frequency: float = 0.1,
                         max_frequency: float = 10.0):
    comps, _ = elastic_iso_components(shape, rho, vp, vs)
    comps["Qp"] = _full(shape, qp)
    comps["Qs"] = _full(shape, qs)
    comps = _apply_gmb(
        comps, int(nmaxwell), float(reference_frequency),
        float(min_frequency), float(max_frequency), shape,
    )
    names = medium_component_names(5, 2, int(nmaxwell))
    return {name: comps[name] for name in names}, names


def write_import_components(output_dir: str, components: Dict[str, torch.Tensor],
                            names, nx: int, ny: int, nz: int) -> str:
    """Write components to ``media_px0_py0_pz0.nc`` with ``(k, j, i)`` dims."""
    return write_media_file(
        output_dir, components, int(nx), int(ny), int(nz), names=list(names)
    )
