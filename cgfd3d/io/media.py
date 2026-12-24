"""3D medium file parsers and NetCDF media helpers.

This module reads the original 3D layered/grid medium text formats
(``.md3lay`` and ``.md3grd``), defines the component naming used by the
original 3D program, and reads/writes the ``media_px*_py*_pz*.nc`` files
used by the ``import`` medium method.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List

import torch
from netCDF4 import Dataset

from ..numeric import f32
from .text import iter_media_tokens

MEDIA_TYPE_CODES = {
    "one_component": 0,
    "acoustic_isotropic": 10,
    "elastic_isotropic": 21,
    "elastic_vti_prem": 22,
    "elastic_vti_thomsen": 23,
    "elastic_vti_cij": 24,
    "elastic_tti_thomsen": 25,
    "elastic_tti_bond": 26,
    "elastic_aniso_cij": 27,
}

ONE_COMPONENT = 0
ACOUSTIC_ISOTROPIC = 10
ELASTIC_ISOTROPIC = 21
ELASTIC_VTI_PREM = 22
ELASTIC_VTI_THOMSEN = 23
ELASTIC_VTI_CIJ = 24
ELASTIC_TTI_THOMSEN = 25
ELASTIC_TTI_BOND = 26
ELASTIC_ANISO_CIJ = 27

MEDIA_FIELDS = {
    ONE_COMPONENT: ["var"],
    ACOUSTIC_ISOTROPIC: ["rho", "vp"],
    ELASTIC_ISOTROPIC: ["rho", "vp", "vs"],
    ELASTIC_VTI_PREM: ["rho", "vph", "vpv", "vsh", "vsv", "eta"],
    ELASTIC_VTI_THOMSEN: ["rho", "vp0", "vs0", "epsilon", "delta", "gamma"],
    ELASTIC_VTI_CIJ: ["rho", "c11", "c33", "c55", "c66", "c13"],
    ELASTIC_TTI_THOMSEN: [
        "rho", "vp0", "vs0", "epsilon", "delta", "gamma", "azimuth", "dip",
    ],
    ELASTIC_TTI_BOND: [
        "rho", "c11", "c33", "c55", "c66", "c13", "azimuth", "dip",
    ],
    ELASTIC_ANISO_CIJ: [
        "rho", "c11", "c12", "c13", "c14", "c15", "c16",
        "c22", "c23", "c24", "c25", "c26",
        "c33", "c34", "c35", "c36",
        "c44", "c45", "c46",
        "c55", "c56", "c66",
    ],
}

GRID_FIELDS = {
    mt: ["elevation"] + names for mt, names in MEDIA_FIELDS.items()
}

# Component variable names in the order used by md_init/md_export.
ANISO_COMPONENT_NAMES = [
    "rho",
    "c11", "c12", "c13", "c14", "c15", "c16",
    "c22", "c23", "c24", "c25", "c26",
    "c33", "c34", "c35", "c36",
    "c44", "c45", "c46",
    "c55", "c56", "c66",
]


def medium_component_names(kind: int, visco_kind: int = 0,
                           nmaxwell: int = 0) -> List[str]:
    """Return medium component variable names in original export order."""
    kind = int(kind)
    if kind == 1:
        return ["rho", "kappa"]
    if kind == 2:
        return ["rho", "lambda", "mu"]
    if kind == 3:
        return ["rho", "c11", "c13", "c33", "c55", "c66"]
    if kind == 4:
        return list(ANISO_COMPONENT_NAMES)
    if kind == 5:
        visco_kind = int(visco_kind)
        if visco_kind == 1:
            return ["rho", "lambda", "mu", "Qs"]
        if visco_kind == 2:
            names = ["rho", "lambda", "mu", "Qp", "Qs"]
            for n in range(int(nmaxwell)):
                names.append(f"Ylam{n + 1}")
                names.append(f"Ymu{n + 1}")
            return names
        raise ValueError(f"unsupported viscoelastic kind: {visco_kind}")
    raise ValueError(f"unsupported medium kind: {kind}")


def _parse_int_token(tok: str, path: str, what: str) -> int:
    if "_" in tok:
        raise ValueError(f"Error: invalid integer '{tok}' in {path} ({what})")
    try:
        return int(tok, 10)
    except ValueError as exc:
        raise ValueError(
            f"Error: invalid integer '{tok}' in {path} ({what})"
        ) from exc


def _parse_float_token(tok: str, path: str, what: str) -> float:
    if "_" in tok:
        raise ValueError(f"Error: invalid number '{tok}' in {path} ({what})")
    try:
        value = float(tok)
    except ValueError as exc:
        raise ValueError(
            f"Error: invalid number '{tok}' in {path} ({what})"
        ) from exc
    try:
        return f32(value)
    except ValueError as exc:
        raise ValueError(
            f"Error: invalid number '{tok}' in {path} ({what})"
        ) from exc


def _iter_grid_tokens(path: str):
    """Whitespace tokenizer for .md3grd files (no comment skipping).

    The original ``read_grid_file`` uses ``fscanf("%s")`` on the raw file, so
    comment lines are not skipped there (unlike the layer reader).
    """
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            for tok in line.split():
                yield tok


def _opened_tokens(path: str, skip_comments: bool):
    try:
        if skip_comments:
            return iter(iter_media_tokens(path))
        return iter(_iter_grid_tokens(path))
    except OSError as exc:
        raise ValueError(f"Error: cannot open media file: {path}") from exc


def read_grid_media_file(
    path: str,
    xmin_req: float,
    xmax_req: float,
    ymin_req: float,
    ymax_req: float,
) -> Dict[str, Any]:
    """Read and range-select a regular-grid ``.md3grd`` table.

    The selected window is ``[xmin_req, xmax_req] x [ymin_req, ymax_req]``
    and reproduces the original FP32 range arithmetic in ``read_grid_file``.
    ``fields`` contains ``elevation`` and all media properties as tensors of
    shape ``(NI, NY, NX)`` (interface/layer row, y, x).
    """
    try:
        tokens = _opened_tokens(path, skip_comments=False)
    except ValueError:
        raise

    def require(what: str) -> str:
        try:
            return next(tokens)
        except StopIteration as exc:
            raise ValueError(
                f"Error: insufficient data in {path} while reading {what}"
            ) from exc

    media_type = require("media type")
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(
            f"Error: media_type = {media_type} is not supported, "
            f"please check {path}!"
        )
    mt = MEDIA_TYPE_CODES[media_type]

    NL = _parse_int_token(require("number of layers"), path,
                          "number of layers")
    if NL < 1:
        raise ValueError("Error: No enough layers (minimum is 1)!")

    NGz: List[int] = []
    NI = 0
    for i in range(NL):
        n = _parse_int_token(require(f"number of grids in layer {i}"),
                             path, "layer row count")
        if n < 1:
            raise ValueError(
                f"Error: each layer must have at least one row ({path})"
            )
        NGz.append(n)
        NI += n

    NX = _parse_int_token(require("NX"), path, "NX")
    NY = _parse_int_token(require("NY"), path, "NY")
    MINX = _parse_float_token(require("MINX"), path, "MINX")
    MINY = _parse_float_token(require("MINY"), path, "MINY")
    DX = _parse_float_token(require("DX"), path, "DX")
    DY = _parse_float_token(require("DY"), path, "DY")
    if NX < 2 or NY < 2:
        raise ValueError(
            "Error: No enough point (NX >= 2, NY >= 2)! "
            f"please check {path}!"
        )
    if DX <= 0.0 or DY <= 0.0:
        raise ValueError(
            f"Error: grid media DX/DY must be > 0!, please check {path}!"
        )

    xmin_req = f32(float(xmin_req))
    xmax_req = f32(float(xmax_req))
    ymin_req = f32(float(ymin_req))
    ymax_req = f32(float(ymax_req))

    def _ratio(value, origin, step):
        diff = f32(float(value) - float(origin))
        return f32(diff / float(step))

    ix0 = int(_ratio(xmin_req, MINX, DX))
    ix1 = int(math.ceil(float(_ratio(xmax_req, MINX, DX))))
    iy0 = int(_ratio(ymin_req, MINY, DY))
    iy1 = int(math.ceil(float(_ratio(ymax_req, MINY, DY))))
    nx = ix1 - ix0 + 1
    ny = iy1 - iy0 + 1
    if (ix0 < 0 or iy0 < 0 or nx <= 0 or ny <= 0
            or ix1 >= NX or iy1 >= NY):
        raise ValueError(
            "Error: The given media range is smaller than the calculation "
            f"grid range in x-direction or y-direction!, please check {path}!"
        )
    minx = f32(f32(float(f32(f32(float(ix0)) * DX))) + MINX)
    miny = f32(f32(float(f32(f32(float(iy0)) * DY))) + MINY)

    field_names = list(GRID_FIELDS[mt])
    ncol = len(field_names)
    flat = {name: [] for name in field_names}
    for _ni in range(NI):
        for iy in range(NY):
            for ix in range(NX):
                selected = ix0 <= ix <= ix1 and iy0 <= iy <= iy1
                for c in range(ncol):
                    tok = require("grid value")
                    value = _parse_float_token(tok, path, "grid value")
                    if selected:
                        flat[field_names[c]].append(value)

    fields = {
        name: torch.tensor(flat[name], dtype=torch.float32).reshape(
            NI, ny, nx
        )
        for name in field_names
    }

    if NL >= 2:
        elev = fields["elevation"]
        ipoint = 0
        for i in range(NL - 1):
            ipoint += NGz[i]
            top = elev[ipoint - 1]
            bot = elev[ipoint]
            if not bool(torch.equal(top, bot)):
                raise ValueError(
                    "Error: The last elevations of #"
                    f"{i} layer should equal to the first elevations of #"
                    f"{i + 1} layer!, please check {path}!"
                )

    return {
        "media_type": media_type,
        "media_type_code": int(mt),
        "NL": int(NL),
        "NGz": [int(v) for v in NGz],
        "NI": int(NI),
        "NX": int(nx),
        "NY": int(ny),
        "COL0": int(ix0),
        "ROW0": int(iy0),
        "MINX": float(minx),
        "MINY": float(miny),
        "DX": float(DX),
        "DY": float(DY),
        "fields": fields,
    }


def read_layer_media_file(path: str) -> Dict[str, Any]:
    """Read a layered ``.md3lay`` file into CPU torch tensors.

    The file has a single uniform interface mesh shared by all interfaces:
    ``media_type NI NX NY MINX MINY DX DY`` followed by rows of
    ``elevation`` and, for each property, base/grad/pow values.  All stored
    arrays have shape ``(NI, NY, NX)``.
    """
    tokens = _opened_tokens(path, skip_comments=True)

    def require(what: str) -> str:
        try:
            return next(tokens)
        except StopIteration as exc:
            raise ValueError(
                f"Error: insufficient data in {path} while reading {what}"
            ) from exc

    media_type = require("media type")
    if media_type not in MEDIA_TYPE_CODES:
        raise ValueError(
            f"Error: media_type={media_type} is not supported, "
            f"please check {path}!"
        )
    mt = MEDIA_TYPE_CODES[media_type]

    NI = _parse_int_token(require("number of layers"), path,
                          "number of layers")
    if NI < 1:
        raise ValueError(
            "Error: No enough interfaes (minimum is 1), please check "
            f"file {path}!"
        )
    NX = _parse_int_token(require("NX"), path, "NX")
    NY = _parse_int_token(require("NY"), path, "NY")
    MINX = _parse_float_token(require("MINX"), path, "MINX")
    MINY = _parse_float_token(require("MINY"), path, "MINY")
    DX = _parse_float_token(require("DX"), path, "DX")
    DY = _parse_float_token(require("DY"), path, "DY")
    if NX < 2 or NY < 2:
        raise ValueError(
            "Error: No enough point (NX >= 2, NY >= 2), please check "
            f"file {path}!"
        )
    if DX <= 0.0 or DY <= 0.0:
        raise ValueError(
            f"Error: layer media DX/DY must be > 0!, please check {path}!"
        )

    props = list(MEDIA_FIELDS[mt])
    row_fields = ["elevation"]
    for name in props:
        row_fields.extend([name, name + "_grad", name + "_pow"])
    ncol = len(row_fields)
    flat = {name: [] for name in row_fields}
    total = NI * NY * NX
    for _ in range(total):
        for c, name in enumerate(row_fields):
            tok = require("layer value")
            flat[name].append(_parse_float_token(tok, path, "layer value"))

    fields = {
        name: torch.tensor(flat[name], dtype=torch.float32).reshape(
            NI, NY, NX
        )
        for name in row_fields
    }
    return {
        "media_type": media_type,
        "media_type_code": int(mt),
        "NI": int(NI),
        "NX": int(NX),
        "NY": int(NY),
        "MINX": float(MINX),
        "MINY": float(MINY),
        "DX": float(DX),
        "DY": float(DY),
        "fields": fields,
    }


def media_filename(directory: str, px: int = 0, py: int = 0,
                   pz: int = 0) -> str:
    return os.path.join(
        directory, f"media_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )


def read_media_file(directory: str, names: List[str], ni: int, nj: int,
                    nk: int, px: int = 0, py: int = 0,
                    pz: int = 0) -> Dict[str, torch.Tensor]:
    """Read a NetCDF medium block (physical ``(nk, nj, ni)`` arrays)."""
    path = media_filename(directory, px, py, pz)
    out: Dict[str, torch.Tensor] = {}
    with Dataset(path, "r") as ds:
        ds.set_auto_mask(False)
        for name in names:
            if name not in ds.variables:
                raise ValueError(
                    f"missing imported medium component: {name} in {path}"
                )
            arr = torch.as_tensor(
                ds.variables[name][:], dtype=torch.float32
            ).contiguous()
            if tuple(arr.shape) != (nk, nj, ni):
                raise ValueError(
                    f"media file {path}: variable {name!r} shape "
                    f"{tuple(arr.shape)} does not match (nk, nj, ni)="
                    f"({nk}, {nj}, {ni})"
                )
            out[name] = arr
    return out


def read_media_region(directory: str, names: List[str],
                      i0: int, i1: int, j0: int, j1: int,
                      k0: int, k1: int, px: int = 0, py: int = 0,
                      pz: int = 0) -> Dict[str, torch.Tensor]:
    """Read physical ``(k, j, i)`` slices from a media block file."""
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        raise ValueError("media read region is empty")
    path = media_filename(directory, px, py, pz)
    expected = (k1 - k0, j1 - j0, i1 - i0)
    out: Dict[str, torch.Tensor] = {}
    with Dataset(path, "r") as ds:
        ds.set_auto_mask(False)
        for name in names:
            if name not in ds.variables:
                raise ValueError(
                    f"missing imported medium component: {name} in {path}"
                )
            arr = torch.as_tensor(
                ds.variables[name][k0:k1, j0:j1, i0:i1],
                dtype=torch.float32,
            ).contiguous()
            if tuple(arr.shape) != expected:
                raise ValueError(
                    f"media file {path}: region for {name!r} has shape "
                    f"{tuple(arr.shape)}, expected {expected}"
                )
            out[name] = arr
    return out


def write_media_file(directory: str, components: Dict[str, torch.Tensor],
                     ni: int, nj: int, nk: int, px: int = 0, py: int = 0,
                     pz: int = 0, global_start=(0, 0, 0),
                     names: List[str] | None = None) -> str:
    """Write a medium block in the original ``media_*.nc`` layout."""
    if not directory:
        raise ValueError("media output directory is empty")
    os.makedirs(directory, exist_ok=True)
    path = media_filename(directory, px, py, pz)
    if names is None:
        names = list(components)
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("i", ni)
        ds.createDimension("j", nj)
        ds.createDimension("k", nk)
        ds.setncattr(
            "global_index_of_first_physical_points",
            torch.tensor(global_start, dtype=torch.int32).__array__(),
        )
        ds.setncattr(
            "count_of_physical_points",
            torch.tensor([ni, nj, nk], dtype=torch.int32).__array__(),
        )
        for name in names:
            if name not in components:
                raise ValueError(f"missing medium component: {name}")
            arr = torch.as_tensor(
                components[name], dtype=torch.float32
            ).detach().cpu().contiguous()
            if arr.numel() != ni * nj * nk:
                raise ValueError(
                    f"{name}: element count {arr.numel()} does not match "
                    f"{ni * nj * nk}"
                )
            arr = arr.reshape(nk, nj, ni)
            var = ds.createVariable(name, "f4", ("k", "j", "i"))
            var[:] = arr.__array__()
    return path
