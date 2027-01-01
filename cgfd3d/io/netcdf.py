"""NetCDF input/output for cgfd3d grid coordinates and metrics."""

from __future__ import annotations

import os
from typing import Any, Dict

import torch
from netCDF4 import Dataset

COORD_VAR_NAMES = ("x", "y", "z")
METRIC_VAR_NAMES = (
    "jac",
    "xi_x",
    "xi_y",
    "xi_z",
    "eta_x",
    "eta_y",
    "eta_z",
    "zeta_x",
    "zeta_y",
    "zeta_z",
)


def _ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def _read_dataset(ds: Dataset) -> None:
    # Disable masked-array output so netCDF4 hands back plain arrays that can
    # be converted immediately to torch tensors.
    ds.set_auto_mask(False)


def _to_tensor(value: Any, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(value, dtype=dtype)


def _to_netcdf_array(value: Any) -> Any:
    tensor = torch.as_tensor(value)
    tensor = tensor.detach().cpu().contiguous()
    return tensor.__array__()


def _int32_attr(values) -> Any:
    return torch.tensor(values, dtype=torch.int32).__array__()


LEGACY_COORD_FILENAME = "coord.nc"


def coord_filename(directory: str, px: int = 0, py: int = 0,
                   pz: int = 0) -> str:
    return os.path.join(
        directory, f"coord_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )


def _resolve_coord_filename(directory: str, px: int = 0, py: int = 0,
                            pz: int = 0) -> str:
    path = coord_filename(directory, px, py, pz)
    if os.path.exists(path):
        return path
    if int(px) == 0 and int(py) == 0 and int(pz) == 0:
        legacy_path = os.path.join(directory, LEGACY_COORD_FILENAME)
        if os.path.exists(legacy_path):
            return legacy_path
    return path


def metric_filename(directory: str, px: int = 0, py: int = 0,
                    pz: int = 0) -> str:
    return os.path.join(
        directory, f"metric_px{int(px)}_py{int(py)}_pz{int(pz)}.nc"
    )


def _read_variable(ds: Dataset, name: str) -> torch.Tensor:
    _read_dataset(ds)
    return _to_tensor(ds.variables[name][:]).contiguous()


def read_coord_file(directory: str, px: int = 0, py: int = 0,
                    pz: int = 0):
    """Read ``coord_px*_py*_pz*.nc`` and return (x, y, z) tensors."""
    path = _resolve_coord_filename(directory, px, py, pz)
    with Dataset(path, "r") as ds:
        x = _read_variable(ds, "x")
        y = _read_variable(ds, "y")
        z = _read_variable(ds, "z")
    if x.ndim != 3 or y.shape != x.shape or z.shape != x.shape:
        raise ValueError(
            f"coord file {path}: expected matching 3D x/y/z variables, got "
            f"{tuple(x.shape)}/{tuple(y.shape)}/{tuple(z.shape)}"
        )
    return x, y, z


def read_metric_file(directory: str, px: int = 0, py: int = 0,
                     pz: int = 0) -> Dict[str, torch.Tensor]:
    """Read ``metric_px*_py*_pz*.nc`` and return all ten metric tensors."""
    path = metric_filename(directory, px, py, pz)
    out: Dict[str, torch.Tensor] = {}
    shape = None
    with Dataset(path, "r") as ds:
        for name in METRIC_VAR_NAMES:
            arr = _read_variable(ds, name)
            if arr.ndim != 3:
                raise ValueError(
                    f"metric file {path}: variable {name!r} is not 3D"
                )
            if shape is None:
                shape = tuple(arr.shape)
            elif tuple(arr.shape) != shape:
                raise ValueError(
                    f"metric file {path}: variable {name!r} shape "
                    f"{tuple(arr.shape)} does not match {shape}"
                )
            out[name] = arr
    return out


def read_coord_region(directory: str, i0: int, i1: int, j0: int, j1: int,
                      k0: int, k1: int, px: int = 0, py: int = 0,
                      pz: int = 0):
    """Read a physical (k, j, i) coordinate window without loading the grid."""
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        raise ValueError("coordinate read region is empty")
    path = _resolve_coord_filename(directory, px, py, pz)
    expected = (k1 - k0, j1 - j0, i1 - i0)
    with Dataset(path, "r") as ds:
        _read_dataset(ds)
        x = _to_tensor(
            ds.variables["x"][k0:k1, j0:j1, i0:i1]
        ).contiguous()
        y = _to_tensor(
            ds.variables["y"][k0:k1, j0:j1, i0:i1]
        ).contiguous()
        z = _to_tensor(
            ds.variables["z"][k0:k1, j0:j1, i0:i1]
        ).contiguous()
    if x.shape != expected or y.shape != expected or z.shape != expected:
        raise ValueError(
            f"coord file {path}: region shape does not match {expected}"
        )
    return x, y, z


def read_metric_region(directory: str, names, i0: int, i1: int,
                       j0: int, j1: int, k0: int, k1: int, px: int = 0,
                       py: int = 0, pz: int = 0) -> Dict[str, torch.Tensor]:
    """Read physical metric windows without loading the full arrays."""
    if i1 <= i0 or j1 <= j0 or k1 <= k0:
        raise ValueError("metric read region is empty")
    path = metric_filename(directory, px, py, pz)
    expected = (k1 - k0, j1 - j0, i1 - i0)
    out: Dict[str, torch.Tensor] = {}
    with Dataset(path, "r") as ds:
        _read_dataset(ds)
        for name in names:
            arr = _to_tensor(
                ds.variables[name][k0:k1, j0:j1, i0:i1]
            ).contiguous()
            if arr.shape != expected:
                raise ValueError(
                    f"metric file {path}: region for {name!r} has shape "
                    f"{tuple(arr.shape)}, expected {expected}"
                )
            out[name] = arr
    return out


def _create_3d_variable(ds: Dataset, name: str):
    return ds.createVariable(name, "f4", ("k", "j", "i"))


def _check_or_reshape(value: Any, ni: int, nj: int, nk: int,
                      name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32).contiguous()
    if tensor.ndim == 3 and tuple(tensor.shape) != (nk, nj, ni):
        raise ValueError(
            f"{name}: shape {tuple(tensor.shape)} does not match "
            f"(nk, nj, ni)=({nk}, {nj}, {ni})"
        )
    if tensor.numel() != nk * nj * ni:
        raise ValueError(
            f"{name}: element count {tensor.numel()} does not match "
            f"{nk * nj * ni}"
        )
    return tensor.reshape(nk, nj, ni)


def write_coord_file(directory: str, x: torch.Tensor, y: torch.Tensor,
                     z: torch.Tensor, ni: int, nj: int, nk: int,
                     px: int = 0, py: int = 0, pz: int = 0,
                     global_start=(0, 0, 0)) -> None:
    _ensure_dir(directory)
    path = coord_filename(directory, px, py, pz)
    xv = _check_or_reshape(x, ni, nj, nk, "x")
    yv = _check_or_reshape(y, ni, nj, nk, "y")
    zv = _check_or_reshape(z, ni, nj, nk, "z")
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("i", ni)
        ds.createDimension("j", nj)
        ds.createDimension("k", nk)
        variables = {
            name: _create_3d_variable(ds, name)
            for name in COORD_VAR_NAMES
        }
        ds.setncattr(
            "global_index_of_first_physical_points",
            _int32_attr(global_start),
        )
        ds.setncattr(
            "count_of_physical_points", _int32_attr([ni, nj, nk])
        )
        variables["x"][:] = _to_netcdf_array(xv)
        variables["y"][:] = _to_netcdf_array(yv)
        variables["z"][:] = _to_netcdf_array(zv)


def write_metric_file(directory: str, metric: Dict[str, torch.Tensor],
                      ni: int, nj: int, nk: int, px: int = 0, py: int = 0,
                      pz: int = 0, global_start=(0, 0, 0)) -> None:
    _ensure_dir(directory)
    path = metric_filename(directory, px, py, pz)
    arrays = {}
    for name in METRIC_VAR_NAMES:
        if name not in metric:
            raise ValueError(f"missing metric component: {name}")
        arrays[name] = _check_or_reshape(metric[name], ni, nj, nk, name)
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("i", ni)
        ds.createDimension("j", nj)
        ds.createDimension("k", nk)
        variables = {
            name: _create_3d_variable(ds, name)
            for name in METRIC_VAR_NAMES
        }
        ds.setncattr(
            "global_index_of_first_physical_points",
            _int32_attr(global_start),
        )
        ds.setncattr(
            "count_of_physical_points", _int32_attr([ni, nj, nk])
        )
        for name in METRIC_VAR_NAMES:
            variables[name][:] = _to_netcdf_array(arrays[name])
