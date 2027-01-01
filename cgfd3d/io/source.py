"""Parser for the 3D JSON and NetCDF source input files.

Positions are absolute physical coordinates or absolute grid indices.  The
JSON schema mirrors the 2D source file with an added ``y`` coordinate and the
three additional 3D force/moment components.  Large discrete source sets
(rupture-dynamics point sources) can be stored in NetCDF; the variables are
ordered as source coordinates first and then the per-source discrete
time-series data, with dimension order ``(number, time)``.
"""

from __future__ import annotations

import json
import operator
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from netCDF4 import Dataset

from ..config.models import SourceConfig
from ..numeric import f32

_SOURCE_KEYS = (
    "event", "coordinate_type", "mechanism", "mechanism_type",
    "stf", "sources",
)
_MECHANISMS = ("force", "moment")
_FORCE_WEIGHT_KEYS = ("x", "y", "z")
_MOMENT_WEIGHT_KEYS = ("xx", "yy", "zz", "xy", "xz", "yz")
_ANGLE_WEIGHT_KEYS = ("strike", "dip", "rake", "mu", "D", "A")
_SAMPLE_KEYS = {
    "force": ("force_x", "force_y", "force_z"),
    "moment": (
        "moment_xx", "moment_yy", "moment_zz",
        "moment_xy", "moment_xz", "moment_yz",
    ),
}
_DISCRETE_ARRAYS = {
    "force_x": "f1",
    "force_y": "f2",
    "force_z": "f3",
    "moment_xx": "m11",
    "moment_yy": "m22",
    "moment_zz": "m33",
    "moment_xy": "m12",
    "moment_xz": "m13",
    "moment_yz": "m23",
}
_INTERNAL_SAMPLE_KEYS = (
    "f1", "f2", "f3",
    "m11", "m22", "m33", "m12", "m13", "m23",
)
_ANGLE_SAMPLE_KEYS = ("strike", "dip", "rake", "mu", "D", "A")
_ALL_SAMPLE_KEYS = _INTERNAL_SAMPLE_KEYS + _ANGLE_SAMPLE_KEYS
_FORCE_KEYS = ("f1", "f2", "f3")
_MOMENT_KEYS = ("m11", "m22", "m33", "m12", "m13", "m23")
_ANGLE_ALIASES = {
    "strike": ("strike", "strike_avg"),
    "dip": ("dip", "dip_avg"),
    "rake": ("rake", "rake_avg"),
    "mu": ("mu", "miu", "shear_modulus"),
    "D": ("d", "slip_rate", "slip", "v", "v_avg", "d_avg"),
    "A": ("a", "area", "a_avg"),
}


def _expect_dict(value: Any, path: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(
            f"{path}: expected an object, got {type(value).__name__}"
        )
    return value


def _required(mapping: Dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{path}.{key}: required field is missing")
    return mapping[key]


def _check_keys(mapping: Dict[str, Any], path: str, allowed) -> None:
    for key in mapping:
        if key not in allowed:
            raise ValueError(
                f"{path}.{key}: unsupported field; allowed fields: "
                + ", ".join(allowed)
            )


def _number(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected a number, got {value!r}")
    return float(f32(value))


def _integer(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path}: expected an integer, got {value!r}")
    return int(value)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}: expected a string, got {value!r}")
    if not value:
        raise ValueError(f"{path}: must be a non-empty string")
    return value


def _parse_mechanism_type_value(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError(
            f"source.mechanism_type: expected 0 or 1, got {value!r}"
        )
    if isinstance(value, int):
        if value not in (0, 1):
            raise ValueError(
                f"source.mechanism_type: expected 0 or 1, got {value}"
            )
        return int(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in ("0", "tensor", "moment_tensor", "mij"):
            return 0
        if key in ("1", "angle", "angle_mu_da", "mu_da",
                   "strike_dip_rake"):
            return 1
    raise ValueError(
        f"source.mechanism_type: expected 0/moment_tensor or "
        f"1/angle_mu_da, got {value!r}"
    )


def _number_list(value: Any, path: str) -> List[float]:
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a list of numbers")
    return [_number(v, f"{path}[{i}]") for i, v in enumerate(value)]


def _zero_arrays(size: int = 0) -> Dict[str, torch.Tensor]:
    return {
        name: torch.zeros(size, dtype=torch.float32)
        for name in (
            "f1", "f2", "f3",
            "m11", "m22", "m33", "m12", "m13", "m23",
        )
    }


def _parse_analytic_source(data: Dict[str, Any], mechanism: str,
                           path: str, mechanism_type: int = 0) -> Dict[str, Any]:
    allowed = ["x", "y", "z", "tstart", "wavelet"]
    if mechanism == "force":
        allowed.append("force")
    if mechanism == "moment":
        allowed.append("moment")
    _check_keys(data, path, allowed)

    x = _number(_required(data, "x", path), f"{path}.x")
    y = _number(_required(data, "y", path), f"{path}.y")
    z = _number(_required(data, "z", path), f"{path}.z")
    tstart = _number(data.get("tstart", 0.0), f"{path}.tstart")

    wavelet = _expect_dict(
        _required(data, "wavelet", path), f"{path}.wavelet"
    )
    _check_keys(wavelet, f"{path}.wavelet", ("type", "coefficients"))
    wavelet_name = _string(
        _required(wavelet, "type", f"{path}.wavelet"),
        f"{path}.wavelet.type",
    )
    coefs = _number_list(
        wavelet.get("coefficients", []), f"{path}.wavelet.coefficients"
    )
    if len(coefs) > 10:
        raise ValueError(
            f"{path}.wavelet.coefficients: expected at most 10 values, "
            f"got {len(coefs)}"
        )
    coefs.extend([0.0] * (10 - len(coefs)))

    rec: Dict[str, Any] = {
        "x": x,
        "y": y,
        "z": z,
        "tstart": tstart,
        "wavelet_name": wavelet_name,
        "coefs": coefs,
        "fx": 0.0,
        "fy": 0.0,
        "fz": 0.0,
        "mxx": 0.0,
        "myy": 0.0,
        "mzz": 0.0,
        "mxy": 0.0,
        "mxz": 0.0,
        "myz": 0.0,
    }
    rec.update(_zero_arrays())
    if mechanism == "force":
        force = _expect_dict(
            _required(data, "force", path), f"{path}.force"
        )
        _check_keys(force, f"{path}.force", _FORCE_WEIGHT_KEYS)
        rec["fx"] = _number(
            _required(force, "x", f"{path}.force"), f"{path}.force.x"
        )
        rec["fy"] = _number(
            _required(force, "y", f"{path}.force"), f"{path}.force.y"
        )
        rec["fz"] = _number(
            _required(force, "z", f"{path}.force"), f"{path}.force.z"
        )
    if mechanism == "moment":
        moment = _expect_dict(
            _required(data, "moment", path), f"{path}.moment"
        )
        if mechanism_type == 0:
            _check_keys(moment, f"{path}.moment", _MOMENT_WEIGHT_KEYS)
            rec["mxx"] = _number(
                _required(moment, "xx", f"{path}.moment"),
                f"{path}.moment.xx",
            )
            rec["myy"] = _number(
                _required(moment, "yy", f"{path}.moment"),
                f"{path}.moment.yy",
            )
            rec["mzz"] = _number(
                _required(moment, "zz", f"{path}.moment"),
                f"{path}.moment.zz",
            )
            rec["mxy"] = _number(
                _required(moment, "xy", f"{path}.moment"),
                f"{path}.moment.xy",
            )
            rec["mxz"] = _number(
                _required(moment, "xz", f"{path}.moment"),
                f"{path}.moment.xz",
            )
            rec["myz"] = _number(
                _required(moment, "yz", f"{path}.moment"),
                f"{path}.moment.yz",
            )
        else:
            _check_keys(moment, f"{path}.moment", _ANGLE_WEIGHT_KEYS)
            for key in _ANGLE_WEIGHT_KEYS:
                rec[key] = _number(
                    _required(moment, key, f"{path}.moment"),
                    f"{path}.moment.{key}",
                )
    return rec


def _parse_discrete_source(data: Dict[str, Any], mechanism: str,
                           nt: int, path: str,
                           mechanism_type: int = 0) -> Dict[str, Any]:
    allowed = ["x", "y", "z", "tstart", "samples"]
    _check_keys(data, path, allowed)
    x = _number(_required(data, "x", path), f"{path}.x")
    y = _number(_required(data, "y", path), f"{path}.y")
    z = _number(_required(data, "z", path), f"{path}.z")
    tstart = _number(data.get("tstart", 0.0), f"{path}.tstart")
    samples = _expect_dict(
        _required(data, "samples", path), f"{path}.samples"
    )
    if mechanism_type == 0:
        allowed_samples = list(_SAMPLE_KEYS[mechanism])
    else:
        allowed_samples = []
        if mechanism == "force":
            allowed_samples.extend(("force_x", "force_y", "force_z"))
        if mechanism == "moment":
            allowed_samples.extend(_ANGLE_WEIGHT_KEYS)
    _check_keys(samples, f"{path}.samples", tuple(allowed_samples))
    rec: Dict[str, Any] = {
        "x": x,
        "y": y,
        "z": z,
        "tstart": tstart,
        "wavelet_name": "",
        "coefs": [0.0] * 10,
        "fx": 0.0,
        "fy": 0.0,
        "fz": 0.0,
        "mxx": 0.0,
        "myy": 0.0,
        "mzz": 0.0,
        "mxy": 0.0,
        "mxz": 0.0,
        "myz": 0.0,
    }
    rec.update(_zero_arrays(nt))
    for sample_key in allowed_samples:
        values = _number_list(
            _required(samples, sample_key, f"{path}.samples"),
            f"{path}.samples.{sample_key}",
        )
        if len(values) != nt:
            raise ValueError(
                f"{path}.samples.{sample_key}: expected {nt} samples, "
                f"got {len(values)}"
            )
        target_key = _DISCRETE_ARRAYS.get(sample_key, sample_key)
        rec[target_key] = torch.tensor(values, dtype=torch.float32)
    return rec


class NetCDFSourceRecords(Sequence):
    """Lazy source-record view backed by compact NetCDF arrays.

    Coordinate and sample arrays are stored as ``(number, time)`` tensors.
    Individual source dictionaries are created only when a source is accessed
    (for example, the local sources that intersect an MPI block), avoiding
    millions of per-source Python objects for large rupture source sets.
    """

    def __init__(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
                 tstart: torch.Tensor, samples: Dict[str, Optional[torch.Tensor]],
                 nt: int, mechanism_type: int):
        self._x = x
        self._y = y
        self._z = z
        self._tstart = tstart
        self._samples = samples
        self._nt = int(nt)
        self._mechanism_type = int(mechanism_type)
        self._zero = torch.zeros(self._nt, dtype=torch.float32)
        self._has_negative_mu = None

    def __len__(self) -> int:
        return int(self._x.numel())

    def coordinates(self):
        return self._x, self._y, self._z

    def tstart_value(self, idx: int) -> float:
        return float(self._tstart[idx])

    def tstart_array(self) -> torch.Tensor:
        return self._tstart

    def sample_array(self, key: str) -> Optional[torch.Tensor]:
        return self._samples.get(key)

    def has_negative_mu(self) -> bool:
        if self._has_negative_mu is None:
            arr = self._samples.get("mu")
            self._has_negative_mu = bool(
                arr is not None and bool((arr < 0.0).any())
            )
        return self._has_negative_mu

    def max_impulse(self, stf_dt: float):
        force_imp = 0.0
        moment_imp = 0.0
        for key in _FORCE_KEYS:
            arr = self._samples.get(key)
            if arr is not None and arr.numel():
                force_imp = max(
                    force_imp,
                    float(arr.abs().sum(dim=1).max().item()) * float(stf_dt),
                )
        if self._mechanism_type != 0:
            if any(self._samples.get(key) is not None
                   for key in _ANGLE_SAMPLE_KEYS):
                return None
            return force_imp, 0.0
        for key in _MOMENT_KEYS:
            arr = self._samples.get(key)
            if arr is not None and arr.numel():
                moment_imp = max(
                    moment_imp,
                    float(arr.abs().sum(dim=1).max().item()) * float(stf_dt),
                )
        return force_imp, moment_imp

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        i = operator.index(index)
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError("source index out of range")
        rec: Dict[str, Any] = {
            "x": float(self._x[i]),
            "y": float(self._y[i]),
            "z": float(self._z[i]),
            "tstart": float(self._tstart[i]),
            "wavelet_name": "",
            "coefs": [0.0] * 10,
            "fx": 0.0,
            "fy": 0.0,
            "fz": 0.0,
            "mxx": 0.0,
            "myy": 0.0,
            "mzz": 0.0,
            "mxy": 0.0,
            "mxz": 0.0,
            "myz": 0.0,
        }
        for key in _ALL_SAMPLE_KEYS:
            arr = self._samples.get(key)
            rec[key] = self._zero if arr is None else arr[i]
        return rec


def _parse_source_object(raw: Dict[str, Any]) -> SourceConfig:
    _check_keys(raw, "source", _SOURCE_KEYS)

    event = _string(_required(raw, "event", "source"), "source.event")
    coordinate_type = _string(
        _required(raw, "coordinate_type", "source"),
        "source.coordinate_type",
    )
    if coordinate_type not in ("physical", "index"):
        raise ValueError(
            "source.coordinate_type: invalid value "
            f"{coordinate_type!r}; expected 'physical' or 'index'"
        )
    mechanism = _string(
        _required(raw, "mechanism", "source"), "source.mechanism"
    )
    if mechanism not in _MECHANISMS:
        raise ValueError(
            "source.mechanism: invalid value "
            f"{mechanism!r}; expected one of " + ", ".join(_MECHANISMS)
        )
    mechanism_type = _parse_mechanism_type_value(
        raw.get("mechanism_type", 0)
    )
    stf = _expect_dict(_required(raw, "stf", "source"), "source.stf")
    stf_type = _string(
        _required(stf, "type", "source.stf"), "source.stf.type"
    )
    if stf_type == "analytic":
        _check_keys(stf, "source.stf", ("type", "length"))
        stf_length = _number(
            _required(stf, "length", "source.stf"), "source.stf.length"
        )
        if stf_length <= 0.0:
            raise ValueError(
                f"source.stf.length: must be > 0, got {stf_length}"
            )
        stf_given = 0
        stf_dt = 0.0
        stf_nt = 1
    elif stf_type == "discrete":
        _check_keys(stf, "source.stf", ("type", "dt", "nt"))
        stf_dt = _number(
            _required(stf, "dt", "source.stf"), "source.stf.dt"
        )
        if stf_dt <= 0.0:
            raise ValueError(
                f"source.stf.dt: must be > 0, got {stf_dt}"
            )
        stf_nt = _integer(
            _required(stf, "nt", "source.stf"), "source.stf.nt"
        )
        if stf_nt <= 0:
            raise ValueError(
                f"source.stf.nt: must be > 0, got {stf_nt}"
            )
        stf_given = 1
        stf_length = 0.0
    else:
        raise ValueError(
            "source.stf.type: invalid value "
            f"{stf_type!r}; expected 'analytic' or 'discrete'"
        )

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("source.sources: expected a non-empty list")
    sources = []
    for idx, item in enumerate(raw_sources):
        path_i = f"source.sources[{idx}]"
        data = _expect_dict(item, path_i)
        if stf_type == "analytic":
            rec = _parse_analytic_source(
                data, mechanism, path_i, mechanism_type
            )
        else:
            rec = _parse_discrete_source(
                data, mechanism, stf_nt, path_i, mechanism_type
            )
        sources.append(rec)

    cmp_type = {"force": 1, "moment": 2}[mechanism]
    return SourceConfig(
        evtnm=event,
        in_num_source=len(sources),
        stf_given=stf_given,
        stf_length=float(f32(stf_length)),
        stf_dt=float(f32(stf_dt)),
        stf_nt=stf_nt,
        cmp_type=cmp_type,
        is_coord=1 if coordinate_type == "physical" else 0,
        sources=sources,
        mechanism_type=mechanism_type,
    )


def _nc_attr(ds, name: str, default=None):
    if name not in ds.ncattrs():
        return default
    return ds.getncattr(name)


def _nc_attr_any(ds, names: Sequence[str], default=None):
    for name in names:
        if name in ds.ncattrs():
            return ds.getncattr(name)
    return default


def _nc_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            return b"".join(value.tolist()).decode("utf-8").rstrip("\x00")
        value = value.item()
    return str(value).strip()


def _nc_pick_var(namespace: Dict[str, str],
                 aliases: Sequence[str]) -> Optional[str]:
    for alias in aliases:
        found = namespace.get(alias.lower())
        if found is not None:
            return found
    return None


def _nc_required_vars(namespace: Dict[str, str],
                      aliases: Dict[str, Sequence[str]], label: str,
                      path: str) -> Dict[str, str]:
    found = {}
    missing = []
    for key, names in aliases.items():
        actual = _nc_pick_var(namespace, names)
        if actual is None:
            missing.append(names[0])
        else:
            found[key] = actual
    if missing:
        raise ValueError(
            f"source file {path}: missing NetCDF variable(s) for {label}: "
            + ", ".join(missing)
        )
    return found


def _nc_read_1d(ds: Dataset, var_name: str, dim_name: str, nsrc: int,
                path: str) -> torch.Tensor:
    var = ds.variables[var_name]
    if tuple(var.dimensions) != (dim_name,):
        raise ValueError(
            f"source file {path}: variable {var_name!r} has dimensions "
            f"{tuple(var.dimensions)}, expected ({dim_name!r},)"
        )
    arr = np.asarray(var[:], dtype=np.float32)
    if arr.shape != (nsrc,):
        raise ValueError(
            f"source file {path}: variable {var_name!r} shape "
            f"{arr.shape}, expected ({nsrc},)"
        )
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32)


def _nc_read_2d(ds: Dataset, var_name: str, num_dim: str, time_dim: str,
                nsrc: int, nt: int, path: str) -> torch.Tensor:
    var = ds.variables[var_name]
    dims = tuple(var.dimensions)
    arr = np.asarray(var[:], dtype=np.float32)
    if dims == (num_dim, time_dim):
        if arr.shape != (nsrc, nt):
            raise ValueError(
                f"source file {path}: variable {var_name!r} shape "
                f"{arr.shape}, expected ({nsrc}, {nt})"
            )
    elif dims == (time_dim, num_dim):
        if arr.shape != (nt, nsrc):
            raise ValueError(
                f"source file {path}: variable {var_name!r} shape "
                f"{arr.shape}, expected ({nt}, {nsrc})"
            )
        arr = arr.T
    else:
        raise ValueError(
            f"source file {path}: variable {var_name!r} has dimensions "
            f"{dims}, expected ({num_dim!r}, {time_dim!r}) or reversed"
        )
    return torch.as_tensor(
        np.ascontiguousarray(arr), dtype=torch.float32
    )


def _parse_nc_mechanism_type(ds: Dataset, path: str) -> int:
    raw = _nc_attr_any(
        ds, ("mechanism_type", "mechanism_format", "mechansim_type"), None
    )
    if raw is None:
        return -1
    if isinstance(raw, (bytes, np.ndarray)):
        raw = _nc_text(raw)
    if isinstance(raw, np.integer):
        raw = int(raw)
    try:
        return _parse_mechanism_type_value(raw)
    except ValueError as exc:
        raise ValueError(
            f"source file {path}: invalid mechanism_type {raw!r}; "
            "expected 0/moment_tensor or 1/angle_mu_da"
        ) from exc


def parse_source_netcdf(path: str) -> SourceConfig:
    """Read a discrete NetCDF source file.

    Coordinate variables appear first in the file, followed by the discrete
    samples of each source in ``(number, time)`` order.  Both the canonical
    layout and the older CGFD3D/GPU layout with ``time/number`` dimensions
    and absolute ``time`` are accepted.
    """
    path_text = str(path)
    try:
        ds = Dataset(path_text, "r")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"source file not found: {path_text}"
        ) from exc
    except OSError as exc:
        raise OSError(f"cannot read source file {path_text}: {exc}") from exc
    with ds:
        ds.set_auto_mask(False)
        suffix = Path(path_text).stem

        event_attr = _nc_attr_any(ds, ("event", "evtnm"), None)
        if event_attr is None:
            event = suffix
            if not event:
                raise ValueError(
                    f"source file {path_text}: missing global attribute "
                    "'event'"
                )
        else:
            event = _nc_text(event_attr)
            if not event:
                raise ValueError(
                    f"source file {path_text}: source.event must be "
                    "non-empty"
                )

        z_depth = _nc_attr_any(
            ds, ("z_is_depth", "flag_loc_z", "loc_3dim"), None
        )
        if z_depth is not None and int(z_depth) != 0:
            raise ValueError(
                f"source file {path_text}: depth-coordinate flag="
                f"{int(z_depth)} is not supported; convert depths with "
                "preprocessing"
            )

        coord_attr = _nc_attr_any(ds, ("coordinate_type",), None)
        legacy_coord = _nc_attr_any(
            ds, ("location_is_axis", "flag_loc", "loc_coord_type"), None
        )
        if coord_attr is None:
            if legacy_coord is None:
                raise ValueError(
                    f"source file {path_text}: missing global attribute "
                    "'coordinate_type'"
                )
            try:
                legacy_int = int(legacy_coord)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"source file {path_text}: invalid coordinate mode "
                    f"{legacy_coord!r}"
                ) from exc
            if legacy_int not in (0, 1):
                raise ValueError(
                    f"source file {path_text}: invalid coordinate mode "
                    f"{legacy_int}; expected 0 or 1"
                )
            coordinate_type = "physical" if legacy_int == 1 else "index"
        else:
            coordinate_type = _nc_text(coord_attr)
            if coordinate_type not in ("physical", "index"):
                raise ValueError(
                    f"source file {path_text}: coordinate_type="
                    f"{coordinate_type!r}; expected 'physical' or 'index'"
                )
            if legacy_coord is not None:
                legacy_int = int(legacy_coord)
                mapped = "physical" if legacy_int == 1 else "index"
                if legacy_int not in (0, 1) or mapped != coordinate_type:
                    raise ValueError(
                        f"source file {path_text}: coordinate_type="
                        f"{coordinate_type!r} conflicts with coordinate "
                        f"mode flag {legacy_int}"
                    )

        stf_type = _nc_attr(ds, "stf_type", None)
        if stf_type is None:
            stf_type = _nc_attr_any(
                ds, ("stf_is_discrete", "flag_of_stf"), None
            )
            if stf_type is not None:
                try:
                    discrete_flag = int(stf_type)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"source file {path_text}: invalid stf_type "
                        f"{stf_type!r}"
                    ) from exc
                if discrete_flag != 1:
                    raise ValueError(
                        f"source file {path_text}: NetCDF sources require "
                        "discrete STF"
                    )
        elif _nc_text(stf_type) != "discrete":
            raise ValueError(
                f"source file {path_text}: stf_type="
                f"{_nc_text(stf_type)!r}; NetCDF sources require "
                "'discrete'"
            )

        dims = ds.dimensions
        num_dim = (
            "number" if "number" in dims
            else "nsrc" if "nsrc" in dims else None
        )
        time_dim = (
            "time" if "time" in dims
            else "nt" if "nt" in dims else None
        )
        if num_dim is None or time_dim is None:
            raise ValueError(
                f"source file {path_text}: expected NetCDF dimensions "
                "'number' and 'time'"
            )
        nsrc = len(dims[num_dim])
        nt = len(dims[time_dim])
        if nsrc <= 0:
            raise ValueError(
                f"source file {path_text}: source number dimension must "
                f"be > 0, got {nsrc}"
            )
        if nt <= 0:
            raise ValueError(
                f"source file {path_text}: time dimension must be > 0, "
                f"got {nt}"
            )

        stf_nt_attr = _nc_attr(ds, "stf_nt", None)
        if stf_nt_attr is not None and int(stf_nt_attr) != nt:
            raise ValueError(
                f"source file {path_text}: stf_nt={int(stf_nt_attr)} "
                f"does not match time dimension ({nt})"
            )

        namespace = {name.lower(): name for name in ds.variables}
        var_x = _nc_pick_var(namespace, ("x", "x_coord", "xcoord"))
        var_y = _nc_pick_var(namespace, ("y", "y_coord", "ycoord"))
        var_z = _nc_pick_var(namespace, ("z", "z_coord", "zcoord"))
        if var_x is None or var_y is None or var_z is None:
            missing = [
                name for name, found in
                (("x", var_x), ("y", var_y), ("z", var_z))
                if found is None
            ]
            raise ValueError(
                f"source file {path_text}: missing NetCDF coordinate "
                "variable(s): " + ", ".join(missing)
            )
        x = _nc_read_1d(ds, var_x, num_dim, nsrc, path_text)
        y = _nc_read_1d(ds, var_y, num_dim, nsrc, path_text)
        z = _nc_read_1d(ds, var_z, num_dim, nsrc, path_text)

        time_var = _nc_pick_var(namespace, ("time",))
        time_values = None
        if time_var is not None:
            time_values = _nc_read_1d(
                ds, time_var, time_dim, nt, path_text
            )

        stf_dt_attr = _nc_attr(ds, "stf_dt", None)
        if stf_dt_attr is None:
            stf_dt_attr = _nc_attr(ds, "dt", None)
        if stf_dt_attr is not None:
            stf_dt = float(f32(float(stf_dt_attr)))
        elif time_values is not None and nt >= 2:
            stf_dt = float(time_values[1] - time_values[0])
        else:
            raise ValueError(
                f"source file {path_text}: missing stf_dt attribute "
                "and time variable"
            )
        if stf_dt <= 0.0:
            raise ValueError(
                f"source file {path_text}: stf_dt must be > 0, got "
                f"{stf_dt}"
            )

        tstart_var = _nc_pick_var(namespace, ("tstart", "t_start", "t0"))
        if tstart_var is not None:
            tstart = _nc_read_1d(ds, tstart_var, num_dim, nsrc, path_text)
        elif time_values is not None:
            tstart = torch.full(
                (nsrc,), float(time_values[0]), dtype=torch.float32
            )
        else:
            tstart = torch.zeros(nsrc, dtype=torch.float32)

        mechanism_type = _parse_nc_mechanism_type(ds, path_text)
        force_aliases = {
            "f1": ("Fx", "force_x", "f1"),
            "f2": ("Fy", "force_y", "f2"),
            "f3": ("Fz", "force_z", "f3"),
        }
        if mechanism_type == 1:
            moment_aliases = dict(_ANGLE_ALIASES)
            moment_label = "angle/muDA moment"
        else:
            moment_aliases = {
                "m11": ("Mxx_rate", "Mxx", "moment_xx", "m11"),
                "m22": ("Myy_rate", "Myy", "moment_yy", "m22"),
                "m33": ("Mzz_rate", "Mzz", "moment_zz", "m33"),
                "m12": ("Mxy_rate", "Mxy", "moment_xy", "m12"),
                "m13": ("Mxz_rate", "Mxz", "moment_xz", "m13"),
                "m23": ("Myz_rate", "Myz", "moment_yz", "m23"),
            }
            moment_label = "moment tensor"
        if mechanism_type == -1:
            tensor_hit = _nc_pick_var(
                namespace,
                ("Mxx_rate", "Mxx", "moment_xx", "m11"),
            ) is not None
            angle_hit = _nc_pick_var(
                namespace, _ANGLE_ALIASES["strike"]
            ) is not None
            mechanism_type = 1 if (angle_hit and not tensor_hit) else 0
            if mechanism_type == 1:
                moment_aliases = dict(_ANGLE_ALIASES)
                moment_label = "angle/muDA moment"

        tstart_attr = _nc_attr(ds, "tstart", None)
        if tstart_attr is not None:
            # Optional scalar default tstart for simple exports.
            has_tstart_var = tstart_var is not None
            if not has_tstart_var:
                tstart = torch.full(
                    (nsrc,), float(f32(float(tstart_attr))),
                    dtype=torch.float32,
                )

        mechanism_attr = _nc_attr(ds, "mechanism", None)
        cmp_attr = _nc_attr_any(
            ds, ("cmp_type", "cmp_fi_mij", "flag_of_cmp"), None
        )
        mechanism = None
        if mechanism_attr is not None:
            mechanism = _nc_text(mechanism_attr)
            if mechanism not in _MECHANISMS:
                raise ValueError(
                    f"source file {path_text}: invalid mechanism "
                    f"{mechanism!r}; expected one of "
                    + ", ".join(_MECHANISMS)
                )
        if cmp_attr is not None:
            try:
                cmp_code = int(cmp_attr)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"source file {path_text}: invalid cmp_type {cmp_attr!r}"
                ) from exc
            cmp_map = {1: "force", 2: "moment"}
            if cmp_code not in cmp_map:
                raise ValueError(
                    f"source file {path_text}: invalid cmp_type "
                    f"{cmp_code}; expected 1 or 2 (force and moment "
                    "sources cannot coexist)"
                )
            mapped = cmp_map[cmp_code]
            if mechanism is not None and mechanism != mapped:
                raise ValueError(
                    f"source file {path_text}: mechanism={mechanism!r} "
                    f"conflicts with cmp_type={cmp_code}"
                )
            mechanism = mapped

        force_found = {}
        moment_found = {}
        force_present = [
            _nc_pick_var(namespace, names)
            for names in force_aliases.values()
        ]
        moment_present = [
            _nc_pick_var(namespace, names)
            for names in moment_aliases.values()
        ]
        if mechanism is None:
            has_force_all = all(v is not None for v in force_present)
            has_force_any = any(v is not None for v in force_present)
            has_moment_all = all(v is not None for v in moment_present)
            has_moment_any = any(v is not None for v in moment_present)
            if has_force_any and not has_force_all:
                _nc_required_vars(
                    namespace, force_aliases, "force", path_text
                )
            if has_moment_any and not has_moment_all:
                _nc_required_vars(
                    namespace, moment_aliases, moment_label, path_text
                )
            if has_force_all and has_moment_all:
                raise ValueError(
                    f"source file {path_text}: force and moment sources "
                    "cannot coexist"
                )
            if has_force_all:
                mechanism = "force"
            elif has_moment_all:
                mechanism = "moment"
            else:
                raise ValueError(
                    f"source file {path_text}: cannot determine source "
                    "mechanism from NetCDF variables"
                )

        has_force_any = any(v is not None for v in force_present)
        has_moment_any = any(v is not None for v in moment_present)
        if mechanism == "force":
            if has_moment_any:
                raise ValueError(
                    f"source file {path_text}: force and moment sources "
                    "cannot coexist"
                )
            force_found = _nc_required_vars(
                namespace, force_aliases, "force", path_text
            )
        else:
            if has_force_any:
                raise ValueError(
                    f"source file {path_text}: force and moment sources "
                    "cannot coexist"
                )
            moment_found = _nc_required_vars(
                namespace, moment_aliases, moment_label, path_text
            )

        samples: Dict[str, Optional[torch.Tensor]] = {
            key: None for key in _ALL_SAMPLE_KEYS
        }
        for key, var_name in force_found.items():
            samples[key] = _nc_read_2d(
                ds, var_name, num_dim, time_dim, nsrc, nt, path_text
            )
        for key, var_name in moment_found.items():
            samples[key] = _nc_read_2d(
                ds, var_name, num_dim, time_dim, nsrc, nt, path_text
            )

        cmp_type = {"force": 1, "moment": 2}[mechanism]

    return SourceConfig(
        evtnm=event,
        in_num_source=nsrc,
        stf_given=1,
        stf_length=0.0,
        stf_dt=float(f32(stf_dt)),
        stf_nt=nt,
        cmp_type=cmp_type,
        is_coord=1 if coordinate_type == "physical" else 0,
        sources=NetCDFSourceRecords(
            x, y, z, tstart, samples, nt, mechanism_type
        ),
        mechanism_type=mechanism_type,
    )


def parse_source_file(path: str) -> SourceConfig:
    """Read and validate a 3D source input file (JSON or NetCDF)."""
    if str(path).lower().endswith((".nc", ".nc4", ".cdf")):
        return parse_source_netcdf(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"source file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in source file {path} "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc
    except OSError as exc:
        raise OSError(f"cannot read source file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"source file {path} must contain a JSON object")
    return _parse_source_object(raw)
