"""Parser for the 3D JSON source input file.

Positions are absolute physical coordinates or absolute grid indices.  The
schema mirrors the 2D source file with an added ``y`` coordinate and the
three additional 3D force/moment components.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import torch

from ..config.models import SourceConfig
from ..numeric import f32

_SOURCE_KEYS = ("event", "coordinate_type", "mechanism", "stf", "sources")
_MECHANISMS = ("force", "moment", "both")
_FORCE_WEIGHT_KEYS = ("x", "y", "z")
_MOMENT_WEIGHT_KEYS = ("xx", "yy", "zz", "xy", "xz", "yz")
_SAMPLE_KEYS = {
    "force": ("force_x", "force_y", "force_z"),
    "moment": (
        "moment_xx", "moment_yy", "moment_zz",
        "moment_xy", "moment_xz", "moment_yz",
    ),
    "both": (
        "force_x", "force_y", "force_z",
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
                           path: str) -> Dict[str, Any]:
    allowed = ["x", "y", "z", "tstart", "wavelet"]
    if mechanism in ("force", "both"):
        allowed.append("force")
    if mechanism in ("moment", "both"):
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
    if mechanism in ("force", "both"):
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
    if mechanism in ("moment", "both"):
        moment = _expect_dict(
            _required(data, "moment", path), f"{path}.moment"
        )
        _check_keys(moment, f"{path}.moment", _MOMENT_WEIGHT_KEYS)
        rec["mxx"] = _number(
            _required(moment, "xx", f"{path}.moment"), f"{path}.moment.xx"
        )
        rec["myy"] = _number(
            _required(moment, "yy", f"{path}.moment"), f"{path}.moment.yy"
        )
        rec["mzz"] = _number(
            _required(moment, "zz", f"{path}.moment"), f"{path}.moment.zz"
        )
        rec["mxy"] = _number(
            _required(moment, "xy", f"{path}.moment"), f"{path}.moment.xy"
        )
        rec["mxz"] = _number(
            _required(moment, "xz", f"{path}.moment"), f"{path}.moment.xz"
        )
        rec["myz"] = _number(
            _required(moment, "yz", f"{path}.moment"), f"{path}.moment.yz"
        )
    return rec


def _parse_discrete_source(data: Dict[str, Any], mechanism: str,
                           nt: int, path: str) -> Dict[str, Any]:
    allowed = ["x", "y", "z", "tstart", "samples"]
    _check_keys(data, path, allowed)
    x = _number(_required(data, "x", path), f"{path}.x")
    y = _number(_required(data, "y", path), f"{path}.y")
    z = _number(_required(data, "z", path), f"{path}.z")
    tstart = _number(data.get("tstart", 0.0), f"{path}.tstart")
    samples = _expect_dict(
        _required(data, "samples", path), f"{path}.samples"
    )
    allowed_samples = _SAMPLE_KEYS[mechanism]
    _check_keys(samples, f"{path}.samples", allowed_samples)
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
        rec[_DISCRETE_ARRAYS[sample_key]] = torch.tensor(
            values, dtype=torch.float32
        )
    return rec


def parse_source_file(path: str) -> SourceConfig:
    """Read and validate a 3D JSON source input file."""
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
            rec = _parse_analytic_source(data, mechanism, path_i)
        else:
            rec = _parse_discrete_source(data, mechanism, stf_nt, path_i)
        sources.append(rec)

    cmp_type = {"force": 1, "moment": 2, "both": 3}[mechanism]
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
    )
