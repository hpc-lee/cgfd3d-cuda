"""JSON source writer and original ``.src`` exporter for 3-D sources.

The JSON schema is the one read by :mod:`cgfd3d.io.source`; positions include
the 3-D ``y`` coordinate.  :func:`json_to_src_text` converts the same source
definition into the original ASCII ``.src`` layout for reference runs.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List

FORCE_KEYS = ("x", "y", "z")
# The original 3-D reader expects mxx, myy, mzz, myz, mxz, mxy.
MOMENT_SRC_KEYS = ("xx", "yy", "zz", "yz", "xz", "xy")


def write_source_json(path: str, source: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(source, fh, indent=2)
        fh.write("\n")


def _fmt(value: float) -> str:
    return format(float(value), ".10g")


def _wavelet_line(source: Dict[str, Any]) -> str:
    wavelet = source.get("wavelet", {})
    name = str(wavelet.get("type", "ricker"))
    coefs = list(wavelet.get("coefficients", []))
    coefs = [float(v) for v in coefs] + [0.0] * max(0, 10 - len(coefs))
    return (
        " ".join([
            _fmt(source.get("tstart", 0.0)), name,
            *[_fmt(v) for v in coefs[:10]],
        ])
    )


def _mechanism_values(source: Dict[str, Any], mechanism: str) -> List[str]:
    values: List[str] = []
    if mechanism in ("force", "both"):
        force = source.get("force", {})
        values.extend(_fmt(force.get(k, 0.0)) for k in FORCE_KEYS)
    if mechanism in ("moment", "both"):
        moment = source.get("moment", {})
        values.extend(_fmt(moment.get(k, 0.0)) for k in MOMENT_SRC_KEYS)
    return values


def _sample_values(source: Dict[str, Any], mechanism: str,
                   it: int) -> List[str]:
    values: List[str] = []
    if mechanism in ("force", "both"):
        for axis in FORCE_KEYS:
            values.append(_fmt(source["samples"][f"force_{axis}"][it]))
    if mechanism in ("moment", "both"):
        for comp in MOMENT_SRC_KEYS:
            values.append(_fmt(source["samples"][f"moment_{comp}"][it]))
    return values


def json_to_src_text(raw: Dict[str, Any]) -> str:
    """Convert a source JSON dictionary to original ``.src`` ASCII text."""
    event = str(raw["event"])
    mechanism = str(raw["mechanism"])
    if mechanism not in ("force", "moment", "both"):
        raise ValueError(f"unsupported mechanism: {mechanism}")
    cmp_code = {"force": 1, "moment": 2, "both": 3}[mechanism]
    coord_code = 1 if raw.get("coordinate_type", "physical") == "physical" else 0
    stf = raw["stf"]
    stf_type = stf["type"]
    sources = list(raw["sources"])
    lines: List[str] = [event, str(len(sources))]
    if stf_type == "analytic":
        lines.append(f"0 {_fmt(stf['length'])}")
    elif stf_type == "discrete":
        lines.append(f"1 {_fmt(stf['dt'])} {int(stf['nt'])}")
    else:
        raise ValueError(f"unsupported stf type: {stf_type}")
    lines.append(f"{cmp_code} 0")
    lines.append(f"{coord_code} 0")
    for source in sources:
        lines.append(
            f"{_fmt(source['x'])} {_fmt(source['y'])} {_fmt(source['z'])}"
        )
    if stf_type == "analytic":
        for source in sources:
            lines.append(_wavelet_line(source))
            lines.append(" ".join(_mechanism_values(source, mechanism)))
    else:
        nt = int(stf["nt"])
        for source in sources:
            lines.append(_fmt(source.get("tstart", 0.0)))
            for it in range(nt):
                lines.append(
                    " ".join(_sample_values(source, mechanism, it))
                )
    return "\n".join(lines) + "\n"


def write_src_from_json(json_path: str, src_path: str) -> None:
    with open(json_path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    with open(src_path, "w", encoding="utf-8") as fh:
        fh.write(json_to_src_text(raw))


def write_src_text(path: str, raw: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json_to_src_text(raw))
