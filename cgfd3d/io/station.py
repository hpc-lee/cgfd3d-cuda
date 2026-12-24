"""Station parsing, localization, and receiver/snapshot setup helpers."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from ..locate import resolve_stations
from ..numeric import f32

_STATION_FILE_KEYS = ("coordinate_type", "stations")
_STATION_KEYS = ("name", "x", "y", "z", "is_depth")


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


def _flag(value: Any, path: str) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ValueError(f"{path}: expected a boolean or 0/1 integer, got {value!r}")


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}: expected a string, got {value!r}")
    if not value:
        raise ValueError(f"{path}: must be a non-empty string")
    return value


def parse_station_file(path: str) -> List[Dict[str, Any]]:
    """Read and validate a 3D JSON station input file.

    Stations use absolute physical coordinates or absolute grid indices;
    ``is_depth`` optionally marks ``z`` as depth below the top surface (the
    same convention as :func:`cgfd3d.locate.resolve_stations`).
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"station file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in station file {path} "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc
    except OSError as exc:
        raise OSError(f"cannot read station file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"station file {path} must contain a JSON object")
    _check_keys(raw, "station_file", _STATION_FILE_KEYS)

    coordinate_type = _string(
        _required(raw, "coordinate_type", "station_file"),
        "station_file.coordinate_type",
    )
    if coordinate_type not in ("physical", "index"):
        raise ValueError(
            "station_file.coordinate_type: invalid value "
            f"{coordinate_type!r}; expected 'physical' or 'index'"
        )
    raw_stations = raw.get("stations")
    if not isinstance(raw_stations, list) or not raw_stations:
        raise ValueError("station_file.stations: expected a non-empty list")
    stations: List[Dict[str, Any]] = []
    seen_names = set()
    for idx, item in enumerate(raw_stations):
        path_i = f"station_file.stations[{idx}]"
        data = _expect_dict(item, path_i)
        _check_keys(data, path_i, _STATION_KEYS)
        name = _string(_required(data, "name", path_i), f"{path_i}.name")
        if name in seen_names:
            raise ValueError(
                f"{path_i}.name: duplicate station name {name!r}"
            )
        seen_names.add(name)
        x = _number(_required(data, "x", path_i), f"{path_i}.x")
        y = _number(_required(data, "y", path_i), f"{path_i}.y")
        z = _number(_required(data, "z", path_i), f"{path_i}.z")
        is_depth = _flag(
            data.get("is_depth", 0), f"{path_i}.is_depth"
        )
        stations.append({
            "name": name,
            "is_coord": 1 if coordinate_type == "physical" else 0,
            "x": x,
            "y": y,
            "z": z,
            "is_depth": is_depth,
        })
    return stations


def merge_station_claims(parts, stations) -> Dict[str, Any]:
    """Merge resolved station lists from MPI blocks in input order."""
    claimed: Dict[str, Dict[str, Any]] = {}
    for part in parts:
        for entry in part:
            name = entry["name"]
            if name in claimed:
                raise RuntimeError(
                    f"station {name!r} claimed by multiple processes"
                )
            claimed[name] = entry
    located = [
        claimed[st["name"]] for st in stations if st["name"] in claimed
    ]
    skipped = [
        st["name"] for st in stations if st["name"] not in claimed
    ]
    return {"stations": located, "skipped": skipped}


def claim_stations(grid, stations, local_claim=True,
                   global_shape=None) -> Dict[str, Any]:
    """Resolve stations on one block and return ordered located/skipped lists."""
    res = resolve_stations(
        grid, stations, local_claim=local_claim,
        global_shape=global_shape,
    )
    return merge_station_claims([res["stations"]], stations)


def station_stencil_indices(grid, station) -> Dict[str, Any]:
    """Return the eight trilinear interpolation stencil indices of a station.

    ``station`` is one entry from :func:`cgfd3d.locate.resolve_stations`.
    Indices are local array offsets with the three ghost layers, in the same
    order as the original ``iorecv_one_t.indx1d`` array.
    """
    i = int(station["i"]) - int(grid.gi0)
    j = int(station["j"]) - int(grid.gj0)
    k = int(station["k"]) - int(grid.gk0)
    if not (0 <= i < grid.nx - 1 and 0 <= j < grid.ny - 1
            and 0 <= k < grid.nz - 1):
        raise ValueError(
            f"station {station.get('name', '')!r} local cell "
            f"({i}, {j}, {k}) is outside the grid block"
        )
    siz_iy = grid.siz_iy
    siz_iz = grid.siz_iz
    base = i + j * siz_iy + k * siz_iz
    indx1d = [
        base,
        base + 1,
        base + siz_iy,
        base + 1 + siz_iy,
        base + siz_iz,
        base + 1 + siz_iz,
        base + siz_iy + siz_iz,
        base + 1 + siz_iy + siz_iz,
    ]
    return {
        "name": station.get("name", ""),
        "i": i,
        "j": j,
        "k": k,
        "di": float(station["di"]),
        "dj": float(station["dj"]),
        "dk": float(station["dk"]),
        "indx1d": indx1d,
    }


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _line_params(line) -> Dict[str, Any]:
    name = _get(line, "name", "")
    if isinstance(line, dict) and "start" not in line and "start_i" in line:
        start = (line["start_i"], line["start_j"], line["start_k"])
        increment = (line["inc_i"], line["inc_j"], line["inc_k"])
    else:
        start = tuple(_get(line, "start"))
        increment = tuple(_get(line, "increment"))
    count = int(_get(line, "count"))
    return {
        "name": str(name),
        "start": tuple(int(v) for v in start),
        "increment": tuple(int(v) for v in increment),
        "count": count,
    }


def localize_receiver_lines(grid, receiver_lines) -> List[Dict[str, Any]]:
    """Locate receiver-line points owned by this grid block in 3D.

    Line ``start`` and ``increment`` are 0-based global physical indices
    ``(i, j, k)``; points inside the block's physical node range are returned
    with local array indices and 1D state pointers.
    """
    gi0 = int(grid.gi0)
    gj0 = int(grid.gj0)
    gk0 = int(grid.gk0)
    gi2 = gi0 + int(grid.ni) - 1
    gj2 = gj0 + int(grid.nj) - 1
    gk2 = gk0 + int(grid.nk) - 1
    result = []
    for n, line in enumerate(receiver_lines):
        p = _line_params(line)
        (si, sj, sk) = p["start"]
        (di, dj, dk) = p["increment"]
        seqs = []
        iptrs = []
        ii = []
        jj = []
        kk = []
        xs = []
        ys = []
        zs = []
        coords = []
        for ipt in range(p["count"]):
            gi = si + ipt * di
            gj = sj + ipt * dj
            gk = sk + ipt * dk
            if not (gi0 <= gi <= gi2 and gj0 <= gj <= gj2
                    and gk0 <= gk <= gk2):
                continue
            i = gi - gi0 + int(grid.fdx_nghosts)
            j = gj - gj0 + int(grid.fdy_nghosts)
            k = gk - gk0 + int(grid.fdz_nghosts)
            iptr = i + j * int(grid.siz_iy) + k * int(grid.siz_iz)
            x = float(grid.x[k, j, i])
            y = float(grid.y[k, j, i])
            z = float(grid.z[k, j, i])
            seqs.append(ipt)
            iptrs.append(iptr)
            ii.append(i)
            jj.append(j)
            kk.append(k)
            xs.append(x)
            ys.append(y)
            zs.append(z)
            coords.append([ipt, x, y, z])
        if not seqs:
            continue
        result.append({
            "name": p["name"],
            "line_index": n,
            "count": len(seqs),
            "recv_seq": seqs,
            "recv_iptr": iptrs,
            "recv_i": ii,
            "recv_j": jj,
            "recv_k": kk,
            "recv_x": xs,
            "recv_y": ys,
            "recv_z": zs,
            "coords": coords,
        })
    return result


def receiver_line_params(grid, receiver_lines) -> List[Dict[str, Any]]:
    """Return per-line configuration dicts with local point coordinates."""
    located = {
        entry["line_index"]: entry
        for entry in localize_receiver_lines(grid, receiver_lines)
    }
    out = []
    for n, line in enumerate(receiver_lines):
        p = _line_params(line)
        entry = located.get(n)
        out.append({
            "name": p["name"],
            "start_i": p["start"][0],
            "start_j": p["start"][1],
            "start_k": p["start"][2],
            "inc_i": p["increment"][0],
            "inc_j": p["increment"][1],
            "inc_k": p["increment"][2],
            "count": p["count"],
            "coords": entry["coords"] if entry is not None else [],
        })
    return out


def _snapshot_params(snap) -> Dict[str, Any]:
    if isinstance(snap, dict):
        if "start" in snap:
            start = tuple(snap["start"])
            count = tuple(snap["count"])
            increment = tuple(snap["increment"])
        else:
            start = (
                snap.get("start_i", 0),
                snap.get("start_j", 0),
                snap.get("start_k", 0),
            )
            count = (
                snap.get("count_i", 0),
                snap.get("count_j", 0),
                snap.get("count_k", 0),
            )
            increment = (
                snap.get("inc_i", 1),
                snap.get("inc_j", 1),
                snap.get("inc_k", 1),
            )
        name = snap.get("name", "")
        time_start = snap.get("time_start", 0)
        time_increment = snap.get(
            "time_increment", snap.get("time_incre", 1)
        )
        save_velocity = snap.get("save_velocity", False)
        save_stress = snap.get("save_stress", False)
        save_strain = snap.get("save_strain", False)
    else:
        start = tuple(_get(snap, "start"))
        count = tuple(_get(snap, "count"))
        increment = tuple(_get(snap, "increment"))
        name = _get(snap, "name", "")
        time_start = _get(snap, "time_start", 0)
        time_increment = _get(snap, "time_increment", 1)
        save_velocity = _get(snap, "save_velocity", False)
        save_stress = _get(snap, "save_stress", False)
        save_strain = _get(snap, "save_strain", False)
    return {
        "name": str(name),
        "start": tuple(int(v) for v in start),
        "count": tuple(int(v) for v in count),
        "increment": tuple(int(v) for v in increment),
        "time_start": int(time_start),
        "time_increment": int(time_increment),
        "save_velocity": bool(save_velocity),
        "save_stress": bool(save_stress),
        "save_strain": bool(save_strain),
    }


def _scan_axis(start: int, count: int, increment: int,
               local_first: int, local_last: int):
    first = -1
    num = 0
    first_in_output = 0
    for n in range(count):
        g = start + n * increment
        if local_first <= g <= local_last:
            if first == -1:
                first = g
                first_in_output = n
            num += 1
        if g > local_last:
            break
    return first, num, first_in_output


def localize_snapshots(grid, snapshots) -> List[Dict[str, Any]]:
    """Intersect configured snapshot boxes with this grid block's nodes.

    Mirrors the original snapshot scan order (z, then y, then x) and returns
    only snapshots having at least one point in this block.  Local array
    indices include the three ghost layers; ``i1_to_glob`` etc. give the
    starting point inside the full configured snapshot.
    """
    gi0 = int(grid.gi0)
    gj0 = int(grid.gj0)
    gk0 = int(grid.gk0)
    gi2 = gi0 + int(grid.ni) - 1
    gj2 = gj0 + int(grid.nj) - 1
    gk2 = gk0 + int(grid.nk) - 1
    out = []
    for n, snap in enumerate(snapshots):
        p = _snapshot_params(snap)
        (si, sj, sk) = p["start"]
        (ci, cj, ck) = p["count"]
        (di, dj, dk) = p["increment"]
        gk1, ngk, k_in_nc = _scan_axis(sk, ck, dk, gk0, gk2)
        gj1, ngj, j_in_nc = _scan_axis(sj, cj, dj, gj0, gj2)
        gi1, ngi, i_in_nc = _scan_axis(si, ci, di, gi0, gi2)
        if ngi <= 0 or ngj <= 0 or ngk <= 0:
            continue
        out.append({
            "name": p["name"],
            "snapshot_index": n,
            "i1": gi1 - gi0 + int(grid.fdx_nghosts),
            "j1": gj1 - gj0 + int(grid.fdy_nghosts),
            "k1": gk1 - gk0 + int(grid.fdz_nghosts),
            "ni": ngi,
            "nj": ngj,
            "nk": ngk,
            "di": di,
            "dj": dj,
            "dk": dk,
            "it1": p["time_start"],
            "dit": p["time_increment"],
            "out_vel": int(p["save_velocity"]),
            "out_stress": int(p["save_stress"]),
            "out_strain": int(p["save_strain"]),
            "i1_to_glob": i_in_nc,
            "j1_to_glob": j_in_nc,
            "k1_to_glob": k_in_nc,
            "siz_max_wrk": ngi * ngj * ngk,
        })
    return out
