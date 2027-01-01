"""Convert 3-D depth points and validate them against a grid domain.

Each non-empty input line contains four fields::

    x y z flag

where ``flag == 1`` marks ``z`` as depth below the top surface and
``flag == 0`` means ``z`` is already an absolute physical coordinate.  Depth
points are converted with the same surface interpolation as the solver
(``cgfd3d.grid.depth_to_axis_values``), and every physical point is checked
against the grid domain (``cgfd3d.grid.coord_to_local_index``).

The tool writes depth-converted points as ``point_index x y z`` lines to
``--converted-out`` (default ``converted_points.dat``), prints them to stdout,
and writes diagnostics to ``--log-out`` (default
``prepare_physical_coordinates.log``).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional, Sequence, TextIO, Tuple

from cgfd3d import grid as grid_mod
from cgfd3d.config.sections import parse_grid
from cgfd3d.numeric import f32


def _load_json(path: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {path} (line {exc.lineno}, column {exc.colno}): "
            f"{exc.msg}"
        ) from exc


def load_grid_config(path: str):
    """Read the grid section from a simulation config or grid-only JSON."""
    raw = _load_json(path)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a JSON object")
    section = raw["grid"] if isinstance(raw.get("grid"), dict) else raw
    return parse_grid(section)


def _fmt_f32(value: float) -> str:
    return format(float(f32(value)), ".9g")


def _is_depth_flag(token: str, line_no: int) -> bool:
    if token == "1":
        return True
    if token == "0":
        return False
    raise ValueError(
        f"points line {line_no}: z-type flag must be 1 (depth) or 0 "
        f"(physical), got {token!r}"
    )


def prepare_points(grid_path: str, text: str):
    """Convert depth points and collect out-of-grid physical points.

    Returns ``(converted_lines, outside_points)`` where each outside entry is
    ``(point_index, line_no, x, y, z)``.
    """
    grid_cfg = load_grid_config(grid_path)
    grid = grid_mod.build_grid(grid_cfg)
    converted: List[str] = []
    outside: List[Tuple[int, int, float, float, float]] = []
    point_index = 0
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        point_index += 1
        tokens = line.replace(",", " ").split()
        if len(tokens) != 4:
            raise ValueError(
                f"points line {line_no}: expected 'x y z flag', got "
                f"{raw_line!r}"
            )
        try:
            x = float(tokens[0])
            y = float(tokens[1])
            zin = float(tokens[2])
        except ValueError as exc:
            raise ValueError(
                f"points line {line_no}: expected numeric x, y and z"
            ) from exc
        is_depth = _is_depth_flag(tokens[3], line_no)
        if is_depth:
            z = grid_mod.depth_to_axis_values(grid, x, y, zin)
            converted.append(
                f"{point_index} {_fmt_f32(x)} {_fmt_f32(y)} {_fmt_f32(z)}"
            )
        else:
            z = zin
        inside, _, _, _, _, _, _ = grid_mod.coord_to_local_index(
            grid, x, y, z, local_claim=False
        )
        if not inside:
            outside.append((point_index, line_no, x, y, z))
    return converted, outside


def _open_input(path: Optional[str]) -> Tuple[TextIO, bool]:
    if path is None or path == "-":
        return sys.stdin, False
    return open(path, "r", encoding="utf-8"), True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cgfd3d-prepare-physical-coordinates",
        description=(
            "Read a 3-D station/source point file with 'x y z flag' lines. "
            "Convert depth points (flag=1) to absolute physical z and check "
            "all physical points against the grid domain."
        ),
    )
    parser.add_argument(
        "--grid", required=True,
        help=(
            "JSON file containing a simulation config with a 'grid' section "
            "or a grid-only JSON object"
        ),
    )
    parser.add_argument(
        "points", nargs="?", default="-",
        help="point file with 'x y z flag' lines; '-' reads stdin",
    )
    parser.add_argument(
        "--converted-out", default="converted_points.dat",
        help="depth-converted points output (default: converted_points.dat)",
    )
    parser.add_argument(
        "--log-out", default="prepare_physical_coordinates.log",
        help="diagnostic log path (default: prepare_physical_coordinates.log)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    in_fp = None
    close_in = False
    try:
        in_fp, close_in = _open_input(args.points)
        text = in_fp.read()
        converted, outside = prepare_points(args.grid, text)
        with open(args.converted_out, "w", encoding="utf-8") as conv_fp:
            for line in converted:
                conv_fp.write(line + "\n")
        if converted:
            sys.stdout.write("\n".join(converted) + "\n")
        log_lines = [f"converted depth point: {line}" for line in converted]
        outside_log = []
        for point_index, line_no, x, y, z in outside:
            msg = (
                f"outside grid point {point_index} (line {line_no}): "
                f"({_fmt_f32(x)}, {_fmt_f32(y)}, {_fmt_f32(z)})"
            )
            log_lines.append(msg)
            outside_log.append(msg)
        log_lines.append(f"converted depth points: {len(converted)}")
        if outside:
            log_lines.append(f"outside grid points: {len(outside)}")
        with open(args.log_out, "w", encoding="utf-8") as log_fp:
            for line in log_lines:
                log_fp.write(line + "\n")
        for line in outside_log:
            print(line, file=sys.stderr)
        if outside:
            print(f"outside grid points: {len(outside)}", file=sys.stderr)
    except Exception as exc:
        print(
            f"cgfd3d-prepare-physical-coordinates: error: {exc}",
            file=sys.stderr,
        )
        return 1
    finally:
        if close_in and in_fp is not None:
            in_fp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
