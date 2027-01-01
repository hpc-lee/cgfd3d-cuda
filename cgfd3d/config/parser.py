"""Configuration loading, validation, and typed normalization."""

from __future__ import annotations

import json
import warnings
from typing import Any, Dict, Iterable

from .models import SimulationConfig
from .schema import (
    BOUNDARY_KEYS,
    BOUNDARY_SIDE_KEYS,
    GRID_KEYS,
    MEDIUM_KEYS,
    METRIC_KEYS,
    OUTPUT_KEYS,
    PARALLEL_KEYS,
    RECEIVER_LINE_KEYS,
    SNAPSHOT_KEYS,
    SOURCE_KEYS,
    STATIONS_KEYS,
    TIME_KEYS,
    TOP_LEVEL_KEYS,
    VISCOELASTIC_KEYS,
)
from .sections import (
    parse_boundaries,
    parse_grid,
    parse_medium,
    parse_metric,
    parse_output,
    parse_parallel,
    parse_receiver_lines,
    parse_snapshots,
    parse_source_section,
    parse_stations_section,
    parse_time,
)


def _warn_unknown_keys(raw: Dict[str, Any]) -> None:
    def check_keys(obj: Any, path: str, valid: Iterable[str]) -> None:
        if not isinstance(obj, dict):
            return
        valid_set = set(valid)
        for key in obj:
            if key not in valid_set:
                warnings.warn(
                    f"Unknown configuration key '{path}.{key}'; valid keys: "
                    + ", ".join(sorted(valid_set)),
                    UserWarning,
                    stacklevel=4,
                )

    check_keys(raw, "config", TOP_LEVEL_KEYS)
    check_keys(raw.get("grid"), "config.grid", GRID_KEYS)
    check_keys(raw.get("metric"), "config.metric", METRIC_KEYS)
    check_keys(raw.get("time"), "config.time", TIME_KEYS)
    boundaries = raw.get("boundaries")
    if isinstance(boundaries, dict):
        check_keys(boundaries, "config.boundaries", BOUNDARY_KEYS)
        for side in BOUNDARY_KEYS:
            check_keys(
                boundaries.get(side),
                f"config.boundaries.{side}",
                BOUNDARY_SIDE_KEYS,
            )
    medium = raw.get("medium")
    if isinstance(medium, dict):
        check_keys(medium, "config.medium", MEDIUM_KEYS)
        check_keys(
            medium.get("viscoelastic"),
            "config.medium.viscoelastic",
            VISCOELASTIC_KEYS,
        )
    check_keys(raw.get("source"), "config.source", SOURCE_KEYS)
    check_keys(raw.get("stations"), "config.stations", STATIONS_KEYS)
    check_keys(raw.get("output"), "config.output", OUTPUT_KEYS)
    check_keys(raw.get("parallel"), "config.parallel", PARALLEL_KEYS)
    for i, item in enumerate(raw.get("receiver_lines", []) or []):
        check_keys(item, f"config.receiver_lines[{i}]", RECEIVER_LINE_KEYS)
    for i, item in enumerate(raw.get("snapshots", []) or []):
        check_keys(item, f"config.snapshots[{i}]", SNAPSHOT_KEYS)


def parse_config(raw: Dict[str, Any]) -> SimulationConfig:
    """Validate and normalize a raw JSON configuration dictionary."""
    if not isinstance(raw, dict):
        raise ValueError("config: expected a JSON object")
    _warn_unknown_keys(raw)
    required_sections = (
        "grid",
        "metric",
        "time",
        "boundaries",
        "medium",
        "source",
        "output",
    )
    for section in required_sections:
        if section not in raw:
            raise ValueError(f"config.{section}: required section is missing")

    grid = parse_grid(raw["grid"])
    metric = parse_metric(raw["metric"])
    time_cfg = parse_time(raw["time"])
    boundaries = parse_boundaries(raw["boundaries"])
    medium = parse_medium(raw["medium"])
    if medium.kind == 4 and time_cfg.dt is None:
        raise ValueError(
            "medium.type: 'elastic_aniso' requires an explicit time.dt"
        )
    source_file = parse_source_section(raw["source"])
    station_file = parse_stations_section(raw.get("stations"))
    receiver_lines = parse_receiver_lines(raw.get("receiver_lines"))
    snapshots = parse_snapshots(raw.get("snapshots"))
    output = parse_output(raw["output"])
    parallel = (
        parse_parallel(raw["parallel"]) if "parallel" in raw else None
    )

    return SimulationConfig(
        grid=grid,
        metric=metric,
        time=time_cfg,
        boundaries=boundaries,
        medium=medium,
        source_file=source_file,
        station_file=station_file,
        receiver_lines=receiver_lines,
        snapshots=snapshots,
        output=output,
        parallel=parallel,
    )


def load_config(path: str) -> SimulationConfig:
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"configuration file not found: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in configuration file {path} "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc
    except OSError as exc:
        raise OSError(
            f"cannot read configuration file {path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError(
            f"configuration file {path} must contain a JSON object"
        )
    return parse_config(raw)
