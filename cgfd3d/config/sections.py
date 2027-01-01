"""Typed, validated section parsers for the JSON configuration."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..numeric import f32
from .models import (
    BoundaryConfig,
    BoundarySideConfig,
    GridConfig,
    MediumConfig,
    MetricConfig,
    OutputConfig,
    ParallelConfig,
    ReceiverLineConfig,
    SnapshotConfig,
    TimeConfig,
    ViscoelasticConfig,
)
from .schema import (
    BOUNDARY_SIDES,
    BOUNDARY_TYPES,
    EQUIVALENT_METHODS,
    GRID_TYPES,
    HOMOGENEOUS_FIELDS,
    HOMOGENEOUS_PROPERTY_KEYS,
    MEDIUM_INPUT_METHODS,
    MEDIUM_KINDS,
    METRIC_TYPES,
    VISCO_KINDS,
)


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


def _check_fields(mapping: Dict[str, Any], path: str,
                  allowed: Tuple[str, ...]) -> None:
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


def _boolean(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{path}: expected true or false, got {value!r}")
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{path}: expected a string, got {value!r}")
    if not value:
        raise ValueError(f"{path}: must be a non-empty string")
    return value


def _triple(value: Any, path: str, kind: str) -> Tuple[Any, Any, Any]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(
            f"{path}: expected a three-element list, got {value!r}"
        )
    if kind == "int":
        return (
            _integer(value[0], f"{path}[0]"),
            _integer(value[1], f"{path}[1]"),
            _integer(value[2], f"{path}[2]"),
        )
    return (
        _number(value[0], f"{path}[0]"),
        _number(value[1], f"{path}[1]"),
        _number(value[2], f"{path}[2]"),
    )


def parse_grid(section: Any) -> GridConfig:
    data = _expect_dict(section, "grid")
    shape = _triple(_required(data, "shape", "grid"), "grid.shape", "int")
    if shape[0] <= 0 or shape[1] <= 0 or shape[2] <= 0:
        raise ValueError(f"grid.shape: elements must be > 0, got {shape}")
    grid_type = _string(_required(data, "type", "grid"), "grid.type")
    if grid_type not in GRID_TYPES:
        raise ValueError(
            f"grid.type: invalid value {grid_type!r}; expected one of "
            + ", ".join(GRID_TYPES)
        )
    if grid_type == "cartesian":
        if "directory" in data:
            raise ValueError(
                "grid.directory: only valid when grid.type is 'import'"
            )
        origin = _triple(
            data.get("origin", [0.0, 0.0, 0.0]), "grid.origin", "float"
        )
        spacing = _triple(
            _required(data, "spacing", "grid"), "grid.spacing", "float"
        )
        if spacing[0] <= 0.0 or spacing[1] <= 0.0 or spacing[2] <= 0.0:
            raise ValueError(
                f"grid.spacing: elements must be > 0, got {spacing}"
            )
        return GridConfig(shape=shape, type=grid_type, origin=origin,
                          spacing=spacing)
    if "origin" in data or "spacing" in data:
        raise ValueError(
            "grid.origin/grid.spacing: only valid when grid.type is "
            "'cartesian'"
        )
    directory = _string(_required(data, "directory", "grid"), "grid.directory")
    return GridConfig(shape=shape, type=grid_type, directory=directory)


def parse_metric(section: Any) -> MetricConfig:
    data = _expect_dict(section, "metric")
    metric_type = _string(_required(data, "type", "metric"), "metric.type")
    if metric_type not in METRIC_TYPES:
        raise ValueError(
            f"metric.type: invalid value {metric_type!r}; expected one of "
            + ", ".join(METRIC_TYPES)
        )
    if metric_type == "calculate":
        if "directory" in data:
            raise ValueError(
                "metric.directory: only valid when metric.type is 'import'"
            )
        return MetricConfig(type=metric_type)
    directory = _string(
        _required(data, "directory", "metric"), "metric.directory"
    )
    return MetricConfig(type=metric_type, directory=directory)


def parse_parallel(section: Any) -> ParallelConfig:
    data = _expect_dict(section, "parallel")
    auto_tune_steps = _integer(
        data.get("auto_tune_steps", 20), "parallel.auto_tune_steps"
    )
    if auto_tune_steps <= 0:
        raise ValueError(
            "parallel.auto_tune_steps: must be > 0, got "
            f"{auto_tune_steps}"
        )
    if "process_grid" not in data:
        process_grid = None
    else:
        raw_grid = data["process_grid"]
        if isinstance(raw_grid, str):
            if raw_grid != "auto":
                raise ValueError(
                    "parallel.process_grid: expected 'auto' or a "
                    f"three-element list, got {raw_grid!r}"
                )
            process_grid = None
        else:
            process_grid = _triple(
                raw_grid, "parallel.process_grid", "int"
            )
            if (process_grid[0] <= 0 or process_grid[1] <= 0
                    or process_grid[2] <= 0):
                raise ValueError(
                    "parallel.process_grid: elements must be > 0, got "
                    f"{process_grid}"
                )
    return ParallelConfig(
        process_grid=process_grid, auto_tune_steps=auto_tune_steps
    )


def parse_time(section: Any) -> TimeConfig:
    data = _expect_dict(section, "time")
    start = _number(data.get("start", 0.0), "time.start")
    if start < 0.0:
        raise ValueError(f"time.start: must be >= 0, got {start}")
    check_stability = _boolean(
        data.get("check_stability", True), "time.check_stability"
    )

    raw_dt = data.get("dt")
    raw_steps = data.get("steps")
    raw_duration = data.get("duration")
    if raw_dt is None:
        if not check_stability:
            raise ValueError(
                "time.dt: must be positive unless check_stability is true"
            )
        if raw_steps is not None:
            raise ValueError(
                "time.steps: cannot be specified when time.dt is omitted"
            )
        if raw_duration is None:
            raise ValueError(
                "time.duration: required when time.dt is omitted"
            )
        duration = _number(raw_duration, "time.duration")
        if duration <= 0.0:
            raise ValueError(f"time.duration: must be > 0, got {duration}")
        return TimeConfig(
            dt=None, steps=None, duration=duration, start=start,
            check_stability=check_stability,
        )

    dt = _number(raw_dt, "time.dt")
    if dt <= 0.0:
        raise ValueError(
            f"time.dt: must be > 0, got {dt}; omit it to estimate from "
            "stability"
        )
    if raw_steps is not None and raw_duration is not None:
        raise ValueError("time: specify only one of steps or duration")
    if raw_steps is not None:
        steps = _integer(raw_steps, "time.steps")
        if steps < 0:
            raise ValueError(f"time.steps: must be >= 0, got {steps}")
        duration = float(f32(f32(dt) * f32(steps)))
    elif raw_duration is not None:
        duration = _number(raw_duration, "time.duration")
        if duration <= 0.0:
            raise ValueError(f"time.duration: must be > 0, got {duration}")
        q = f32(duration / dt)
        steps = int(float(q) + 0.5)
        if steps < 1:
            raise ValueError(
                "time.duration: must be at least one time step"
            )
        duration = float(f32(f32(dt) * f32(steps)))
    else:
        raise ValueError("time: steps or duration is required when dt is set")
    return TimeConfig(
        dt=dt, steps=steps, duration=duration, start=start,
        check_stability=check_stability,
    )


def _parse_boundary_side(section: Any, path: str,
                         side: str) -> BoundarySideConfig:
    data = _expect_dict(section, path)
    boundary_type = _string(_required(data, "type", path), f"{path}.type")
    if boundary_type not in BOUNDARY_TYPES:
        raise ValueError(
            f"{path}.type: invalid value {boundary_type!r}; expected one of "
            + ", ".join(BOUNDARY_TYPES)
        )
    if boundary_type == "free" and side != "z_top":
        raise ValueError(
            f"{path}.type: 'free' is only supported on boundaries.z_top"
        )
    if boundary_type in ("none", "free"):
        _check_fields(data, path, ("type",))
        return BoundarySideConfig(type=boundary_type)
    if boundary_type == "ablexp":
        _check_fields(data, path, ("type", "number_of_layers", "ref_vel"))
        layers = _integer(
            _required(data, "number_of_layers", path),
            f"{path}.number_of_layers",
        )
        if layers <= 0:
            raise ValueError(
                f"{path}.number_of_layers: must be > 0, got {layers}"
            )
        ref_vel = _number(_required(data, "ref_vel", path), f"{path}.ref_vel")
        if ref_vel <= 0.0:
            raise ValueError(f"{path}.ref_vel: must be > 0, got {ref_vel}")
        return BoundarySideConfig(
            type=boundary_type, number_of_layers=layers, ref_vel=ref_vel
        )
    _check_fields(
        data, path,
        ("type", "number_of_layers", "alpha_max", "beta_max", "ref_vel"),
    )
    layers = _integer(
        _required(data, "number_of_layers", path),
        f"{path}.number_of_layers",
    )
    if layers <= 0:
        raise ValueError(f"{path}.number_of_layers: must be > 0, got {layers}")
    alpha_max = _number(
        _required(data, "alpha_max", path), f"{path}.alpha_max"
    )
    beta_max = _number(
        _required(data, "beta_max", path), f"{path}.beta_max"
    )
    ref_vel = _number(_required(data, "ref_vel", path), f"{path}.ref_vel")
    if ref_vel <= 0.0:
        raise ValueError(f"{path}.ref_vel: must be > 0, got {ref_vel}")
    if alpha_max < 0.0:
        raise ValueError(f"{path}.alpha_max: must be >= 0, got {alpha_max}")
    if beta_max <= 0.0:
        raise ValueError(f"{path}.beta_max: must be > 0, got {beta_max}")
    return BoundarySideConfig(
        type=boundary_type,
        number_of_layers=layers,
        alpha_max=alpha_max,
        beta_max=beta_max,
        ref_vel=ref_vel,
    )


def parse_boundaries(section: Any) -> BoundaryConfig:
    data = _expect_dict(section, "boundaries")
    _check_fields(data, "boundaries", BOUNDARY_SIDES)
    sides = {}
    for side in BOUNDARY_SIDES:
        raw_side = data.get(side)
        if raw_side is None:
            sides[side] = BoundarySideConfig()
        else:
            sides[side] = _parse_boundary_side(
                raw_side, f"boundaries.{side}", side
            )
    return BoundaryConfig(**sides)


def parse_viscoelastic(section: Any) -> ViscoelasticConfig:
    data = _expect_dict(section, "medium.viscoelastic")
    visco_type = _string(
        _required(data, "type", "medium.viscoelastic"),
        "medium.viscoelastic.type",
    )
    if visco_type not in VISCO_KINDS:
        raise ValueError(
            "medium.viscoelastic.type: invalid value "
            f"{visco_type!r}; expected one of " + ", ".join(VISCO_KINDS)
        )
    qs_freq = _number(data.get("Qs_freq", 0.0), "medium.viscoelastic.Qs_freq")
    if qs_freq <= 0.0:
        raise ValueError(
            "medium.viscoelastic.Qs_freq: must be > 0, got "
            f"{qs_freq}"
        )
    if visco_type == "gmb":
        _check_fields(
            data, "medium.viscoelastic",
            (
                "type",
                "Qs_freq",
                "number_of_maxwell",
                "reference_frequency",
                "min_frequency",
                "max_frequency",
            ),
        )
        nmaxwell = _integer(
            _required(data, "number_of_maxwell", "medium.viscoelastic"),
            "medium.viscoelastic.number_of_maxwell",
        )
        if nmaxwell <= 0:
            raise ValueError(
                "medium.viscoelastic.number_of_maxwell: must be > 0, got "
                f"{nmaxwell}"
            )
        refer = _number(
            _required(data, "reference_frequency", "medium.viscoelastic"),
            "medium.viscoelastic.reference_frequency",
        )
        fmin = _number(
            _required(data, "min_frequency", "medium.viscoelastic"),
            "medium.viscoelastic.min_frequency",
        )
        fmax = _number(
            _required(data, "max_frequency", "medium.viscoelastic"),
            "medium.viscoelastic.max_frequency",
        )
        if refer <= 0.0:
            raise ValueError(
                "medium.viscoelastic.reference_frequency: must be > 0"
            )
        if fmin <= 0.0 or fmax <= 0.0:
            raise ValueError(
                "medium.viscoelastic.min_frequency/max_frequency: must be > 0"
            )
        if fmin > fmax:
            raise ValueError(
                "medium.viscoelastic.min_frequency: must be <= max_frequency"
            )
        return ViscoelasticConfig(
            type=visco_type,
            kind=VISCO_KINDS[visco_type],
            Qs_freq=qs_freq,
            number_of_maxwell=nmaxwell,
            reference_frequency=refer,
            min_frequency=fmin,
            max_frequency=fmax,
        )
    _check_fields(data, "medium.viscoelastic", ("type", "Qs_freq"))
    return ViscoelasticConfig(
        type=visco_type, kind=VISCO_KINDS[visco_type], Qs_freq=qs_freq
    )


def parse_medium(section: Any) -> MediumConfig:
    data = _expect_dict(section, "medium")
    medium_type = _string(_required(data, "type", "medium"), "medium.type")
    if medium_type not in MEDIUM_KINDS:
        raise ValueError(
            f"medium.type: invalid value {medium_type!r}; expected one of "
            + ", ".join(MEDIUM_KINDS)
        )
    input_method = _string(_required(data, "input", "medium"), "medium.input")
    if input_method not in MEDIUM_INPUT_METHODS:
        raise ValueError(
            f"medium.input: invalid value {input_method!r}; expected one of "
            + ", ".join(MEDIUM_INPUT_METHODS)
        )
    cfg = MediumConfig(
        type=medium_type,
        kind=MEDIUM_KINDS[medium_type],
        input=input_method,
    )
    if input_method == "homogeneous":
        for field in ("directory", "grid_file", "layer_file"):
            if field in data:
                raise ValueError(
                    f"medium.{field}: not valid for medium.input "
                    "'homogeneous'"
                )
        if "equivalent_method" in data:
            raise ValueError(
                "medium.equivalent_method: only valid for medium.input "
                "'grid' or 'layer'"
            )
        allowed = HOMOGENEOUS_FIELDS[medium_type]
        for name in tuple(HOMOGENEOUS_PROPERTY_KEYS) + ("Qp", "Qs"):
            if name in data and name not in allowed:
                raise ValueError(
                    f"medium.{name}: not valid for medium.type "
                    f"{medium_type!r} with medium.input 'homogeneous'"
                )
        base_fields = [name for name in allowed if name not in ("Qp", "Qs")]
        for name in base_fields:
            value = _number(
                _required(data, name, "medium"), f"medium.{name}"
            )
            if name in ("rho", "vp", "vs", "vp0", "vs0") and value <= 0.0:
                raise ValueError(
                    f"medium.{name}: must be > 0, got {value}"
                )
            cfg.homogeneous[name] = value
        for name in ("Qp", "Qs"):
            if name in data:
                value = _number(data[name], f"medium.{name}")
                if value <= 0.0:
                    raise ValueError(
                        f"medium.{name}: must be > 0, got {value}"
                    )
                cfg.homogeneous[name] = value
    elif input_method == "import":
        cfg.directory = _string(
            _required(data, "directory", "medium"), "medium.directory"
        )
        for field in ("grid_file", "layer_file"):
            if field in data:
                raise ValueError(
                    f"medium.{field}: only valid for medium.input "
                    "'grid' or 'layer'"
                )
        if "equivalent_method" in data:
            raise ValueError(
                "medium.equivalent_method: only valid for medium.input "
                "'grid' or 'layer'"
            )
    elif input_method in ("grid", "layer"):
        file_field = input_method + "_file"
        cfg_value = _string(
            _required(data, file_field, "medium"), f"medium.{file_field}"
        )
        setattr(cfg, file_field, cfg_value)
        if "directory" in data:
            raise ValueError(
                "medium.directory: only valid for medium.input 'import'"
            )
        other = "layer_file" if input_method == "grid" else "grid_file"
        if other in data:
            raise ValueError(
                f"medium.{other}: only valid for medium.input "
                f"'{'layer' if input_method == 'grid' else 'grid'}'"
            )
        method = _string(
            data.get("equivalent_method", "loc"), "medium.equivalent_method"
        )
        if method == "tti":
            raise ValueError(
                "medium.equivalent_method: 'tti' has been removed; expected "
                "one of " + ", ".join(EQUIVALENT_METHODS)
            )
        if method not in EQUIVALENT_METHODS:
            raise ValueError(
                "medium.equivalent_method: invalid value "
                f"{method!r}; expected one of " + ", ".join(EQUIVALENT_METHODS)
            )
        cfg.equivalent_method = method
    else:
        raise ValueError(
            f"medium.input: unsupported value {input_method!r}"
        )

    if input_method != "homogeneous":
        for name in HOMOGENEOUS_PROPERTY_KEYS:
            if name in data:
                raise ValueError(
                    f"medium.{name}: only valid for medium.input "
                    "'homogeneous'"
                )
    if ("Qp" in data or "Qs" in data) and medium_type != "viscoelastic_iso":
        raise ValueError(
            "medium.Qp/Qs: only valid for medium.type 'viscoelastic_iso'"
        )

    visco = data.get("viscoelastic")
    if medium_type == "viscoelastic_iso":
        if visco is None:
            raise ValueError(
                "medium.viscoelastic: required for viscoelastic_iso"
            )
        cfg.viscoelastic = parse_viscoelastic(visco)
    elif visco is not None:
        raise ValueError(
            "medium.viscoelastic: only valid for viscoelastic_iso"
        )
    if medium_type == "viscoelastic_iso" and input_method == "homogeneous":
        required_q = ("Qp", "Qs") if cfg.viscoelastic.kind == 2 else ("Qs",)
        for name in required_q:
            if name not in cfg.homogeneous:
                raise ValueError(
                    f"medium.{name}: required for viscoelastic_iso "
                    "homogeneous medium"
                )
    return cfg


def parse_source_section(section: Any) -> str:
    data = _expect_dict(section, "source")
    return _string(_required(data, "file", "source"), "source.file")


def parse_stations_section(section: Any) -> str:
    if section is None:
        return ""
    data = _expect_dict(section, "stations")
    if "file" not in data:
        raise ValueError("stations.file: required field is missing")
    return _string(data["file"], "stations.file")


def parse_receiver_lines(section: Any) -> List[ReceiverLineConfig]:
    if section is None:
        return []
    if not isinstance(section, list):
        raise ValueError("receiver_lines: expected a list")
    lines: List[ReceiverLineConfig] = []
    for idx, item in enumerate(section):
        path = f"receiver_lines[{idx}]"
        data = _expect_dict(item, path)
        _check_fields(data, path, ("name", "start", "increment", "count"))
        name = _string(_required(data, "name", path), f"{path}.name")
        start = _triple(
            _required(data, "start", path), f"{path}.start", "int"
        )
        if start[0] < 0 or start[1] < 0 or start[2] < 0:
            raise ValueError(
                f"{path}.start: indices must be >= 0, got {start}"
            )
        increment = _triple(
            _required(data, "increment", path), f"{path}.increment", "int"
        )
        count = _integer(_required(data, "count", path), f"{path}.count")
        if count < 0:
            raise ValueError(f"{path}.count: must be >= 0, got {count}")
        lines.append(
            ReceiverLineConfig(
                name=name, start=start, increment=increment, count=count
            )
        )
    return lines


def parse_snapshots(section: Any) -> List[SnapshotConfig]:
    if section is None:
        return []
    if not isinstance(section, list):
        raise ValueError("snapshots: expected a list")
    snapshots: List[SnapshotConfig] = []
    for idx, item in enumerate(section):
        path = f"snapshots[{idx}]"
        data = _expect_dict(item, path)
        _check_fields(
            data, path,
            (
                "name", "start", "count", "increment", "time_start",
                "time_increment", "save_velocity", "save_stress", "save_strain",
            ),
        )
        name = _string(_required(data, "name", path), f"{path}.name")
        start = _triple(
            _required(data, "start", path), f"{path}.start", "int"
        )
        if start[0] < 0 or start[1] < 0 or start[2] < 0:
            raise ValueError(
                f"{path}.start: indices must be >= 0, got {start}"
            )
        count = _triple(
            _required(data, "count", path), f"{path}.count", "int"
        )
        if count[0] < 0 or count[1] < 0 or count[2] < 0:
            raise ValueError(
                f"{path}.count: elements must be >= 0, got {count}"
            )
        increment = _triple(
            _required(data, "increment", path), f"{path}.increment", "int"
        )
        if increment[0] <= 0 or increment[1] <= 0 or increment[2] <= 0:
            raise ValueError(
                f"{path}.increment: elements must be > 0, got {increment}"
            )
        time_start = _integer(data.get("time_start", 0), f"{path}.time_start")
        if time_start < 0:
            raise ValueError(
                f"{path}.time_start: must be >= 0, got {time_start}"
            )
        time_increment = _integer(
            data.get("time_increment", 1), f"{path}.time_increment"
        )
        if time_increment <= 0:
            raise ValueError(
                f"{path}.time_increment: must be > 0, got {time_increment}"
            )
        save_velocity = _boolean(
            data.get("save_velocity", False), f"{path}.save_velocity"
        )
        save_stress = _boolean(
            data.get("save_stress", False), f"{path}.save_stress"
        )
        save_strain = _boolean(
            data.get("save_strain", False), f"{path}.save_strain"
        )
        if not (save_velocity or save_stress or save_strain):
            raise ValueError(
                f"{path}: at least one of save_velocity/save_stress/"
                "save_strain must be true"
            )
        snapshots.append(
            SnapshotConfig(
                name=name,
                start=start,
                count=count,
                increment=increment,
                time_start=time_start,
                time_increment=time_increment,
                save_velocity=save_velocity,
                save_stress=save_stress,
                save_strain=save_strain,
            )
        )
    return snapshots


def parse_output(section: Any) -> OutputConfig:
    data = _expect_dict(section, "output")
    directory = _string(
        _required(data, "directory", "output"), "output.directory"
    )
    grid_directory = _string(
        data.get("grid_directory", directory), "output.grid_directory"
    )
    medium_directory = _string(
        data.get("medium_directory", directory), "output.medium_directory"
    )
    chunk_steps = _integer(
        data.get("chunk_steps", 10), "output.chunk_steps"
    )
    if chunk_steps < 1:
        raise ValueError(
            f"output.chunk_steps: must be >= 1, got {chunk_steps}"
        )
    return OutputConfig(
        directory=directory,
        grid_directory=grid_directory,
        medium_directory=medium_directory,
        export_grid=_boolean(
            data.get("export_grid", True), "output.export_grid"
        ),
        export_metric=_boolean(
            data.get("export_metric", True), "output.export_metric"
        ),
        export_medium=_boolean(
            data.get("export_medium", True), "output.export_medium"
        ),
        chunk_steps=chunk_steps,
    )
