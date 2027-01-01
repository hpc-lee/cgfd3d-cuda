"""Typed configuration models for the 3D simulation JSON file."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class GridConfig:
    shape: Tuple[int, int, int]
    type: str
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    spacing: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    directory: str = ""


@dataclass
class MetricConfig:
    type: str = "calculate"
    directory: str = ""


@dataclass
class TimeConfig:
    dt: Optional[float]
    steps: Optional[int]
    duration: Optional[float]
    start: float = 0.0
    check_stability: bool = True


@dataclass
class BoundarySideConfig:
    type: str = "none"
    number_of_layers: int = 0
    alpha_max: float = 0.0
    beta_max: float = 0.0
    ref_vel: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pml": int(self.type == "cfspml"),
            "ablexp": int(self.type == "ablexp"),
            "free_surf": int(self.type == "free"),
            "num_layers": self.number_of_layers,
            "alpha_max": self.alpha_max,
            "beta_max": self.beta_max,
            "ref_vel": self.ref_vel,
        }


@dataclass
class BoundaryConfig:
    x_left: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    x_right: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    y_front: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    y_back: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    z_bottom: BoundarySideConfig = field(default_factory=BoundarySideConfig)
    z_top: BoundarySideConfig = field(default_factory=BoundarySideConfig)

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {
            side: getattr(self, side).to_dict()
            for side in (
                "x_left", "x_right", "y_front", "y_back",
                "z_bottom", "z_top",
            )
        }


@dataclass
class ViscoelasticConfig:
    type: str
    kind: int
    Qs_freq: float = 0.0
    number_of_maxwell: int = 0
    reference_frequency: float = 0.0
    min_frequency: float = 0.0
    max_frequency: float = 0.0


@dataclass
class MediumConfig:
    type: str
    kind: int
    input: str
    directory: str = ""
    grid_file: str = ""
    layer_file: str = ""
    equivalent_method: str = "loc"
    homogeneous: Dict[str, float] = field(default_factory=dict)
    viscoelastic: Optional[ViscoelasticConfig] = None


@dataclass
class ReceiverLineConfig:
    name: str
    start: Tuple[int, int, int]
    increment: Tuple[int, int, int]
    count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "start_i": self.start[0],
            "start_j": self.start[1],
            "start_k": self.start[2],
            "inc_i": self.increment[0],
            "inc_j": self.increment[1],
            "inc_k": self.increment[2],
            "count": self.count,
        }


@dataclass
class SnapshotConfig:
    name: str
    start: Tuple[int, int, int]
    count: Tuple[int, int, int]
    increment: Tuple[int, int, int]
    time_start: int = 0
    time_increment: int = 1
    save_velocity: bool = False
    save_stress: bool = False
    save_strain: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "start_i": self.start[0],
            "start_j": self.start[1],
            "start_k": self.start[2],
            "count_i": self.count[0],
            "count_j": self.count[1],
            "count_k": self.count[2],
            "inc_i": self.increment[0],
            "inc_j": self.increment[1],
            "inc_k": self.increment[2],
            "time_start": self.time_start,
            "time_incre": self.time_increment,
            "save_velocity": int(self.save_velocity),
            "save_stress": int(self.save_stress),
            "save_strain": int(self.save_strain),
        }


@dataclass
class OutputConfig:
    directory: str
    grid_directory: str
    medium_directory: str
    export_grid: bool = True
    export_metric: bool = True
    export_medium: bool = True
    chunk_steps: int = 10


@dataclass
class SourceConfig:
    evtnm: str
    in_num_source: int
    stf_given: int
    stf_length: float
    stf_dt: float
    stf_nt: int
    cmp_type: int
    is_coord: int
    sources: List[Dict[str, Any]]
    mechanism_type: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evtnm": self.evtnm,
            "in_num_source": self.in_num_source,
            "stf_given": self.stf_given,
            "stf_length": self.stf_length,
            "stf_dt": self.stf_dt,
            "stf_nt": self.stf_nt,
            "cmp_type": self.cmp_type,
            "is_coord": self.is_coord,
            "mechanism_type": self.mechanism_type,
            "sources": self.sources,
        }


@dataclass
class ParallelConfig:
    process_grid: Optional[Tuple[int, int, int]] = None
    auto_tune_steps: int = 20

    @property
    def is_auto(self) -> bool:
        return self.process_grid is None


@dataclass
class SimulationConfig:
    grid: GridConfig
    metric: MetricConfig
    time: TimeConfig
    boundaries: BoundaryConfig
    medium: MediumConfig
    source_file: str
    station_file: str
    receiver_lines: List[ReceiverLineConfig]
    snapshots: List[SnapshotConfig]
    output: OutputConfig
    parallel: Optional[ParallelConfig] = None

    def summary(self) -> str:
        dt = f"{self.time.dt:g}" if self.time.dt is not None else "auto"
        steps = str(self.time.steps) if self.time.steps is not None else "auto"
        return (
            f"medium={self.medium.type} "
            f"grid={self.grid.shape[0]}x{self.grid.shape[1]}"
            f"x{self.grid.shape[2]} "
            f"dt={dt} steps={steps}"
        )
