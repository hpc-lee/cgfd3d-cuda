"""Configuration constants, enumerations, and recognized JSON keys."""

from __future__ import annotations

GRID_TYPES = ("cartesian", "import")
METRIC_TYPES = ("calculate", "import")
BOUNDARY_SIDES = (
    "x_left",
    "x_right",
    "y_front",
    "y_back",
    "z_bottom",
    "z_top",
)
BOUNDARY_TYPES = ("none", "cfspml", "ablexp", "free")

MEDIUM_KINDS = {
    "acoustic_iso": 1,
    "elastic_iso": 2,
    "elastic_vti": 3,
    "elastic_aniso": 4,
    "viscoelastic_iso": 5,
}
MEDIUM_INPUT_METHODS = ("code", "import", "grid", "layer")
EQUIVALENT_METHODS = ("loc", "har", "ari")
VISCO_KINDS = {
    "graves": 1,
    "gmb": 2,
}

TOP_LEVEL_KEYS = (
    "grid",
    "metric",
    "time",
    "boundaries",
    "medium",
    "source",
    "stations",
    "receiver_lines",
    "snapshots",
    "output",
    "parallel",
)
GRID_KEYS = ("shape", "type", "origin", "spacing", "directory")
METRIC_KEYS = ("type", "directory")
TIME_KEYS = ("dt", "steps", "duration", "start", "check_stability")
BOUNDARY_KEYS = BOUNDARY_SIDES
BOUNDARY_SIDE_KEYS = (
    "type",
    "number_of_layers",
    "alpha_max",
    "beta_max",
    "ref_vel",
)
MEDIUM_KEYS = (
    "type",
    "input",
    "directory",
    "grid_file",
    "layer_file",
    "equivalent_method",
    "viscoelastic",
)
VISCOELASTIC_KEYS = (
    "type",
    "Qs_freq",
    "number_of_maxwell",
    "reference_frequency",
    "min_frequency",
    "max_frequency",
)
SOURCE_KEYS = ("file",)
STATIONS_KEYS = ("file",)
RECEIVER_LINE_KEYS = ("name", "start", "increment", "count")
SNAPSHOT_KEYS = (
    "name",
    "start",
    "count",
    "increment",
    "time_start",
    "time_increment",
    "save_velocity",
    "save_stress",
    "save_strain",
)
PARALLEL_KEYS = ("process_grid",)
OUTPUT_KEYS = (
    "directory",
    "grid_directory",
    "medium_directory",
    "export_grid",
    "export_metric",
    "export_medium",
    "chunk_steps",
)
