"""Configuration-driven 3-D curvilinear grid generator.

The grid is built directly by linear interpolation between a horizontal
bottom boundary ``bz1`` and a top boundary ``bz2`` (optionally with a
centre Gaussian hill).  All parameters are read from ``config.json``; the
resulting ``(nz, ny, nx)`` coordinates are written as
``coord_px0_py0_pz0.nc`` in the format read by ``cgfd3d`` when
``grid.type == "import"``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd3d.io.netcdf import write_coord_file

_DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"
_REQUIRED_FIELDS = (
    "number_of_grid_points_x",
    "number_of_grid_points_y",
    "number_of_grid_points_z",
    "dx",
    "dy",
    "dz",
    "origin_x",
    "origin_y",
    "origin_z",
    "flag_topo",
    "grid_export_dir",
)
_TOPOGY_TYPES = ("gaussian_center", "gaussian")


def _required(data: Dict[str, Any], key: str, path: str) -> Any:
    if key not in data:
        raise ValueError(f"{path}.{key}: required field is missing")
    return data[key]


def _as_int(value: Any, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path}: expected an integer, got {value!r}")
    return int(value)


def _as_float(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path}: expected a number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path}: must be finite, got {value!r}")
    return result


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Read and validate the grid generator configuration."""
    path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG
    try:
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except OSError as exc:
        raise ValueError(
            f"cannot read grid configuration {path}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in grid configuration {path}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ValueError("grid configuration must be a JSON object")
    for key in _REQUIRED_FIELDS:
        if key not in raw:
            raise ValueError(f"config.{key}: required field is missing")

    nx = _as_int(raw["number_of_grid_points_x"],
                 "config.number_of_grid_points_x")
    ny = _as_int(raw["number_of_grid_points_y"],
                 "config.number_of_grid_points_y")
    nz = _as_int(raw["number_of_grid_points_z"],
                 "config.number_of_grid_points_z")
    for name, value in (("x", nx), ("y", ny), ("z", nz)):
        if value < 2:
            raise ValueError(
                f"config.number_of_grid_points_{name}: must be >= 2, "
                f"got {value}"
            )
    dx = _as_float(raw["dx"], "config.dx")
    dy = _as_float(raw["dy"], "config.dy")
    dz = _as_float(raw["dz"], "config.dz")
    for name, value in (("dx", dx), ("dy", dy), ("dz", dz)):
        if value <= 0.0:
            raise ValueError(f"config.{name}: must be > 0, got {value}")
    origin_x = _as_float(raw["origin_x"], "config.origin_x")
    origin_y = _as_float(raw["origin_y"], "config.origin_y")
    origin_z = _as_float(raw["origin_z"], "config.origin_z")
    flag_topo = _as_int(raw["flag_topo"], "config.flag_topo")
    if flag_topo not in (0, 1):
        raise ValueError(
            f"config.flag_topo: must be 0 or 1, got {flag_topo}"
        )
    export_dir = raw["grid_export_dir"]
    if not isinstance(export_dir, str) or not export_dir.strip():
        raise ValueError(
            "config.grid_export_dir: expected a non-empty string"
        )

    topo_cfg: Optional[Dict[str, Any]] = None
    if flag_topo == 1:
        topo_raw = _required(raw, "topography", "config")
        if not isinstance(topo_raw, dict):
            raise ValueError("config.topography: expected a JSON object")
        for key in ("type", "sigma", "h"):
            if key not in topo_raw:
                raise ValueError(
                    f"config.topography.{key}: required field is missing"
                )
        topo_type = topo_raw["type"]
        if topo_type not in _TOPOGY_TYPES:
            raise ValueError(
                "config.topography.type: expected 'gaussian_center', got "
                f"{topo_type!r}"
            )
        sigma = _as_float(topo_raw["sigma"], "config.topography.sigma")
        if sigma <= 0.0:
            raise ValueError(
                f"config.topography.sigma: must be > 0, got {sigma}"
            )
        h = _as_float(topo_raw["h"], "config.topography.h")
        xc = _as_float(
            topo_raw.get("xc", origin_x + 0.5 * (nx - 1) * dx),
            "config.topography.xc",
        )
        yc = _as_float(
            topo_raw.get("yc", origin_y + 0.5 * (ny - 1) * dy),
            "config.topography.yc",
        )
        topo_cfg = {
            "type": "gaussian_center",
            "xc": xc,
            "yc": yc,
            "sigma": sigma,
            "h": h,
        }
    return {
        "number_of_grid_points_x": nx,
        "number_of_grid_points_y": ny,
        "number_of_grid_points_z": nz,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "origin_z": origin_z,
        "flag_topo": flag_topo,
        "topography": topo_cfg,
        "grid_export_dir": export_dir,
    }


def _gaussian_topography(x: float, y: float, topo: Dict[str, Any]) -> float:
    dx = x - float(topo["xc"])
    dy = y - float(topo["yc"])
    sigma = float(topo["sigma"])
    return float(topo["h"]) * math.exp(
        -(dx * dx + dy * dy) / (sigma ** 2)
    )


def build_boundaries(cfg: Optional[Dict[str, Any]] = None
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create the bottom (``bz1``) and top (``bz2``) boundary arrays.

    Both arrays have shape ``(nx, ny, 3)`` with coordinate components
    ``(x, y, z)``, matching the 3-D boundary scripts.
    """
    if cfg is None:
        cfg = load_config()
    nx = int(cfg["number_of_grid_points_x"])
    ny = int(cfg["number_of_grid_points_y"])
    nz = int(cfg["number_of_grid_points_z"])
    dx = float(cfg["dx"])
    dy = float(cfg["dy"])
    dz = float(cfg["dz"])
    origin_x = float(cfg["origin_x"])
    origin_y = float(cfg["origin_y"])
    origin_z = float(cfg["origin_z"])
    bz1 = torch.zeros((nx, ny, 3), dtype=torch.float64)
    bz2 = torch.zeros((nx, ny, 3), dtype=torch.float64)
    bottom_z = origin_z - (nz - 1) * dz
    topo = cfg.get("topography") if int(cfg["flag_topo"]) == 1 else None
    for i in range(nx):
        x = origin_x + i * dx
        for j in range(ny):
            y = origin_y + j * dy
            bz1[i, j, 0] = x
            bz1[i, j, 1] = y
            bz1[i, j, 2] = bottom_z
            bz2[i, j, 0] = x
            bz2[i, j, 1] = y
            bz2[i, j, 2] = origin_z
            if topo is not None:
                bz2[i, j, 2] = bz2[i, j, 2] + _gaussian_topography(
                    x, y, topo
                )
    return bz1, bz2


def build_grid(cfg: Optional[Dict[str, Any]] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the ``(nz, ny, nx)`` grid by linear interpolation."""
    if cfg is None:
        cfg = load_config()
    nx = int(cfg["number_of_grid_points_x"])
    ny = int(cfg["number_of_grid_points_y"])
    nz = int(cfg["number_of_grid_points_z"])
    dx = float(cfg["dx"])
    dy = float(cfg["dy"])
    bz1, bz2 = build_boundaries(cfg)
    thickness = bz2[:, :, 2] - bz1[:, :, 2]
    if bool((thickness <= 0.0).any()):
        raise ValueError("top surface elevation must be above bottom boundary")
    jac = dx * dy * thickness / float(nz - 1)
    if bool((jac <= 0.0).any()):
        raise ValueError("grid Jacobian must be positive everywhere")

    bottom2d = bz1[:, :, 2].transpose(0, 1).contiguous()
    top2d = bz2[:, :, 2].transpose(0, 1).contiguous()
    x2d = bz2[:, :, 0].transpose(0, 1).to(torch.float32).contiguous()
    y2d = bz2[:, :, 1].transpose(0, 1).to(torch.float32).contiguous()
    x = x2d.unsqueeze(0).expand(nz, ny, nx).contiguous()
    y = y2d.unsqueeze(0).expand(nz, ny, nx).contiguous()
    z = torch.empty((nz, ny, nx), dtype=torch.float32)
    for k in range(nz):
        t = float(k) / float(nz - 1)
        z64 = bottom2d + t * (top2d - bottom2d)
        z[k] = z64.to(torch.float32)
    z[0] = bottom2d.to(torch.float32)
    z[-1] = top2d.to(torch.float32)
    return x.contiguous(), y.contiguous(), z.contiguous()


def plot_grid(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, path: str,
              flag_topo: int = 1) -> None:
    """Plot two orthogonal vertical slices of the generated grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xa = torch.as_tensor(x).detach().cpu().numpy()
    ya = torch.as_tensor(y).detach().cpu().numpy()
    za = torch.as_tensor(z).detach().cpu().numpy()
    nz, ny, nx = xa.shape
    j_slice = ny // 2
    i_slice = nx // 2
    stride_i = max(1, nx // 40)
    stride_k = max(1, nz // 25)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    for i in range(0, nx, stride_i):
        ax.plot(xa[:, j_slice, i], za[:, j_slice, i], color="0.65", lw=0.4)
    for k in range(0, nz, stride_k):
        ax.plot(xa[k, j_slice, :], za[k, j_slice, :], color="0.65", lw=0.4)
    ax.set_title(f"Y = {ya[0, j_slice, 0]:g} m")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_aspect("equal", adjustable="box")
    ax = axes[1]
    for j in range(0, ny, max(1, ny // 40)):
        ax.plot(ya[:, j, i_slice], za[:, j, i_slice], color="0.65", lw=0.4)
    for k in range(0, nz, stride_k):
        ax.plot(ya[k, :, i_slice], za[k, :, i_slice], color="0.65", lw=0.4)
    ax.set_title(f"X = {xa[0, 0, i_slice]:g} m")
    ax.set_xlabel("Y (m)")
    ax.set_ylabel("Z (m)")
    ax.set_aspect("equal", adjustable="box")
    top_label = "with topography" if flag_topo else "flat top"
    fig.suptitle(f"Curvilinear grid ({nx} x {ny} x {nz}, {top_label})")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build a 3-D curvilinear grid from config.json and write "
            "coord_px0_py0_pz0.nc and grid.png."
        )
    )
    parser.add_argument(
        "--config", default=str(_DEFAULT_CONFIG),
        help="grid configuration JSON (default: config.json beside this script)",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="optional override of grid_export_dir",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    x, y, z = build_grid(cfg)
    out_dir = Path(args.output_dir) if args.output_dir else Path(
        cfg["grid_export_dir"]
    )
    nx = int(cfg["number_of_grid_points_x"])
    ny = int(cfg["number_of_grid_points_y"])
    nz = int(cfg["number_of_grid_points_z"])
    write_coord_file(str(out_dir), x, y, z, nx, ny, nz)
    out = out_dir / "coord_px0_py0_pz0.nc"
    print(f"wrote {out}: nx={nx}, ny={ny}, nz={nz}")
    plot_path = out_dir / "grid.png"
    plot_grid(x, y, z, str(plot_path), int(cfg["flag_topo"]))
    print(f"wrote {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
