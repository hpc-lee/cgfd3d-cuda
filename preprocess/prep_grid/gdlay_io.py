"""GDLay interface file I/O, grid interpolation, and plotting helpers.

GDLay interfaces are read, written, and interpolated following the
``gdlay_export.m`` / ``gdlay_import.m`` file layout.  Interfaces are ordered
from the deepest interface (index 0) to the
free surface (last index); each interface array has shape ``(ny, nx)``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from cgfd3d.io.netcdf import write_coord_file


def random_topography(nx: int, ny: int, filter_width: float = 10.0,
                      scale: float = 1.0e3, seed: int = 0) -> np.ndarray:
    """Band-limited random free surface with shape ``(ny, nx)``.

    Uses the Gaussian spectral filter of the MATLAB grid scripts.
    A fixed default seed keeps generated benchmark grids reproducible.
    """
    rng = np.random.default_rng(int(seed))
    xg, yg = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
    ix = np.minimum(xg, nx - 1 - xg)
    iy = np.minimum(yg, ny - 1 - yg)
    filt = np.exp(-0.5 * (ix.astype(np.float64) ** 2
                          + iy.astype(np.float64) ** 2)
                  / float(filter_width) ** 2)
    z = np.real(
        np.fft.ifft2(filt * np.fft.fft2(rng.standard_normal((ny, nx))))
    )
    return z * float(scale)


def build_gdlay_model(nx: int, ny: int, dx: float, dy: float,
                      x0: float, y0: float,
                      num_of_cell_per_layer: Sequence[int],
                      avg_dz_of_layer: Sequence[float],
                      smooth_length: Sequence[int],
                      free_topo: np.ndarray,
                      dz_is_equal_of_layer: Sequence[int] | None = None,
                      nghost: int = 3) -> Dict:
    """Assemble interface coordinate arrays from a free-surface topography."""
    from .smooth2 import smooth2

    cells = [int(v) for v in num_of_cell_per_layer]
    avg_dz = [float(v) for v in avg_dz_of_layer]
    if len(cells) != len(avg_dz):
        raise ValueError("cell count and average dz lists must match")
    if dz_is_equal_of_layer is None:
        dz_is_equal_of_layer = [1] * len(cells)
    nint = len(cells) + 1
    if len(smooth_length) < nint:
        raise ValueError("smooth_length needs at least num_of_interfaces entries")
    x_start = float(x0) - float(nghost) * float(dx)
    y_start = float(y0) - float(nghost) * float(dy)
    x1d = x_start + np.arange(nx, dtype=np.float64) * float(dx)
    y1d = y_start + np.arange(ny, dtype=np.float64) * float(dy)
    z_iface = np.zeros(nint, dtype=np.float64)
    for i in range(nint - 2, -1, -1):
        z_iface[i] = z_iface[i + 1] - avg_dz[i] * cells[i]
    free_topo = np.asarray(free_topo, dtype=np.float64)
    if free_topo.shape != (ny, nx):
        raise ValueError(
            f"free_topo shape {free_topo.shape} != expected {(ny, nx)}"
        )
    x3d = np.empty((nint, ny, nx), dtype=np.float64)
    y3d = np.empty((nint, ny, nx), dtype=np.float64)
    z3d = np.empty((nint, ny, nx), dtype=np.float64)
    for n in range(nint):
        x3d[n] = x1d[None, :]
        y3d[n] = y1d[:, None]
    z3d[nint - 1] = free_topo
    for i in range(nint - 1):
        topo = smooth2(free_topo, int(smooth_length[i]))
        z3d[i] = topo + z_iface[i]
    return {
        "num_of_interfaces": nint,
        "num_of_cell_per_layer": cells,
        "dz_is_equal_of_layer": [int(v) for v in dz_is_equal_of_layer],
        "nx": int(nx),
        "ny": int(ny),
        "x3d": torch.from_numpy(x3d),
        "y3d": torch.from_numpy(y3d),
        "z3d": torch.from_numpy(z3d),
    }


def gdlay_export(path: str, x3d, y3d, z3d,
                 num_of_cell_per_layer: Sequence[int],
                 dz_is_equal_of_layer: Sequence[int]) -> None:
    """Write interface coordinates to a ``.gdlay`` file.

    ``x3d``, ``y3d`` and ``z3d`` have shape ``(num_interfaces, ny, nx)``.
    """
    xa = np.asarray(x3d, dtype=np.float64)
    ya = np.asarray(y3d, dtype=np.float64)
    za = np.asarray(z3d, dtype=np.float64)
    if xa.ndim != 3 or ya.shape != xa.shape or za.shape != xa.shape:
        raise ValueError("x3d/y3d/z3d must be matching 3-D arrays")
    nint, ny, nx = xa.shape
    cells = [int(v) for v in num_of_cell_per_layer]
    equal = [int(v) for v in dz_is_equal_of_layer]
    if len(cells) != nint - 1 or len(equal) != nint - 1:
        raise ValueError(
            "cell and dz-flag lists must have num_interfaces-1 entries"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"{nint}\n")
        fh.write(" ".join(str(v) for v in cells) + "\n")
        fh.write(" ".join(str(v) for v in equal) + "\n")
        fh.write(f"{nx} {ny}\n")
        for n in range(nint):
            for j in range(ny):
                for i in range(nx):
                    fh.write(
                        f"{xa[n, j, i]:.10g} {ya[n, j, i]:.10g} "
                        f"{za[n, j, i]:.10g}\n"
                    )


def gdlay_import(path: str) -> Dict:
    """Read a ``.gdlay`` file into arrays of shape ``(nint, ny, nx)``."""
    tokens: List[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            tokens.extend(line.split())
    it = iter(tokens)
    try:
        nint = int(next(it))
        cells = [int(next(it)) for _ in range(nint - 1)]
        equal = [int(next(it)) for _ in range(nint - 1)]
        nx = int(next(it))
        ny = int(next(it))
    except StopIteration as exc:
        raise ValueError(f"truncated gdlay header in {path}") from exc
    total = nint * ny * nx
    values = np.empty((total, 3), dtype=np.float64)
    for r in range(total):
        try:
            values[r, 0] = float(next(it))
            values[r, 1] = float(next(it))
            values[r, 2] = float(next(it))
        except StopIteration as exc:
            raise ValueError(f"truncated gdlay data in {path}") from exc
    values = values.reshape(nint, ny, nx, 3)
    return {
        "num_of_interfaces": nint,
        "num_of_cell_per_layer": cells,
        "dz_is_equal_of_layer": equal,
        "nx": nx,
        "ny": ny,
        "x3d": torch.from_numpy(values[..., 0].copy()),
        "y3d": torch.from_numpy(values[..., 1].copy()),
        "z3d": torch.from_numpy(values[..., 2].copy()),
    }


def interpolate_grid_from_gdlay(gd: Dict):
    """Interpolate the full ``(nz, ny, nx)`` grid between interfaces.

    Mirrors ``plot_gdlay.m``: every layer is linearly interpolated between
    consecutive interfaces, deepest interface at row 0.
    """
    x3d = np.asarray(gd["x3d"], dtype=np.float64)
    y3d = np.asarray(gd["y3d"], dtype=np.float64)
    z3d = np.asarray(gd["z3d"], dtype=np.float64)
    cells = [int(v) for v in gd["num_of_cell_per_layer"]]
    nint, ny, nx = x3d.shape
    nz = sum(cells) + 1
    gx = np.zeros((nz, ny, nx), dtype=np.float64)
    gy = np.zeros((nz, ny, nx), dtype=np.float64)
    gz = np.zeros((nz, ny, nx), dtype=np.float64)
    k0 = 0
    for n in range(nint - 1):
        ncell = cells[n]
        k1 = k0
        k2 = k1 + ncell
        gx[k1] = x3d[n]
        gy[k1] = y3d[n]
        gz[k1] = z3d[n]
        gx[k2] = x3d[n + 1]
        gy[k2] = y3d[n + 1]
        gz[k2] = z3d[n + 1]
        for kc in range(1, ncell + 1):
            frac = float(kc) / float(ncell)
            w1 = 1.0 - frac
            k = k1 + kc
            gx[k] = x3d[n] * w1 + x3d[n + 1] * frac
            gy[k] = y3d[n] * w1 + y3d[n + 1] * frac
            gz[k] = z3d[n] * w1 + z3d[n + 1] * frac
        k0 += ncell
    return gx, gy, gz


def write_coord_from_gdlay(gd: Dict, output_dir: str):
    """Write ``coord_px0_py0_pz0.nc`` from GDLay interface definitions."""
    gx, gy, gz = interpolate_grid_from_gdlay(gd)
    nz, ny, nx = gx.shape
    x = torch.from_numpy(gx.astype(np.float32)).contiguous()
    y = torch.from_numpy(gy.astype(np.float32)).contiguous()
    z = torch.from_numpy(gz.astype(np.float32)).contiguous()
    write_coord_file(output_dir, x, y, z, nx, ny, nz)
    return x, y, z


def plot_grid(x, y, z, path: str, title: str = "Curvilinear grid") -> None:
    """Plot two orthogonal vertical slices of the generated grid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    za = np.asarray(z, dtype=np.float64)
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
    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
