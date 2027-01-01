"""PyTorch grid generation, metric calculation, and coordinate export."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from .locate import coord_to_local_index, depth_to_axis_values  # noqa: F401
from .numeric import f32

_NGHOSTS = 3
_METRIC_NAMES = (
    "jac",
    "xi_x",
    "xi_y",
    "xi_z",
    "eta_x",
    "eta_y",
    "eta_z",
    "zeta_x",
    "zeta_y",
    "zeta_z",
)


def _symmetry_sides(v: torch.Tensor, ni: int, nj: int, nk: int,
                    physical=(True, True, True, True, True, True),
                    offset: int = _NGHOSTS) -> torch.Tensor:
    """Apply geometric symmetry on selected physical sides.

    ``physical`` is ``(x_low, x_high, y_front, y_back, z_bottom, z_top)``.
    Split MPI sides skip reflection so neighbor values are retained.  Sides
    are processed in x, y, then z order.
    """
    ni1 = nj1 = nk1 = offset
    ni2 = ni1 + ni - 1
    nj2 = nj1 + nj - 1
    nk2 = nk1 + nk - 1
    nz, ny, nx = v.shape
    x_left, x_right, y_front, y_back, z_bottom, z_top = physical
    if x_left and ni1 > 0:
        idx = torch.arange(ni1, device=v.device)
        mirror = 2 * ni1 - idx
        v[:, :, :ni1] = 2.0 * v[:, :, ni1:ni1 + 1] - v[:, :, mirror]
    if x_right and ni2 + 1 < nx:
        idx = torch.arange(ni2 + 1, nx, device=v.device)
        mirror = 2 * ni2 - idx
        v[:, :, ni2 + 1:] = (
            2.0 * v[:, :, ni2:ni2 + 1] - v[:, :, mirror]
        )
    if y_front and nj1 > 0:
        idx = torch.arange(nj1, device=v.device)
        mirror = 2 * nj1 - idx
        v[:, :nj1, :] = 2.0 * v[:, nj1:nj1 + 1, :] - v[:, mirror, :]
    if y_back and nj2 + 1 < ny:
        idx = torch.arange(nj2 + 1, ny, device=v.device)
        mirror = 2 * nj2 - idx
        v[:, nj2 + 1:, :] = (
            2.0 * v[:, nj2:nj2 + 1, :] - v[:, mirror, :]
        )
    if z_bottom and nk1 > 0:
        idx = torch.arange(nk1, device=v.device)
        mirror = 2 * nk1 - idx
        v[:nk1, :, :] = 2.0 * v[nk1:nk1 + 1, :, :] - v[mirror, :, :]
    if z_top and nk2 + 1 < nz:
        idx = torch.arange(nk2 + 1, nz, device=v.device)
        mirror = 2 * nk2 - idx
        v[nk2 + 1:, :, :] = (
            2.0 * v[nk2:nk2 + 1, :, :] - v[mirror, :, :]
        )
    return v


def _symmetry(v: torch.Tensor, ni: int, nj: int, nk: int) -> torch.Tensor:
    """Apply the ghost-cell geometric symmetry used throughout the solver."""
    return _symmetry_sides(v, ni, nj, nk)


class Grid:
    """Grid coordinate/metric tensors plus integer layout metadata.

    Arrays use x-fastest ordering with shape ``(nz, ny, nx)`` including three
    ghost layers on every side.  A serial grid covers the full physical
    domain; local MPI blocks record their global origin, physical side flags,
    process coordinates, and neighbor ranks.
    """

    def __init__(self, ni: int, nj: int, nk: int, x: torch.Tensor,
                 y: torch.Tensor, z: torch.Tensor,
                 physical=(True, True, True, True, True, True),
                 gi0: int = 0, gj0: int = 0, gk0: int = 0,
                 global_shape=None):
        self.ni = int(ni)
        self.nj = int(nj)
        self.nk = int(nk)
        self.physical = tuple(bool(v) for v in physical)
        if len(self.physical) != 6:
            raise ValueError("physical must have six side flags")
        self.gi0 = int(gi0)
        self.gj0 = int(gj0)
        self.gk0 = int(gk0)
        if global_shape is None:
            self.global_ni = self.ni
            self.global_nj = self.nj
            self.global_nk = self.nk
        else:
            self.global_ni = int(global_shape[0])
            self.global_nj = int(global_shape[1])
            self.global_nk = int(global_shape[2])
        self.mpi_rank = 0
        self.mpi_size = 1
        self.mpi_launched = False
        self.npx = 1
        self.npy = 1
        self.npz = 1
        self.neigh_x_low = -1
        self.neigh_x_high = -1
        self.neigh_y_front = -1
        self.neigh_y_back = -1
        self.neigh_z_low = -1
        self.neigh_z_high = -1
        self.fdx_nghosts = _NGHOSTS
        self.fdy_nghosts = _NGHOSTS
        self.fdz_nghosts = _NGHOSTS
        self.npoint_ghosts = _NGHOSTS
        self.nx = self.ni + 2 * self.fdx_nghosts
        self.ny = self.nj + 2 * self.fdy_nghosts
        self.nz = self.nk + 2 * self.fdz_nghosts
        self.ni1 = self.fdx_nghosts
        self.ni2 = self.ni1 + self.ni - 1
        self.nj1 = self.fdy_nghosts
        self.nj2 = self.nj1 + self.nj - 1
        self.nk1 = self.fdz_nghosts
        self.nk2 = self.nk1 + self.nk - 1
        self.siz_iy = self.nx
        self.siz_iz = self.nx * self.ny
        self.siz_icmp = self.nx * self.ny * self.nz
        self.x = torch.as_tensor(x, dtype=torch.float32).contiguous()
        self.y = torch.as_tensor(y, dtype=torch.float32).contiguous()
        self.z = torch.as_tensor(z, dtype=torch.float32).contiguous()
        shape = (self.nz, self.ny, self.nx)
        if (
            self.x.shape != shape or self.y.shape != shape
            or self.z.shape != shape
        ):
            raise ValueError(
                f"Grid coordinate shape {tuple(self.x.shape)} does not "
                f"match {shape}"
            )
        self.jac: Optional[torch.Tensor] = None
        self.xi_x: Optional[torch.Tensor] = None
        self.xi_y: Optional[torch.Tensor] = None
        self.xi_z: Optional[torch.Tensor] = None
        self.eta_x: Optional[torch.Tensor] = None
        self.eta_y: Optional[torch.Tensor] = None
        self.eta_z: Optional[torch.Tensor] = None
        self.zeta_x: Optional[torch.Tensor] = None
        self.zeta_y: Optional[torch.Tensor] = None
        self.zeta_z: Optional[torch.Tensor] = None
        self.xmin = float(self.x.min())
        self.xmax = float(self.x.max())
        self.ymin = float(self.y.min())
        self.ymax = float(self.y.max())
        self.zmin = float(self.z.min())
        self.zmax = float(self.z.max())
        inner = (
            slice(self.nk1, self.nk2 + 1),
            slice(self.nj1, self.nj2 + 1),
            slice(self.ni1, self.ni2 + 1),
        )
        self.xmin_phy = float(self.x[inner].min())
        self.xmax_phy = float(self.x[inner].max())
        self.ymin_phy = float(self.y[inner].min())
        self.ymax_phy = float(self.y[inner].max())
        self.zmin_phy = float(self.z[inner].min())
        self.zmax_phy = float(self.z[inner].max())


def _interior(v: torch.Tensor, ni: int, nj: int, nk: int) -> torch.Tensor:
    return v[_NGHOSTS:_NGHOSTS + nk, _NGHOSTS:_NGHOSTS + nj,
             _NGHOSTS:_NGHOSTS + ni]


def export_physical(grid: Grid, v: torch.Tensor) -> torch.Tensor:
    return _interior(v, grid.ni, grid.nj, grid.nk).clone().contiguous()


def generate_cartesian(
    ni: int, nj: int, nk: int,
    dx: float, dy: float, dz: float,
    x0: float, y0: float, z0: float,
    physical=(True, True, True, True, True, True),
    gi0: int = 0, gj0: int = 0, gk0: int = 0,
    global_shape=None,
) -> Grid:
    nx = ni + 2 * _NGHOSTS
    ny = nj + 2 * _NGHOSTS
    nz = nk + 2 * _NGHOSTS
    dx_t = torch.tensor(f32(dx), dtype=torch.float32)
    dy_t = torch.tensor(f32(dy), dtype=torch.float32)
    dz_t = torch.tensor(f32(dz), dtype=torch.float32)
    x_start = torch.tensor(f32(x0), dtype=torch.float32) + (
        torch.tensor(f32(float(gi0 - _NGHOSTS)), dtype=torch.float32) * dx_t
    )
    y_start = torch.tensor(f32(y0), dtype=torch.float32) + (
        torch.tensor(f32(float(gj0 - _NGHOSTS)), dtype=torch.float32) * dy_t
    )
    z_start = torch.tensor(f32(z0), dtype=torch.float32) + (
        torch.tensor(f32(float(gk0 - _NGHOSTS)), dtype=torch.float32) * dz_t
    )
    xs = x_start + torch.arange(nx, dtype=torch.float32) * dx_t
    ys = y_start + torch.arange(ny, dtype=torch.float32) * dy_t
    zs = z_start + torch.arange(nz, dtype=torch.float32) * dz_t
    x = xs.view(1, 1, nx).expand(nz, ny, nx).contiguous()
    y = ys.view(1, ny, 1).expand(nz, ny, nx).contiguous()
    z = zs.view(nz, 1, 1).expand(nz, ny, nx).contiguous()
    return Grid(
        ni, nj, nk, x, y, z, physical=physical,
        gi0=gi0, gj0=gj0, gk0=gk0, global_shape=global_shape,
    )


def import_coords(ni: int, nj: int, nk: int, x_phys: torch.Tensor,
                  y_phys: torch.Tensor, z_phys: torch.Tensor) -> Grid:
    x_phys = torch.as_tensor(x_phys, dtype=torch.float32).contiguous()
    y_phys = torch.as_tensor(y_phys, dtype=torch.float32).contiguous()
    z_phys = torch.as_tensor(z_phys, dtype=torch.float32).contiguous()
    expected = (nk, nj, ni)
    if (
        x_phys.shape != expected or y_phys.shape != expected
        or z_phys.shape != expected
    ):
        raise ValueError(
            f"Imported coord shape {tuple(x_phys.shape)}/"
            f"{tuple(y_phys.shape)}/{tuple(z_phys.shape)} does not match "
            f"grid (nk, nj, ni)=({nk}, {nj}, {ni})"
        )
    nx = ni + 2 * _NGHOSTS
    ny = nj + 2 * _NGHOSTS
    nz = nk + 2 * _NGHOSTS
    x = torch.zeros((nz, ny, nx), dtype=torch.float32)
    y = torch.zeros((nz, ny, nx), dtype=torch.float32)
    z = torch.zeros((nz, ny, nx), dtype=torch.float32)
    sl = (
        slice(_NGHOSTS, _NGHOSTS + nk),
        slice(_NGHOSTS, _NGHOSTS + nj),
        slice(_NGHOSTS, _NGHOSTS + ni),
    )
    x[sl] = x_phys
    y[sl] = y_phys
    z[sl] = z_phys
    _symmetry(x, ni, nj, nk)
    _symmetry(y, ni, nj, nk)
    _symmetry(z, ni, nj, nk)
    return Grid(ni, nj, nk, x, y, z)


def build_grid(grid_cfg) -> Grid:
    """Build a full grid (Cartesian formula or imported coordinate file)."""
    ni, nj, nk = grid_cfg.shape
    if grid_cfg.type == "cartesian":
        dx, dy, dz = grid_cfg.spacing
        x0, y0, z0 = grid_cfg.origin
        return generate_cartesian(ni, nj, nk, dx, dy, dz, x0, y0, z0)
    if grid_cfg.type == "import":
        from .io import netcdf as io_netcdf
        x, y, z = io_netcdf.read_coord_file(grid_cfg.directory)
        if x.shape != (nk, nj, ni) or y.shape != (nk, nj, ni) or (
            z.shape != (nk, nj, ni)
        ):
            raise ValueError(
                f"Imported coord shape {tuple(x.shape)}/{tuple(y.shape)}/"
                f"{tuple(z.shape)} does not match grid "
                f"(nk, nj, ni)=({nk}, {nj}, {ni})"
            )
        return import_coords(ni, nj, nk, x, y, z)
    raise ValueError(f"unsupported grid type: {grid_cfg.type}")


def import_metric(grid: Grid, metric: Dict[str, torch.Tensor]) -> None:
    for name in _METRIC_NAMES:
        if name not in metric:
            raise ValueError(f"missing imported metric component: {name}")
        arr = torch.as_tensor(metric[name], dtype=torch.float32).contiguous()
        if arr.shape != (grid.nk, grid.nj, grid.ni):
            raise ValueError(
                f"Imported metric {name} shape {tuple(arr.shape)} does not "
                f"match ({grid.nk}, {grid.nj}, {grid.ni})"
            )
        dst = torch.zeros((grid.nz, grid.ny, grid.nx), dtype=torch.float32)
        dst[
            grid.nk1:grid.nk2 + 1,
            grid.nj1:grid.nj2 + 1,
            grid.ni1:grid.ni2 + 1,
        ] = arr
        _symmetry(dst, grid.ni, grid.nj, grid.nk)
        setattr(grid, name, dst)


def _metric_offset(arr: torch.Tensor, indx, coef: torch.Tensor,
                   grid: Grid, axis: int) -> torch.Tensor:
    out = None
    for n, sh in enumerate(indx):
        sh = int(sh)
        if axis == 0:
            sl = arr[grid.nk1:grid.nk2 + 1,
                     grid.nj1:grid.nj2 + 1,
                     grid.ni1 + sh:grid.ni2 + 1 + sh]
        elif axis == 1:
            sl = arr[grid.nk1:grid.nk2 + 1,
                     grid.nj1 + sh:grid.nj2 + 1 + sh,
                     grid.ni1:grid.ni2 + 1]
        else:
            sl = arr[grid.nk1 + sh:grid.nk2 + 1 + sh,
                     grid.nj1:grid.nj2 + 1,
                     grid.ni1:grid.ni2 + 1]
        term = coef[n] * sl
        out = term if out is None else out + term
    return out


def _cross(ax: torch.Tensor, ay: torch.Tensor, az: torch.Tensor,
           bx: torch.Tensor, by: torch.Tensor, bz: torch.Tensor):
    c0 = ay * bz - az * by
    c1 = az * bx - ax * bz
    c2 = ax * by - ay * bx
    return c0, c1, c2


def calc_metric(grid: Grid, coef=None, indx=None) -> None:
    if coef is None or indx is None:
        from .fd import centered_operator
        c, i = centered_operator()
        if coef is None:
            coef = c
        if indx is None:
            indx = i
    else:
        coef = torch.as_tensor(coef, dtype=torch.float32)
        indx = torch.as_tensor(indx, dtype=torch.int32)

    x_xi = _metric_offset(grid.x, indx, coef, grid, 0)
    y_xi = _metric_offset(grid.y, indx, coef, grid, 0)
    z_xi = _metric_offset(grid.z, indx, coef, grid, 0)
    x_et = _metric_offset(grid.x, indx, coef, grid, 1)
    y_et = _metric_offset(grid.y, indx, coef, grid, 1)
    z_et = _metric_offset(grid.z, indx, coef, grid, 1)
    x_zt = _metric_offset(grid.x, indx, coef, grid, 2)
    y_zt = _metric_offset(grid.y, indx, coef, grid, 2)
    z_zt = _metric_offset(grid.z, indx, coef, grid, 2)

    c0, c1, c2 = _cross(x_xi, y_xi, z_xi, x_et, y_et, z_et)
    jac_l = torch.zeros_like(c0)
    jac_l = jac_l + c0 * x_zt
    jac_l = jac_l + c1 * y_zt
    jac_l = jac_l + c2 * z_zt

    xi0, xi1, xi2 = _cross(x_et, y_et, z_et, x_zt, y_zt, z_zt)
    et0, et1, et2 = _cross(x_zt, y_zt, z_zt, x_xi, y_xi, z_xi)
    zt0, zt1, zt2 = c0, c1, c2

    xi_x_l = xi0 / jac_l
    xi_y_l = xi1 / jac_l
    xi_z_l = xi2 / jac_l
    eta_x_l = et0 / jac_l
    eta_y_l = et1 / jac_l
    eta_z_l = et2 / jac_l
    zeta_x_l = zt0 / jac_l
    zeta_y_l = zt1 / jac_l
    zeta_z_l = zt2 / jac_l

    shape = (grid.nz, grid.ny, grid.nx)
    raw = {
        "jac": jac_l,
        "xi_x": xi_x_l,
        "xi_y": xi_y_l,
        "xi_z": xi_z_l,
        "eta_x": eta_x_l,
        "eta_y": eta_y_l,
        "eta_z": eta_z_l,
        "zeta_x": zeta_x_l,
        "zeta_y": zeta_y_l,
        "zeta_z": zeta_z_l,
    }
    sl = (
        slice(grid.nk1, grid.nk2 + 1),
        slice(grid.nj1, grid.nj2 + 1),
        slice(grid.ni1, grid.ni2 + 1),
    )
    for name in _METRIC_NAMES:
        arr = torch.zeros(shape, dtype=torch.float32)
        arr[sl] = raw[name]
        _symmetry(arr, grid.ni, grid.nj, grid.nk)
        setattr(grid, name, arr)


def export_coord_x(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.x)


def export_coord_y(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.y)


def export_coord_z(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.z)


def export_metric_jac(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.jac)


def export_metric_xi_x(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.xi_x)


def export_metric_xi_y(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.xi_y)


def export_metric_xi_z(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.xi_z)


def export_metric_eta_x(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.eta_x)


def export_metric_eta_y(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.eta_y)


def export_metric_eta_z(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.eta_z)


def export_metric_zeta_x(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.zeta_x)


def export_metric_zeta_y(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.zeta_y)


def export_metric_zeta_z(grid: Grid) -> torch.Tensor:
    return export_physical(grid, grid.zeta_z)


def export_metric(grid: Grid) -> Dict[str, torch.Tensor]:
    return {
        "jac": export_metric_jac(grid),
        "xi_x": export_metric_xi_x(grid),
        "xi_y": export_metric_xi_y(grid),
        "xi_z": export_metric_xi_z(grid),
        "eta_x": export_metric_eta_x(grid),
        "eta_y": export_metric_eta_y(grid),
        "eta_z": export_metric_eta_z(grid),
        "zeta_x": export_metric_zeta_x(grid),
        "zeta_y": export_metric_zeta_y(grid),
        "zeta_z": export_metric_zeta_z(grid),
    }


# ---------------------------------------------------------------------------
# Local MPI block preparation (padded coordinates and metric windows)
# ---------------------------------------------------------------------------

_LOCAL_PAD = 6


def _padded_global_symmetry(arr: torch.Tensor, axis: int, gi0: int, gn: int,
                            ni: int, pad: int) -> None:
    """Apply geometric symmetry at global outer boundaries in a padded array.

    ``axis`` is the tensor axis: 0=z, 1=y, 2=x for arrays shaped
    ``(nz, ny, nx)``.
    """
    length = int(arr.shape[axis])
    p0 = pad - gi0
    if gi0 - pad < 0 and p0 < length:
        idx = torch.arange(0, p0, dtype=torch.int64, device=arr.device)
        mirror = 2 * p0 - idx
        if int(mirror.max()) < length:
            if axis == 2:
                arr[:, :, 0:p0] = (
                    2.0 * arr[:, :, p0:p0 + 1] - arr[:, :, mirror]
                )
            elif axis == 1:
                arr[:, 0:p0, :] = (
                    2.0 * arr[:, p0:p0 + 1, :] - arr[:, mirror, :]
                )
            else:
                arr[0:p0, :, :] = (
                    2.0 * arr[p0:p0 + 1, :, :] - arr[mirror, :, :]
                )
    p1 = pad + (gn - 1 - gi0)
    if p1 + 1 < length and p1 >= 0:
        idx = torch.arange(
            p1 + 1, length, dtype=torch.int64, device=arr.device
        )
        mirror = 2 * p1 - idx
        if int(mirror.min()) >= 0:
            if axis == 2:
                arr[:, :, p1 + 1:] = (
                    2.0 * arr[:, :, p1:p1 + 1] - arr[:, :, mirror]
                )
            elif axis == 1:
                arr[:, p1 + 1:, :] = (
                    2.0 * arr[:, p1:p1 + 1, :] - arr[:, mirror, :]
                )
            else:
                arr[p1 + 1:, :, :] = (
                    2.0 * arr[p1:p1 + 1, :, :] - arr[mirror, :, :]
                )


def _local_padded_coords(grid_cfg, gi0: int, gj0: int, gk0: int,
                         ni: int, nj: int, nk: int,
                         physical, global_shape):
    """Build local coordinates with a 6-cell halo for metric stencils."""
    gn_i, gn_j, gn_k = (
        int(global_shape[0]), int(global_shape[1]), int(global_shape[2])
    )
    pad = _LOCAL_PAD
    nx_pad = ni + 2 * pad
    ny_pad = nj + 2 * pad
    nz_pad = nk + 2 * pad
    if grid_cfg.type == "cartesian":
        dx, dy, dz = grid_cfg.spacing
        x0, y0, z0 = grid_cfg.origin
        dx_t = torch.tensor(f32(dx), dtype=torch.float32)
        dy_t = torch.tensor(f32(dy), dtype=torch.float32)
        dz_t = torch.tensor(f32(dz), dtype=torch.float32)
        x_start = torch.tensor(f32(x0), dtype=torch.float32) + (
            torch.tensor(f32(float(-_NGHOSTS)), dtype=torch.float32) * dx_t
        )
        y_start = torch.tensor(f32(y0), dtype=torch.float32) + (
            torch.tensor(f32(float(-_NGHOSTS)), dtype=torch.float32) * dy_t
        )
        z_start = torch.tensor(f32(z0), dtype=torch.float32) + (
            torch.tensor(f32(float(-_NGHOSTS)), dtype=torch.float32) * dz_t
        )
        # Padded index p maps global array index gi0 - pad + 3 + p.
        idx_i = (
            torch.arange(nx_pad, dtype=torch.int64)
            + int(gi0 - pad + _NGHOSTS)
        ).to(torch.float32)
        idx_j = (
            torch.arange(ny_pad, dtype=torch.int64)
            + int(gj0 - pad + _NGHOSTS)
        ).to(torch.float32)
        idx_k = (
            torch.arange(nz_pad, dtype=torch.int64)
            + int(gk0 - pad + _NGHOSTS)
        ).to(torch.float32)
        xs = x_start + idx_i * dx_t
        ys = y_start + idx_j * dy_t
        zs = z_start + idx_k * dz_t
        x_pad = xs.view(1, 1, nx_pad).expand(
            nz_pad, ny_pad, nx_pad
        ).contiguous()
        y_pad = ys.view(1, ny_pad, 1).expand(
            nz_pad, ny_pad, nx_pad
        ).contiguous()
        z_pad = zs.view(nz_pad, 1, 1).expand(
            nz_pad, ny_pad, nx_pad
        ).contiguous()
        return x_pad, y_pad, z_pad

    from .io import netcdf as io_netcdf

    x_pad = torch.zeros((nz_pad, ny_pad, nx_pad), dtype=torch.float32)
    y_pad = torch.zeros_like(x_pad)
    z_pad = torch.zeros_like(x_pad)
    g_i0 = max(0, gi0 - pad)
    g_i1 = min(gn_i, gi0 + ni + pad)
    g_j0 = max(0, gj0 - pad)
    g_j1 = min(gn_j, gj0 + nj + pad)
    g_k0 = max(0, gk0 - pad)
    g_k1 = min(gn_k, gk0 + nk + pad)
    if g_i1 > g_i0 and g_j1 > g_j0 and g_k1 > g_k0:
        x_reg, y_reg, z_reg = io_netcdf.read_coord_region(
            grid_cfg.directory, g_i0, g_i1, g_j0, g_j1, g_k0, g_k1
        )
        if (x_reg.shape != (g_k1 - g_k0, g_j1 - g_j0, g_i1 - g_i0)
                or y_reg.shape != x_reg.shape
                or z_reg.shape != x_reg.shape):
            raise ValueError(
                "Imported coord file shape does not match global grid shape"
            )
        pi0 = g_i0 - (gi0 - pad)
        pj0 = g_j0 - (gj0 - pad)
        pk0 = g_k0 - (gk0 - pad)
        sl = (
            slice(pk0, pk0 + (g_k1 - g_k0)),
            slice(pj0, pj0 + (g_j1 - g_j0)),
            slice(pi0, pi0 + (g_i1 - g_i0)),
        )
        x_pad[sl] = x_reg
        y_pad[sl] = y_reg
        z_pad[sl] = z_reg
    # The serial imported grid applies geometric symmetry only at global
    # outer boundaries; split-side ghosts keep neighbor physical values.
    _padded_global_symmetry(x_pad, 2, gi0, gn_i, ni, pad)
    _padded_global_symmetry(x_pad, 1, gj0, gn_j, nj, pad)
    _padded_global_symmetry(x_pad, 0, gk0, gn_k, nk, pad)
    _padded_global_symmetry(y_pad, 2, gi0, gn_i, ni, pad)
    _padded_global_symmetry(y_pad, 1, gj0, gn_j, nj, pad)
    _padded_global_symmetry(y_pad, 0, gk0, gn_k, nk, pad)
    _padded_global_symmetry(z_pad, 2, gi0, gn_i, ni, pad)
    _padded_global_symmetry(z_pad, 1, gj0, gn_j, nj, pad)
    _padded_global_symmetry(z_pad, 0, gk0, gn_k, nk, pad)
    return x_pad, y_pad, z_pad


def generate_local_grid(grid_cfg, gi0: int, gj0: int, gk0: int,
                        ni: int, nj: int, nk: int, physical,
                        global_shape):
    """Generate a local grid block plus its temporary padded coordinates."""
    x_pad, y_pad, z_pad = _local_padded_coords(
        grid_cfg, gi0, gj0, gk0, ni, nj, nk, physical, global_shape
    )
    start = _LOCAL_PAD - _NGHOSTS
    x = x_pad[
        start:start + nk + 2 * _NGHOSTS,
        start:start + nj + 2 * _NGHOSTS,
        start:start + ni + 2 * _NGHOSTS,
    ].clone().contiguous()
    y = y_pad[
        start:start + nk + 2 * _NGHOSTS,
        start:start + nj + 2 * _NGHOSTS,
        start:start + ni + 2 * _NGHOSTS,
    ].clone().contiguous()
    z = z_pad[
        start:start + nk + 2 * _NGHOSTS,
        start:start + nj + 2 * _NGHOSTS,
        start:start + ni + 2 * _NGHOSTS,
    ].clone().contiguous()
    gd = Grid(
        ni, nj, nk, x, y, z, physical=physical,
        gi0=gi0, gj0=gj0, gk0=gk0, global_shape=global_shape,
    )
    return gd, (x_pad, y_pad, z_pad)


def _local_metric_offset(arr_pad: torch.Tensor, indx, coef: torch.Tensor,
                         grid: Grid, axis: int) -> torch.Tensor:
    start = _LOCAL_PAD - _NGHOSTS
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    out = None
    for n, sh in enumerate(indx):
        sh = int(sh)
        if axis == 0:
            sl = arr_pad[
                start:start + nz,
                start:start + ny,
                start + sh:start + sh + nx,
            ]
        elif axis == 1:
            sl = arr_pad[
                start:start + nz,
                start + sh:start + sh + ny,
                start:start + nx,
            ]
        else:
            sl = arr_pad[
                start + sh:start + sh + nz,
                start:start + ny,
                start:start + nx,
            ]
        term = coef[n] * sl
        out = term if out is None else out + term
    return out


def calc_metric_local(grid: Grid, x_pad: torch.Tensor, y_pad: torch.Tensor,
                      z_pad: torch.Tensor, coef=None, indx=None) -> None:
    """Calculate metric terms on a local block including split-side ghosts."""
    if coef is None or indx is None:
        from .fd import centered_operator
        c, i = centered_operator()
        if coef is None:
            coef = c
        if indx is None:
            indx = i
    else:
        coef = torch.as_tensor(coef, dtype=torch.float32)
        indx = torch.as_tensor(indx, dtype=torch.int32)
    x_xi = _local_metric_offset(x_pad, indx, coef, grid, 0)
    y_xi = _local_metric_offset(y_pad, indx, coef, grid, 0)
    z_xi = _local_metric_offset(z_pad, indx, coef, grid, 0)
    x_et = _local_metric_offset(x_pad, indx, coef, grid, 1)
    y_et = _local_metric_offset(y_pad, indx, coef, grid, 1)
    z_et = _local_metric_offset(z_pad, indx, coef, grid, 1)
    x_zt = _local_metric_offset(x_pad, indx, coef, grid, 2)
    y_zt = _local_metric_offset(y_pad, indx, coef, grid, 2)
    z_zt = _local_metric_offset(z_pad, indx, coef, grid, 2)

    c0, c1, c2 = _cross(x_xi, y_xi, z_xi, x_et, y_et, z_et)
    jac_l = torch.zeros_like(c0)
    jac_l = jac_l + c0 * x_zt
    jac_l = jac_l + c1 * y_zt
    jac_l = jac_l + c2 * z_zt

    xi0, xi1, xi2 = _cross(x_et, y_et, z_et, x_zt, y_zt, z_zt)
    et0, et1, et2 = _cross(x_zt, y_zt, z_zt, x_xi, y_xi, z_xi)
    zt0, zt1, zt2 = c0, c1, c2
    raw = {
        "jac": jac_l,
        "xi_x": xi0 / jac_l,
        "xi_y": xi1 / jac_l,
        "xi_z": xi2 / jac_l,
        "eta_x": et0 / jac_l,
        "eta_y": et1 / jac_l,
        "eta_z": et2 / jac_l,
        "zeta_x": zt0 / jac_l,
        "zeta_y": zt1 / jac_l,
        "zeta_z": zt2 / jac_l,
    }
    i_lo = max(0, _NGHOSTS - grid.gi0)
    i_hi = min(
        grid.nx - 1, _NGHOSTS + (grid.global_ni - 1) - grid.gi0
    )
    j_lo = max(0, _NGHOSTS - grid.gj0)
    j_hi = min(
        grid.ny - 1, _NGHOSTS + (grid.global_nj - 1) - grid.gj0
    )
    k_lo = max(0, _NGHOSTS - grid.gk0)
    k_hi = min(
        grid.nz - 1, _NGHOSTS + (grid.global_nk - 1) - grid.gk0
    )
    for name in _METRIC_NAMES:
        arr = torch.zeros((grid.nz, grid.ny, grid.nx), dtype=torch.float32)
        if i_hi >= i_lo and j_hi >= j_lo and k_hi >= k_lo:
            arr[
                k_lo:k_hi + 1,
                j_lo:j_hi + 1,
                i_lo:i_hi + 1,
            ] = raw[name][
                k_lo:k_hi + 1,
                j_lo:j_hi + 1,
                i_lo:i_hi + 1,
            ]
        _symmetry_sides(
            arr, grid.ni, grid.nj, grid.nk,
            physical=grid.physical, offset=_NGHOSTS,
        )
        setattr(grid, name, arr)


def import_metric_local(grid: Grid, directory: str, px: int = 0,
                        py: int = 0, pz: int = 0) -> None:
    """Read metric data for this local block and its ghosts.

    When the global ``metric_px0_py0_pz0.nc`` is present, only the physical
    region covering this block plus ghost layers is read from it.  Otherwise
    a per-process shard ``metric_px{px}_py{py}_pz{pz}.nc`` is read locally.
    """
    import os

    from .io import netcdf as io_netcdf

    global_path = io_netcdf.metric_filename(directory, 0, 0, 0)
    if os.path.exists(global_path):
        gi_first = max(0, grid.gi0 - _NGHOSTS)
        gi_end = min(grid.global_ni, grid.gi0 + grid.ni + _NGHOSTS)
        gj_first = max(0, grid.gj0 - _NGHOSTS)
        gj_end = min(grid.global_nj, grid.gj0 + grid.nj + _NGHOSTS)
        gk_first = max(0, grid.gk0 - _NGHOSTS)
        gk_end = min(grid.global_nk, grid.gk0 + grid.nk + _NGHOSTS)
        if (gi_end <= gi_first or gj_end <= gj_first
                or gk_end <= gk_first):
            raise RuntimeError("imported metric local region is empty")
        region = io_netcdf.read_metric_region(
            directory, list(_METRIC_NAMES),
            gi_first, gi_end, gj_first, gj_end, gk_first, gk_end,
        )
        i0 = gi_first - grid.gi0 + _NGHOSTS
        j0 = gj_first - grid.gj0 + _NGHOSTS
        k0 = gk_first - grid.gk0 + _NGHOSTS
        for name in _METRIC_NAMES:
            arr = torch.zeros(
                (grid.nz, grid.ny, grid.nx), dtype=torch.float32
            )
            reg = region[name]
            expected = (
                gk_end - gk_first, gj_end - gj_first, gi_end - gi_first
            )
            if tuple(reg.shape) != expected:
                raise ValueError(
                    "Imported metric file shape does not match global grid "
                    "shape"
                )
            arr[
                k0:k0 + reg.shape[0],
                j0:j0 + reg.shape[1],
                i0:i0 + reg.shape[2],
            ] = reg
            _symmetry_sides(
                arr, grid.ni, grid.nj, grid.nk,
                physical=grid.physical, offset=_NGHOSTS,
            )
            setattr(grid, name, arr)
        return

    local = io_netcdf.read_metric_file(directory, px=px, py=py, pz=pz)
    for name in _METRIC_NAMES:
        reg = local[name]
        if tuple(reg.shape) != (grid.nk, grid.nj, grid.ni):
            raise ValueError(
                "Imported metric file shape does not match global grid shape"
            )
        arr = torch.zeros((grid.nz, grid.ny, grid.nx), dtype=torch.float32)
        arr[
            _NGHOSTS:_NGHOSTS + grid.nk,
            _NGHOSTS:_NGHOSTS + grid.nj,
            _NGHOSTS:_NGHOSTS + grid.ni,
        ] = reg
        _symmetry_sides(
            arr, grid.ni, grid.nj, grid.nk,
            physical=grid.physical, offset=_NGHOSTS,
        )
        setattr(grid, name, arr)
