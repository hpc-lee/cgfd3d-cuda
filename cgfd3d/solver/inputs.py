"""Prepared solver inputs passed from Python to C++ in one structure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SolverInputs:
    # Grid layout and full-grid tensors (including three ghost layers).
    ni: int
    nj: int
    nk: int
    nx: int
    ny: int
    nz: int
    ni1: int
    ni2: int
    nj1: int
    nj2: int
    nk1: int
    nk2: int
    fdx_nghosts: int
    fdy_nghosts: int
    fdz_nghosts: int
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float
    zmax: float
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    jac: torch.Tensor
    xi_x: torch.Tensor
    xi_y: torch.Tensor
    xi_z: torch.Tensor
    eta_x: torch.Tensor
    eta_y: torch.Tensor
    eta_z: torch.Tensor
    zeta_x: torch.Tensor
    zeta_y: torch.Tensor
    zeta_z: torch.Tensor
    fd: Any = None
    source: Any = None
    global_ni: int = 0
    global_nj: int = 0
    global_nk: int = 0
    gi0: int = 0
    gj0: int = 0
    gk0: int = 0
    physical_left: bool = True
    physical_right: bool = True
    physical_front: bool = True
    physical_back: bool = True
    physical_bottom: bool = True
    physical_top: bool = True
    mpi_rank: int = 0
    mpi_size: int = 1
    mpi_launched: bool = False
    npx: int = 1
    npy: int = 1
    npz: int = 1
    neigh_x_low: int = -1
    neigh_x_high: int = -1
    neigh_y_front: int = -1
    neigh_y_back: int = -1
    neigh_z_low: int = -1
    neigh_z_high: int = -1
    global_xmin: float = 0.0
    global_xmax: float = 0.0
    global_ymin: float = 0.0
    global_ymax: float = 0.0
    global_zmin: float = 0.0
    global_zmax: float = 0.0
    topoid: tuple = (0, 0, 0)
    px: int = 0
    py: int = 0
    pz: int = 0

    @classmethod
    def from_grid_and_fd(cls, grid, fd_tables) -> "SolverInputs":
        physical = getattr(
            grid, "physical", (True, True, True, True, True, True)
        )
        return cls(
            ni=grid.ni,
            nj=grid.nj,
            nk=grid.nk,
            nx=grid.nx,
            ny=grid.ny,
            nz=grid.nz,
            ni1=grid.ni1,
            ni2=grid.ni2,
            nj1=grid.nj1,
            nj2=grid.nj2,
            nk1=grid.nk1,
            nk2=grid.nk2,
            fdx_nghosts=grid.fdx_nghosts,
            fdy_nghosts=grid.fdy_nghosts,
            fdz_nghosts=grid.fdz_nghosts,
            xmin=float(grid.xmin),
            xmax=float(grid.xmax),
            ymin=float(grid.ymin),
            ymax=float(grid.ymax),
            zmin=float(grid.zmin),
            zmax=float(grid.zmax),
            x=grid.x,
            y=grid.y,
            z=grid.z,
            jac=grid.jac,
            xi_x=grid.xi_x,
            xi_y=grid.xi_y,
            xi_z=grid.xi_z,
            eta_x=grid.eta_x,
            eta_y=grid.eta_y,
            eta_z=grid.eta_z,
            zeta_x=grid.zeta_x,
            zeta_y=grid.zeta_y,
            zeta_z=grid.zeta_z,
            fd=fd_tables,
            global_ni=int(getattr(grid, "global_ni", grid.ni)),
            global_nj=int(getattr(grid, "global_nj", grid.nj)),
            global_nk=int(getattr(grid, "global_nk", grid.nk)),
            gi0=int(getattr(grid, "gi0", 0)),
            gj0=int(getattr(grid, "gj0", 0)),
            gk0=int(getattr(grid, "gk0", 0)),
            physical_left=bool(physical[0]),
            physical_right=bool(physical[1]),
            physical_front=bool(physical[2]),
            physical_back=bool(physical[3]),
            physical_bottom=bool(physical[4]),
            physical_top=bool(physical[5]),
            mpi_rank=int(getattr(grid, "mpi_rank", 0)),
            mpi_size=int(getattr(grid, "mpi_size", 1)),
            mpi_launched=bool(getattr(grid, "mpi_launched", False)),
            npx=int(getattr(grid, "npx", 1)),
            npy=int(getattr(grid, "npy", 1)),
            npz=int(getattr(grid, "npz", 1)),
            neigh_x_low=int(getattr(grid, "neigh_x_low", -1)),
            neigh_x_high=int(getattr(grid, "neigh_x_high", -1)),
            neigh_y_front=int(getattr(grid, "neigh_y_front", -1)),
            neigh_y_back=int(getattr(grid, "neigh_y_back", -1)),
            neigh_z_low=int(getattr(grid, "neigh_z_low", -1)),
            neigh_z_high=int(getattr(grid, "neigh_z_high", -1)),
            global_xmin=float(getattr(grid, "global_xmin", grid.xmin)),
            global_xmax=float(getattr(grid, "global_xmax", grid.xmax)),
            global_ymin=float(getattr(grid, "global_ymin", grid.ymin)),
            global_ymax=float(getattr(grid, "global_ymax", grid.ymax)),
            global_zmin=float(getattr(grid, "global_zmin", grid.zmin)),
            global_zmax=float(getattr(grid, "global_zmax", grid.zmax)),
            topoid=tuple(getattr(grid, "topoid", (0, 0, 0))),
            px=int(getattr(grid, "px", 0)),
            py=int(getattr(grid, "py", 0)),
            pz=int(getattr(grid, "pz", 0)),
        )
