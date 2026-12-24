"""MPI worker that verifies 3D halo exchange, including face corners.

Invoked by tests/test_mpi.py under mpirun.  Each rank fills only its local
interior with an exact integer field, sets ghost cells to a sentinel, runs two
halo exchanges through the CUDA extension, and checks that every ghost node
inside the global physical domain (faces, edges and corners) received the
neighbour field value.
"""

from __future__ import annotations

import sys

import torch
from mpi4py import MPI

from cgfd3d import _cuda
from cgfd3d.boundary import prepare_boundary
from cgfd3d.config.models import BoundaryConfig, GridConfig
from cgfd3d.fd import build_fd_tables
from cgfd3d.grid import calc_metric_local, generate_local_grid
from cgfd3d.medium import build_medium
from cgfd3d.parallel import ParallelContext, make_partition
from cgfd3d.solver.allocation import allocate_device_buffers
from cgfd3d.solver.inputs import SolverInputs
from cgfd3d.solver.interface import ABI_VERSION


SENTINEL = -999999.0


def main(argv) -> int:
    shape = tuple(int(v) for v in argv[1:4])
    process_grid = tuple(int(v) for v in argv[4:7])
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    part = make_partition(shape, size, None, process_grid=process_grid)
    cart = comm.Create_cart(
        [part.npx, part.npy, part.npz],
        periods=[False, False, False],
        reorder=False,
    )
    if cart.Get_rank() != rank:
        raise RuntimeError("Cartesian rank ordering mismatch")
    ix, iy, iz = cart.Get_coords(rank)
    block = part.block(ix, iy, iz)
    physical = (
        ix == 0, ix == part.npx - 1,
        iy == 0, iy == part.npy - 1,
        iz == 0, iz == part.npz - 1,
    )
    ctx = ParallelContext(
        cart, part, rank, size, ix, iy, iz, block, physical,
        part.neighbors(ix, iy, iz),
    )
    cfg = GridConfig(
        shape=shape, type="cartesian", origin=(0.0, 0.0, -600.0),
        spacing=(50.0, 50.0, 50.0),
    )
    gd, (x_pad, y_pad, z_pad) = generate_local_grid(
        cfg, ctx.gi0, ctx.gj0, ctx.gk0, ctx.ni, ctx.nj, ctx.nk,
        ctx.physical, shape,
    )
    ctx.attach_grid(gd)
    calc_metric_local(gd, x_pad, y_pad, z_pad)
    fd = build_fd_tables(siz_iy=gd.nx, siz_iz=gd.nx * gd.ny)
    inputs = SolverInputs.from_grid_and_fd(gd, fd)
    md = build_medium(inputs, {"kind": 2, "input": "code"})
    md.rho_to_slow()
    boundary_params = BoundaryConfig().to_dict()
    boundary_data = prepare_boundary(
        boundary_params, inputs, md, 0.001, parallel=ctx
    )
    params = {
        "dt": 0.001, "steps": 1, "t0": 0.0,
        "boundary": boundary_params, "boundary_data": boundary_data,
        "stations": [], "lines": [], "snapshots": [], "chunk_steps": 1,
    }
    buffers = allocate_device_buffers(inputs, md, params)
    sim = _cuda.Simulation(inputs, md, params, buffers, ABI_VERSION)
    sim.set_levels(
        buffers["wave"][0], buffers["wave"][1],
        buffers["wave"][2], buffers["wave"][3],
    )
    plan = sim.halo_plan()
    if size > 1 and not bool(plan["active"]):
        raise RuntimeError("halo exchange is not active")

    ncmp = int(sim.metadata()["ncmp"])
    nz, ny, nx = gd.nz, gd.ny, gd.nx
    gi = ctx.gi0 + torch.arange(nx, dtype=torch.int64) - 3
    gj = ctx.gj0 + torch.arange(ny, dtype=torch.int64) - 3
    gk = ctx.gk0 + torch.arange(nz, dtype=torch.int64) - 3
    base = (
        gk.view(-1, 1, 1) * 10000
        + gj.view(1, -1, 1) * 100
        + gi.view(1, 1, -1)
    ).to(torch.float32)
    valid_i = (gi >= 0) & (gi < shape[0])
    valid_j = (gj >= 0) & (gj < shape[1])
    valid_k = (gk >= 0) & (gk < shape[2])
    valid3 = (
        valid_k.view(-1, 1, 1)
        & valid_j.view(1, -1, 1)
        & valid_i.view(1, 1, -1)
    )
    interior = torch.zeros((nz, ny, nx), dtype=torch.bool)
    ni, nj, nk = ctx.ni, ctx.nj, ctx.nk
    interior[
        gd.nk1:gd.nk1 + nk, gd.nj1:gd.nj1 + nj, gd.ni1:gd.ni1 + ni
    ] = True
    ghost_valid = valid3 & ~interior
    checked_total = int(valid3.sum().item())
    ghost_total = int(ghost_valid.sum().item())

    failures = 0
    device = buffers["wave"].device
    for exchange in range(2):
        field = base + float(exchange) * 200000.0
        host = torch.full(
            (ncmp, nz, ny, nx), SENTINEL, dtype=torch.float32
        )
        host[
            :,
            gd.nk1:gd.nk1 + nk,
            gd.nj1:gd.nj1 + nj,
            gd.ni1:gd.ni1 + ni,
        ] = field[
            gd.nk1:gd.nk1 + nk,
            gd.nj1:gd.nj1 + nj,
            gd.ni1:gd.ni1 + ni,
        ]
        buffers["wave"][1].copy_(host.reshape(ncmp, -1).to(device))
        torch.cuda.synchronize()
        sim.halo_begin()
        sim.halo_send(1)
        sim.halo_finish(1)
        torch.cuda.synchronize()
        got = buffers["wave"][1].cpu().reshape(ncmp, nz, ny, nx)
        expected = field.unsqueeze(0).expand(ncmp, nz, ny, nx)
        mask = valid3.unsqueeze(0).expand(ncmp, nz, ny, nx)
        if not torch.equal(got[mask], expected[mask]):
            diff = (got[mask] - expected[mask]).abs()
            bad = int((diff != 0).sum().item())
            failures += 1
            if rank == 0:
                print(
                    f"halo exchange {exchange}: {bad} mismatched values, "
                    f"max diff {float(diff.max().item()):g}",
                    flush=True,
                )

    local = (
        failures, checked_total, ghost_total,
        int(valid3.sum().item()), int(ghost_valid.sum().item()),
    )
    all_parts = comm.allgather(local)
    total_fail = sum(p[0] for p in all_parts)
    total_checked = sum(p[1] for p in all_parts)
    total_ghost = sum(p[2] for p in all_parts)
    if total_checked <= 0 or total_ghost <= 0:
        total_fail += 1
    comm.Barrier()
    if rank == 0:
        if total_fail:
            print(
                f"halo-fail ranks={size} checked={total_checked} "
                f"ghost_checked={total_ghost} failures={total_fail}",
                flush=True,
            )
        else:
            print(
                f"halo-ok ranks={size} checked={total_checked} "
                f"ghost_checked={total_ghost}",
                flush=True,
            )
    return 0 if total_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
