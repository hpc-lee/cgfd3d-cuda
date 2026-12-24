"""3D domain decomposition and MPI process-grid helpers.

The partition rule follows the original ``gd_t.cu``: CFSPML layers are added
to the physical point count before taking the average, the remainder is given
to the lower process coordinates, and boundary processes on physical outer
sides subtract their CFSPML layer count.  Every process owns a contiguous
block in x, y and z; solver arrays add ``nghosts`` (3) layers on each side.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


NGHOSTS = 3
_BOUNDARY_NAMES = (
    "x_left", "x_right", "y_front", "y_back", "z_bottom", "z_top",
)


@dataclass(frozen=True)
class AxisPartition:
    total: int
    pml_low: int
    pml_high: int
    nprocs: int
    nghosts: int
    starts: Tuple[int, ...]
    sizes: Tuple[int, ...]

    def local(self, coord: int) -> Tuple[int, int]:
        """Return ``(global_start, size)`` for process coordinate ``coord``."""
        return self.starts[coord], self.sizes[coord]


def _axis_partition(total: int, pml_low: int, pml_high: int,
                    nprocs: int, nghosts: int = NGHOSTS) -> AxisPartition:
    if total <= 0:
        raise ValueError(f"grid size must be > 0, got {total}")
    if nprocs <= 0:
        raise ValueError(f"process count must be > 0, got {nprocs}")
    if pml_low < 0 or pml_high < 0:
        raise ValueError("PML layer counts must be >= 0")
    effective = total + pml_low + pml_high
    avg, rem = divmod(effective, nprocs)
    min_points = 2 * nghosts
    if avg < min_points:
        raise ValueError(
            f"cannot split axis of {total} points over {nprocs} processes: "
            f"average {avg} < {min_points} (2*nghosts)"
        )
    if avg < pml_low or avg < pml_high:
        raise ValueError(
            f"cannot split axis of {total} points over {nprocs} processes: "
            f"average {avg} < PML layers ({pml_low},{pml_high})"
        )
    sizes = []
    for coord in range(nprocs):
        n = avg
        if coord == 0:
            n -= pml_low
        if coord == nprocs - 1:
            n -= pml_high
        if coord < rem:
            n += 1
        if n <= 0:
            raise ValueError(
                f"process {coord} on axis of {total} points gets {n} "
                "points"
            )
        sizes.append(n)
    starts = []
    cursor = 0
    for n in sizes:
        starts.append(cursor)
        cursor += n
    if cursor != total:
        raise AssertionError(
            f"partition sizes [{sizes}] sum to {cursor}, expected {total}"
        )
    return AxisPartition(
        total=total,
        pml_low=pml_low,
        pml_high=pml_high,
        nprocs=nprocs,
        nghosts=nghosts,
        starts=tuple(starts),
        sizes=tuple(sizes),
    )


@dataclass(frozen=True)
class Partition:
    global_ni: int
    global_nj: int
    global_nk: int
    npx: int
    npy: int
    npz: int
    x: AxisPartition
    y: AxisPartition
    z: AxisPartition

    @property
    def nprocs(self) -> int:
        return self.npx * self.npy * self.npz

    def rank(self, ix: int, iy: int, iz: int) -> int:
        # MPI Cartesian ordering for dims [npx, npy, npz]: the last
        # dimension varies fastest.
        return (ix * self.npy + iy) * self.npz + iz

    def coords(self, rank: int) -> Tuple[int, int, int]:
        if not 0 <= rank < self.nprocs:
            raise ValueError(f"rank {rank} outside [0,{self.nprocs})")
        return (
            rank // (self.npy * self.npz),
            (rank // self.npz) % self.npy,
            rank % self.npz,
        )

    def block(self, ix: int, iy: int, iz: int):
        xi0, xni = self.x.local(ix)
        yj0, ynj = self.y.local(iy)
        zk0, znk = self.z.local(iz)
        return xi0, yj0, zk0, xni, ynj, znk

    def neighbors(self, ix: int, iy: int, iz: int) -> Dict[str, Optional[int]]:
        def at(cx: int, cy: int, cz: int) -> Optional[int]:
            if (cx < 0 or cx >= self.npx or cy < 0 or cy >= self.npy
                    or cz < 0 or cz >= self.npz):
                return None
            return self.rank(cx, cy, cz)

        return {
            "x_low": at(ix - 1, iy, iz),
            "x_high": at(ix + 1, iy, iz),
            "y_front": at(ix, iy - 1, iz),
            "y_back": at(ix, iy + 1, iz),
            "z_low": at(ix, iy, iz - 1),
            "z_high": at(ix, iy, iz + 1),
        }


def _side_layers(side) -> int:
    if isinstance(side, dict):
        kind = side.get("type", "none")
        layers = side.get("number_of_layers", 0)
    else:
        kind = getattr(side, "type", "none")
        layers = getattr(side, "number_of_layers", 0)
    return int(layers) if kind == "cfspml" else 0


def pml_layers_from_boundaries(
    boundaries,
) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    """Extract ``((x_low,x_high),(y_low,y_high),(z_low,z_high))`` PML layers."""
    if boundaries is None:
        return ((0, 0), (0, 0), (0, 0))
    get = boundaries.get if isinstance(boundaries, dict) else (
        lambda name: getattr(boundaries, name, None)
    )
    return (
        (_side_layers(get("x_left")), _side_layers(get("x_right"))),
        (_side_layers(get("y_front")), _side_layers(get("y_back"))),
        (_side_layers(get("z_bottom")), _side_layers(get("z_top"))),
    )


def make_partition(shape: Tuple[int, int, int], nprocs: int,
                   boundaries=None,
                   process_grid: Optional[Tuple[int, int, int]] = None,
                   nghosts: int = NGHOSTS) -> Partition:
    """Build a Cartesian x/y/z decomposition for ``shape=(ni, nj, nk)``."""
    if len(shape) != 3:
        raise ValueError(f"grid shape must have three entries, got {shape}")
    ni, nj, nk = int(shape[0]), int(shape[1]), int(shape[2])
    if ni <= 0 or nj <= 0 or nk <= 0:
        raise ValueError(f"grid shape must be positive, got {shape}")
    if nprocs <= 0:
        raise ValueError(f"process count must be > 0, got {nprocs}")
    pml_x, pml_y, pml_z = pml_layers_from_boundaries(boundaries)
    if process_grid is None:
        raise ValueError(
            "process_grid must be configured explicitly via "
            "parallel.process_grid"
        )
    if len(process_grid) != 3:
        raise ValueError(
            f"process grid must have three entries, got {process_grid}"
        )
    npx, npy, npz = (int(process_grid[0]), int(process_grid[1]),
                     int(process_grid[2]))
    if npx <= 0 or npy <= 0 or npz <= 0 or npx * npy * npz != nprocs:
        raise ValueError(
            f"process grid {process_grid} must be positive and multiply "
            f"to {nprocs}"
        )
    xpart = _axis_partition(ni, pml_x[0], pml_x[1], npx, nghosts=nghosts)
    ypart = _axis_partition(nj, pml_y[0], pml_y[1], npy, nghosts=nghosts)
    zpart = _axis_partition(nk, pml_z[0], pml_z[1], npz, nghosts=nghosts)
    return Partition(
        global_ni=ni,
        global_nj=nj,
        global_nk=nk,
        npx=npx,
        npy=npy,
        npz=npz,
        x=xpart,
        y=ypart,
        z=zpart,
    )


# Launcher-specific environment markers only; scheduler allocation variables
# such as SLURM_NTASKS do not imply that this process was started by mpirun.
# PMIX_RANK is also set by a singleton mpi4py initialization, which is not an
# MPI launch; require the OpenMPI world-size marker or a non-singleton PMIx
# environment in that case.
_MPI_ENV_KEYS = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "MV2_COMM_WORLD_SIZE",
)


def mpi_launched() -> bool:
    """Return True only when the process was started by an MPI launcher."""
    if any(key in os.environ for key in _MPI_ENV_KEYS):
        return True
    return (
        "PMIX_RANK" in os.environ
        and os.environ.get("OMPI_MCA_ess") != "singleton"
    )


class ParallelContext:
    """Runtime MPI context (Cartesian communicator plus local domain)."""

    def __init__(self, comm, partition: Partition, rank: int, size: int,
                 ix: int, iy: int, iz: int, block, physical, neighbors):
        self.comm = comm
        self.partition = partition
        self.rank = int(rank)
        self.size = int(size)
        self.ix = int(ix)
        self.iy = int(iy)
        self.iz = int(iz)
        self.block = tuple(int(v) for v in block)
        self.physical = tuple(bool(v) for v in physical)
        self.neighbors = dict(neighbors)

    @property
    def gi0(self) -> int:
        return self.block[0]

    @property
    def gj0(self) -> int:
        return self.block[1]

    @property
    def gk0(self) -> int:
        return self.block[2]

    @property
    def ni(self) -> int:
        return self.block[3]

    @property
    def nj(self) -> int:
        return self.block[4]

    @property
    def nk(self) -> int:
        return self.block[5]

    @classmethod
    def create(cls, cfg) -> Optional["ParallelContext"]:
        if not mpi_launched():
            if cfg.parallel is None:
                return None
            pg = tuple(int(v) for v in cfg.parallel.process_grid)
            if pg != (1, 1, 1):
                raise RuntimeError(
                    f"parallel.process_grid {list(pg)} requires launching "
                    "with mpirun/mpiexec"
                )
            return None
        from mpi4py import MPI

        world = MPI.COMM_WORLD
        size = world.Get_size()
        if cfg.parallel is None:
            raise ValueError(
                "parallel.process_grid must be set in configuration when "
                "running under MPI"
            )
        process_grid = tuple(int(v) for v in cfg.parallel.process_grid)
        if process_grid[0] * process_grid[1] * process_grid[2] != size:
            raise ValueError(
                f"parallel.process_grid {list(process_grid)} product "
                f"{process_grid[0] * process_grid[1] * process_grid[2]} "
                f"does not match MPI process count {size}"
            )
        partition = make_partition(
            cfg.grid.shape, size, cfg.boundaries,
            process_grid=process_grid,
        )
        cart = world.Create_cart(
            [partition.npx, partition.npy, partition.npz],
            periods=[False, False, False],
            reorder=False,
        )
        rank = cart.Get_rank()
        ix, iy, iz = cart.Get_coords(rank)
        if partition.rank(ix, iy, iz) != rank:
            raise RuntimeError("MPI Cartesian rank ordering mismatch")
        block = partition.block(ix, iy, iz)
        physical = (
            ix == 0,
            ix == partition.npx - 1,
            iy == 0,
            iy == partition.npy - 1,
            iz == 0,
            iz == partition.npz - 1,
        )
        neighbors = partition.neighbors(ix, iy, iz)
        return cls(cart, partition, rank, size, ix, iy, iz, block, physical,
                   neighbors)

    def attach_grid(self, gd) -> None:
        gd.mpi_launched = True
        gd.mpi_rank = self.rank
        gd.mpi_size = self.size
        gd.npx = self.partition.npx
        gd.npy = self.partition.npy
        gd.npz = self.partition.npz
        gd.topoid = (self.ix, self.iy, self.iz)
        gd.px = self.ix
        gd.py = self.iy
        gd.pz = self.iz
        gd.neigh_x_low = (
            -1 if self.neighbors["x_low"] is None
            else int(self.neighbors["x_low"])
        )
        gd.neigh_x_high = (
            -1 if self.neighbors["x_high"] is None
            else int(self.neighbors["x_high"])
        )
        gd.neigh_y_front = (
            -1 if self.neighbors["y_front"] is None
            else int(self.neighbors["y_front"])
        )
        gd.neigh_y_back = (
            -1 if self.neighbors["y_back"] is None
            else int(self.neighbors["y_back"])
        )
        gd.neigh_z_low = (
            -1 if self.neighbors["z_low"] is None
            else int(self.neighbors["z_low"])
        )
        gd.neigh_z_high = (
            -1 if self.neighbors["z_high"] is None
            else int(self.neighbors["z_high"])
        )

    def allreduce_min(self, value: float) -> float:
        from mpi4py import MPI

        return float(self.comm.allreduce(float(value), op=MPI.MIN))

    def allreduce_max(self, value: float) -> float:
        from mpi4py import MPI

        return float(self.comm.allreduce(float(value), op=MPI.MAX))

    def gather_to_root(self, obj: Any) -> Optional[Any]:
        return self.comm.gather(obj, root=0)

    def allgather(self, obj: Any):
        return self.comm.allgather(obj)


def local_boundary_dict(boundary_cfg, physical) -> Dict[str, Dict[str, Any]]:
    """Return boundary settings active on this process.

    Sides that are process-grid splits (not global physical boundaries) are
    disabled on this rank; physical outer sides keep their configured BC.
    """
    full = boundary_cfg.to_dict() if hasattr(boundary_cfg, "to_dict") else (
        dict(boundary_cfg)
    )
    physical = tuple(bool(v) for v in physical)
    if len(physical) != 6:
        raise ValueError("physical must have six side flags")
    disabled = {
        "pml": 0, "ablexp": 0, "free_surf": 0, "num_layers": 0,
        "alpha_max": 0.0, "beta_max": 0.0, "ref_vel": 0.0,
    }
    out = {}
    for idx, name in enumerate(_BOUNDARY_NAMES):
        out[name] = dict(full[name]) if physical[idx] else dict(disabled)
    return out
