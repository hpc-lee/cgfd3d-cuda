"""Parallel context placeholder for the 3D solver (step 5 single process).

Step 7 implements the x/y/z process decomposition and halo transport.  This
module currently accepts only serial runs (``process_grid == [1, 1, 1]``).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

from .config.models import SimulationConfig


class ParallelContext:
    def __init__(self, rank: int = 0, size: int = 1, comm: Any = None,
                 physical: Tuple[bool, ...] = (True,) * 6,
                 process_grid: Tuple[int, int, int] = (1, 1, 1)):
        self.rank = int(rank)
        self.size = int(size)
        self.comm = comm
        self.physical = tuple(bool(v) for v in physical)
        self.process_grid = tuple(int(v) for v in process_grid)

    @classmethod
    def create(cls, cfg: SimulationConfig) -> Optional["ParallelContext"]:
        if cfg.parallel is None:
            return None
        pg = tuple(int(v) for v in cfg.parallel.process_grid)
        if pg != (1, 1, 1):
            raise NotImplementedError(
                "3D multi-process partitioning is completed in step 7"
            )
        return None


def local_boundary_dict(boundaries, physical) -> dict:
    return boundaries.to_dict()
