"""Optional CUDA path for physical-coordinate source/station localization."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import torch

from .parallel import local_rank_from_env, mpi_local_rank


def enabled() -> bool:
    """Return True when CUDA physical-coordinate localization is available."""
    mode = os.environ.get("CGFD3D_SOURCE_CUDA", "auto").strip().lower()
    if mode in ("0", "off", "false", "no", "cpu"):
        return False
    if not torch.cuda.is_available():
        return False
    try:
        from . import _cuda
        if not hasattr(_cuda, "source_localize"):
            return False
    except Exception:
        return False
    return True


def _select_device(grid) -> torch.device:
    env_rank = local_rank_from_env()
    if (
        bool(getattr(grid, "mpi_launched", False))
        or int(getattr(grid, "mpi_size", 1)) > 1
        or env_rank is not None
    ):
        rank = int(getattr(grid, "mpi_rank", 0))
        local = mpi_local_rank(rank)
        count = torch.cuda.device_count()
        if count <= 0:
            raise RuntimeError(
                f"MPI local rank {local} has no visible CUDA device"
            )
        device_index = local % count
        torch.cuda.set_device(device_index)
    return torch.device("cuda", torch.cuda.current_device())


def localize_points(grid, xs: Sequence[float], ys: Sequence[float],
                    zs: Sequence[float]) -> Dict[str, List]:
    """Localize physical points against one local grid block on CUDA.

    Returns CPU lists for:
    ``inside, si, sj, sk, di, dj, dk, ci, cj, ck``.
    ``(si,sj,sk)`` and ``(ci,cj,ck)`` are local array indices including the
    three ghost layers; ``inside=1`` only when this rank owns the canonical
    containing cell.
    """
    from . import _cuda

    npts = len(xs)
    if npts == 0:
        empty_i: List[int] = []
        empty_f: List[float] = []
        return {
            "inside": empty_i,
            "si": list(empty_i), "sj": list(empty_i), "sk": list(empty_i),
            "di": list(empty_f), "dj": list(empty_f), "dk": list(empty_f),
            "ci": list(empty_i), "cj": list(empty_i), "ck": list(empty_i),
        }
    if len(ys) != npts or len(zs) != npts:
        raise ValueError("physical point coordinate arrays have different size")

    device = _select_device(grid)
    x = grid.x.detach().to(device=device, dtype=torch.float32).contiguous()
    y = grid.y.detach().to(device=device, dtype=torch.float32).contiguous()
    z = grid.z.detach().to(device=device, dtype=torch.float32).contiguous()
    def _to_device(values):
        if isinstance(values, torch.Tensor):
            return values.detach().to(
                device=device, dtype=torch.float32
            ).contiguous()
        return torch.tensor(
            list(values), dtype=torch.float32, device=device
        ).contiguous()

    sx = _to_device(xs)
    sy = _to_device(ys)
    sz = _to_device(zs)

    inside = torch.empty(npts, dtype=torch.int32, device=device)
    si = torch.empty(npts, dtype=torch.int32, device=device)
    sj = torch.empty(npts, dtype=torch.int32, device=device)
    sk = torch.empty(npts, dtype=torch.int32, device=device)
    di = torch.empty(npts, dtype=torch.float32, device=device)
    dj = torch.empty(npts, dtype=torch.float32, device=device)
    dk = torch.empty(npts, dtype=torch.float32, device=device)
    ci = torch.empty(npts, dtype=torch.int32, device=device)
    cj = torch.empty(npts, dtype=torch.int32, device=device)
    ck = torch.empty(npts, dtype=torch.int32, device=device)

    _cuda.source_localize(
        x, y, z, sx, sy, sz,
        npts, int(grid.nz), int(grid.ny), int(grid.nx),
        int(grid.ni1), int(grid.ni2),
        int(grid.nj1), int(grid.nj2),
        int(grid.nk1), int(grid.nk2),
        int(grid.global_ni), int(grid.global_nj), int(grid.global_nk),
        int(grid.gi0), int(grid.gj0), int(grid.gk0),
        float(grid.xmin), float(grid.xmax),
        float(grid.ymin), float(grid.ymax),
        float(grid.zmin), float(grid.zmax),
        [inside, si, sj, sk, di, dj, dk, ci, cj, ck],
    )
    return {
        "inside": inside.cpu().tolist(),
        "si": si.cpu().tolist(),
        "sj": sj.cpu().tolist(),
        "sk": sk.cpu().tolist(),
        "di": di.cpu().tolist(),
        "dj": dj.cpu().tolist(),
        "dk": dk.cpu().tolist(),
        "ci": ci.cpu().tolist(),
        "cj": cj.cpu().tolist(),
        "ck": ck.cpu().tolist(),
    }


def localize_local(grid, src_cfg) -> List[Tuple[int, int, int, int,
                                                float, float, float]]:
    """Localize all physical-coordinate sources on this local grid block.

    Returns the same per-block claim tuples as the CPU path:
    ``(isrc, global_si, global_sj, global_sk, sx_inc, sy_inc, sz_inc)``.
    Only the canonical owner rank returns each source.
    """
    nsrc = int(src_cfg.in_num_source)
    if nsrc <= 0:
        return []
    getter = getattr(src_cfg.sources, "coordinates", None)
    if callable(getter):
        xs, ys, zs = getter()
    else:
        recs = src_cfg.sources
        xs = [float(rec["x"]) for rec in recs]
        ys = [float(rec["y"]) for rec in recs]
        zs = [float(rec["z"]) for rec in recs]
    loc = localize_points(grid, xs, ys, zs)
    gi0 = int(grid.gi0)
    gj0 = int(grid.gj0)
    gk0 = int(grid.gk0)
    claims = []
    for i in range(nsrc):
        if not loc["inside"][i]:
            continue
        claims.append((
            int(i),
            int(loc["si"][i]) + gi0,
            int(loc["sj"][i]) + gj0,
            int(loc["sk"][i]) + gk0,
            float(loc["di"][i]),
            float(loc["dj"][i]),
            float(loc["dk"][i]),
        ))
    return claims
