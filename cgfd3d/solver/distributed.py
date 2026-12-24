"""Parallel helpers for halo calls, metadata reductions, and output gathering.

Halo MPI traffic is issued inside the CUDA extension with CUDA-aware MPI;
``HaloExchange`` only calls ``halo_begin``/``halo_send``/``halo_finish``.
``mpi4py`` remains used here for metadata allgathers and gathering output
chunks to rank 0.  Single-process runs leave all helpers inactive.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

from .contract import (
    SNAPSHOT_META_FIELD_KEYS,
    snapshot_fields,
    validate_halo_plan,
)


class HaloExchange:
    """Halo exchange driven by the CUDA extension's MPI implementation."""

    def __init__(self, sim, parallel):
        self.sim = sim
        self.active = False
        if parallel is None or parallel.size <= 1:
            return
        plan = sim.halo_plan()
        validate_halo_plan(plan)
        if not bool(plan["active"]):
            return
        self.active = True

    def begin(self) -> None:
        if self.active:
            self.sim.halo_begin()

    def send(self, stage_kind: int) -> None:
        if self.active:
            self.sim.halo_send(int(stage_kind))

    def finish(self, stage_kind: int) -> None:
        if self.active:
            self.sim.halo_finish(int(stage_kind))


def complete_parallel_metadata(meta: Dict[str, Any], parallel) -> Dict[str, Any]:
    """Combine rank-local receiver stiffness and line coordinates on all ranks."""
    if parallel is None or parallel.size <= 1:
        return meta
    receivers = meta.get("receivers", [])
    local_recv = [
        (idx, float(rec["lam0"]), float(rec["mu0"]))
        for idx, rec in enumerate(receivers)
        if rec.get("owned")
    ]
    for part in parallel.allgather(local_recv):
        for idx, lam0, mu0 in part:
            receivers[idx]["lam0"] = lam0
            receivers[idx]["mu0"] = mu0

    lines = meta.get("lines", [])
    local_lines = []
    for l_idx, line in enumerate(lines):
        recv_x = line["recv_x"]
        recv_y = line["recv_y"]
        recv_z = line["recv_z"]
        for slot in line.get("local_slots", []):
            slot = int(slot)
            local_lines.append((
                l_idx, slot, float(recv_x[slot]), float(recv_y[slot]),
                float(recv_z[slot]),
            ))
    for part in parallel.allgather(local_lines):
        for l_idx, slot, x, y, z in part:
            lines[l_idx]["recv_x"][slot] = x
            lines[l_idx]["recv_y"][slot] = y
            lines[l_idx]["recv_z"][slot] = z
    return meta


def _snapshot_fields(info: Dict[str, Any]) -> List[str]:
    return list(snapshot_fields(info))


def gather_chunk_outputs(local_chunk: Dict[str, Any], parallel,
                         meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Gather local output chunks to rank 0 and assemble serial-layout chunks."""
    if parallel is None or parallel.size <= 1:
        return local_chunk
    from mpi4py import MPI

    comm = parallel.comm
    is_root = parallel.rank == 0
    header = dict(local_chunk)
    header["snapshots"] = [
        {key: snap[key] for key in SNAPSHOT_META_FIELD_KEYS if key in snap}
        for snap in local_chunk.get("snapshots", [])
    ]
    headers = comm.gather(header, root=0)

    local_snaps = {
        int(snap["index"]): snap
        for snap in local_chunk.get("snapshots", [])
    }
    snap_info_list = meta.get("snapshots", [])
    arrays_by_sn: List[Dict[str, torch.Tensor]] = [
        {} for _ in snap_info_list
    ]
    for sn_idx, info in enumerate(snap_info_list):
        local_snap = local_snaps.get(sn_idx)
        nframes = (
            int(local_snap["times"].numel())
            if local_snap is not None else 0
        )
        global_nk = int(info["nk"])
        global_nj = int(info["nj"])
        global_ni = int(info["ni"])
        fields = _snapshot_fields(info)
        if nframes == 0:
            if is_root:
                for field in fields:
                    arrays_by_sn[sn_idx][field] = torch.zeros(
                        (0, global_nk, global_nj, global_ni),
                        dtype=torch.float32,
                    )
            continue
        for field in fields:
            send_flat = local_snap[field].reshape(-1)
            if is_root:
                counts = []
                displs = []
                cursor = 0
                for rank_header in headers:
                    h_snap = next(
                        (s for s in rank_header["snapshots"]
                         if int(s["index"]) == sn_idx),
                        None,
                    )
                    count = 0
                    if h_snap is not None and bool(
                        h_snap.get("local_active", 0)
                    ):
                        lni = int(h_snap.get("local_ni", 0))
                        lnj = int(h_snap.get("local_nj", 0))
                        lnk = int(h_snap.get("local_nk", 0))
                        if lni > 0 and lnj > 0 and lnk > 0:
                            count = nframes * lnk * lnj * lni
                    counts.append(count)
                    displs.append(cursor)
                    cursor += count
                recv_flat = torch.empty(cursor, dtype=torch.float32)
                comm.Gatherv(
                    [send_flat, MPI.FLOAT],
                    [recv_flat, counts, displs, MPI.FLOAT],
                    root=0,
                )
                arr = torch.zeros(
                    (nframes, global_nk, global_nj, global_ni),
                    dtype=torch.float32,
                )
                for rank_header, count, disp in zip(
                    headers, counts, displs
                ):
                    if count == 0:
                        continue
                    h_snap = next(
                        (s for s in rank_header["snapshots"]
                         if int(s["index"]) == sn_idx)
                    )
                    lni = int(h_snap["local_ni"])
                    lnj = int(h_snap["local_nj"])
                    lnk = int(h_snap["local_nk"])
                    i0 = int(h_snap["local_i0"])
                    j0 = int(h_snap["local_j0"])
                    k0 = int(h_snap["local_k0"])
                    segment = recv_flat[disp:disp + count].reshape(
                        nframes, lnk, lnj, lni
                    )
                    arr[:, k0:k0 + lnk, j0:j0 + lnj, i0:i0 + lni] = segment
                arrays_by_sn[sn_idx][field] = arr
            else:
                comm.Gatherv([send_flat, MPI.FLOAT], None, root=0)

    if not is_root:
        return None
    root = headers[0]
    out: Dict[str, Any] = {
        "start_step": root["start_step"],
        "nsteps": root["nsteps"],
        "times": root["times"],
    }

    nsteps = int(root["nsteps"])
    ncmp = int(meta["ncmp"])
    nsta = len(meta.get("receivers", []))
    receivers = torch.zeros((nsta, ncmp, nsteps), dtype=torch.float32)
    for part in headers:
        slots = part.get("receiver_slots", [])
        if slots:
            idx = torch.tensor(slots, dtype=torch.long)
            receivers[idx] = part["receivers"]
    out["receivers"] = receivers

    lines_out = []
    for l_idx, info in enumerate(meta.get("lines", [])):
        nr = int(info["nr"])
        arr = torch.zeros((nr, ncmp, nsteps), dtype=torch.float32)
        for part in headers:
            line_slots = part.get("line_slots", [])
            if l_idx < len(line_slots) and line_slots[l_idx]:
                slots = line_slots[l_idx]
                idx = torch.tensor(slots, dtype=torch.long)
                arr[idx] = part["lines"][l_idx]
        lines_out.append(arr)
    out["lines"] = lines_out

    snapshots_out = []
    for sn_idx, info in enumerate(snap_info_list):
        root_snap = next(
            (s for s in root["snapshots"] if int(s["index"]) == sn_idx),
            None,
        )
        times = (
            root_snap["times"] if root_snap is not None
            else torch.zeros(0, dtype=torch.float32)
        )
        snap_out: Dict[str, Any] = {
            "index": sn_idx,
            "name": info["name"],
            "times": times,
        }
        snap_out.update(arrays_by_sn[sn_idx])
        snapshots_out.append(snap_out)
    out["snapshots"] = snapshots_out
    return out
