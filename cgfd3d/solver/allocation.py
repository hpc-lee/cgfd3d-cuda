"""PyTorch-managed CUDA buffer allocation for the 3D extension operators."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch

from ..parallel import local_rank_from_env, mpi_local_rank
from .contract import solver_ncmp
from .scaling import (
    MEDIUM_SCALE_BASE,
    MEDIUM_SCALE_ORDER,
    METRIC_SCALE_BASE,
    METRIC_SCALE_INDEX,
    SCALE_VECTOR_LEN,
    quantize_half_cpu,
    tensor_scale,
)

_METRIC_NAMES = (
    "jac",
    "xi_x", "xi_y", "xi_z",
    "eta_x", "eta_y", "eta_z",
    "zeta_x", "zeta_y", "zeta_z",
)

_SOURCE_INT_KEYS = ("it_begin", "it_end", "ext_num", "ext_indx")
_SOURCE_FLOAT_KEYS = (
    "ext_coef",
    "Fx", "Fy", "Fz",
    "Mxx", "Myy", "Mzz",
    "Mxy", "Mxz", "Myz",
)
_SOURCE_STF_KEYS = (
    "Fx", "Fy", "Fz",
    "Mxx", "Myy", "Mzz",
    "Mxy", "Mxz", "Myz",
)


def _select_device(inputs) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for the cgfd3d solver")
    env_rank = local_rank_from_env()
    if (bool(getattr(inputs, "mpi_launched", False))
            or int(getattr(inputs, "mpi_size", 1)) > 1
            or env_rank is not None):
        rank = int(getattr(inputs, "mpi_rank", 0))
        local = mpi_local_rank(rank)
        count = torch.cuda.device_count()
        if count <= 0:
            raise RuntimeError(
                f"MPI local rank {local} has no visible CUDA device"
            )
        device_index = local % count
        torch.cuda.set_device(device_index)
    return torch.device("cuda", torch.cuda.current_device())


def _to_gpu(value, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.detach().to(dtype=dtype).contiguous()
    else:
        t = torch.as_tensor(value, dtype=dtype).contiguous()
    return t.to(device=device)


def _scan_global(start: int, count: int, inc: int, global_n: int):
    first = -1
    num = 0
    first_out = 0
    for n in range(count):
        g = start + n * inc
        if 0 <= g < global_n:
            if first == -1:
                first = g
                first_out = n
            num += 1
        if g > global_n - 1:
            break
    return first, num, first_out


def _local_block_counts(first_g: int, num_g: int, inc: int,
                        lo: int, hi: int):
    if first_g < 0 or num_g <= 0:
        return 0, 0
    first = -1
    last = -1
    for c in range(num_g):
        g = first_g + c * inc
        if lo <= g < hi:
            if first < 0:
                first = c
            last = c
    if first < 0:
        return 0, 0
    return last - first + 1, first


def _max_snapshot_frames(it1: int, dit: int, steps: int,
                         chunk_steps: int) -> int:
    if dit <= 0 or steps <= 0:
        return 0
    max_frames = 0
    for cs in range(0, steps, chunk_steps):
        ce = min(steps, cs + chunk_steps)
        cnt = 0
        for it in range(cs, ce):
            if it < it1:
                continue
            if (it - it1) % dit == 0 and (it - it1) // dit <= (
                steps - it1
            ) // dit:
                cnt += 1
        max_frames = max(max_frames, cnt)
    return max_frames


def allocate_device_buffers(inputs, md, params: Dict[str, Any],
                            wave_scales: Optional[Sequence[float]] = None
                            ) -> Dict[str, torch.Tensor]:
    """Allocate all persistent GPU arrays as torch tensors."""
    device = _select_device(inputs)
    lowmem_fp16 = bool(params.get("lowmem_fp16", False))
    nx = int(inputs.nx)
    ny = int(inputs.ny)
    nz = int(inputs.nz)
    siz_icmp = nx * ny * nz
    ncmp = solver_ncmp(md)

    buffers: Dict[str, torch.Tensor] = {}
    bdata = params["boundary_data"]
    pml_rows = bdata["pml"]

    # Four-level wavefield state: (level, component, flat x-fastest index).
    wave_dtype = torch.float16 if lowmem_fp16 else torch.float32
    buffers["wave"] = torch.zeros(
        (4, ncmp, siz_icmp), dtype=wave_dtype, device=device
    )

    # PML auxiliary state: (level, face-major/component-major block).
    aux_layer_len = 0
    for idim in range(3):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            ax = int(pd["ni2"]) - int(pd["ni1"]) + 1
            ay = int(pd["nj2"]) - int(pd["nj1"]) + 1
            az = int(pd["nk2"]) - int(pd["nk1"]) + 1
            aux_layer_len += ncmp * ax * ay * az
    if aux_layer_len > 0:
        buffers["pml_aux"] = torch.zeros(
            (4, aux_layer_len), dtype=torch.float32, device=device
        )
    else:
        buffers["pml_aux"] = torch.empty(
            (4, 0), dtype=torch.float32, device=device
        )

    if lowmem_fp16:
        if wave_scales is None:
            raise RuntimeError("wave_scales are required for lowmem fp16")
        if len(wave_scales) != ncmp:
            raise RuntimeError("wave_scales length does not match components")
        scales_cpu = torch.ones(SCALE_VECTOR_LEN, dtype=torch.float32)
        for i in range(ncmp):
            scales_cpu[i] = float(wave_scales[i])
        for name in _METRIC_NAMES:
            src = getattr(inputs, name)
            sc = tensor_scale(src)
            scales_cpu[METRIC_SCALE_BASE + METRIC_SCALE_INDEX[name]] = sc
            buffers[f"metric_{name}"] = quantize_half_cpu(src, sc).to(
                device=device
            )
        for name in md.component_names():
            if name == "wl":
                continue
            src = md.raw_component(name)
            if name in MEDIUM_SCALE_ORDER:
                sc = tensor_scale(src)
                slot = MEDIUM_SCALE_ORDER.index(name)
                scales_cpu[MEDIUM_SCALE_BASE + slot] = sc
                buffers[f"medium_{name}"] = quantize_half_cpu(src, sc).to(
                    device=device
                )
            else:
                buffers[f"medium_{name}"] = _to_gpu(
                    src, torch.float32, device
                )
        if md.kind == 5 and int(getattr(md, "visco_kind", 0)) == 2:
            wl = md.wl
            if wl is None:
                raise RuntimeError("missing GMB wl tensor")
            buffers["medium_wl"] = _to_gpu(wl, torch.float32, device)
        buffers["scales"] = scales_cpu.to(device=device).contiguous()
    else:
        # Metric arrays (full grid including ghosts).
        for name in _METRIC_NAMES:
            buffers[f"metric_{name}"] = _to_gpu(
                getattr(inputs, name), torch.float32, device
            )

        # Medium components (all grid-valued components plus GMB wl).
        for name in md.component_names():
            if name == "wl":
                continue
            buffers[f"medium_{name}"] = _to_gpu(
                md.raw_component(name), torch.float32, device
            )
        if md.kind == 5 and int(getattr(md, "visco_kind", 0)) == 2:
            wl = md.wl
            if wl is None:
                raise RuntimeError("missing GMB wl tensor")
            buffers["medium_wl"] = _to_gpu(wl, torch.float32, device)

    # Source arrays/metadata (empty arrays when inactive).
    source = getattr(inputs, "source", None) or {}

    def _source_int(name: str, default: int = 0) -> int:
        value = source.get(name, default)
        if isinstance(value, torch.Tensor):
            return int(value.item())
        if value is None:
            return int(default)
        return int(value)

    source_windowed = _source_int("stf_windowed") != 0
    source_force = _source_int("force_actived") != 0
    source_moment = _source_int("moment_actived") != 0
    if source_force and source_moment:
        raise ValueError(
            "force and moment sources cannot coexist; "
            "source mechanism must be force or moment"
        )
    src_total = _source_int("total_number")
    stf_window_nt = _source_int(
        "stf_window_nt", _source_int("max_nt")
    )
    src_max_stage = _source_int("max_stage")
    stf_numel = src_total * stf_window_nt * src_max_stage
    force_stf_keys = ("Fx", "Fy", "Fz")
    for key in _SOURCE_INT_KEYS + _SOURCE_FLOAT_KEYS:
        dtype = torch.int32 if key in _SOURCE_INT_KEYS else torch.float32
        value = source.get(key)
        if key in _SOURCE_STF_KEYS:
            active = (
                (source_force and key in force_stf_keys)
                or (source_moment and key not in force_stf_keys)
            )
            if not active or stf_numel <= 0:
                buffers[f"source_{key}"] = torch.empty(
                    (0,), dtype=dtype, device=device
                )
                continue
            if source_windowed:
                buffers[f"source_{key}"] = torch.empty(
                    (stf_numel,), dtype=dtype, device=device
                )
                continue
        if value is None:
            buffers[f"source_{key}"] = torch.empty(
                (0,), dtype=dtype, device=device
            )
            continue
        if isinstance(value, torch.Tensor):
            if value.dtype not in (torch.int32, torch.float32):
                raise TypeError(
                    f"unsupported source tensor dtype for {key}: {value.dtype}"
                )
            numel = int(value.numel())
        else:
            numel = int(torch.as_tensor(value).numel())
        if numel == 0:
            buffers[f"source_{key}"] = torch.empty(
                (0,), dtype=dtype, device=device
            )
            continue
        buffers[f"source_{key}"] = _to_gpu(value, dtype, device)

    # Boundary coefficients/masks.
    if "matVx2Vz2" in bdata:
        buffers["boundary_matVx2Vz"] = _to_gpu(
            bdata["matVx2Vz2"], torch.float32, device
        )
    if "matVy2Vz2" in bdata:
        buffers["boundary_matVy2Vz"] = _to_gpu(
            bdata["matVy2Vz2"], torch.float32, device
        )
    if "matD" in bdata:
        buffers["boundary_matD"] = _to_gpu(
            bdata["matD"], torch.float32, device
        )
    buffers["boundary_ablexp_Ex"] = _to_gpu(
        bdata["ablexp_Ex"], torch.float32, device
    )
    buffers["boundary_ablexp_Ey"] = _to_gpu(
        bdata["ablexp_Ey"], torch.float32, device
    )
    buffers["boundary_ablexp_Ez"] = _to_gpu(
        bdata["ablexp_Ez"], torch.float32, device
    )
    for idim in range(3):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            prefix = f"boundary_pml_{idim}_{iside}"
            for key in ("A", "B", "D"):
                buffers[f"{prefix}_{key}"] = _to_gpu(
                    pd[key], torch.float32, device
                )

    # Finite-difference operator tables.
    fd = inputs.fd
    npairs = int(fd.num_of_pairs)
    nstages = int(fd.num_rk_stages)
    nops = int(fd.num_of_fdx_op)
    kmax = 5
    axes = (
        ("fdx", fd.pair_fdx_indx, fd.pair_fdx_coef, fd.pair_fdx_len, 1),
        ("fdy", fd.pair_fdy_indx, fd.pair_fdy_coef, fd.pair_fdy_len, nx),
        ("fdz", fd.pair_fdz_indx, fd.pair_fdz_coef, fd.pair_fdz_len,
         nx * ny),
    )
    for name, indx, coef, lens, stride in axes:
        indx_t = torch.as_tensor(indx, dtype=torch.int32).contiguous()
        coef_t = torch.as_tensor(coef, dtype=torch.float32).contiguous()
        lens_t = torch.as_tensor(lens, dtype=torch.int32).contiguous()
        shift_t = (indx_t.to(torch.int64) * int(stride)).contiguous()
        buffers[f"fd_{name}_indx"] = _to_gpu(indx_t, torch.int32, device)
        buffers[f"fd_{name}_coef"] = _to_gpu(coef_t, torch.float32, device)
        buffers[f"fd_{name}_shift"] = _to_gpu(shift_t, torch.int64, device)
        buffers[f"fd_{name}_len"] = _to_gpu(lens_t, torch.int32, device)
    del npairs, nstages, nops, kmax

    # MPI halo send/receive buffers (only for multiple ranks).
    mpi_size = int(getattr(inputs, "mpi_size", 1))
    if mpi_size > 1:
        counts = {
            "x": ncmp * nz * ny * 3,
            "y": ncmp * nz * 3 * nx,
            "z": ncmp * 3 * ny * nx,
        }
        for axis, count in counts.items():
            buffers[f"halo_send_{axis}"] = torch.empty(
                (2, count), dtype=torch.float32, device=device
            )
            buffers[f"halo_recv_{axis}"] = torch.empty(
                (2, count), dtype=torch.float32, device=device
            )
    else:
        for axis in ("x", "y", "z"):
            buffers[f"halo_send_{axis}"] = torch.empty(
                (0,), dtype=torch.float32, device=device
            )
            buffers[f"halo_recv_{axis}"] = torch.empty(
                (0,), dtype=torch.float32, device=device
            )

    # Sampling buffers: [chunk_steps, points, ncmp].
    nsta = len(params.get("stations", []))
    nline = sum(int(line.get("count", 0)) for line in params.get("lines", []))
    chunk_steps = int(params.get("chunk_steps", 10))
    max_points = nsta + nline
    raw_cap = (nsta * 8 + nline) * ncmp
    buffers["sample_index"] = torch.empty(
        (raw_cap,), dtype=torch.int32, device=device
    )
    buffers["sample_weights"] = torch.empty(
        (max_points, ncmp, 6), dtype=torch.float32, device=device
    )
    buffers["sample_accum"] = torch.empty(
        (chunk_steps, max_points, ncmp), dtype=torch.float32, device=device
    )

    # Point mask used by fused RK: bit 0 = source, bit 1 = PML.
    mask_cpu = torch.zeros(siz_icmp, dtype=torch.uint8)
    mask_view = mask_cpu.view(nz, ny, nx)
    for idim in range(3):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            if int(pd["is_pml"]) != 1:
                continue
            mask_view[
                int(pd["nk1"]):int(pd["nk2"]) + 1,
                int(pd["nj1"]):int(pd["nj2"]) + 1,
                int(pd["ni1"]):int(pd["ni2"]) + 1,
            ] |= 2
    ext_indx = source.get("ext_indx")
    ext_num = source.get("ext_num")
    max_ext = int(
        source.get("max_ext", 0).item()
        if isinstance(source.get("max_ext"), torch.Tensor)
        else source.get("max_ext", 0)
    )
    unique_idx = torch.empty(0, dtype=torch.int64)
    total_number = source.get("total_number", 0)
    if isinstance(total_number, torch.Tensor):
        total_number = int(total_number.item())
    if (ext_indx is not None and ext_num is not None and
            max_ext > 0 and int(total_number) > 0):
        ei = torch.as_tensor(ext_indx).reshape(-1).to(dtype=torch.int64)
        en = torch.as_tensor(ext_num).reshape(-1).to(dtype=torch.int64)
        total_ext = int(en.numel()) * max_ext
        if en.numel() > 0 and ei.numel() > 0:
            valid = torch.zeros(total_ext, dtype=torch.bool)
            for i, num in enumerate(en.tolist()):
                if num > 0:
                    valid[i * max_ext:i * max_ext + int(num)] = True
            idx = ei[:total_ext][valid]
            if idx.numel() > 0:
                if int(idx.min()) < 0 or int(idx.max()) >= siz_icmp:
                    raise RuntimeError("source footprint index out of range")
                mask_cpu[idx.long()] |= 1
                unique_idx = torch.unique(idx, sorted=True)
    buffers["source_mask"] = _to_gpu(mask_cpu, torch.uint8, device)
    buffers["source_combine_index"] = _to_gpu(
        unique_idx.to(torch.int32), torch.int32, device
    )

    # Snapshot frame staging tensors, shape [max_frames, ncomp, frame_elems].
    steps = int(params.get("steps", 0))
    ni_l, nj_l, nk_l = int(inputs.ni), int(inputs.nj), int(inputs.nk)
    gi0 = int(getattr(inputs, "gi0", 0))
    gj0 = int(getattr(inputs, "gj0", 0))
    gk0 = int(getattr(inputs, "gk0", 0))
    global_ni = int(getattr(inputs, "global_ni", ni_l))
    global_nj = int(getattr(inputs, "global_nj", nj_l))
    global_nk = int(getattr(inputs, "global_nk", nk_l))
    for si, snap in enumerate(params.get("snapshots", [])):
        start_i = int(snap["start_i"])
        start_j = int(snap["start_j"])
        start_k = int(snap["start_k"])
        count_i = int(snap["count_i"])
        count_j = int(snap["count_j"])
        count_k = int(snap["count_k"])
        inc_i = int(snap["inc_i"])
        inc_j = int(snap["inc_j"])
        inc_k = int(snap["inc_k"])
        gi1, ngi, _ = _scan_global(start_i, count_i, inc_i, global_ni)
        gj1, ngj, _ = _scan_global(start_j, count_j, inc_j, global_nj)
        gk1, ngk, _ = _scan_global(start_k, count_k, inc_k, global_nk)
        if ngi <= 0 or ngj <= 0 or ngk <= 0:
            buffers[f"snapshot_{si}_frames"] = torch.empty(
                (0,), dtype=torch.float32, device=device
            )
            continue
        local_ni, _ = _local_block_counts(gi1, ngi, inc_i, gi0, gi0 + ni_l)
        local_nj, _ = _local_block_counts(gj1, ngj, inc_j, gj0, gj0 + nj_l)
        local_nk, _ = _local_block_counts(gk1, ngk, inc_k, gk0, gk0 + nk_l)
        ncomp = 0
        is_acoustic = int(md.kind) == 1
        if int(snap.get("save_velocity", 0)) == 1:
            ncomp += 3
        if int(snap.get("save_stress", 0)) == 1:
            ncomp += 1 if is_acoustic else 6
        if int(snap.get("save_strain", 0)) == 1 and not is_acoustic:
            ncomp += 6
        it1 = int(snap.get("time_start", 0))
        dit = int(snap.get("time_incre", 1))
        max_frames = _max_snapshot_frames(it1, dit, steps, chunk_steps)
        frame_elems = local_ni * local_nj * local_nk
        if ncomp > 0 and max_frames > 0 and frame_elems > 0:
            buffers[f"snapshot_{si}_frames"] = torch.empty(
                (max_frames, ncomp, frame_elems),
                dtype=torch.float32,
                device=device,
            )
        else:
            buffers[f"snapshot_{si}_frames"] = torch.empty(
                (0,), dtype=torch.float32, device=device
            )

    return buffers
