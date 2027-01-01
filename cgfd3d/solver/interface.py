"""Simulation ABI version and flat pointer-table setup (3D)."""

from __future__ import annotations

from typing import Any, Dict

import torch

from .contract import solver_ncmp
from .scaling import SCALE_VECTOR_LEN

ABI_VERSION = 2

_METRIC_NAMES = (
    "jac",
    "xi_x", "xi_y", "xi_z",
    "eta_x", "eta_y", "eta_z",
    "zeta_x", "zeta_y", "zeta_z",
)

_MEDIUM_KEYS = (
    "rho", "kappa", "lambda", "mu",
    "c11", "c13", "c15", "c33", "c35", "c55", "c66",
)


def _scalar_int(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.item())
    return int(value)


def _buffer_ptr(
    buffers: Dict[str, torch.Tensor],
    key: str,
    *,
    required: bool = True,
    dtype: torch.dtype = torch.float32,
) -> tuple[int, int]:
    tensor = buffers.get(key)
    if tensor is None:
        if required:
            raise RuntimeError(f"missing device buffer: {key}")
        return 0, 0
    if not tensor.is_cuda:
        raise RuntimeError(f"device buffer is not on CUDA: {key}")
    if not tensor.is_contiguous():
        raise RuntimeError(f"device buffer is not contiguous: {key}")
    if tensor.dtype != dtype:
        raise RuntimeError(
            f"device buffer {key} has dtype {tensor.dtype}, expected {dtype}"
        )
    numel = int(tensor.numel())
    if numel == 0:
        return 0, 0
    return int(tensor.data_ptr()), numel


def _active_medium_names(md, medium_kind: int) -> set:
    names = set(md.component_names())
    if medium_kind == 1:
        active = {"rho", "kappa"}
    elif medium_kind == 2:
        active = {"rho", "lambda", "mu"}
    elif medium_kind == 3:
        active = {"rho", "c11", "c13", "c33", "c55", "c66"}
    elif medium_kind == 4:
        active = set(names)
    elif medium_kind == 5:
        visco_kind = int(getattr(md, "visco_kind", 0))
        if visco_kind == 1:
            active = {"rho", "lambda", "mu", "Qs"}
        else:
            n = int(getattr(md, "nmaxwell", 0))
            active = {"rho", "lambda", "mu", "Qp", "Qs"}
            for m in range(n):
                active.add(f"Ylam{m + 1}")
                active.add(f"Ymu{m + 1}")
    else:
        raise RuntimeError(f"unsupported medium kind: {medium_kind}")
    missing = active - names
    if missing:
        raise RuntimeError(
            "medium component names do not match medium kind; missing "
            + ", ".join(sorted(missing))
        )
    return active


def simulation_setup(
    inputs, md, params: Dict[str, Any], buffers: Dict[str, torch.Tensor]
) -> tuple[list[int], list[float], list[int], list[str]]:
    """Flatten primitive setup metadata and device pointers for the extension."""
    ncmp = solver_ncmp(md)
    ni, nj, nk = int(inputs.ni), int(inputs.nj), int(inputs.nk)
    nx, ny, nz = int(inputs.nx), int(inputs.ny), int(inputs.nz)
    siz_icmp = nx * ny * nz
    source = getattr(inputs, "source", None) or {}
    boundary = params["boundary"]
    bdata = params["boundary_data"]
    pml_rows = bdata["pml"]
    top_free = int(boundary["z_top"]["free_surf"]) == 1
    medium_kind = _scalar_int(md.kind)
    visco_kind = int(getattr(md, "visco_kind", 0))
    nmaxwell = int(getattr(md, "nmaxwell", 0))
    qs_freq = float(getattr(
        md, "visco_Qs_freq", params.get("Qs_freq", 0.0)
    ))
    steps = int(params["steps"])
    chunk_steps = int(params.get("chunk_steps", 10))
    dt = float(params["dt"])
    t0 = float(params.get("t0", 0.0))
    ablexp_enable = int(bdata.get("is_enable_ablexp", 0))
    lowmem = bool(params.get("lowmem_fp16", False))
    wave_tensor = buffers.get("wave")
    if wave_tensor is not None and wave_tensor.dtype == torch.float16:
        lowmem = True

    src_total = _scalar_int(source.get("total_number", 0))
    src_max_nt = _scalar_int(source.get("max_nt", 0))
    src_stf_window_nt = _scalar_int(
        source.get("stf_window_nt", src_max_nt)
    )
    src_max_stage = _scalar_int(source.get("max_stage", 0))
    src_max_ext = _scalar_int(source.get("max_ext", 0))
    src_force = _scalar_int(source.get("force_actived", 0))
    src_moment = _scalar_int(source.get("moment_actived", 0))
    if src_force == 1 and src_moment == 1:
        raise ValueError(
            "force and moment sources cannot coexist; "
            "source mechanism must be force or moment"
        )
    combine_tensor = buffers.get("source_combine_index")
    combine_count = (
        int(combine_tensor.numel())
        if combine_tensor is not None and src_total > 0 else 0
    )
    sample_index = buffers["sample_index"]
    sample_accum = buffers["sample_accum"]
    accum_stride = 0
    if chunk_steps > 0 and int(sample_accum.numel()) % chunk_steps == 0:
        accum_stride = int(sample_accum.numel()) // chunk_steps

    # PML face geometry and auxiliary block offsets (relative to aux row).
    pml_aux_layer_len = 0
    pml_rows_meta = []
    for idim in range(3):
        for iside in range(2):
            pd = pml_rows[idim][iside]
            is_pml = int(pd["is_pml"])
            num_layers = int(pd["num_layers"])
            pni1, pni2 = int(pd["ni1"]), int(pd["ni2"])
            pnj1, pnj2 = int(pd["nj1"]), int(pd["nj2"])
            pnk1, pnk2 = int(pd["nk1"]), int(pd["nk2"])
            if is_pml == 1:
                aux_siz = (pni2 - pni1 + 1) * (pnj2 - pnj1 + 1) * (
                    pnk2 - pnk1 + 1
                )
                off = pml_aux_layer_len
                pml_aux_layer_len += ncmp * aux_siz
            else:
                off = 0
            pml_rows_meta.append((
                is_pml, num_layers, pni1, pni2, pnj1, pnj2,
                pnk1, pnk2, off,
            ))

    vi: list[int] = [
        ni, nj, nk, nx, ny, nz,
        int(inputs.ni1), int(inputs.ni2),
        int(inputs.nj1), int(inputs.nj2),
        int(inputs.nk1), int(inputs.nk2),
        int(inputs.fdx_nghosts), int(inputs.fdy_nghosts),
        int(inputs.fdz_nghosts),
        int(getattr(inputs, "global_ni", ni)),
        int(getattr(inputs, "global_nj", nj)),
        int(getattr(inputs, "global_nk", nk)),
        int(getattr(inputs, "gi0", 0)),
        int(getattr(inputs, "gj0", 0)),
        int(getattr(inputs, "gk0", 0)),
        int(getattr(inputs, "mpi_rank", 0)),
        int(getattr(inputs, "mpi_size", 1)),
        1 if bool(getattr(inputs, "mpi_launched", False)) else 0,
        int(getattr(inputs, "neigh_x_low", -1)),
        int(getattr(inputs, "neigh_x_high", -1)),
        int(getattr(inputs, "neigh_y_front", -1)),
        int(getattr(inputs, "neigh_y_back", -1)),
        int(getattr(inputs, "neigh_z_low", -1)),
        int(getattr(inputs, "neigh_z_high", -1)),
        medium_kind, visco_kind, nmaxwell, steps, chunk_steps,
        src_total, src_stf_window_nt, src_max_stage, src_max_ext,
        src_force, src_moment, combine_count,
        1 if top_free else 0,
        int(sample_index.numel()),
        accum_stride,
        ablexp_enable,
        1 if lowmem else 0,
    ]
    vf: list[float] = [dt, t0, qs_freq]
    names: list[str] = []

    # ------------------------------------------------------------------
    # Finite-difference metadata (same order as the C++ parser)
    # ------------------------------------------------------------------
    fd = inputs.fd
    fdx_len = fd.pair_fdx_len.to(torch.int64).cpu()
    fdy_len = fd.pair_fdy_len.to(torch.int64).cpu()
    fdz_len = fd.pair_fdz_len.to(torch.int64).cpu()
    fdx_indx = fd.pair_fdx_indx.to(torch.int64).cpu()
    fdy_indx = fd.pair_fdy_indx.to(torch.int64).cpu()
    fdz_indx = fd.pair_fdz_indx.to(torch.int64).cpu()
    num_pairs = int(fd.num_of_pairs)
    num_stages = int(fd.num_rk_stages)
    num_ops = int(fd.num_of_fdx_op)
    kmax = 5
    if (tuple(fdx_len.shape) != (num_pairs, num_stages, num_ops) or
            tuple(fdy_len.shape) != (num_pairs, num_stages, num_ops) or
            tuple(fdz_len.shape) != (num_pairs, num_stages, num_ops) or
            tuple(fdx_indx.shape) != (num_pairs, num_stages, num_ops, kmax) or
            tuple(fdy_indx.shape) != (num_pairs, num_stages, num_ops, kmax) or
            tuple(fdz_indx.shape) != (num_pairs, num_stages, num_ops, kmax)):
        raise RuntimeError("fd table shape mismatch")
    vi.extend([num_pairs, num_stages, num_ops, kmax])

    def _dir(first: int) -> int:
        if first == -3:
            return 0
        if first == -1:
            return 1
        raise RuntimeError("unexpected DRP stencil orientation")

    vi.extend(int(x) for x in fdx_len.reshape(-1).tolist())
    for ip in range(num_pairs):
        for ist in range(num_stages):
            vi.append(_dir(int(fdx_indx[ip, ist, num_ops - 1, 0])))
    vi.extend(int(x) for x in fdy_len.reshape(-1).tolist())
    for ip in range(num_pairs):
        for ist in range(num_stages):
            vi.append(_dir(int(fdy_indx[ip, ist, num_ops - 1, 0])))
    vi.extend(int(x) for x in fdz_len.reshape(-1).tolist())
    for ip in range(num_pairs):
        for ist in range(num_stages):
            vi.append(_dir(int(fdz_indx[ip, ist, num_ops - 1, 0])))
    fdz_last = []
    for ip in range(num_pairs):
        for ist in range(num_stages):
            for ilay in range(num_ops):
                ln = int(fdz_len[ip, ist, ilay])
                fdz_last.append(int(fdz_indx[ip, ist, ilay, ln - 1]))
    vi.extend(fdz_last)

    # PML face descriptors.
    vi.append(int(pml_aux_layer_len))
    for meta in pml_rows_meta:
        vi.extend(int(v) for v in meta)

    # Stations: name, (i,j,k), (x,y,z,di,dj,dk).
    stations = params.get("stations", [])
    vi.append(len(stations))
    for st in stations:
        names.append(str(st["name"]))
        vi.extend([int(st["i"]), int(st["j"]), int(st["k"])])
        vf.extend([
            float(st["x"]), float(st["y"]), float(st["z"]),
            float(st["di"]), float(st["dj"]), float(st["dk"]),
        ])

    # Receiver lines: header then local coordinate slots.
    lines = params.get("lines", [])
    vi.append(len(lines))
    for line in lines:
        names.append(str(line["name"]))
        coords = line.get("coords", [])
        vi.extend([
            int(line["start_i"]), int(line["start_j"]),
            int(line["start_k"]),
            int(line["inc_i"]), int(line["inc_j"]), int(line["inc_k"]),
            int(line["count"]), len(coords),
        ])
        for coord in coords:
            vi.append(int(coord[0]))
            vf.extend([float(coord[1]), float(coord[2]), float(coord[3])])

    # Snapshots: name and 15 integers including staging buffer numel.
    snapshots = params.get("snapshots", [])
    vi.append(len(snapshots))
    snap_ptr_keys = []
    for sn, snap in enumerate(snapshots):
        names.append(str(snap["name"]))
        key = f"snapshot_{sn}_frames"
        snap_ptr_keys.append(key)
        numel = int(buffers[key].numel()) if key in buffers else 0
        vi.extend([
            int(snap["start_i"]), int(snap["start_j"]), int(snap["start_k"]),
            int(snap["count_i"]), int(snap["count_j"]), int(snap["count_k"]),
            int(snap["inc_i"]), int(snap["inc_j"]), int(snap["inc_k"]),
            int(snap["time_start"]), int(snap["time_incre"]),
            int(snap["save_velocity"]), int(snap["save_stress"]),
            int(snap["save_strain"]), numel,
        ])

    # ------------------------------------------------------------------
    # Device pointer table (fixed order matching BufferIndex in C++)
    # ------------------------------------------------------------------
    nsta_count = len(stations)
    nline_count = sum(int(line.get("count", 0)) for line in lines)
    max_points = nsta_count + nline_count
    raw_cap = (nsta_count * 8 + nline_count) * ncmp
    ptrs: list[int] = []

    def add(key: str, *, required: bool = True,
            dtype: torch.dtype = torch.float32,
            expected: int | None = None) -> int:
        addr, numel = _buffer_ptr(
            buffers, key, required=required, dtype=dtype
        )
        if expected is not None and numel != expected:
            if required or numel != 0:
                raise RuntimeError(
                    f"device buffer {key} has {numel} elements, "
                    f"expected {expected}"
                )
        ptrs.append(addr)
        return numel

    wave_dtype = torch.float16 if lowmem else torch.float32
    coef_dtype = torch.float16 if lowmem else torch.float32
    add("wave", dtype=wave_dtype, expected=4 * ncmp * siz_icmp)
    add("pml_aux", required=False, expected=4 * pml_aux_layer_len)
    for name in _METRIC_NAMES:
        add(f"metric_{name}", dtype=coef_dtype, expected=siz_icmp)
    active_medium = _active_medium_names(md, medium_kind)
    for name in _MEDIUM_KEYS:
        if name in active_medium:
            add(f"medium_{name}", dtype=coef_dtype, expected=siz_icmp)
        else:
            ptrs.append(0)
    src_next = src_total * src_max_ext
    src_ntime = src_total * src_stf_window_nt * src_max_stage
    add("source_mask", dtype=torch.uint8, expected=siz_icmp)
    add("source_combine_index", required=False, dtype=torch.int32)
    add("source_it_begin", dtype=torch.int32, expected=src_total)
    add("source_it_end", dtype=torch.int32, expected=src_total)
    add("source_ext_num", dtype=torch.int32, expected=src_total)
    add("source_ext_indx", dtype=torch.int32, expected=src_next)
    add("source_ext_coef", expected=src_next)
    for key in ("source_Fx", "source_Fy", "source_Fz"):
        if src_force == 1:
            add(key, expected=src_ntime)
        else:
            ptrs.append(0)
    for key in (
        "source_Mxx", "source_Myy", "source_Mzz",
        "source_Mxy", "source_Mxz", "source_Myz",
    ):
        if src_moment == 1:
            add(key, expected=src_ntime)
        else:
            ptrs.append(0)
    mat_len = nx * ny * 9
    if top_free:
        add("boundary_matVx2Vz", expected=mat_len)
        add("boundary_matVy2Vz", expected=mat_len)
    else:
        add("boundary_matVx2Vz", required=False, expected=mat_len)
        add("boundary_matVy2Vz", required=False, expected=mat_len)
    add("boundary_matD", required=False)
    for idim in range(3):
        for iside in range(2):
            prefix = f"boundary_pml_{idim}_{iside}"
            pd = pml_rows[idim][iside]
            active = int(pd["is_pml"]) == 1
            expected = int(pd["num_layers"]) + 1 if active else None
            for key in ("A", "B", "D"):
                add(f"{prefix}_{key}", required=active, expected=expected)
    fd_sizes = {
        "indx": num_pairs * num_stages * num_ops * kmax,
        "coef": num_pairs * num_stages * num_ops * kmax,
        "shift": num_pairs * num_stages * num_ops * kmax,
        "len": num_pairs * num_stages * num_ops,
    }
    for axis in ("fdx", "fdy", "fdz"):
        add(f"fd_{axis}_indx", dtype=torch.int32, expected=fd_sizes["indx"])
        add(f"fd_{axis}_coef", expected=fd_sizes["coef"])
        add(f"fd_{axis}_shift", dtype=torch.int64, expected=fd_sizes["shift"])
        add(f"fd_{axis}_len", dtype=torch.int32, expected=fd_sizes["len"])
    mpi_size = int(getattr(inputs, "mpi_size", 1))
    halo_sizes = {
        "halo_send_x": 2 * ncmp * nz * ny * 3,
        "halo_recv_x": 2 * ncmp * nz * ny * 3,
        "halo_send_y": 2 * ncmp * nz * 3 * nx,
        "halo_recv_y": 2 * ncmp * nz * 3 * nx,
        "halo_send_z": 2 * ncmp * 3 * ny * nx,
        "halo_recv_z": 2 * ncmp * 3 * ny * nx,
    }
    for key, expected in halo_sizes.items():
        add(key, required=mpi_size > 1, expected=expected)
    add("sample_index", dtype=torch.int32, expected=raw_cap)
    add("sample_weights", required=False,
        expected=max_points * ncmp * 6)
    add("sample_accum", expected=chunk_steps * max_points * ncmp)
    add("boundary_ablexp_Ex", required=False, expected=nx)
    add("boundary_ablexp_Ey", required=False, expected=ny)
    add("boundary_ablexp_Ez", required=False, expected=nz)
    add("scales", required=False, dtype=torch.float32,
        expected=(SCALE_VECTOR_LEN if lowmem else None))
    for key in snap_ptr_keys:
        add(key, required=False)
    extra_keys: list[str] = []
    if medium_kind == 4:
        extra_keys = [
            "c12", "c14", "c16",
            "c22", "c23", "c24", "c25", "c26",
            "c34", "c36",
            "c44", "c45", "c46",
            "c56",
        ]
    elif medium_kind == 5 and visco_kind == 2:
        extra_keys = ["Qp", "Qs", "wl"]
        for m in range(nmaxwell):
            extra_keys.extend([f"Ylam{m + 1}", f"Ymu{m + 1}"])
    elif medium_kind == 5 and visco_kind == 1:
        extra_keys = ["Qs"]
    def _medium_dtype(name: str) -> torch.dtype:
        if not lowmem:
            return torch.float32
        if name == "wl" or name.startswith("Ylam") or name.startswith("Ymu"):
            return torch.float32
        return torch.float16

    for name in extra_keys:
        expected = nmaxwell if name == "wl" else siz_icmp
        add(f"medium_{name}", dtype=_medium_dtype(name), expected=expected)
    return vi, vf, ptrs, names
