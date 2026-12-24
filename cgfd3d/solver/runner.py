"""High-level orchestration of the 3D elastic isotropic solver."""

from __future__ import annotations

import math
import os
import time
import warnings
from typing import Any, Dict, Optional

import torch

from .. import _cuda as _core
from .. import fd as fd_mod
from .. import source as source_mod
from ..boundary import prepare_boundary
from ..config.models import SimulationConfig
from ..io import source as source_io
from ..io.station import (
    merge_station_claims,
    parse_station_file,
    receiver_line_params,
)
from ..locate import resolve_stations
from ..numeric import f32
from ..parallel import ParallelContext, local_boundary_dict
from .allocation import allocate_device_buffers
from .contract import solver_ncmp, validate_metadata
from .distributed import (
    HaloExchange,
    complete_parallel_metadata,
    gather_chunk_outputs,
)
from .inputs import SolverInputs
from .interface import ABI_VERSION
from .outputs import (
    OutputWriters,
    estimate_snapshot_bytes,
    write_pgvad_file,
)
from .progress import (
    log_detail,
    log_diagnostic,
    log_info,
    set_log_enabled,
)
from .scaling import WAVE_STORAGE_TARGET_EXPONENT, scale_from_estimate
from .setup import prepare_grid, prepare_medium, prepare_metric
from .state import WaveLevels
from .time import resolve_time


STAGE_FIRST = 0
STAGE_MIDDLE = 1
STAGE_FINAL = 2


def _check_core_abi() -> None:
    core_abi = getattr(_core, "ABI_VERSION", None)
    if core_abi != ABI_VERSION:
        raise RuntimeError(
            "cgfd3d._cuda ABI mismatch (extension ABI "
            + repr(core_abi) + ", Python ABI " + str(ABI_VERSION)
            + "); rebuild the extension with "
            "`python3 setup.py build_ext --inplace`"
        )


def _stage_kind(istage: int, nstages: int) -> int:
    if istage == 0:
        return STAGE_FIRST
    if istage == nstages - 1:
        return STAGE_FINAL
    return STAGE_MIDDLE


def run_rk_stage(sim, fd_tables, dt: float, it: int, istage: int,
                 levels: WaveLevels, halo=None) -> None:
    """Run one RK stage in the reference operator/halo order."""
    nstages = int(fd_tables.num_rk_stages)
    stage_kind = _stage_kind(istage, nstages)
    dt32 = f32(float(dt))
    coef_b = f32(float(dt32) * float(fd_tables.rk_b[istage]))
    if stage_kind in (STAGE_FIRST, STAGE_MIDDLE):
        coef_a = f32(float(dt32) * float(fd_tables.rk_a[istage]))
    else:
        coef_a = 0.0
    if halo is not None:
        halo.begin()
    sim.onestage(it, istage, float(coef_a), float(coef_b), stage_kind)
    if stage_kind == STAGE_MIDDLE:
        if hasattr(sim, "lowmem") and sim.lowmem():
            sim.lowmem_rk_combine_tmp(float(coef_a))
        else:
            levels.rk_combine_tmp(coef_a)
    elif stage_kind == STAGE_FINAL:
        if hasattr(sim, "apply_ablexp"):
            sim.apply_ablexp()
        else:
            levels.apply_ablexp()
    if halo is not None:
        halo.send(stage_kind)
        halo.finish(stage_kind)


def run_time_step(sim, fd_tables, dt: float, it: int,
                  levels: WaveLevels, halo=None) -> None:
    """Advance one time step using the Python orchestration loop."""
    for istage in range(int(fd_tables.num_rk_stages)):
        run_rk_stage(sim, fd_tables, dt, it, istage, levels, halo=halo)
    sim.sample_step(it)
    levels.rotate_levels()
    if levels.aux is not None:
        sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs,
            levels.aux_end,
        )
    else:
        sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)


def _load_input_records(cfg: SimulationConfig):
    src_cfg = source_io.parse_source_file(cfg.source_file)
    stations = (
        parse_station_file(cfg.station_file) if cfg.station_file else []
    )
    return src_cfg, stations


def _localize_sources(gd, src_cfg, ni: int, nj: int, nk: int, parallel,
                      t0: float, dt: float, fd_tables):
    if int(src_cfg.is_coord) == 0:
        src_locs = source_mod.localize_sources_index(
            src_cfg, (ni, nj, nk)
        )
    else:
        local_claims = source_mod.localize_sources_local(gd, src_cfg)
        parts = (
            parallel.allgather(local_claims)
            if parallel is not None else [local_claims]
        )
        src_locs = source_mod.gather_source_claims(
            parts, len(src_cfg.sources)
        )
    src_data = source_mod.build_local_source_data(
        gd, (ni, nj, nk), src_locs, src_cfg, float(t0), float(dt),
        fd_tables.rk_rhs_time,
    )
    skipped_sources = [
        idx for idx, inside in enumerate(src_locs["inside"])
        if inside != 1
    ]
    located_indices = [
        idx for idx, inside in enumerate(src_locs["inside"])
        if inside == 1
    ]
    return {
        "data": src_data,
        "skipped": skipped_sources,
        "located_indices": located_indices,
        "si": [src_locs["si"][idx] for idx in located_indices],
        "sj": [src_locs["sj"][idx] for idx in located_indices],
        "sk": [src_locs["sk"][idx] for idx in located_indices],
        "sx_inc": [src_locs["sx_inc"][idx] for idx in located_indices],
        "sy_inc": [src_locs["sy_inc"][idx] for idx in located_indices],
        "sz_inc": [src_locs["sz_inc"][idx] for idx in located_indices],
        "it": [
            source_mod.source_time_range(
                src_cfg.sources[idx], float(t0), float(dt),
                src_data.max_nt,
            )
            for idx in located_indices
        ],
    }


def _log_source_localization(cfg: SimulationConfig, src_cfg,
                             source_info, verbose: int) -> None:
    skipped_sources = source_info["skipped"]
    located_indices = source_info["located_indices"]
    if skipped_sources:
        warnings.warn(
            "source(s) outside calculation area skipped: "
            + ", ".join(str(idx) for idx in skipped_sources),
            RuntimeWarning,
            stacklevel=2,
        )
    log_detail(
        f"source: file={cfg.source_file}, event={src_cfg.evtnm}, "
        f"requested={src_cfg.in_num_source}, located={len(located_indices)}, "
        f"skipped={len(skipped_sources)}, stf_given={src_cfg.stf_given}",
        verbose,
    )
    log_detail("src located results:", verbose)
    for idx in range(len(located_indices)):
        extra = (
            f", it=[{source_info['it'][idx][0]},"
            f"{source_info['it'][idx][1]}]"
        )
        log_detail(
            f"-- {idx}: indx=({source_info['si'][idx]},"
            f"{source_info['sj'][idx]},{source_info['sk'][idx]}), "
            f"inc=({source_info['sx_inc'][idx]:.6f},"
            f"{source_info['sy_inc'][idx]:.6f},"
            f"{source_info['sz_inc'][idx]:.6f}){extra}",
            verbose,
        )


def _claim_stations(gd, stations, ni: int, nj: int, nk: int, parallel):
    local_st = resolve_stations(
        gd, stations, local_claim=True, global_shape=(ni, nj, nk)
    )
    station_parts = (
        parallel.allgather(local_st["stations"])
        if parallel is not None else [local_st["stations"]]
    )
    return merge_station_claims(station_parts, stations)


def _warn_receiver_lines(cfg: SimulationConfig, ni: int, nj: int,
                         nk: int) -> None:
    for line in cfg.receiver_lines:
        outside = 0
        for ipt in range(line.count):
            gi = line.start[0] + ipt * line.increment[0]
            gj = line.start[1] + ipt * line.increment[1]
            gk = line.start[2] + ipt * line.increment[2]
            if (gi < 0 or gi >= ni or gj < 0 or gj >= nj or
                    gk < 0 or gk >= nk):
                outside += 1
        if outside == 0 and line.count > 0:
            continue
        if outside == line.count:
            warnings.warn(
                f"receiver line {line.name!r} has no points inside "
                "calculation area; skipped",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"receiver line {line.name!r}: {outside} of {line.count} "
                "points outside calculation area skipped",
                RuntimeWarning,
                stacklevel=2,
            )


def _prepare_boundary_data(cfg: SimulationConfig, inputs, md, dt: float,
                           parallel):
    boundary_params = (
        local_boundary_dict(cfg.boundaries, parallel.physical)
        if parallel is not None else cfg.boundaries.to_dict()
    )
    boundary_data = prepare_boundary(
        boundary_params, inputs, md, float(dt), parallel=parallel
    )
    return boundary_params, boundary_data


def _analytic_wavelet_l1(src_cfg, rec, dt: float) -> float:
    """Integral of |wavelet(t)| over the source duration (cached)."""
    cache = getattr(_analytic_wavelet_l1, "_cache", None)
    if cache is None:
        cache = {}
        _analytic_wavelet_l1._cache = cache
    name = str(rec.get("wavelet_name", ""))
    coefs = tuple(float(v) for v in rec.get("coefs", []) or [])
    length = float(src_cfg.stf_length)
    key = (name, coefs, length)
    if key in cache:
        return cache[key]
    if name == "" or length <= 0.0:
        cache[key] = 0.0
        return 0.0
    n = max(256, min(4001, int(length / max(float(dt), 1e-12) * 4) + 1))
    wsum = 0.0
    for i in range(n):
        t = length * float(i) / float(n - 1)
        wsum += abs(float(source_mod.cal_wavelet(t, name, coefs)))
    value = wsum * length / float(n - 1)
    cache[key] = value
    return value


def _source_impulse_from_config(src_cfg, dt: float):
    """Estimate max force and moment source impulses from global config."""
    force_imp = 0.0
    moment_imp = 0.0
    stf_given = int(getattr(src_cfg, "stf_given", 0))
    stf_dt = float(getattr(src_cfg, "stf_dt", 0.0))
    for rec in getattr(src_cfg, "sources", []) or []:
        if stf_given == 1:
            for key in ("f1", "f2", "f3"):
                arr = rec.get(key)
                if arr is None:
                    continue
                t = torch.as_tensor(arr).detach().to(
                    device="cpu", dtype=torch.float32
                )
                if int(t.numel()) > 0:
                    force_imp = max(
                        force_imp, float(t.abs().sum().item()) * stf_dt
                    )
            for key in ("m11", "m22", "m33", "m12", "m13", "m23"):
                arr = rec.get(key)
                if arr is None:
                    continue
                t = torch.as_tensor(arr).detach().to(
                    device="cpu", dtype=torch.float32
                )
                if int(t.numel()) > 0:
                    moment_imp = max(
                        moment_imp, float(t.abs().sum().item()) * stf_dt
                    )
        else:
            wl1 = _analytic_wavelet_l1(src_cfg, rec, dt)
            if wl1 <= 0.0:
                continue
            fcoef = max(
                abs(float(rec.get("fx", 0.0) or 0.0)),
                abs(float(rec.get("fy", 0.0) or 0.0)),
                abs(float(rec.get("fz", 0.0) or 0.0)),
            )
            mcoef = max(
                abs(float(rec.get("mxx", 0.0) or 0.0)),
                abs(float(rec.get("myy", 0.0) or 0.0)),
                abs(float(rec.get("mzz", 0.0) or 0.0)),
                abs(float(rec.get("mxy", 0.0) or 0.0)),
                abs(float(rec.get("mxz", 0.0) or 0.0)),
                abs(float(rec.get("myz", 0.0) or 0.0)),
            )
            force_imp = max(force_imp, fcoef * wl1)
            moment_imp = max(moment_imp, mcoef * wl1)
    return force_imp, moment_imp


def _local_mean_positive(tensor):
    t = torch.as_tensor(tensor, dtype=torch.float32).reshape(-1)
    mask = torch.isfinite(t) & (t > 1e-30)
    if not bool(mask.any()):
        return 0.0, 0
    vals = t[mask]
    return float(vals.sum().item()), int(vals.numel())


def _global_mean_positive(tensor, parallel):
    total, count = _local_mean_positive(tensor)
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        parts = parallel.allgather((total, count))
        total = float(sum(p[0] for p in parts))
        count = int(sum(p[1] for p in parts))
    return (total / count) if count > 0 else 0.0


def _medium_impedance(md) -> float:
    rho = torch.as_tensor(
        md.raw_component("rho"), dtype=torch.float32
    )
    kind = int(md.kind)
    if kind == 1:
        kappa = torch.as_tensor(
            md.raw_component("kappa"), dtype=torch.float32
        )
        prod = rho * kappa
    elif kind in (2, 5):
        lam = torch.as_tensor(
            md.raw_component("lambda"), dtype=torch.float32
        )
        mu = torch.as_tensor(md.raw_component("mu"), dtype=torch.float32)
        prod = rho * (lam + 2.0 * mu)
    elif kind == 3:
        c11 = torch.as_tensor(
            md.raw_component("c11"), dtype=torch.float32
        )
        c33 = torch.as_tensor(
            md.raw_component("c33"), dtype=torch.float32
        )
        prod = rho * torch.maximum(c11, c33)
    else:
        diag = []
        for name in ("c11", "c22", "c33"):
            if name in md.component_names():
                diag.append(torch.as_tensor(
                    md.raw_component(name), dtype=torch.float32
                ))
        if not diag:
            return 0.0
        c_diag = diag[0]
        for arr in diag[1:]:
            c_diag = torch.maximum(c_diag, arr)
        prod = rho * c_diag
    mask = torch.isfinite(prod) & (prod > 0.0)
    if not bool(mask.any()):
        return 0.0
    return float(torch.sqrt(prod[mask]).max().item())


def _static_wave_scales(inputs, md, src_cfg, dt: float, parallel=None,
                        verbose: int = 1) -> list[float]:
    """Static FP16 wavefield scales derived from source and medium data."""
    ncmp = solver_ncmp(md)
    rho_ref = _global_mean_positive(md.raw_component("rho"), parallel)
    if not math.isfinite(rho_ref) or rho_ref <= 0.0:
        rho_ref = 1.0
    slw_ref = 1.0 / rho_ref
    z_local = _medium_impedance(md)
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        z_ref = float(parallel.allreduce_max(z_local))
    else:
        z_ref = float(z_local)
    if not math.isfinite(z_ref) or z_ref <= 0.0:
        z_ref = 1.0
    jac_ref = _global_mean_positive(inputs.jac, parallel)
    if not math.isfinite(jac_ref) or jac_ref <= 0.0:
        jac_ref = 1.0

    is_root = parallel is None or int(getattr(parallel, "rank", 0)) == 0
    scales = None
    if is_root:
        force_imp, moment_imp = _source_impulse_from_config(src_cfg, dt)
        sigma_est_moment = moment_imp / jac_ref
        v_est_force = force_imp / jac_ref * slw_ref
        sigma_est_force = z_ref * v_est_force
        v_est_moment = sigma_est_moment / z_ref
        sigma_est = max(sigma_est_moment, sigma_est_force)
        v_est = max(v_est_force, v_est_moment)
        vel_scale = scale_from_estimate(
            v_est, WAVE_STORAGE_TARGET_EXPONENT
        )
        stress_scale = scale_from_estimate(
            sigma_est, WAVE_STORAGE_TARGET_EXPONENT
        )
        j_est = v_est * rho_ref / z_ref
        j_scale = scale_from_estimate(
            j_est, WAVE_STORAGE_TARGET_EXPONENT
        )
        if ncmp == 4:
            scales = [vel_scale, vel_scale, vel_scale, stress_scale]
        else:
            scales = ([vel_scale, vel_scale, vel_scale]
                      + [stress_scale] * 6)
            if ncmp > 9:
                scales += [j_scale] * (ncmp - 9)
        log_detail(
            "lowmem fp16 static scales: "
            f"rho_ref={rho_ref:.4g}, Z_ref={z_ref:.4g}, "
            f"jac_ref={jac_ref:.4g}, force_imp={force_imp:.4g}, "
            f"moment_imp={moment_imp:.4g}, v_est={v_est:.4g}, "
            f"sigma_est={sigma_est:.4g}, vel_scale={vel_scale:.4g}, "
            f"stress_scale={stress_scale:.4g}, j_est={j_est:.4g}, "
            f"j_scale={j_scale:.4g}",
            verbose,
        )
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        scales = parallel.comm.bcast(scales, root=0)
    return scales


_LOWMEM_FINITE_CHECK_STRIDE = 1000


def _all_finite(tensor) -> bool:
    return bool(_core.all_finite(tensor))


def _check_lowmem_finite(levels: WaveLevels, completed_steps: int) -> None:
    active = levels.pre
    if int(active.numel()) > 0 and not _all_finite(active):
        raise RuntimeError(
            "CGFD3D_LOWMEM=fp16: non-finite value in active wavefield layer "
            f"during run (completed steps={completed_steps})"
        )
    aux = getattr(levels, "aux_pre", None)
    if aux is not None and int(aux.numel()) > 0 and not _all_finite(aux):
        raise RuntimeError(
            "CGFD3D_LOWMEM=fp16: non-finite value in active PML auxiliary "
            f"layer during run (completed steps={completed_steps})"
        )


def _run_solver_chunks(sim, cfg: SimulationConfig, fd_tables, dt: float,
                       steps: int, writers, parallel, meta,
                       levels: WaveLevels) -> None:
    try:
        chunk_steps = int(cfg.output.chunk_steps)
        halo = HaloExchange(sim, parallel)
        if not halo.active:
            halo = None
        next_finite_check = _LOWMEM_FINITE_CHECK_STRIDE
        for start in range(0, int(steps), chunk_steps):
            n = min(chunk_steps, int(steps) - start)
            for it in range(start, start + n):
                run_time_step(sim, fd_tables, float(dt), it, levels,
                              halo=halo)
            completed = start + n
            if sim.lowmem() and (
                completed >= next_finite_check or completed >= int(steps)
            ):
                _check_lowmem_finite(levels, completed)
                while next_finite_check <= completed:
                    next_finite_check += _LOWMEM_FINITE_CHECK_STRIDE
            local_chunk = sim.finish_chunk()
            chunk = gather_chunk_outputs(local_chunk, parallel, meta)
            if writers is not None and chunk is not None:
                writers.write(chunk)
    finally:
        if writers is not None:
            writers.close()


def _run_simulation(cfg: SimulationConfig, verbose: int,
                    parallel: Optional[ParallelContext]) -> Dict[str, Any]:
    t_start = time.perf_counter()
    is_root = parallel is None or parallel.rank == 0
    set_log_enabled(is_root)
    log_info(f"running: {cfg.summary()}", verbose)
    if parallel is not None and not is_root:
        warnings.simplefilter("ignore")
    ni, nj, nk = cfg.grid.shape

    src_cfg, stations = _load_input_records(cfg)

    gd = prepare_grid(cfg, verbose=verbose, parallel=parallel)
    fd_tables = fd_mod.build_fd_tables(
        siz_iy=gd.nx, siz_iz=gd.nx * gd.ny
    )
    prepare_metric(cfg, gd, fd_tables=fd_tables, verbose=verbose,
                   parallel=parallel)
    inputs = SolverInputs.from_grid_and_fd(gd, fd_tables)
    md = prepare_medium(cfg, inputs, verbose=verbose, parallel=parallel)

    dt, t0, steps = resolve_time(
        cfg, inputs, md, verbose=verbose, parallel=parallel
    )

    source_info = _localize_sources(
        gd, src_cfg, ni, nj, nk, parallel, t0, dt, fd_tables
    )
    station_res = _claim_stations(gd, stations, ni, nj, nk, parallel)
    inputs.source = source_info["data"].to_dict()
    _log_source_localization(cfg, src_cfg, source_info, verbose)

    skipped_stations = list(station_res["skipped"])
    if skipped_stations:
        warnings.warn(
            "station(s) outside calculation area skipped: "
            + ", ".join(skipped_stations),
            RuntimeWarning,
            stacklevel=2,
        )
    _warn_receiver_lines(cfg, ni, nj, nk)

    log_detail(
        f"outputs: station_file={cfg.station_file or '<none>'}, "
        f"stations={len(stations)}, located={len(station_res['stations'])}, "
        f"skipped={len(skipped_stations)}, lines={len(cfg.receiver_lines)}, "
        f"snapshots={len(cfg.snapshots)}",
        verbose,
    )
    boundary_params, boundary_data = _prepare_boundary_data(
        cfg, inputs, md, float(dt), parallel
    )
    lowmem_fp16 = (
        os.environ.get("CGFD3D_LOWMEM", "").strip().lower() == "fp16"
    )
    params = {
        "dt": float(dt),
        "steps": int(steps),
        "t0": float(t0),
        "lowmem_fp16": lowmem_fp16,
        "boundary": boundary_params,
        "boundary_data": boundary_data,
        "stations": station_res["stations"],
        "lines": receiver_line_params(gd, cfg.receiver_lines),
        "snapshots": [snap.to_dict() for snap in cfg.snapshots],
        "chunk_steps": int(cfg.output.chunk_steps),
    }

    snapshot_bytes = estimate_snapshot_bytes(cfg, int(steps))
    log_info(
        f"estimated snapshot storage: "
        f"{snapshot_bytes / (1024.0 * 1024.0):.2f} MiB",
        verbose,
    )
    log_info("start solver ...", verbose)
    wave_scales = None
    if lowmem_fp16:
        wave_scales = _static_wave_scales(
            inputs, md, src_cfg, float(dt), parallel=parallel,
            verbose=verbose,
        )
    md.rho_to_slow()
    if lowmem_fp16:
        device_buffers = allocate_device_buffers(
            inputs, md, params, lowmem_fp16=True, wave_scales=wave_scales
        )
    else:
        device_buffers = allocate_device_buffers(inputs, md, params)
    _check_core_abi()
    sim = _core.Simulation(inputs, md, params, device_buffers, ABI_VERSION)
    meta = sim.metadata()
    levels = WaveLevels.from_buffers(
        device_buffers, boundary_data, boundary_params,
        meta["ncmp"], int(inputs.nx), int(inputs.ny), int(inputs.nz),
        bounds=(gd.ni1, gd.ni2, gd.nj1, gd.nj2, gd.nk1, gd.nk2),
        ablexp_enabled=bool(boundary_data.get("is_enable_ablexp", 0)),
    )
    if levels.aux is not None:
        sim.set_levels(
            levels.pre, levels.tmp, levels.rhs, levels.end,
            levels.aux_pre, levels.aux_tmp, levels.aux_rhs,
            levels.aux_end,
        )
    else:
        sim.set_levels(levels.pre, levels.tmp, levels.rhs, levels.end)
    validate_metadata(meta)
    meta = complete_parallel_metadata(meta, parallel)
    result = dict(meta)
    result["active_snapshots"] = len(meta["snapshots"])
    writers = OutputWriters(cfg, meta, src_cfg) if is_root else None
    t_preprocess = time.perf_counter() - t_start
    t_solve = time.perf_counter()
    _run_solver_chunks(
        sim, cfg, fd_tables, dt, steps, writers, parallel, meta, levels
    )
    t_solve = time.perf_counter() - t_solve
    pg = sim.pgvad() if hasattr(sim, "pgvad") else None
    if parallel is None or parallel.size <= 1:
        if is_root and pg is not None and int(pg.numel()) > 0:
            write_pgvad_file(
                cfg.output.directory, pg,
                int(inputs.nx), int(inputs.ny), ni, nj,
                global_start=(int(gd.gi0), int(gd.gj0)),
            )
    else:
        local_pg = None
        if pg is not None and int(pg.numel()) > 0:
            local_pg = pg.detach().cpu().numpy()
        parts = parallel.comm.allgather((
            local_pg, int(inputs.ni), int(inputs.nj),
            int(gd.gi0), int(gd.gj0),
        ))
        if is_root and any(part[0] is not None for part in parts):
            gn_i, gn_j, _ = cfg.grid.shape
            full = torch.zeros(
                (15, gn_j + 6, gn_i + 6), dtype=torch.float32
            )
            for arr, lni, lnj, gi0, gj0 in parts:
                if arr is None:
                    continue
                t = torch.from_numpy(arr).reshape(15, lnj + 6, lni + 6)
                full[
                    :, gj0 + 3:gj0 + 3 + lnj, gi0 + 3:gi0 + 3 + lni
                ] = t[:, 3:3 + lnj, 3:3 + lni]
            write_pgvad_file(
                cfg.output.directory, full,
                gn_i + 6, gn_j + 6, gn_i, gn_j,
                global_start=(0, 0),
            )
    result["timings"] = {
        "preprocess": t_preprocess,
        "solve": t_solve,
        "total": t_preprocess + t_solve,
    }
    if is_root:
        log_info(
            f"timing: preprocess={t_preprocess:.4f}s, solve={t_solve:.4f}s, "
            f"total={t_preprocess + t_solve:.4f}s",
            verbose,
        )
        log_detail(
            f"result: receivers={len(result.get('receivers', []))}, "
            f"lines={len(result.get('lines', []))}, "
            f"snapshots={len(result.get('snapshots', []))}, "
            f"steps={result.get('steps')}, ncmp={result.get('ncmp')}",
            verbose,
        )
        log_diagnostic(
            f"output directory: {cfg.output.directory}, "
            f"medium_type={result.get('medium_type')}, "
            f"visco_type={result.get('visco_type')}, "
            f"active_snapshots={result.get('active_snapshots')}",
            verbose,
        )
    return result


def run_simulation(cfg: SimulationConfig, verbose: int = 1) -> Dict[str, Any]:
    parallel = ParallelContext.create(cfg)
    return _run_simulation(cfg, verbose, parallel)
