"""High-level orchestration of the 3D elastic isotropic solver."""

from __future__ import annotations

import gc
import math
import os
import time
import warnings
from dataclasses import replace
from typing import Any, Dict, Optional, Tuple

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
from ..parallel import (
    ParallelContext,
    feasible_process_grids,
    local_boundary_dict,
    make_partition,
    mpi_launched,
)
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
    log_progress,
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
        levels.swap_tmp_rhs()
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


def _source_chunk_steps() -> int:
    raw = os.environ.get("CGFD3D_SOURCE_CHUNK_STEPS", "200")
    text = raw.strip().lower()
    if text in ("", "0", "off", "false", "no", "none"):
        return 0
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(
            "CGFD3D_SOURCE_CHUNK_STEPS must be a non-negative integer"
        ) from exc
    if value < 0:
        raise ValueError(
            "CGFD3D_SOURCE_CHUNK_STEPS must be a non-negative integer"
        )
    return value


def _localize_sources(gd, src_cfg, ni: int, nj: int, nk: int, parallel,
                      t0: float, dt: float, fd_tables, md=None,
                      source_chunk_steps: int = 0):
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
    mu3d = None
    if md is not None and "mu" in md.component_names():
        mu3d = md.raw_component("mu")
    stf_window_nt = (
        int(source_chunk_steps) if int(source_chunk_steps) > 0 else None
    )
    src_data = source_mod.build_local_source_data(
        gd, (ni, nj, nk), src_locs, src_cfg, float(t0), float(dt),
        fd_tables.rk_rhs_time, mu3d=mu3d,
        stf_window_nt=stf_window_nt,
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
            source_mod.source_time_range_at(
                src_cfg, idx, float(t0), float(dt), src_data.max_nt
            )
            for idx in located_indices
        ],
        "reload": {
            "grid": gd,
            "src_cfg": src_cfg,
            "t0": float(t0),
            "dt": float(dt),
            "rk_rhs_time": fd_tables.rk_rhs_time,
            "mu3d": mu3d,
        },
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
    mechanism_type = int(getattr(src_cfg, "mechanism_type", 0))
    fast = getattr(
        getattr(src_cfg, "sources", None), "max_impulse", None
    )
    if stf_given == 1 and callable(fast):
        result = fast(stf_dt)
        if result is not None:
            return result
        if mechanism_type == 1:
            return source_mod.angle_source_impulse(src_cfg, stf_dt)
    moment_active = int(getattr(src_cfg, "cmp_type", 0)) == 2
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
            if not moment_active:
                continue
            if mechanism_type == 1:
                moment_lists = source_mod._angle_moment_sample_lists(rec)
                for values in moment_lists.values():
                    t = torch.tensor(values, dtype=torch.float32)
                    if int(t.numel()) > 0:
                        moment_imp = max(
                            moment_imp,
                            float(t.abs().sum().item()) * stf_dt,
                        )
            else:
                for key in ("m11", "m22", "m33", "m12", "m13", "m23"):
                    arr = rec.get(key)
                    if arr is None:
                        continue
                    t = torch.as_tensor(arr).detach().to(
                        device="cpu", dtype=torch.float32
                    )
                    if int(t.numel()) > 0:
                        moment_imp = max(
                            moment_imp,
                            float(t.abs().sum().item()) * stf_dt,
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
            force_imp = max(force_imp, fcoef * wl1)
            if not moment_active:
                continue
            if mechanism_type == 1:
                mu_val = float(rec["mu"])
                if mu_val < 0.0:
                    raise RuntimeError(
                        "negative mu in angle source requires elastic "
                        "model mu; static FP16 source impulse estimate "
                        "is unavailable"
                    )
                moment_weights = source_mod._mu_da_to_moment(
                    rec["strike"], rec["dip"], rec["rake"],
                    mu_val, rec["D"], rec["A"],
                )
                mcoef = max(abs(float(v)) for v in moment_weights)
            else:
                mcoef = max(
                    abs(float(rec.get("mxx", 0.0) or 0.0)),
                    abs(float(rec.get("myy", 0.0) or 0.0)),
                    abs(float(rec.get("mzz", 0.0) or 0.0)),
                    abs(float(rec.get("mxy", 0.0) or 0.0)),
                    abs(float(rec.get("mxz", 0.0) or 0.0)),
                    abs(float(rec.get("myz", 0.0) or 0.0)),
                )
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


_SOURCE_FORCE_KEYS = ("Fx", "Fy", "Fz")
_SOURCE_MOMENT_KEYS = ("Mxx", "Myy", "Mzz", "Mxy", "Mxz", "Myz")


class _SourceWindowLoader:
    """Streams STF windows from host memory into persistent GPU buffers."""

    def __init__(self, source_data, reload_info, device_buffers):
        self.data = source_data
        self.info = reload_info
        self.device_buffers = device_buffers
        self.window_nt = int(source_data.stf_window_nt)
        if self.window_nt <= 0:
            raise RuntimeError("invalid source STF window length")
        self.num_here = int(source_data.total_number)
        self.max_stage = int(source_data.max_stage)
        self.row_width = self.window_nt * self.max_stage
        self.current_start = 0
        self.device = device_buffers["wave"].device
        self._pinned_warned = False
        self.active_keys = []
        if int(source_data.force_actived) == 1:
            self.active_keys.extend(_SOURCE_FORCE_KEYS)
        if int(source_data.moment_actived) == 1:
            self.active_keys.extend(_SOURCE_MOMENT_KEYS)

    def _build(self, it: int):
        return source_mod.build_source_stf_window(
            self.info["src_cfg"], self.data, self.info["grid"],
            self.info["t0"], self.info["dt"],
            self.info["rk_rhs_time"], int(it),
            mu3d=self.info["mu3d"],
            pin_memory=bool(torch.cuda.is_available()),
        )

    def _pin_arrays(self, arrays):
        if arrays is None:
            return None
        rows = arrays.get("active_rows") or []
        if not rows:
            return arrays
        out = {"active_rows": rows}
        for key in self.active_keys:
            if key not in arrays:
                continue
            src = arrays[key]
            if not torch.cuda.is_available():
                out[key] = src
                continue
            if bool(src.is_pinned()):
                out[key] = src
                continue
            try:
                pinned = torch.empty(
                    int(src.numel()), dtype=src.dtype, pin_memory=True
                )
                pinned.copy_(src)
                out[key] = pinned
            except RuntimeError:
                if not self._pinned_warned:
                    warnings.warn(
                        "could not allocate pinned source staging "
                        "memory; falling back to pageable host memory",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._pinned_warned = True
                out[key] = src
        return out

    def _build_pinned(self, it: int):
        return self._pin_arrays(self._build(int(it)))

    def _upload(self, arrays) -> None:
        if arrays is None:
            return
        rows = arrays.get("active_rows") or []
        if not rows:
            return
        nrows = len(rows)
        rows_t = torch.tensor(
            rows, dtype=torch.long, device=self.device
        )
        torch.cuda.synchronize(self.device)
        for key in self.active_keys:
            dst = self.device_buffers.get(f"source_{key}")
            if dst is None or int(dst.numel()) == 0:
                continue
            expected = self.num_here * self.row_width
            if int(dst.numel()) != expected:
                raise RuntimeError(
                    f"source STF buffer size mismatch for {key}: "
                    f"{int(dst.numel())} != {expected}"
                )
            src = arrays[key]
            if int(src.numel()) != nrows * self.row_width:
                raise RuntimeError(
                    f"source STF window size mismatch for {key}: "
                    f"{int(src.numel())} != {nrows * self.row_width}"
                )
            src_t = src.to(
                device=dst.device, dtype=dst.dtype, non_blocking=True
            ).view(nrows, self.row_width)
            dst.view(self.num_here, self.row_width).index_copy_(
                0, rows_t, src_t
            )
        torch.cuda.synchronize(self.device)

    def activate(self, sim) -> None:
        arrays = self._build_pinned(0)
        self._upload(arrays)
        arrays = None
        self.current_start = 0
        sim.set_source_window(0, True)

    def maybe_reload(self, sim, it: int) -> None:
        if not self.data.stf_windowed:
            return
        if it == self.current_start:
            return
        if it <= 0 or it % self.window_nt != 0:
            return
        arrays = self._build_pinned(int(it))
        self._upload(arrays)
        arrays = None
        self.current_start = int(it)
        sim.set_source_window(int(it), True)


def _run_solver_chunks(sim, cfg: SimulationConfig, fd_tables, dt: float,
                       steps: int, writers, parallel, meta,
                       levels: WaveLevels, source_loader=None,
                       collect_outputs: bool = True, t0: float = 0.0) -> None:
    try:
        chunk_steps = int(cfg.output.chunk_steps)
        halo = HaloExchange(sim, parallel)
        if not halo.active:
            halo = None
        next_finite_check = _LOWMEM_FINITE_CHECK_STRIDE
        t_start = time.perf_counter()
        for start in range(0, int(steps), chunk_steps):
            n = min(chunk_steps, int(steps) - start)
            for it in range(start, start + n):
                if source_loader is not None:
                    source_loader.maybe_reload(sim, it)
                run_time_step(sim, fd_tables, float(dt), it, levels,
                              halo=halo)
            completed = start + n
            log_progress(
                completed, int(steps), float(dt), float(t0),
                time.perf_counter() - t_start,
            )
            if sim.lowmem() and (
                completed >= next_finite_check or completed >= int(steps)
            ):
                _check_lowmem_finite(levels, completed)
                while next_finite_check <= completed:
                    next_finite_check += _LOWMEM_FINITE_CHECK_STRIDE
            local_chunk = sim.finish_chunk()
            if collect_outputs:
                chunk = gather_chunk_outputs(local_chunk, parallel, meta)
                if writers is not None and chunk is not None:
                    writers.write(chunk)
    finally:
        if writers is not None:
            writers.close()


def _run_simulation(cfg: SimulationConfig, verbose: int,
                    parallel: Optional[ParallelContext],
                    trial_steps: Optional[int] = None,
                    quiet: bool = False) -> Dict[str, Any]:
    t_start = time.perf_counter()
    is_root = parallel is None or parallel.rank == 0
    if quiet:
        set_log_enabled(False)
    else:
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
        gd, src_cfg, ni, nj, nk, parallel, t0, dt, fd_tables, md=md,
        source_chunk_steps=_source_chunk_steps(),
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
    device_buffers = allocate_device_buffers(
        inputs, md, params, wave_scales=wave_scales
    )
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
    writers = (
        OutputWriters(cfg, meta, src_cfg)
        if is_root and trial_steps is None else None
    )
    src_data = source_info["data"]
    source_loader = None
    if src_data.stf_windowed:
        source_loader = _SourceWindowLoader(
            src_data, source_info["reload"], device_buffers
        )
        source_loader.activate(sim)
        log_detail(
            f"source STF window: total_steps={src_data.max_nt}, "
            f"window_steps={src_data.stf_window_nt}",
            verbose,
        )
    if trial_steps is not None:
        tune_steps = min(int(trial_steps), int(steps))
        torch.cuda.synchronize()
        if parallel is not None and parallel.size > 1:
            parallel.comm.Barrier()
        t_trial = time.perf_counter()
        _run_solver_chunks(
            sim, cfg, fd_tables, float(dt), tune_steps, None, parallel,
            meta, levels, source_loader=source_loader,
            collect_outputs=False, t0=t0,
        )
        torch.cuda.synchronize()
        local_elapsed = time.perf_counter() - t_trial
        if parallel is not None and parallel.size > 1:
            elapsed = parallel.allreduce_max(local_elapsed)
        else:
            elapsed = local_elapsed
        t_pre = time.perf_counter() - t_start
        return {
            "timings": {
                "preprocess": t_pre,
                "solve": elapsed,
                "total": t_pre + elapsed,
            }
        }
    t_preprocess = time.perf_counter() - t_start
    t_solve = time.perf_counter()
    _run_solver_chunks(
        sim, cfg, fd_tables, dt, steps, writers, parallel, meta, levels,
        source_loader=source_loader, t0=t0,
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


def _auto_tune_steps(cfg: SimulationConfig) -> int:
    if cfg.parallel is None:
        return 20
    return int(cfg.parallel.auto_tune_steps)


def _trial_config(cfg: SimulationConfig) -> SimulationConfig:
    output = replace(
        cfg.output,
        export_grid=False,
        export_metric=False,
        export_medium=False,
    )
    return replace(cfg, output=output)


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _run_trial_candidate(cfg: SimulationConfig, verbose: int, parallel,
                         tune_steps: int) -> float:
    trial_cfg = _trial_config(cfg)
    try:
        result = _run_simulation(
            trial_cfg, verbose, parallel,
            trial_steps=tune_steps, quiet=True,
        )
    finally:
        _release_gpu_memory()
    return float(result["timings"]["solve"])


def _select_auto_process_grid(cfg: SimulationConfig, size: int,
                              verbose: int, comm) -> Tuple[int, int, int]:
    tune_steps = _auto_tune_steps(cfg)
    if tune_steps <= 0:
        raise ValueError(
            "parallel.auto_tune_steps: must be > 0, got "
            f"{tune_steps}"
        )
    feasible, skipped = feasible_process_grids(
        cfg.grid.shape, size, cfg.boundaries
    )
    if not feasible:
        raise ValueError(
            "parallel.process_grid 'auto': no feasible x/y/z split for grid "
            f"{cfg.grid.shape} with {size} processes"
        )
    root = int(comm.Get_rank()) == 0
    set_log_enabled(root)
    timings = []
    for process_grid in feasible:
        parallel = ParallelContext.create(cfg, process_grid=process_grid)
        try:
            elapsed = _run_trial_candidate(
                cfg, verbose, parallel, tune_steps
            )
        finally:
            set_log_enabled(root)
        timings.append((process_grid, elapsed))
        if root:
            log_info(
                f"auto process grid: candidate {list(process_grid)} "
                f"time={elapsed:.6f} s",
                verbose,
            )
    best_grid, _ = min(timings, key=lambda item: item[1])
    payload = list(best_grid) if root else None
    selected = tuple(int(v) for v in comm.bcast(payload, root=0))
    partition = make_partition(
        cfg.grid.shape, size, cfg.boundaries,
        process_grid=selected,
    )
    lines = [f"auto_tune_steps: {tune_steps}"]
    for process_grid, elapsed in timings:
        lines.append(
            f"candidate {list(process_grid)}: time_s={elapsed:.6f}"
        )
    for process_grid, reason in skipped:
        lines.append(f"skipped {list(process_grid)}: {reason}")
    lines.append(f"selected_process_grid: {list(selected)}")
    lines.append(f"process_count: {partition.nprocs}")
    rank_lines = []
    for rank in range(partition.nprocs):
        ix, iy, iz = partition.coords(rank)
        gi0, gj0, gk0, ni, nj, nk = partition.block(ix, iy, iz)
        rank_lines.append(
            f"rank {rank}: coords=({ix}, {iy}, {iz}) "
            f"start=({gi0}, {gj0}, {gk0}) shape=({ni}, {nj}, {nk}) "
            f"points={ni * nj * nk}"
        )
    lines.extend(rank_lines)
    if root:
        for process_grid, reason in skipped:
            log_info(
                f"auto process grid: skipped {list(process_grid)}: {reason}",
                verbose,
            )
        log_info(
            f"auto process grid: selected {list(selected)}", verbose
        )
        for line in rank_lines:
            log_info(f"auto process grid: {line}", verbose)
        os.makedirs(cfg.output.directory, exist_ok=True)
        path = os.path.join(cfg.output.directory, "process_grid.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    comm.Barrier()
    return selected


def run_simulation(cfg: SimulationConfig, verbose: int = 1) -> Dict[str, Any]:
    manual = None if cfg.parallel is None else cfg.parallel.process_grid
    if manual is not None:
        parallel = ParallelContext.create(cfg)
        return _run_simulation(cfg, verbose, parallel)
    if not mpi_launched():
        return _run_simulation(cfg, verbose, None)
    from mpi4py import MPI

    world = MPI.COMM_WORLD
    size = int(world.Get_size())
    if size <= 1:
        parallel = ParallelContext.create(cfg, process_grid=(1, 1, 1))
        return _run_simulation(cfg, verbose, parallel)
    selected = _select_auto_process_grid(cfg, size, verbose, world)
    parallel = ParallelContext.create(cfg, process_grid=selected)
    return _run_simulation(cfg, verbose, parallel)
