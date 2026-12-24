"""Grid, metric, and medium setup helpers for the 3D solver."""

from __future__ import annotations

import os

import torch

from .. import grid as grid_mod
from ..config.models import SimulationConfig
from ..io import media as media_io
from ..io import netcdf as io_netcdf
from ..medium import Medium, build_medium
from .inputs import SolverInputs
from .progress import log_detail, log_diagnostic, log_info


def _gather_blocks(parallel, tensors):
    """Gather local physical blocks to rank 0 and assemble global arrays."""
    local = {
        name: torch.as_tensor(value, dtype=torch.float32).contiguous()
        for name, value in tensors.items()
    }
    gathered = parallel.gather_to_root(local)
    if parallel.rank != 0:
        return None
    gnk = int(parallel.partition.global_nk)
    gnj = int(parallel.partition.global_nj)
    gni = int(parallel.partition.global_ni)
    out = {}
    for name in local:
        arr = torch.zeros((gnk, gnj, gni), dtype=torch.float32)
        for rank, item in enumerate(gathered):
            if item is None:
                continue
            ix, iy, iz = parallel.partition.coords(rank)
            gi0, gj0, gk0, ni, nj, nk = parallel.partition.block(
                ix, iy, iz
            )
            arr[
                gk0:gk0 + nk, gj0:gj0 + nj, gi0:gi0 + ni
            ] = torch.as_tensor(
                item[name], dtype=torch.float32
            ).reshape(nk, nj, ni)
        out[name] = arr
    return out


def _mirror_medium_physical(arr: torch.Tensor, inputs) -> None:
    """Apply the original mirror-copy symmetry on physical outer sides."""
    fdx = int(getattr(inputs, "fdx_nghosts", 3))
    fdy = int(getattr(inputs, "fdy_nghosts", 3))
    fdz = int(getattr(inputs, "fdz_nghosts", 3))
    ni, nj, nk = int(inputs.ni), int(inputs.nj), int(inputs.nk)
    nx, ny, nz = int(inputs.nx), int(inputs.ny), int(inputs.nz)
    ni2 = fdx + ni - 1
    nj2 = fdy + nj - 1
    nk2 = fdz + nk - 1
    if bool(getattr(inputs, "physical_left", True)):
        idx = torch.arange(0, fdx, dtype=torch.int64)
        arr[:, :, 0:fdx] = arr[:, :, 2 * fdx - idx]
    if bool(getattr(inputs, "physical_right", True)):
        idx = torch.arange(ni2 + 1, nx, dtype=torch.int64)
        arr[:, :, ni2 + 1:] = arr[:, :, 2 * ni2 - idx]
    if bool(getattr(inputs, "physical_front", True)):
        idx = torch.arange(0, fdy, dtype=torch.int64)
        arr[:, 0:fdy, :] = arr[:, 2 * fdy - idx, :]
    if bool(getattr(inputs, "physical_back", True)):
        idx = torch.arange(nj2 + 1, ny, dtype=torch.int64)
        arr[:, nj2 + 1:, :] = arr[:, 2 * nj2 - idx, :]
    if bool(getattr(inputs, "physical_bottom", True)):
        idx = torch.arange(0, fdz, dtype=torch.int64)
        arr[0:fdz, :, :] = arr[2 * fdz - idx, :, :]
    if bool(getattr(inputs, "physical_top", True)):
        idx = torch.arange(nk2 + 1, nz, dtype=torch.int64)
        arr[nk2 + 1:, :, :] = arr[2 * nk2 - idx, :, :]


def _attach_imported_medium_components(inputs, params, parallel) -> None:
    """Read imported medium components for this local block and ghosts."""
    names = media_io.medium_component_names(
        int(params["kind"]), int(params.get("visco_kind", 0)),
        int(params.get("nmaxwell", 0)),
    )
    directory = params["directory"]
    fdx = int(getattr(inputs, "fdx_nghosts", 3))
    fdy = int(getattr(inputs, "fdy_nghosts", 3))
    fdz = int(getattr(inputs, "fdz_nghosts", 3))
    ni, nj, nk = int(inputs.ni), int(inputs.nj), int(inputs.nk)
    nx, ny, nz = int(inputs.nx), int(inputs.ny), int(inputs.nz)
    gi0 = int(getattr(inputs, "gi0", 0))
    gj0 = int(getattr(inputs, "gj0", 0))
    gk0 = int(getattr(inputs, "gk0", 0))
    gni = int(getattr(inputs, "global_ni", ni))
    gnj = int(getattr(inputs, "global_nj", nj))
    gnk = int(getattr(inputs, "global_nk", nk))
    gi_first = max(0, gi0 - fdx)
    gi_end = min(gni, gi0 + ni + fdx)
    gj_first = max(0, gj0 - fdy)
    gj_end = min(gnj, gj0 + nj + fdy)
    gk_first = max(0, gk0 - fdz)
    gk_end = min(gnk, gk0 + nk + fdz)
    components = {}
    global_path = media_io.media_filename(directory)
    if os.path.exists(global_path):
        region = media_io.read_media_region(
            directory, names,
            gi_first, gi_end, gj_first, gj_end, gk_first, gk_end,
        )
        i0 = gi_first - (gi0 - fdx)
        j0 = gj_first - (gj0 - fdy)
        k0 = gk_first - (gk0 - fdz)
        for name in names:
            arr = torch.zeros((nz, ny, nx), dtype=torch.float32)
            reg = region[name]
            arr[
                k0:k0 + reg.shape[0],
                j0:j0 + reg.shape[1],
                i0:i0 + reg.shape[2],
            ] = reg
            _mirror_medium_physical(arr, inputs)
            components[name] = arr.contiguous()
    else:
        px = int(getattr(parallel, "ix", 0))
        py = int(getattr(parallel, "iy", 0))
        pz = int(getattr(parallel, "iz", 0))
        local = media_io.read_media_file(
            directory, names, ni, nj, nk, px=px, py=py, pz=pz
        )
        for name in names:
            arr = torch.zeros((nz, ny, nx), dtype=torch.float32)
            arr[
                fdz:fdz + nk, fdy:fdy + nj, fdx:fdx + ni
            ] = local[name]
            _mirror_medium_physical(arr, inputs)
            components[name] = arr.contiguous()
    params["components"] = components


def _prepare_grid_local(cfg: SimulationConfig, parallel, verbose: int = 1):
    ni, nj, nk = cfg.grid.shape
    grid_cfg = cfg.grid
    log_info("allocate grid vars ...", verbose)
    if grid_cfg.type == "cartesian":
        log_info("generate cartesian grid in code ...", verbose)
    else:
        log_info("import grid vars ...", verbose)
    gd, padded = grid_mod.generate_local_grid(
        grid_cfg,
        parallel.gi0, parallel.gj0, parallel.gk0,
        parallel.ni, parallel.nj, parallel.nk,
        parallel.physical, (ni, nj, nk),
    )
    parallel.attach_grid(gd)
    gd.global_xmin = parallel.allreduce_min(gd.xmin)
    gd.global_xmax = parallel.allreduce_max(gd.xmax)
    gd.global_ymin = parallel.allreduce_min(gd.ymin)
    gd.global_ymax = parallel.allreduce_max(gd.ymax)
    gd.global_zmin = parallel.allreduce_min(gd.zmin)
    gd.global_zmax = parallel.allreduce_max(gd.zmax)
    if cfg.metric.type == "calculate":
        gd._padded_coords = padded
    else:
        del padded
    log_detail(
        f"grid: type={grid_cfg.type}, "
        f"local_shape=({parallel.ni},{parallel.nj},{parallel.nk}), "
        f"global_shape=({ni},{nj},{nk}), local_bounds="
        f"x[{float(gd.xmin):g},{float(gd.xmax):g}] "
        f"y[{float(gd.ymin):g},{float(gd.ymax):g}] "
        f"z[{float(gd.zmin):g},{float(gd.zmax):g}]",
        verbose,
    )
    log_diagnostic(
        f"grid export: enabled={cfg.output.export_grid}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if cfg.output.export_grid:
        log_info("export coord to file ...", verbose)
        glob = _gather_blocks(parallel, {
            "x": grid_mod.export_coord_x(gd),
            "y": grid_mod.export_coord_y(gd),
            "z": grid_mod.export_coord_z(gd),
        })
        if parallel.rank == 0:
            io_netcdf.write_coord_file(
                cfg.output.grid_directory,
                glob["x"], glob["y"], glob["z"], ni, nj, nk,
            )
    else:
        log_info("do not export coord", verbose)
    return gd


def prepare_grid(cfg: SimulationConfig, verbose: int = 1,
                 parallel=None) -> grid_mod.Grid:
    if parallel is not None:
        return _prepare_grid_local(cfg, parallel, verbose)
    ni, nj, nk = cfg.grid.shape
    grid_cfg = cfg.grid
    log_info("allocate grid vars ...", verbose)
    if grid_cfg.type == "cartesian":
        log_info("generate cartesian grid in code ...", verbose)
    else:
        log_info("import grid vars ...", verbose)
    gd = grid_mod.build_grid(grid_cfg)
    log_detail(
        f"grid: type={grid_cfg.type}, shape=({ni},{nj},{nk}), "
        f"total_shape=({gd.nx},{gd.ny},{gd.nz}), bounds="
        f"x[{float(gd.xmin):g},{float(gd.xmax):g}] "
        f"y[{float(gd.ymin):g},{float(gd.ymax):g}] "
        f"z[{float(gd.zmin):g},{float(gd.zmax):g}]",
        verbose,
    )
    log_diagnostic(
        f"grid export: enabled={cfg.output.export_grid}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if cfg.output.export_grid:
        log_info("export coord to file ...", verbose)
        io_netcdf.write_coord_file(
            cfg.output.grid_directory,
            grid_mod.export_coord_x(gd),
            grid_mod.export_coord_y(gd),
            grid_mod.export_coord_z(gd),
            ni, nj, nk,
        )
    else:
        log_info("do not export coord", verbose)
    return gd


def _prepare_metric_local(cfg: SimulationConfig, gd: grid_mod.Grid,
                          parallel, fd_tables=None, verbose: int = 1):
    ni, nj, nk = cfg.grid.shape
    metric_cfg = cfg.metric
    log_info("prepare metric ...", verbose)
    log_detail(
        f"metric: type={metric_cfg.type}, "
        f"directory={metric_cfg.directory or '<none>'}",
        verbose,
    )
    log_diagnostic(
        f"metric export: enabled={cfg.output.export_metric}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if metric_cfg.type == "calculate":
        log_info("calculate metrics ...", verbose)
        padded = getattr(gd, "_padded_coords", None)
        if padded is None:
            raise RuntimeError(
                "local metric preparation requires padded coords"
            )
        x_pad, y_pad, z_pad = padded
        try:
            if fd_tables is not None:
                grid_mod.calc_metric_local(
                    gd, x_pad, y_pad, z_pad,
                    coef=fd_tables.fdc_coef, indx=fd_tables.fdc_indx,
                )
            else:
                grid_mod.calc_metric_local(gd, x_pad, y_pad, z_pad)
        finally:
            if hasattr(gd, "_padded_coords"):
                delattr(gd, "_padded_coords")
    else:
        log_info("import metric file ...", verbose)
        grid_mod.import_metric_local(gd, metric_cfg.directory)
    if cfg.output.export_metric:
        log_info("export metric to file ...", verbose)
        glob = _gather_blocks(parallel, grid_mod.export_metric(gd))
        if parallel.rank == 0:
            io_netcdf.write_metric_file(
                cfg.output.grid_directory, glob, ni, nj, nk
            )
    else:
        log_info("do not export metric", verbose)


def prepare_metric(cfg: SimulationConfig, gd: grid_mod.Grid,
                   fd_tables=None, verbose: int = 1,
                   parallel=None) -> None:
    if parallel is not None:
        _prepare_metric_local(cfg, gd, parallel, fd_tables, verbose)
        return
    ni, nj, nk = cfg.grid.shape
    metric_cfg = cfg.metric
    log_info("prepare metric ...", verbose)
    log_detail(
        f"metric: type={metric_cfg.type}, "
        f"directory={metric_cfg.directory or '<none>'}",
        verbose,
    )
    log_diagnostic(
        f"metric export: enabled={cfg.output.export_metric}, "
        f"directory={cfg.output.grid_directory}",
        verbose,
    )
    if metric_cfg.type == "calculate":
        log_info("calculate metrics ...", verbose)
        if fd_tables is not None:
            grid_mod.calc_metric(
                gd, fd_tables.fdc_coef, fd_tables.fdc_indx
            )
        else:
            grid_mod.calc_metric(gd)
    else:
        log_info("import metric file ...", verbose)
        metric = io_netcdf.read_metric_file(metric_cfg.directory)
        grid_mod.import_metric(gd, metric)

    if cfg.output.export_metric:
        log_info("export metric to file ...", verbose)
        io_netcdf.write_metric_file(
            cfg.output.grid_directory,
            grid_mod.export_metric(gd),
            ni, nj, nk,
        )
    else:
        log_info("do not export metric", verbose)


def prepare_medium(cfg: SimulationConfig, inputs: SolverInputs,
                   verbose: int = 1, parallel=None) -> Medium:
    ni, nj, nk = cfg.grid.shape
    log_info("allocate media vars ...", verbose)
    med_cfg = cfg.medium
    visco_cfg = med_cfg.viscoelastic
    medium_kind = int(med_cfg.kind)
    if visco_cfg is not None:
        visco_kind = int(visco_cfg.kind)
        nmaxwell = int(visco_cfg.number_of_maxwell)
        qs_freq = float(visco_cfg.Qs_freq)
        refer_freq = float(visco_cfg.reference_frequency)
        min_freq = float(visco_cfg.min_frequency)
        max_freq = float(visco_cfg.max_frequency)
    else:
        visco_kind = 0
        nmaxwell = 0
        qs_freq = 0.0
        refer_freq = 0.0
        min_freq = 0.0
        max_freq = 0.0
    way = med_cfg.input
    log_detail(
        f"medium: type={med_cfg.type}, kind={medium_kind}, input={way}, "
        f"equivalent_method={med_cfg.equivalent_method}",
        verbose,
    )
    if visco_cfg is not None:
        log_detail(
            f"viscoelastic: type={visco_cfg.type}, "
            f"Qs_freq={qs_freq:g}, nmaxwell={nmaxwell}",
            verbose,
        )
    params = {
        "kind": medium_kind,
        "visco_kind": visco_kind,
        "nmaxwell": nmaxwell,
        "Qs_freq": qs_freq,
        "refer_freq": refer_freq,
        "min_freq": min_freq,
        "max_freq": max_freq,
        "input": way,
        "equivalent_method": med_cfg.equivalent_method,
    }
    if way == "code":
        log_info("generate simple medium in code ...", verbose)
    elif way == "import":
        log_info("import discrete medium file ...", verbose)
        params["directory"] = med_cfg.directory
        if parallel is not None:
            _attach_imported_medium_components(inputs, params, parallel)
    elif way == "grid":
        log_info("read and discretize grid medium file ...", verbose)
        params["grid_file"] = med_cfg.grid_file
        if parallel is not None:
            xmin = float(inputs.global_xmin)
            xmax = float(inputs.global_xmax)
            ymin = float(inputs.global_ymin)
            ymax = float(inputs.global_ymax)
        else:
            xmin = float(inputs.xmin)
            xmax = float(inputs.xmax)
            ymin = float(inputs.ymin)
            ymax = float(inputs.ymax)
        params["grid_model"] = media_io.read_grid_media_file(
            med_cfg.grid_file, xmin, xmax, ymin, ymax,
        )
    elif way == "layer":
        log_info("read and discretize layer medium file ...", verbose)
        params["layer_file"] = med_cfg.layer_file
        params["layer_model"] = media_io.read_layer_media_file(
            med_cfg.layer_file
        )
    else:
        raise ValueError(f"Unsupported medium input: {way}")

    md = build_medium(inputs, params)
    if cfg.output.export_medium:
        log_info("export discrete medium to file ...", verbose)
        components = md.export()
        log_diagnostic(
            f"medium components: {', '.join(components)} -> "
            f"{cfg.output.medium_directory}",
            verbose,
        )
        glob = _gather_blocks(parallel, components) if parallel is not None \
            else components
        if parallel is None or parallel.rank == 0:
            media_io.write_media_file(
                cfg.output.medium_directory, glob, ni, nj, nk
            )
    else:
        log_info("do not export medium", verbose)
    return md
