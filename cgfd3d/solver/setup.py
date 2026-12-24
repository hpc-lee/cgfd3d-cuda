"""Grid, metric, and medium setup helpers for the 3D solver."""

from __future__ import annotations

from .. import grid as grid_mod
from ..config.models import SimulationConfig
from ..io import media as media_io
from ..io import netcdf as io_netcdf
from ..medium import Medium, build_medium
from .inputs import SolverInputs
from .progress import log_detail, log_diagnostic, log_info


def prepare_grid(cfg: SimulationConfig, verbose: int = 1,
                 parallel=None) -> grid_mod.Grid:
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        raise NotImplementedError(
            "3D MPI grid blocks are completed in step 7"
        )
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


def prepare_metric(cfg: SimulationConfig, gd: grid_mod.Grid,
                   fd_tables=None, verbose: int = 1,
                   parallel=None) -> None:
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        raise NotImplementedError(
            "3D MPI metric setup is completed in step 7"
        )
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
    if parallel is not None and int(getattr(parallel, "size", 1)) > 1:
        raise NotImplementedError(
            "3D MPI medium setup is completed in step 7"
        )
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
    elif way == "grid":
        log_info("read and discretize grid medium file ...", verbose)
        params["grid_file"] = med_cfg.grid_file
        params["grid_model"] = media_io.read_grid_media_file(
            med_cfg.grid_file,
            float(inputs.xmin), float(inputs.xmax),
            float(inputs.ymin), float(inputs.ymax),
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
        media_io.write_media_file(
            cfg.output.medium_directory, components, ni, nj, nk
        )
    else:
        log_info("do not export medium", verbose)
    return md
