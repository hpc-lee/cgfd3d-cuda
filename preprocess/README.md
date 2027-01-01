# cgfd3d-cuda Preprocessing

`preprocess/` is the preparation and example stage of `cgfd3d-cuda`.  The
repository is organized as three stages:

- `preprocess/`: simulation input generators (grids, media, sources,
  stations) and the example configuration.
- `cgfd3d/`: the simulation runtime package (`python3 -m cgfd3d CONFIG`).
- `post/`: post-processing helpers and plotting scripts for 3-D NetCDF output.

Simulation output is written to the directory selected by `output.directory`
in the JSON configuration (the example uses `output/` at the repository root).

## Contents

- `config.json`: self-consistent default example: imported 501 x 401 x 301
  curvilinear grid (flat free surface), homogeneous elastic isotropic medium
  (`rho=1500`, `vp=3000`, `vs=1700`), five 30-layer CFSPML sides (300 m; inside the 501 x 401 x 301 grid, effective x interior 441 points and y interior 341 points) plus a free
  top, an explosion moment source at `(2500, 2000, -1500) m` with a 5 Hz
  Ricker wavelet, nine surface stations `s0..s8` at `z = 0`, 1500 steps at
  `dt = 0.002 s`, and free-surface velocity snapshots every 100 steps.
- `prep_grid/`: configuration-driven curvilinear grid generator:
  - `config.json`: grid parameters (default 501 x 401 x 301 points,
    10 m spacing in x/y/z, origin (0, 0, 0), `flag_topo: 0` for the flat
    example surface; the retained `topography` block describes a centre
    Gaussian hill with `sigma = 500` and `h = 500` when `flag_topo` is 1,
    and `grid_export_dir`).
  - `gen_grid.py`: linear interpolation between a horizontal bottom boundary
    and the top boundary; validates required fields, top above bottom, and
    positive Jacobian, then writes one global `coord_px0_py0_pz0.nc` and
    `grid.png`.  Invalid configurations raise an error without writing files.
- `prep_medium/`: medium-file preparation for every supported layered medium
  type, following the 3-D MATLAB preparation workflow:
  - `media_io.py`: C-compatible `.md3lay` and `.md3grd` export/import.
  - `model_common.py`: basin geometry, property assembly and layered grid
    row construction.
  - `gen_1cmp_lay.py` (`one_component`), `gen_aciso_lay.py`
    (`acoustic_isotropic`), `gen_eliso_lay.py` (`elastic_isotropic`),
    `gen_elvti_lay.py` (`elastic_vti_thomsen`), `gen_elvti_prem_lay.py`
    (`elastic_vti_prem`), `gen_elvti_cij_lay.py` (`elastic_vti_cij`),
    `gen_eltti_lay.py` (`elastic_tti_thomsen`), `gen_eltti_bond_lay.py`
    (`elastic_tti_bond`), `gen_elaniso_lay.py` (`elastic_aniso_cij`), and
    `gen_eliso_grid.py` (`elastic_isotropic` grid table).
  - Import-block generators writing `media_px0_py0_pz0.nc`:
    `gen_aciso_import.py`, `gen_eliso_import.py`, `gen_elvti_import.py`,
    `gen_elaniso_import.py`, `gen_visco_gmb_import.py`,
    `gen_visco_graves_import.py`, plus shared `import_models.py`.
  - All media type names in `cgfd3d.io.media` are supported:
    `one_component`, `acoustic_isotropic`, `elastic_isotropic`,
    `elastic_vti_prem`, `elastic_vti_thomsen`, `elastic_vti_cij`,
    `elastic_tti_thomsen`, `elastic_tti_bond`, `elastic_aniso_cij`.
- `prep_source/`:
  - `gen_src_stfname.py`: analytic wavelet source JSON (`preprocess/source.json`)
    with 3-D `y` coordinates and force/moment mechanisms.
  - `gen_src_stfvalue.py`: discrete source-time-function sample source JSON.
  - `source_io.py`: JSON writer plus the `.src` exporter for legacy
    reference-solver input files.
  - `wavelets.py`: Ricker, Gaussian and derivative wavelets.
- `prep_station/gen_station.py`: generates `preprocess/station.json`.
- `prepare_physical_coordinates.py`: converts 3-D depth points (`x y z flag`,
  flag 1 = depth below the free surface, 0 = physical z) and checks them
  against the grid domain.

## Run the example

From the repository root, generate the grid and inputs, run, and plot:

```bash
python3 preprocess/prep_grid/gen_grid.py
python3 preprocess/prep_source/gen_src_stfname.py
python3 preprocess/prep_station/gen_station.py
CUDA_VISIBLE_DEVICES=0 python3 -m cgfd3d preprocess/config.json --verbose 101
python3 post/plot_example.py
```

The default example uses physical coordinates only:

| Item | Default value |
|---|---|
| Grid | imported curvilinear `501 x 401 x 301`, spacing 10 m, `x = 0..5000 m`, `y = 0..4000 m`, `z = -3000..0 m` (flat free surface `z = 0`); 30-layer CFSPML (300 m) is inside these points, leaving effective interiors 441 points in x (501 - 60) and 341 in y (401 - 60) |
| Source | `(2500, 2000, -1500) m`, `Mxx = Myy = Mzz = 1e10`, Ricker `f0 = 5 Hz`, delay `0.2 s` |
| Stations | 9 surface stations `s0..s8`, `y = 2000 m`, `z = 0`, `x = 500..4500 m` (step 500 m) |
| Medium | homogeneous `elastic_iso`, `rho = 1500`, `vp = 3000`, `vs = 1700` |
| Time and snapshot | `dt = 0.002 s`, 1500 steps (3 s); full free-surface slice (`501 x 401` points), velocity only (`Vx`, `Vy`, `Vz`) every 100 steps (0.2 s), 15 frames, about 36 MB |
| Runtime | about 5-6 minutes on one NVIDIA A40 (including snapshot I/O) |

The generated grid files (`preprocess/prep_grid/coord_px0_py0_pz0.nc`,
`preprocess/prep_grid/grid.png`) and the `output/` directory are ignored by
git.  The solver writes `coord_px0_py0_pz0.nc`, `metric_px0_py0_pz0.nc`,
`media_px0_py0_pz0.nc`, `volume_vel.nc`, `event_example.stations.nc`, and
`PG_V_A_D_px0_py0_pz0.nc` to `output/`; `post/plot_example.py` writes
`post/example_figure.png`.

Snapshot frames are controlled by `snapshots[0].time_increment`: the default
saves velocity only (`save_velocity: true`, `save_stress: false`,
`save_strain: false`) every 100 steps (0.2 s) with `time_start = 99` on the
full free-surface slice (`501 x 401 = 200,901` points,
`increment = [1, 1, 1]`), producing 15 frames through 3 s.  Each frame holds
`Vx`, `Vy`, `Vz` and is about 2.4 MB, about 36 MB total for 15 frames.
Increase `time_increment` to save fewer frames; set `save_stress: true` if
stress is also needed.  The 5 Hz source corresponds to a shear wavelength
of 1700/5 = 340 m, or about 34 grid points per wavelength at `dx = 10 m`
(about 17 points at 10 Hz).

The grid generator may also be invoked with another configuration or output
directory:

```bash
python3 preprocess/prep_grid/gen_grid.py --config config.json --output-dir /tmp/grid_out
```

It writes one global `coord_px0_py0_pz0.nc` and `grid.png`.  Set
`flag_topo: 0` for a horizontal top (default example) or `flag_topo: 1` to
enable the retained Gaussian-hill topography, then rerun
`python3 preprocess/prep_grid/gen_grid.py` to regenerate the grid.  Under MPI,
the solver reads only each process's coordinate, metric, and medium region
and exports per-process files `coord_px{px}_py{py}_pz{pz}.nc`,
`metric_px{px}_py{py}_pz{pz}.nc`, and `media_px{px}_py{py}_pz{pz}.nc` (no
global gather).

Generate all layered medium files:

```bash
python3 preprocess/prep_medium/gen_1cmp_lay.py
python3 preprocess/prep_medium/gen_aciso_lay.py
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_medium/gen_elvti_prem_lay.py
python3 preprocess/prep_medium/gen_elvti_lay.py
python3 preprocess/prep_medium/gen_elvti_cij_lay.py
python3 preprocess/prep_medium/gen_eltti_lay.py
python3 preprocess/prep_medium/gen_eltti_bond_lay.py
python3 preprocess/prep_medium/gen_elaniso_lay.py
python3 preprocess/prep_medium/gen_eliso_grid.py --nx 22 --ny 18 --ngz 5 6 10
```

The default `gen_eliso_grid.py` resolution (126 x 106 x 133 rows) produces a
large text table; pass `--nx`, `--ny`, `--ngz` for a compact demonstration
file.  Every interior row of both the default and compact outputs satisfies
`vp > sqrt(2) * vs`.  The default example uses a homogeneous medium; a
layered example is configured as:

```json
"medium": {
  "type": "elastic_iso",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_iso.md3lay",
  "equivalent_method": "loc"
}
```

To use the generated grid medium instead, set `"input": "grid"` and
`"grid_file": "preprocess/prep_medium/topolay_el_iso.md3grd"` with a grid
shape covered by the table.  Other layer files can be selected similarly, for
example `elastic_vti` with `basin_el_vti.md3lay`, `elastic_aniso` with
`basin_el_tti.md3lay` (or `basin_el_aniso.md3lay`), and `viscoelastic_iso`
with a base elastic medium plus the appropriate `viscoelastic` section.

Generate an import medium block, for example a GMB viscoelastic model for a
10 x 9 x 8 grid:

```bash
python3 preprocess/prep_medium/gen_visco_gmb_import.py \
  --output-dir /tmp/visco_media --nx 10 --ny 9 --nz 8 \
  --json-out /tmp/visco_media/visco.json
```

Then configure `"medium": {"type": "viscoelastic_iso", "input": "import",
"directory": "/tmp/visco_media", "viscoelastic": ...}` using the saved
`visco.json` values.

## Source and station files

Edit the parameters at the top of `prep_source/gen_src_stfname.py` or
`prep_source/gen_src_stfvalue.py` and run them; both default to writing under
`preprocess/`.  `--output` selects another path.

`prep_station/gen_station.py` writes a line of stations at the script-defined
coordinates; `--output` selects another path.

## Physical-coordinate preparation

`prepare_physical_coordinates.py` converts 3-D depth-type station/source
points (`x y z flag`) to absolute physical `z` and checks them against the
grid.  Example point file:

```text
# x y z flag (1=depth below free surface, 0=physical z)
2500 2000 100 1
2500 2000 -500 0
```

Run it from the repository root:

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid preprocess/config.json points.dat \
  --converted-out converted_points.dat \
  --log-out prepare_physical_coordinates.log
```

## Post-processing

Individual plots can be produced from the example output with:

```bash
python3 -c "from post import draw_snap; draw_snap('preprocess/config.json', 'output', id=1, varnm='Vx', ns=1, ne=1, slice_axis='z', slice_index=-1, save_dir='post', clrmp='seismic')"
python3 -c "from post import draw_grid_coord; draw_grid_coord('output', flag_print=0)"
python3 -c "from post import draw_media; draw_media('output', varnm='Vp', flag_print=0)"
python3 -c "from post import draw_seismo_recv; draw_seismo_recv('preprocess/config.json', 'output', varnm='Vx')"
```

(Replace `ne` with the number of saved frames reported by the solver.)
