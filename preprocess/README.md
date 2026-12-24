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

- `config.json`: example 21 x 17 x 15 Cartesian-grid elastic-isotropic model
  with CFSPML absorbing boundaries, a free top surface, an analytic moment
  source, a layered basin medium, two receiver lines and a volume snapshot.
- `prep_grid/`: Python translations of the original grid-interface workflow:
  - `gen_single_lay.py`: single-layer curvilinear grid with a random
    band-limited free surface (`random_topo_single.gdlay`), writing
    `coord_px0_py0_pz0.nc` and `grid_single_lay.png`.
  - `gen_multi_lay.py`: four-interface curvilinear grid
    (`random_topo.gdlay`), writing `coord_px0_py0_pz0.nc` and
    `grid_multi_lay.png`.
  - `gdlay_io.py`: `gdlay_export`/`gdlay_import`, interface-to-grid linear
    interpolation, coordinate NetCDF writer and slice plotting.
  - `smooth2.py`: running-mean interface smoothing helper.
- `prep_medium/`: medium-file preparation for every supported layered medium
  type, following the original 3-D MATLAB preparation workflow:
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
  - All legacy media type names in `cgfd3d.io.media` are supported:
    `one_component`, `acoustic_isotropic`, `elastic_isotropic`,
    `elastic_vti_prem`, `elastic_vti_thomsen`, `elastic_vti_cij`,
    `elastic_tti_thomsen`, `elastic_tti_bond`, `elastic_aniso_cij`.
- `prep_source/`:
  - `gen_src_stfname.py`: analytic wavelet source JSON (`preprocess/source.json`)
    with 3-D `y` coordinates and force/moment mechanisms.
  - `gen_src_stfvalue.py`: discrete source-time-function sample source JSON.
  - `source_io.py`, `src_export.py`: JSON writer and original `.src` exporter.
  - `wavelets.py`: Ricker, Gaussian and derivative wavelets.
- `prep_station/gen_station.py`: generates `preprocess/station.json`.
- `prepare_physical_coordinates.py`: converts 3-D depth points (`x y z flag`,
  flag 1 = depth below the free surface, 0 = physical z) and checks them
  against the grid domain.

## Run the example

From the repository root, generate the example inputs first:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_source/gen_src_stfname.py
python3 preprocess/prep_station/gen_station.py
```

Then run the solver and plot the final free-surface snapshot:

```bash
python3 -m cgfd3d preprocess/config.json
python3 post/plot_example.py
```

The solver writes its files to `output/` and `post/plot_example.py` writes
`post/example_figure.png` from the final `Vx` snapshot.

Generate example curvilinear grids (optional; the default resolution matches
the original 126 x 106 interface mesh):

```bash
python3 preprocess/prep_grid/gen_single_lay.py
python3 preprocess/prep_grid/gen_multi_lay.py
python3 preprocess/prep_grid/gen_single_lay.py --nx 20 --ny 16 --cells 6 --output-dir /tmp/grid_single
python3 preprocess/prep_grid/gen_multi_lay.py --nx 20 --ny 16 --cells 3 3 --output-dir /tmp/grid_multi
```

To run with an imported multi-layer grid, set the grid section to
`"type": "import"`, `"shape": [20, 16, 7]`, and
`"directory": "/tmp/grid_multi"` (two layers of three cells give
`nz = 3 + 3 + 1 = 7`).  For the example source and stations, choose a grid
domain covering the example coordinates or generate matching source/station
files.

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
`vp > sqrt(2) * vs`.  The example configuration uses the layered file
generated by `gen_eliso_lay.py`:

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
`preprocess/`.  `--output` selects another path and `--src-output` also emits
the original ASCII `.src` layout used by the legacy program.

`prep_station/gen_station.py` writes a line of stations at the script-defined
coordinates; `--output` selects another path.

## Physical-coordinate preparation

`prepare_physical_coordinates.py` converts 3-D depth-type station/source
points (`x y z flag`) to absolute physical `z` and checks them against the
grid.  Example point file:

```text
# x y z flag (1=depth below free surface, 0=physical z)
4600 4900 100 1
4600 4900 -500 0
```

Run it from the repository root:

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid preprocess/config.json points.dat \
  --converted-out converted_points.dat \
  --log-out prepare_physical_coordinates.log
```

## Post-processing

See `benchmark/README.md` for benchmark commands.  Individual plots can be
produced from the example output with:

```bash
python3 -c "from post import draw_snap; draw_snap('preprocess/config.json', 'output', id=1, varnm='Vx', ns=1, ne=4, slice_axis='z', slice_index=-1, save_dir='post', clrmp='seismic')"
python3 -c "from post import draw_grid_coord; draw_grid_coord('output', flag_print=0)"
python3 -c "from post import draw_media; draw_media('output', varnm='Vp', flag_print=0)"
python3 -c "from post import draw_seismo_recv; draw_seismo_recv('preprocess/config.json', 'output', varnm='Vx')"
```

(Replace `ne` with the number of saved frames reported by the solver.)
