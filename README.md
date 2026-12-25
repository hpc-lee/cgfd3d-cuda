# cgfd3d-cuda

`cgfd3d-cuda` is a GPU solver for three-dimensional (3D) elastic, viscoelastic,
and acoustic wave propagation on Cartesian or curvilinear finite-difference
grids.  It follows the same three-stage organization as the companion 2D
solver:

- `preprocess/`: example inputs and preparation tools (grids, media, sources,
  stations, depth conversion);
- `cgfd3d/`: Python runtime package (configuration, CLI, grid/metric and
  medium preparation, source/station handling, time-step orchestration, MPI
  helpers, NetCDF output);
- `post/`: post-processing and plotting helpers for 3D NetCDF outputs;

plus the pybind11 CUDA/C++17 extension:

- `src_cuda/`: `cgfd3d._cuda`, implementing the 9-component curvilinear
  velocity-stress operators, six-face boundaries, GMB memory-variable update,
  source injection, sampling/snapshot kernels, and CUDA-aware MPI halo
  transport.

The full user manual (configuration reference, 3D file formats, numerical
methods, viscoelastic attenuation, MPI details, and output conventions) is
available as
[`docs/user_manual/manual_CGFD3D.pdf`](docs/user_manual/manual_CGFD3D.pdf);
its LaTeX sources and build script are in `docs/user_manual/`.

## Features

- First-order 3D velocity-stress formulation with nine components
  (`Vx`, `Vy`, `Vz`, `Txx`, `Tyy`, `Tzz`, `Txy`, `Txz`, `Tyz`), advanced by a
  four-stage DRP/MacCormack Runge-Kutta scheme on Cartesian or curvilinear
  grids.  Acoustic media use four components (`Vx`, `Vy`, `Vz`, `P`, with `P`
  stored in the `Txx` slot internally).
- Cartesian grids (`grid.type: "cartesian"`) and imported curvilinear grids
  (`grid.type: "import"`); metric calculation or metric import.  Geometry is
  described by the nine metric coefficients (`xi_x`, `xi_y`, `xi_z`,
  `eta_x`, `eta_y`, `eta_z`, `zeta_x`, `zeta_y`, `zeta_z`) and the Jacobian
  `jac` (ten exported arrays).
- Six independently configured boundary faces: `x_left`, `x_right`,
  `y_front`, `y_back`, `z_bottom`, `z_top`.  Types: CFSPML, ABLEXP, and a
  free top surface (`free`, only valid on `z_top`).
- Media types: `acoustic_iso`, `elastic_iso`, `elastic_vti`,
  `elastic_aniso` (full 21-component stiffness, including TTI Bond/Thomsen
  rotation with dip and azimuth), and `viscoelastic_iso` with Graves-Q
  attenuation or generalized-Maxwell-body (GMB) relaxation.
- Media input: `code`, `import` (NetCDF `media_px0_py0_pz0.nc`), `grid`
  (`.md3grd`), and `layer` (`.md3lay`), with equivalent-medium methods `loc`
  (default), `har`, and `ari` for grid and layer inputs.
- Sources: analytic wavelets (Ricker, Ricker derivative, Gaussian, Gaussian
  derivative) and discrete source-time functions; mechanisms `force`,
  `moment`, or `both`.  Force has three components (`x`, `y`, `z`) and
  moment has six (`xx`, `yy`, `zz`, `xy`, `xz`, `yz`).  Isotropic explosion
  sources are moment tensors with `Mxx = Myy = Mzz` and zero off-diagonals.
- Outputs (all NetCDF3 64-bit offset): coordinates, metric, media, volume
  snapshots, station traces, receiver-line traces, and free-surface
  PGV/PGA/PGD (`PG_V_A_D_px0_py0_pz0.nc`) distributions.  Arrays are stored
  x-fastest: exported volumes have shape `(nk, nj, ni)`, solver arrays add
  three ghost layers on every side, and snapshots have shape
  `(time, k, j, i)`.
- 3D MPI execution with `parallel.process_grid = [npx, npy, npz]`, three
  ghost layers on every side of each local block, and CUDA-aware halo
  exchange in x-then-y-then-z face order.
- Optional FP16 low-memory storage (`CGFD3D_LOWMEM=fp16`): scaled FP16
  wavefield, metric, and active medium arrays with FP32 arithmetic, PML
  auxiliary state, and I/O; see the FP16 section below.
- Post-processing and plotting tools in `post/` for grid, metric, media,
  snapshots, slices, station seismograms, receiver-line seismograms, and
  PGVAD maps.

Not supported or limited:

- The `equivalent_method: "tti"` averaging mode is not supported and is
  rejected with an explicit error.  TTI physics is available through
  `elastic_aniso` with TTI/Thomsen/Bond property formats and Bond rotation;
  it is not an equivalent-medium averaging method.
- `viscoelastic_iso` is usable with `medium.input` `code` and `import`
  (Graves-Q or GMB).  Viscoelastic `layer`/`grid` input requires auxiliary
  Qp/Qs models that are not part of the JSON medium schema and stop with an
  explicit error.
- `elastic_aniso` requires an explicit positive `time.dt`; stability
  time-step estimation is not implemented for that type.
- The free surface is only supported on `z_top`.
- Acoustic snapshots with `save_strain: true` create an `Eii` variable for
  format parity but do not populate it.  Strain trace columns (`Exx`, `Eyy`,
  `Ezz`, `Exy`, `Exz`, `Eyz`) are written for `elastic_iso` stations;
  snapshot strain is computed for all non-acoustic media (direct isotropic
  formulas for isotropic/viscoelastic, 6x6 stiffness inversion for VTI and
  anisotropic).
- Output is NetCDF only; SAC output is not produced.

## Requirements and build

- Python >= 3.8 with `torch`, `netCDF4`, `numpy`, and `mpi4py` (runtime);
  `pybind11` is required to build the extension; `matplotlib` and `Pillow`
  are needed for `post/`.
- CUDA toolkit (tested with CUDA 11.8) and a supported GPU architecture
  (default `SMCODE=sm_86`).
- A CUDA-aware OpenMPI installation (`include/mpi.h`, `libmpi`, and
  `libcudart` are linked by the build).

Build the extension from the repository root:

```bash
python3 setup.py build_ext --inplace
```

This produces `cgfd3d/_cuda*.so`.  Host C++ is compiled with
`-std=c++17 -O3`; CUDA sources are compiled by parallel `nvcc` jobs with
`-O3 -std=c++17 -arch=$SMCODE`.  A clean rebuild is
`rm -rf build cgfd3d/_cuda*.so && python3 setup.py build_ext --inplace`.

The build auto-detects CUDA and MPI.  Optional environment variables:

| Variable | Meaning |
|---|---|
| `CUDAHOME` | CUDA toolkit root containing `bin/nvcc`; auto-detected. |
| `MPI_HOME` | OpenMPI root containing `include/mpi.h`; auto-detected from common locations or `mpirun`/`mpicc`. |
| `SMCODE` | CUDA architecture passed to `nvcc`; default `sm_86`. |
| `CGFD3D_NVCC_EXTRA` | Extra options appended to every `nvcc` command. |
| `CGFD3D_LOWMEM` | Set to `fp16` to enable FP16 low-memory storage; default is FP32. |

## Quick start

From the repository root, generate the example inputs, run the solver, and
plot the final free-surface snapshot:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py
python3 preprocess/prep_source/gen_src_stfname.py
python3 preprocess/prep_station/gen_station.py
python3 -m cgfd3d preprocess/config.json --verbose 101
python3 post/plot_example.py
```

The example `preprocess/config.json` is a 21 x 17 x 15 Cartesian
elastic-isotropic model with CFSPML on five faces, a free top surface, a
layered basin medium (`layer` input, `loc`), an analytic moment source, five
stations, two receiver lines, and one volume snapshot.  Outputs are written
to `output/` (`coord_px0_py0_pz0.nc`, `metric_px0_py0_pz0.nc`,
`media_px0_py0_pz0.nc`, `volume_vel.nc`, `event_example.stations.nc`,
`event_example.line_x_1.nc`, `event_example.line_y_1.nc`, and
`PG_V_A_D_px0_py0_pz0.nc`).  `post/plot_example.py` writes
`post/example_figure.png`.

## Preparing inputs

### Grid

For a Cartesian grid set `grid.shape` `[nx, ny, nz]`, `grid.origin`
`[x0, y0, z0]`, and `grid.spacing` `[dx, dy, dz]`, with metric calculation:

```json
"grid": {
  "shape": [21, 17, 15],
  "type": "cartesian",
  "origin": [4000.0, 4000.0, -1400.0],
  "spacing": [100.0, 100.0, 100.0]
},
"metric": {"type": "calculate"}
```

Coordinates use a right-handed `x, y, z` convention with `z` positive
upward; `z_top` is the free-surface side.  The `shape` entries count physical
interior points; three ghost layers are added on every side internally.

For an imported curvilinear grid, `grid.directory` must contain
`coord_px0_py0_pz0.nc` with variables `x`, `y`, `z` of shape `(nk, nj, ni)`.
Files written by the solver and the grid generators also carry the
attributes `count_of_physical_points = [ni, nj, nk]` and
`global_index_of_first_physical_points = [0, 0, 0]`:

```json
"grid": {
  "shape": [20, 16, 7],
  "type": "import",
  "directory": "/tmp/grid_multi"
},
"metric": {"type": "calculate"}
```

`metric.type` may instead be `"import"` with a directory containing
`metric_px0_py0_pz0.nc` with variables `jac`, `xi_x`, `xi_y`, `xi_z`,
`eta_x`, `eta_y`, `eta_z`, `zeta_x`, `zeta_y`, `zeta_z` on `(k, j, i)`.

Example grid generators (Python scripts for the 3D interface workflow):

```bash
python3 preprocess/prep_grid/gen_single_lay.py --nx 20 --ny 16 --cells 6 --output-dir /tmp/grid_single
python3 preprocess/prep_grid/gen_multi_lay.py --nx 20 --ny 16 --cells 3 3 --output-dir /tmp/grid_multi
```

They write `.gdlay` interface files, `coord_px0_py0_pz0.nc`, and a grid plot.
The default resolution for `gen_single_lay.py` is 126 x 106 x 64 points
(63 cells); for `gen_multi_lay.py` it is 126 x 106 x 64 points
(43 + 10 + 10 cells).  `gdlay_io.py`
provides `gdlay_export`, `gdlay_import`, and coordinate writing helpers.

### Medium

Choose `medium.type` and `medium.input`:

| `medium.type` | Properties |
|---|---|
| `acoustic_iso` | `rho`, `kappa` |
| `elastic_iso` | `rho`, `lambda`, `mu` |
| `elastic_vti` | `rho`, `c11`, `c13`, `c33`, `c55`, `c66` |
| `elastic_aniso` | `rho` + 21 `cij` components |
| `viscoelastic_iso` | Graves: `rho`, `lambda`, `mu`, `Qs`; GMB: `rho`, `lambda`, `mu`, `Qp`, `Qs`, `Ylam1..`, `Ymu1..` |

Input methods:

- `code`: built-in synthetic medium.  Acoustic `rho=1500`, `Vp=3000`;
  elastic `rho=1500`, `Vp=3000`, `Vs=2000`; VTI/anisotropic use the built-in
  constants (`rho=1500`, `c11=25.2e9`, `c13=10.962e9`, `c33=18.0e9`,
  `c55=5.12e9`, `c66=7.168e9`); viscoelastic code uses `Qp=80`, `Qs=40`
  (GMB) or `Qs=20` (Graves).
- `import`: NetCDF `media_px0_py0_pz0.nc` in `medium.directory` on
  `(nk, nj, ni)` containing the active components for the selected type.
  For GMB the file must include `rho`, `lambda`, `mu`, `Qp`, `Qs`, and the
  `Ylam*`/`Ymu*` arrays generated by the preprocessing tool; calibration is
  also performed during setup.
- `layer`: C-compatible `.md3lay` file (`medium.layer_file`), optional
  `equivalent_method` (`loc`, `har`, `ari`).
- `grid`: C-compatible `.md3grd` file (`medium.grid_file`), optional
  `equivalent_method`.

```json
"medium": {
  "type": "elastic_iso",
  "input": "layer",
  "layer_file": "preprocess/prep_medium/basin_el_iso.md3lay",
  "equivalent_method": "loc"
}
```

`.md3lay` stores a uniform interface mesh
(`media_type NI NX NY MINX MINY DX DY`) and rows of
`elevation p p_grad p_pow ...` for every property; property evaluation below
an interface uses
`p(z) = p_base + (z_interface - z)^p_pow * p_grad`, with base, gradient, and
power bilinearly interpolated in `x, y`.  `.md3grd` stores a layered regular
grid (`media_type NL NGz[0..NL-1] NX NY X0 Y0 DX DY`) and rows of
`elevation prop ...` with `NI = sum(NGz)`, ordered by layer, `y`, and `x`.
Property columns per media type are defined in `cgfd3d/io/media.py` and the
manual.  `loc` evaluates pointwise; `har`/`ari` subdivide each cell cut by an
interface into an 8 x 8 x 8 submesh (729 points) and apply harmonic or
arithmetic averaging.

Supported `(medium.type, file media type)` combinations:

- `acoustic_iso` with `acoustic_isotropic`;
- `elastic_iso` with `elastic_isotropic`;
- `elastic_vti` with `elastic_vti_prem`, `elastic_vti_thomsen`, or
  `elastic_vti_cij`;
- `elastic_aniso` with isotropic, VTI, TTI, or anisotropic CIJ formats:
  `elastic_isotropic`, `elastic_vti_prem`, `elastic_vti_thomsen`,
  `elastic_vti_cij`, `elastic_tti_thomsen`, `elastic_tti_bond`,
  `elastic_aniso_cij`.  TTI formats include `dip` and `azimuth` (degrees) and
  are rotated by the Bond transform.

Viscoelastic configuration uses a nested `viscoelastic` section:

```json
"medium": {
  "type": "viscoelastic_iso",
  "input": "import",
  "directory": "/tmp/visco_media",
  "viscoelastic": {
    "type": "gmb",
    "Qs_freq": 1.0,
    "number_of_maxwell": 2,
    "reference_frequency": 5.0,
    "min_frequency": 1.0,
    "max_frequency": 15.0
  }
}
```

For Graves-Q use `"viscoelastic": {"type": "graves", "Qs_freq": 2.0}`.  GMB
requires `Qs_freq`, `number_of_maxwell` (two or more mechanisms are
recommended; up to 10 are accepted), `reference_frequency`,
`min_frequency`, and `max_frequency`.  The GMB calibration (relaxation
frequencies, least-squares weights `Ylam`/`Ymu`, relaxed `lambda`/`mu`, and
memory update coefficients) is computed once in Python and stored/uploaded
with the medium.  See Chapter 6 of the manual for the equations.

Example medium generators:

```bash
python3 preprocess/prep_medium/gen_eliso_lay.py       # basin_el_iso.md3lay
python3 preprocess/prep_medium/gen_eliso_grid.py --nx 22 --ny 18 --ngz 5 6 10
python3 preprocess/prep_medium/gen_aciso_lay.py
python3 preprocess/prep_medium/gen_elvti_lay.py
python3 preprocess/prep_medium/gen_eltti_bond_lay.py
python3 preprocess/prep_medium/gen_elaniso_lay.py
python3 preprocess/prep_medium/gen_visco_gmb_import.py \
  --output-dir /tmp/visco_media --nx 10 --ny 9 --nz 8 \
  --json-out /tmp/visco_media/visco.json
python3 preprocess/prep_medium/gen_visco_graves_import.py \
  --output-dir /tmp/visco_graves --nx 10 --ny 9 --nz 8
```

`preprocess/prep_medium/` also contains `gen_1cmp_lay.py`,
`gen_aciso_import.py`, `gen_eliso_import.py`, `gen_elvti_import.py`,
`gen_elvti_prem_lay.py`, `gen_elvti_cij_lay.py`, `gen_eltti_lay.py`,
`gen_elaniso_import.py`, `import_models.py`, and `media_io.py`.  See
`preprocess/README.md` for the full list and parameters.

### Source, stations, and receiver lines

Generate example JSON files:

```bash
python3 preprocess/prep_source/gen_src_stfname.py --output preprocess/source.json
python3 preprocess/prep_station/gen_station.py --output preprocess/station.json
```

Set `"source": {"file": "preprocess/source.json"}` and
`"stations": {"file": "preprocess/station.json"}` in the configuration.
A source JSON has top-level `event`, `coordinate_type` (`physical` or
`index`), `mechanism` (`force`, `moment`, `both`), `stf`, and `sources`.
For analytic wavelets `stf` is `{"type": "analytic", "length": <seconds>}`
and each record has `x`, `y`, `z`, `tstart`, `wavelet`
(`{"type": "ricker"|"ricker_deriv"|"gaussian"|"gaussian_deriv",
"coefficients": [...]}`), plus `force` (`x`, `y`, `z`) and/or `moment`
(`xx`, `yy`, `zz`, `xy`, `xz`, `yz`).  For discrete STF `stf` is
`{"type": "discrete", "dt": ..., "nt": ...}` and each record has a `samples`
object with keys `force_x`, `force_y`, `force_z`, `moment_xx`, `moment_yy`,
`moment_zz`, `moment_xy`, `moment_xz`, `moment_yz` as required by the
mechanism.  Coefficients for Ricker wavelets are `[f_c, t_0]`; for Gaussian
wavelets they are `[a, t_0]` (width and time shift in seconds).

Station JSON has `coordinate_type` (`physical` or `index`) and a list of
records with unique `name`, `x`, `y`, `z`, and optional `is_depth`
(`1`/`true` means `z` is depth below the top surface and is converted by the
solver's surface-row interpolation; `0` means absolute physical `z`).
Source records do not have an `is_depth` field; use absolute coordinates or
convert them beforehand.

Receiver lines are configured in the simulation JSON with 0-based global
physical grid indices in `[i, j, k] = [x, y, z]` order:

```json
"receiver_lines": [
  {"name": "line_x_1", "start": [4, 8, 14],
   "increment": [3, 0, 0], "count": 5},
  {"name": "line_y_1", "start": [10, 2, 14],
   "increment": [0, 3, 0], "count": 5}
]
```

Stations are interpolated trilinearly from the eight surrounding grid nodes;
receiver-line points are exact grid nodes (`start + n * increment`).  Points
outside the computation domain are skipped with a warning.

Snapshots are configured as a list:

```json
"snapshots": [
  {"name": "volume_vel", "start": [0, 0, 0], "count": [21, 17, 15],
   "increment": [1, 1, 1], "time_start": 0, "time_increment": 25,
   "save_velocity": true, "save_stress": true, "save_strain": false}
]
```

`start`, `count`, and `increment` are in `[i, j, k]`; `time_start` is the
0-based step index and `time_increment` the positive frame interval.  A frame
is saved at step `it` when `it >= time_start` and
`(it - time_start) % time_increment == 0`.  At least one of
`save_velocity`, `save_stress`, `save_strain` must be true.  Times are
post-step: `t = (it + 1) * dt + t0`; no `t = 0` frame is written.  When
`z_top` is a free surface, the solver also writes the free-surface
`PG_V_A_D_px0_py0_pz0.nc` file containing `PGV`, `PGVh`, `PGVx`, `PGVy`,
`PGVz`, `PGA`, `PGAh`, `PGAx`, `PGAy`, `PGAz`, `PGD`, `PGDh`, `PGDx`,
`PGDy`, `PGDz` on a ghost-inclusive `(j, i)` plane.  `post.gather_pgvad`
returns the physical interior by default.

### Converting depth points and checking points against the grid

`preprocess/prepare_physical_coordinates.py` converts 3D depth points to
absolute physical `z` and checks that station/source points lie inside the
grid.  Each non-empty input line is `x y z flag`, where `flag=1` means `z`
is depth below the top surface and `flag=0` means `z` is already absolute.
It uses the same FP32 surface-row interpolation as the solver, reports
out-of-grid points on stderr and in `--log-out`, and writes converted depth
points as `point_index x y z` to `--converted-out` (and stdout):

```bash
python3 -m preprocess.prepare_physical_coordinates \
  --grid preprocess/config.json preprocess/points.dat \
  --converted-out converted_points.dat \
  --log-out prepare_physical_coordinates.log
```

`--grid` accepts a full simulation configuration JSON or a grid-only JSON;
the point file may be omitted or `-` to read stdin.  Blank lines and `#`
comments are ignored.

## Running simulations

```bash
python3 -m cgfd3d preprocess/config.json
python3 -m cgfd3d config.json --verbose 101
```

`--verbose`/`-v` defaults to 1; values above 100 print detailed setup
(source localization, time settings, medium information), and values above
1000 print diagnostics.  Errors print to stderr and return a non-zero exit
status.  `output.chunk_steps` (default 10) controls how many time steps are
buffered per NetCDF write.

Time control: if `time.dt` is omitted, `time.duration` is required and
`check_stability` must be true; the solver estimates `dtmax` (CFL 1.3) and
uses the first three significant digits of `dtmax` as `dt`, with
`steps = round(duration / dt)`.  If `dt` is supplied, specify exactly one of
`steps` or `duration`.  With `check_stability: true`, `dt` must not exceed
`dtmax`.  `elastic_aniso` requires an explicit `time.dt`.

### MPI runs

Set `parallel.process_grid = [npx, npy, npz]` in the JSON configuration; the
product must equal the MPI process count.  Launch with a CUDA-aware MPI:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 mpirun -np 4 python3 -m cgfd3d config.json
```

Each rank uses the GPU whose visible index equals its rank.  The process grid
is `[npx, npy, npz]` (rank order x slowest, z fastest).  Each axis is
partitioned using the rule that adds CFSPML layers before averaging and
subtracts each physical boundary process's PML layers; every local block
must have at least six points (two times the three ghost layers) and at least
its PML layer count.  Local arrays are `(local_ni + 6) x (local_nj + 6) x
(local_nk + 6)`.  Halo exchange uses CUDA-aware MPI on device buffers with
non-blocking receives started before each RK stage; at stage end x faces are
packed/sent, waited/unpacked, then y faces (including fresh x ghosts), then z
faces (including fresh x/y ghosts), populating all corner ghost cells.
Outputs are gathered to rank 0 and written in the same layout as serial
runs.  Serial runs never initialize MPI.

The bundled `benchmark/mpi_consistency.py` runs b01 with `[2,2,1]` on four
ranks and checks bitwise equality with the serial output:

```bash
python3 benchmark/mpi_consistency.py --gpu-list 0,1,2,3
```

### Performance and verification

The large performance case (`benchmark/cases/large/config.json`) uses a
300 x 200 x 200 Cartesian elastic-isotropic grid, 20-layer CFSPML on five
sides, a free top surface, 100 steps at `dt = 0.025`, and one surface
snapshot.  Measured on an NVIDIA A40 (CUDA 11.8, PyTorch 2.7.1+cu118,
OpenMPI 4.1.5) with report
`benchmark/output/reports/large_performance.json`:

| Program | Wall (s) | Inner time loop (s) | Preprocess (s) | Solve (100 steps) (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|
| cgfd3d-cuda (ours) | 12.02 | n/a | 1.59 | 8.63 (86.3 ms/step) | 3528 |
| the reference solver gpu-CGFD3D-elastic | 10.02 | 7.00 (101 iterations, 69.3 ms/iter) | n/a | n/a | 3544 |

The reference solver gpu-CGFD3D-elastic executes `steps + 1 = 101` time-loop
iterations while this solver performs exactly the configured 100 steps; the
wall-time ratio is 0.834 (ours 1.20x the reference wall time including
Python/setup overhead) and the solve-timer/inner-loop ratio is 1.16.  Peak GPU memory is essentially
identical (3528 vs 3544 MiB including the ~7 MiB idle baseline).  See
`docs/performance.md` for details.

Small benchmark cases `b01`-`b06` (Cartesian CFSPML, ABLEXP, imported
curvilinear grid, force+moment discrete STF, layer `loc`/`har`/`ari`, and
import acoustic/VTI/anisotropic/GMB/Graves) all pass against the saved
reference outputs with `max_rel` between `2.59e-7` and `7.27e-7`, below the
`5e-5` target and `1e-4` limit.  Four-rank `[2,2,1]` b01 output is bitwise equal
(`max_abs = 0`) to the serial run for snapshot, station, receiver-line, and
PGVAD files.  Run the benchmark suite with:

```bash
python3 benchmark/run_cases.py --all --gpu 0
python3 benchmark/run_cases.py --case large --gpu 0
python3 benchmark/run_cases.py --case b05 --variant har --gpu 0
```

### FP16 low-memory storage

Enable with:

```bash
CGFD3D_LOWMEM=fp16 python3 -m cgfd3d config.json
CGFD3D_LOWMEM=fp16 CUDA_VISIBLE_DEVICES=0,1,2,3 \
  mpirun -np 4 python3 -m cgfd3d config.json
```

In this mode the four wavefield state layers (all active components), the
ten metric arrays, and the active medium components are stored as scaled
FP16.  PML auxiliary state, viscoelastic relaxation weights and frequencies
(`Ylam*`, `Ymu*`, `wl`), source and boundary coefficients, finite-difference
and RK coefficients, sampling/snapshot staging, halo exchange buffers and
scale factors, and NetCDF I/O remain FP32.  All arithmetic is FP32: values
are loaded with `__half2float(v) * scale` and stored with
`__float2half_rn(v * inv_scale)` using power-of-two scales.

Scales are static and computed at startup.  Metric and medium scales use
full-array maxima (`scale_from_max`, mapping each array maximum to at most
`2^14`).  Wavefield scales are estimated on rank 0 from the global source
impulse, mean positive density and Jacobian, and the maximum medium
characteristic impedance; multiple sources take the maximum per source and
component, velocity and stress are coupled by `sigma ~ Z_ref * v`, GMB
memory components use a strain scale, and the target stored peak is about
`2^8` (`scale_from_estimate`).  Rank 0 broadcasts the scales in MPI runs.
MPI halo exchange transfers physical FP32 values through FP32 buffers while
persistent wavefield storage remains FP16.  The active wavefield and PML
auxiliary layers are checked for `NaN`/`Inf` approximately every 1000 steps
and at the final step; sampling and snapshot kernels read the active FP16
layer and convert to FP32 into FP32 staging buffers.

Without `CGFD3D_LOWMEM=fp16`, the low-memory switch is inactive and the
solver uses FP32 storage throughout; on the 12 `b01`-`b06` variants, the
default path produces output files bitwise identical to the FP32 storage
path.  FP16 strong-trace relative L2 errors (traces above 10%
of the case/class peak) are at most 0.383% for velocity (b06), 0.230% for
stress (b06), 0.227% for strain (b03), and 0.289% for GMB memory variables
(b06); the limits are 1% for velocity and 3% for stress/strain.  All FP16
outputs are finite.  b01 FP16 runs on 2 ranks (`[2,1,1]`, `[1,2,1]`), 4
ranks (`[2,2,1]`), and z-split grids (`[1,1,2]`, `[2,1,2]`) are bitwise
identical to the serial FP16 run.  Re-run the accuracy check with:

```bash
python3 benchmark/fp16_validate.py --gpu 0
```

On an NVIDIA A40 with 20-layer CFSPML on five sides and a free top, the
700 x 500 x 500, 100-step case (`benchmark/cases/large_mem/config.json`)
uses 38848 MiB peak GPU in FP32 and 21966 MiB in FP16 (43.4% reduction);
solve time is 91.80 s (918 ms/step) in FP32 and 52.81 s (528 ms/step) in
FP16 (1.74x faster), with comparable preprocessing (8.94 s versus 9.21 s).
The larger 900 x 600 x 400, 20-step case (`benchmark/cases/large_fp16/`)
runs in FP16 at 26518 MiB peak; FP32 allocation exceeds the 45 GiB usable
device memory and fails with CUDA out of memory.  See
`docs/user_manual/manual_CGFD3D.pdf` Chapter 8 for details.

## Post-processing

`post/plot_example.py` reads `preprocess/config.json` and the example output
and plots the final `Vx` snapshot on the free surface, writing
`post/example_figure.png`:

```bash
python3 post/plot_example.py
```

The `post/` package provides NetCDF readers (`gather_coord`, `gather_media`,
`gather_metric`, `gather_snap`, `gather_slice`, `gather_pgvad`,
`open_netcdf` in `post/netcdf_io.py`) and plotting helpers (`draw_grid_coord`,
`draw_media`, `draw_metric`, `draw_snap`, `draw_slice`, `draw_seismo_recv`;
`post/_shared.py` contains slicing and axis helpers).  Example API usage:

```python
from post import (
    draw_snap, draw_grid_coord, draw_media, draw_metric,
    draw_seismo_recv, draw_slice, gather_pgvad,
)

cfg = "preprocess/config.json"
out = "output"
draw_grid_coord(out, flag_print=1, output_path="/tmp/grid.png")
draw_media(out, varnm="Vp", flag_print=1, output_path="/tmp/vp.png")
draw_metric(out, varnm="jac", flag_print=1, output_path="/tmp/jac.png")
draw_snap(cfg, out, id=1, varnm="Vx", ns=1, ne=4, slice_axis="z",
          slice_index=-1, save_dir="/tmp/post", clrmp="seismic")
draw_slice(cfg, out, id=1, varnm="Vx", axis="z", index=14,
           flag_print=1, save_dir="/tmp/post")
draw_seismo_recv(cfg, out, varnm="Vx", flag_print=1, out_dir="/tmp/post")
pgv = gather_pgvad(out, "PGV")
```

Snapshot and trace times are post-step `t = (it + 1) dt + t0`;
`draw_seismo_recv(..., include_t0=True)` prepends a zero sample at `t0`.
`draw_snap`/`draw_media`/`draw_metric` accept `slice_axis` in `x`, `y`, `z`
and `slice_index=-1` for the last plane; `draw_slice` uses a 0-based global
grid index from the snapshot configuration.  The NetCDF readers work
identically on serial and MPI-gathered output.

## Repository layout

```text
cgfd3d/                    Python runtime package
  __main__.py              CLI entry point
  config/                  configuration schema, models, parser, validation
  grid.py, locate.py       grid/metric setup, depth conversion, localization
  boundary.py              six-face CFSPML/ABLEXP/free-surface coefficients
  source.py, fd.py         wavelets/injection and 3D DRP/MacCormack tables
  medium.py                medium container, code/import, viscoelastic GMB
  medium_grid.py           grid-medium loc/har/ari and stiffness conversion
  medium_layer.py          layer-medium loc/har/ari
  medium_common.py         shared FP32 arithmetic, interpolation, Bond/VTI
                           helpers for medium construction
  io/                      JSON, .md3grd/.md3lay, NetCDF I/O
  solver/                  setup, allocation, interface, state, time loop,
                           distribution, outputs, progress
  parallel.py, numeric.py  3D MPI partition and scalar FP32 helpers
src_cuda/
  include/                 C++ headers (Simulation, MediumView, Grid, FD)
  bindings/                pybind11 torch tensor helpers
  cuda/                    per-medium kernels, boundary kernels, DRP/fd
                           headers, halo_exchange.cu, solver_cuda.cu
  pybind_module.cpp        cgfd3d._cuda module
preprocess/                example inputs and preparation tools
post/                      post-processing and plotting helpers
benchmark/                 test cases b01-b06/large, references, reports
tests/                     unit and end-to-end tests
docs/                      performance record and user manual source/PDF
setup.py, pyproject.toml   build configuration
```

## Testing

```bash
python3 -m unittest discover -s tests
```

The suite covers configuration parsing, grid/metric construction,
localization, medium processing (including viscoelastic calibration), boundary
coefficients, FD tables, source/station/output modules, the extension
interface contract, small GPU runs for every medium type, and MPI halo
helpers.  Tests requiring saved reference outputs are skipped unless
`CGFD3D_REF_DIR` is set.
