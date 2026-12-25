# cgfd3d-cuda Benchmarks

`benchmark/` contains small verification cases (`b01`-`b06`) and the large
performance case (`large`), together with the reference outputs produced by
the reference solver gpu-CGFD3D-elastic.

## Layout

- `cases/b01` ... `cases/b06`, `cases/large`: each directory holds the
  simulation `config.json`, additional variant configs (b05/b06) and a
  `prepare.py` input generator.  `cases/large_mem` and `cases/large_fp16`
  hold the FP16 memory/timing configurations and reuse the `large` inputs.
- `cases/b06`: five import-medium configs (`config_acoustic.json`,
  `config_vti.json`, `config_aniso.json`, `config_gmb.json`,
  `config_graves.json`); `prepare.py` writes the media blocks with the
  `preprocess/prep_medium/gen_*_import.py` helpers.
- `run_cases.py`: prepares inputs, runs `cgfd3d`, compares against the saved
  reference outputs, and runs the large timing case.
- `common.py`: reference-config translation, reference generation, output
  comparison, and the monitored run helper.
- `mpi_consistency.py`: runs b01 with 4 MPI ranks (`process_grid [2,2,1]`)
  and checks all NetCDF outputs bitwise against the serial run.
- `fp16_validate.py`: runs all `b01`-`b06` variants in FP32 and
  `CGFD3D_LOWMEM=fp16` modes and checks strong-trace relative L2 errors.
- `output/reference/`: saved reference outputs.
- `output/reports/`: JSON comparison and performance reports.
- `output/run/`: temporary run outputs (ignored by git).

## Cases

| Case | Grid / medium / physics | Reference |
|---|---|---|
| `b01` | 12x10x9 Cartesian, CFSPML + free top, `elastic_iso` code medium, analytic moment source | the reference solver gpu-CGFD3D-elastic |
| `b02` | same grid, ABLEXP + free top | the reference solver gpu-CGFD3D-elastic |
| `b03` | 12x10x9 imported curvilinear grid (3 layers), CFSPML + free top | the reference solver gpu-CGFD3D-elastic |
| `b04` | force + moment source with discrete STF samples | linear superposition of reference force-only and moment-only runs |
| `b05` | 12x10x9 grid over the layered basin model, `loc` / `har` / `ari` variants | the reference solver gpu-CGFD3D-elastic |
| `b06` | 10x9x8 grid, import media: acoustic, VTI, rotated anisotropic TTI, viscoelastic GMB, viscoelastic Graves-Q | the reference solver gpu-CGFD3D-elastic (Graves build for the Graves variant) |
| `large` | 300x200x200 Cartesian, 20-layer CFSPML + free top, `elastic_iso` code, 100 steps, dt=0.025 | performance measurement only; output not saved |

All small cases use `dt=0.001`, 20 steps, a 3-component Ricker analytic source
(b04 uses 21 discrete samples), three stations (s1 fractional, s2/s3 near
nodes), one 4-point or 3-point receiver line, and a full-volume snapshot
saved every 5 steps with velocity and stress.

## Run

Check that the selected GPU is idle, then from the repository root:

```bash
python3 benchmark/run_cases.py --list
python3 benchmark/run_cases.py --all --gpu 1
python3 benchmark/run_cases.py --case b05 --variant har --gpu 1
python3 benchmark/run_cases.py --case large --gpu 1
python3 benchmark/mpi_consistency.py --gpu-list 0,1,2,3
```

`run_cases.py` calls each case's `prepare.py` automatically (use
`--skip-prepare` to keep existing inputs).  The b01-b06 commands compare our
outputs against the saved references and write
`benchmark/output/reports/<case>_<variant>.json`.  A failing comparison
returns exit status 1.

To regenerate the references, run the reference solver gpu-CGFD3D-elastic
through the same translation layer:

```bash
CGFD3D_ORIG_BIN=/path/to/cgfd3d_orig/main \
CGFD3D_GRAVES_BIN=/path/to/cgfd3d_graves_ref/main \
python3 benchmark/run_cases.py --all --generate-reference --gpu 1
```

`--orig-bin` and `--orig-graves-bin` override the environment variables.
For the larger case, `--orig-bin` (or `CGFD3D_ORIG_BIN`) is required unless
`--no-original` is passed.

The reference solver gpu-CGFD3D-elastic was built from the read-only
`gpu-CGFD3D-elastic` source at commit `ed6b418`.  The Graves reference
binary carries the fixes needed to activate the Graves-Q update and surface
handling.

## Reference mapping notes

- Grid axis order in our config is `[nx, ny, nz]`; the reference solver
  config uses `number_of_total_grid_points_x/y/z`.  Our snapshot
  `time_start = t` maps to the reference `time_index_start = t + 1`;
  reference snapshot files are named `<name>_px0_py0_pz0.nc` and our files
  are `<name>.nc`.
- Stations/lines: the reference solver writes per-station/per-line SAC
  files; we write NetCDF with `station`/`record` axes including `y`.  The
  comparison skips the reference SAC sample at `t=0` and compares the
  post-step samples.
- **b04 force+moment**: the reference solver source reader activates force
  and moment with an `else if` chain, so `cmp_fi_mij == 3` only activates the
  force source (`force_actived=1, moment_actived=0`).  Because the elastic
  solver is linear, the b04 reference is the sum of two independent reference
  runs: force-only and moment-only with the same discrete STF.  Snapshots, station
  SAC traces and receiver-line SAC traces are summed; PGVAD is not included
  in the b04 reference.
- **PGVAD**: our `PG_V_A_D` covers the configured steps.  The reference
  solver runs `nt_total = steps + 1` time-loop iterations and therefore
  includes one additional surface update in PGV/PGA/PGD.  PGVAD comparisons are saved
  separately under `pgvad_components` in the reports and are not part of the
  pass threshold.
- **b05 mixed interface cells**: the b05 grid uses non-aligned spacing
  `[137, 123, 73]` with an origin that crosses an interface, so `loc`,
  `har`, and `ari` produce distinct reference outputs and distinct solver
  results.
- **Layer har/ari near-interface rule**: the reference solver's `isEqual()`
  in `media_utility.cpp` calls unqualified `abs(a - b)` on a float difference,
  which truncates to `int`; interface averaging therefore triggers whenever
  `|dz| < 1.0` model length unit rather than at `FLT_EPSILON`.  The Python
  layer evaluator uses the same condition so `layer` media `har`/`ari`
  exports match the reference bitwise, including interface subpoints.

## Verification results

Relative error for a component is `max_abs_diff / max_ref`, where `max_ref`
is the largest reference magnitude of the same physical variable in the case
(snapshot, station and receiver-line components are pooled per variable).
Per-trace relative errors are also recorded as `rel_trace`.  The acceptance
target is `5e-5` and the hard limit is `1e-4`.

| Case / variant | Components | `max_rel` | `max_trace_rel` | Status |
|---|---:|---:|---:|---|
| b01 | 90 | 3.97e-07 | 2.02e-06 | pass |
| b02 | 90 | 5.77e-07 | 1.59e-06 | pass |
| b03 | 90 | 4.01e-07 | 1.23e-06 | pass |
| b04 | 90 | 4.27e-07 | 1.89e-05 | pass |
| b05 loc | 90 | 3.20e-07 | 1.02e-06 | pass |
| b05 har | 90 | 7.27e-07 | 2.58e-06 | pass |
| b05 ari | 90 | 3.59e-07 | 5.03e-07 | pass |
| b06 acoustic | 28 | 2.59e-07 | 2.39e-04 | pass |
| b06 vti | 63 | 3.29e-07 | 5.27e-07 | pass |
| b06 aniso | 63 | 4.99e-07 | 6.26e-07 | pass |
| b06 gmb | 135 | 4.80e-07 | 1.17e-05 | pass |
| b06 graves | 63 | 2.70e-07 | 1.26e-06 | pass |

The acoustic `max_trace_rel` of `2.4e-4` comes from a station `Vy` trace
whose peak amplitude is ~`2.7e-11` (near-zero by symmetry); its absolute
error is `6.4e-15`, and the error normalized by the case `Vy` scale is
`2.6e-7`.

Multi-process consistency: `mpi_consistency.py` reports `bitwise_equal=true`
(`max_abs=0`) for snapshot, station, receiver-line and PGVAD files between
the serial run and the 4-rank `[2,2,1]` run.  The report is saved as
`output/reports/b01_mpi_consistency.json`.

See [`../docs/performance.md`](../docs/performance.md) for the large-case
timing and GPU memory results.  FP16 accuracy, MPI consistency, and
memory/timing validation are run with:

```bash
python3 benchmark/fp16_validate.py --gpu 0
```
