# Performance and Verification Record

Date: 2026-12-25

## Environment

- GPU: NVIDIA A40, 46068 MiB (4 devices; all GPU work was run on an idle
  device, GPU 1 for single-process runs and GPUs 0-3 for the 4-rank MPI
  consistency check)
- Driver: 535.104.05
- CUDA toolkit: 11.8 (V11.8.89), PyTorch 2.7.1+cu118, Python 3.11.14
- OpenMPI 4.1.5 (CUDA-aware)
- Build: `rm -rf build cgfd3d/_cuda*.so && python3 setup.py build_ext
  --inplace` (SM code `sm_86`), clean build succeeds.

## Large performance case

Configuration (`benchmark/cases/large/config.json`):

- Grid: 300 x 200 x 200, Cartesian, origin `[0, 0, -19900]`, spacing 100 m
- Physics: elastic isotropic, `code` medium, 20-layer CFSPML on five sides,
  free top surface, analytic moment source, 3 stations, 5-point receiver line,
  one surface snapshot frame (surface output is ~0.69 MiB; grid/metric/medium
  export disabled)
- Time: `dt = 0.025`, 100 configured steps (2.5 s)
- Run command:

```bash
python3 benchmark/run_cases.py --case large --gpu 1 --timeout 500
```

Measured on 2026-12-25 (report:
`benchmark/output/reports/large_performance.json`):

| Program | Wall (s) | Inner time loop (s) | Preprocess (s) | Solve / solve timer (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|---:|
| cgfd3d-cuda (ours) | 12.02 | n/a | 1.59 | 8.63 (100 steps) | 3528 |
| reference run | 10.02 | 7.00 (101 loop iterations) | n/a | n/a | 3544 |

Notes:

- The reference run executes its time loop for `nt_total = steps + 1 = 101`
  iterations, while our solver performs exactly the configured 100 steps.
  Our per-step solve time is 86.3 ms/step; the reference inner loop is
  69.3 ms/iteration (101 iterations).  Wall-time ratio is `0.834` (ours
  1.20x the reference wall time including Python and orchestration startup);
  solve/loop ratio is `1.16` (our solve timer divided by the reference inner
  loop).
- Peak GPU memory is essentially identical (3528 MiB vs 3544 MiB, including
  the ~7 MiB idle baseline), measured by polling `nvidia-smi` every 50 ms.
- Large output files are deleted after timing; only the JSON report and logs
  under `benchmark/output/run/large/` are retained.

## Small benchmark verification

Commands:

```bash
python3 benchmark/run_cases.py --all --gpu 1
python3 benchmark/mpi_consistency.py --gpu-list 0,1,2,3
```

All `b01`-`b06` variants (loc/har/ari and acoustic/VTI/aniso/GMB/Graves)
pass with `max_rel` between `2.59e-7` and `7.27e-7`, below the `5e-5` target
and `1e-4` limit.  Detailed component errors are in
`benchmark/output/reports/`.  The b04 reference is a linear superposition of
force-only and moment-only reference runs because the `cmp_fi_mij == 3`
input path only activates force; the PGVAD comparison is reported separately
because the reference run includes one extra post-step update.

Multi-process consistency: b01 with `process_grid [2,2,1]` (4 ranks) is
bitwise identical (`max_abs = 0`) to the serial run for snapshot, station,
receiver-line and PGVAD outputs (`b01_mpi_consistency.json`).

## FP16 low-memory validation

Without `CGFD3D_LOWMEM=fp16`, the low-memory switch is inactive and the
solver uses FP32 storage throughout; on all 12 `b01`-`b06` variants, the
default path produces output files bitwise identical to the FP32 storage
path.  The FP16 path (`CGFD3D_LOWMEM=fp16`) was validated with
`benchmark/fp16_validate.py` on the same variants: strong-trace relative L2
errors (traces whose peak exceeds 10% of the case/class peak) are at most
0.383% for velocity (b06), 0.230% for stress (b06), 0.227% for strain
(b03), and 0.289% for GMB memory variables (b06); all outputs are finite.
b01 FP16 runs with 2 ranks (`[2,1,1]`, `[1,2,1]`), 4 ranks (`[2,2,1]`),
and z-split grids (`[1,1,2]`, `[2,1,2]` with 18 z points) are bitwise
identical (`max_abs = 0`) to the serial FP16 run.

Memory and solve time were measured on one NVIDIA A40 (20-layer CFSPML on
five sides, free top):

| Case | Mode | Steps | Solve (s) | ms/step | Peak GPU (MiB) |
|---|---|---:|---:|---:|---:|
| `large_mem` 700x500x500 | FP32 | 100 | 91.80 | 918 | 38848 |
| `large_mem` 700x500x500 | FP16 | 100 | 52.81 | 528 | 21966 |
| `large_fp16` 900x600x400 | FP16 | 20 | 12.94 | 647 | 26518 |

FP16 reduces peak memory by 43.4% and solve time by 1.74x on `large_mem`;
preprocessing is comparable (8.94 s versus 9.21 s).  The larger `large_fp16`
case fits in 26518 MiB with FP16 but fails FP32 allocation with CUDA out of
memory (about 46.9 GiB required versus 45 GiB usable).  Configurations are
in `benchmark/cases/large_mem` and `benchmark/cases/large_fp16`.

## Test suite

```bash
python3 -m unittest discover -s tests
```

Result: 148 tests, OK (10 skipped when `CGFD3D_REF_DIR` is unset; 4 skipped
when it is set: optional reference-compare tests).  Includes
`tests/test_fp16.py`, `tests/test_preprocess.py`, and `tests/test_post.py`.
