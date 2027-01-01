# cgfd3d-cuda

`cgfd3d-cuda` is a GPU finite-difference solver for 3D elastic, viscoelastic,
and acoustic wave propagation on Cartesian or curvilinear grids.  It uses a
first-order velocity-stress formulation with a four-stage DRP/MacCormack
Runge-Kutta scheme, six configurable boundary faces, multiple medium formats,
explicit or automatic MPI process grids, and optional FP16 low-memory storage.

Detailed configuration, input formats, medium types, boundary notes, MPI/FP16
details, and the post-processing API are in the user manual
[`docs/user_manual/manual_CGFD3D.pdf`](docs/user_manual/manual_CGFD3D.pdf).

## Repository layout

| Path | Description |
|---|---|
| `cgfd3d/` | Python package: configuration, CLI, preprocessing, time stepping |
| `src_cuda/` | CUDA/C++ extension with the GPU operators |
| `preprocess/` | Example inputs and input generators |
| `post/` | Plotting helpers |
| `docs/` | User manual and usage details |
| `setup.py`, `pyproject.toml` | Build configuration |

## Quick start

Requirements: Python >= 3.8 with `torch`, `netCDF4`, `numpy`, `mpi4py`
(runtime), `pybind11` (build), and `matplotlib`/`Pillow` (post-processing);
CUDA toolkit (tested with CUDA 11.8), a supported GPU architecture (default
`SMCODE=sm_86`), and a CUDA-aware OpenMPI installation.

### MPI requirements

Halo data is exchanged directly between GPU memories, so the MPI library must
be **CUDA-aware** (built with CUDA support).  A plain MPI build fails at the
first halo exchange with a CUDA-pointer error.  CUDA-aware options include:

- OpenMPI built with `--with-cuda` (e.g. a 4.1.x cuda-aware build);
- MPICH built with `--with-cuda`;
- MVAPICH2-GDR (GPU-Direct RDMA over InfiniBand);
- HPE hpcx (OpenMPI + UCX), NVIDIA HPC SDK MPI, Intel MPI 2021 or later.

Check an OpenMPI installation with:

```bash
ompi_info --parsable --all | grep mpi_built_with_cuda_support:value
# expected output: mpi_built_with_cuda_support:value:true
```

Build the extension from the repository root:

```bash
python3 setup.py build_ext --inplace
```

Generate the example grid and inputs, run the solver, and plot the final
free-surface snapshot:

```bash
python3 preprocess/prep_grid/gen_grid.py
python3 preprocess/prep_source/gen_src_stfname.py
python3 preprocess/prep_station/gen_station.py
CUDA_VISIBLE_DEVICES=0 python3 -m cgfd3d preprocess/config.json --verbose 101
python3 post/plot_example.py
```

The generated grid (`preprocess/prep_grid/coord_px0_py0_pz0.nc`, `grid.png`)
and the `output/` directory are ignored by git.  Outputs are written to
`output/` and `post/plot_example.py` writes `post/example_figure.png`.

### Multi-node runs

Hostfile lines use `node slots=8`; use a CUDA-aware MPI build and shared
filesystem; do not set `CUDA_VISIBLE_DEVICES`.  Set `parallel.process_grid`
for the total process count (`[2, 3, 4]` or `"auto"` for 24 processes):

```bash
mpirun --hostfile hosts hostname
mpirun --hostfile hosts -np 24 python3 -m cgfd3d preprocess/config.json
mpirun --hostfile hosts --map-by node:8 -np 24 python3 -m cgfd3d preprocess/config.json
mpirun --hostfile hosts --map-by ppr:N:node -x CUDA_VISIBLE_DEVICES=0,1,2,3 -np 24 python3 -m cgfd3d preprocess/config.json
```

Details: [`docs/user_manual/manual_CGFD3D.pdf`](docs/user_manual/manual_CGFD3D.pdf),
"Running Simulations" -> "Multi-node runs".

## Default example

| Item | Value |
|---|---|
| Grid | Imported curvilinear `501 x 401 x 301`, spacing 10 m, `x = 0..5000 m`, `y = 0..4000 m`, `z = -3000..0 m`, flat free surface at `z = 0` |
| Medium | Homogeneous elastic isotropic: `rho = 1500 kg/m^3`, `vp = 3000 m/s`, `vs = 1700 m/s` |
| Boundaries | Free top; 30-layer CFSPML (300 m) on the other five faces (`alpha_max = 3.0`, `beta_max = 2.5`, `ref_vel = 5000 m/s`); effective interior 441 points in x and 341 in y |
| Source | Explosion moment at `(x, y, z) = (2500, 2000, -1500) m`, `Mxx = Myy = Mzz = 1e10`, 5 Hz Ricker wavelet, delay `0.2 s` |
| Stations | 9 surface stations `s0..s8` at `y = 2000 m`, `z = 0`, `x = 500, 1000, ..., 4500 m` |
| Time and snapshot | `dt = 0.002 s`, 1500 steps (3 s); velocity only (`Vx`, `Vy`, `Vz`) on the full free-surface slice (`501 x 401`) every 100 steps, 15 frames, about 36 MB |

## Performance

Single-step solve time for the default example configuration on one GPU with
snapshot output disabled:

| Device | Grid | PML layers | Snapshot output | Time per step |
|---|---|---|---|---|
| NVIDIA H100 (single GPU) | `501 x 401 x 301` | 30-layer CFSPML (five faces, free top) | Disabled | 57.5 ms |
| NVIDIA A100-SXM4-80GB (single GPU) | `501 x 401 x 301` | 30-layer CFSPML (five faces, free top) | Disabled | 97.9 ms |
| NVIDIA A40 (single GPU) | `501 x 401 x 301` | 30-layer CFSPML (five faces, free top) | Disabled | 205 ms |

Test conditions: default example geometry, homogeneous medium, `dt = 0.002 s`,
single GPU per run, no snapshot output.  The A40 value is the measured solve
time difference between different step counts.

## Algorithm references

The numerical algorithms implemented in this code are based on the following publications:

1. W. Zhang and X. Chen, "Traction image method for irregular free surface boundaries in finite difference seismic wave simulation," *Geophysical Journal International*, 167, 337-353, 2006 (traction-image free-surface treatment).
2. W. Zhang and Y. Shen, "Unsplit complex frequency-shifted PML implementation using auxiliary differential equations for seismic wave modeling," *Geophysics*, 75(4), T141-T154, 2010 (unsplit CFS-PML).
3. W. Zhang, Z. Zhang, and X. Chen, "Three-dimensional elastic wave numerical modelling in the presence of surface topography by a collocated-grid finite-difference method on curvilinear grids," *Geophysical Journal International*, 190(1), 358-378, 2012 (3-D collocated-grid curvilinear finite-difference formulation).
4. H. Li, "Structured Grid Generation under Complex Topography Conditions and Heterogeneous Computing for Seismic Wave Simulation," PhD thesis, Southern University of Science and Technology, Shenzhen, China, 2025 (structured grid generation and heterogeneous-computing implementation).

## Documentation

See the [user manual](docs/user_manual/manual_CGFD3D.pdf) for configuration, formats, numerical methods, and post-processing.

## License

MIT License. See [LICENSE](LICENSE).
