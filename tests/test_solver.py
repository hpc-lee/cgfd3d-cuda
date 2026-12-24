"""Tests for the 3D solver interface, allocation, metadata, and small runs."""

import json
import os
import tempfile
import unittest

import numpy as np
import torch
from netCDF4 import Dataset

from cgfd3d import _cuda
from cgfd3d.boundary import prepare_boundary
from cgfd3d.config.parser import parse_config
from cgfd3d.config.models import ReceiverLineConfig, SnapshotConfig
from cgfd3d.fd import build_fd_tables
from cgfd3d.grid import calc_metric, generate_cartesian
from cgfd3d.io.station import receiver_line_params
from cgfd3d.locate import resolve_stations
from cgfd3d.medium import build_medium
from cgfd3d.solver.allocation import allocate_device_buffers
from cgfd3d.solver.contract import validate_halo_plan, validate_metadata
from cgfd3d.solver.inputs import SolverInputs
from cgfd3d.solver.interface import ABI_VERSION, simulation_setup
from cgfd3d.solver.runner import run_simulation

CUDA = torch.cuda.is_available()


def _boundary_params(pml_layers=1, free_top=True):
    def pml(n):
        return {
            "pml": 1 if n else 0,
            "ablexp": 0,
            "free_surf": 0,
            "num_layers": n,
            "alpha_max": 3.0 if n else 0.0,
            "beta_max": 2.5 if n else 0.0,
            "ref_vel": 5000.0 if n else 0.0,
        }

    return {
        "x_left": pml(pml_layers),
        "x_right": pml(pml_layers),
        "y_front": pml(pml_layers),
        "y_back": pml(pml_layers),
        "z_bottom": pml(pml_layers),
        "z_top": {
            "pml": 0, "ablexp": 0, "free_surf": 1 if free_top else 0,
            "num_layers": 0, "alpha_max": 0.0, "beta_max": 0.0,
            "ref_vel": 0.0,
        },
    }


@unittest.skipUnless(CUDA, "CUDA required")
class TestSolverInterface(unittest.TestCase):
    def _make_setup(self, source=None, kind=2):
        gd = generate_cartesian(
            7, 6, 5, 10.0, 10.0, 10.0, 0.0, 0.0, -50.0
        )
        calc_metric(gd)
        fd = build_fd_tables(siz_iy=gd.nx, siz_iz=gd.nx * gd.ny)
        inputs = SolverInputs.from_grid_and_fd(gd, fd)
        md = build_medium(inputs, {"kind": kind, "input": "code"})
        boundary = _boundary_params(1, True)
        bdata = prepare_boundary(boundary, inputs, md, 0.001)
        stations = resolve_stations(
            gd,
            [{"name": "s1", "is_coord": 1, "is_depth": 0,
              "x": 15.0, "y": 15.0, "z": -35.0}],
            local_claim=True, global_shape=(7, 6, 5),
        )["stations"]
        lines = receiver_line_params(
            gd,
            [ReceiverLineConfig(
                name="line1", start=(1, 1, 1), increment=(1, 1, 0),
                count=3,
            )],
        )
        snapshots = [SnapshotConfig(
            name="snap", start=(0, 0, 0), count=(3, 3, 2),
            increment=(2, 2, 1), time_start=0, time_increment=1,
            save_velocity=True, save_stress=True, save_strain=True,
        ).to_dict()]
        params = {
            "dt": 0.001, "steps": 2, "t0": 0.0,
            "boundary": boundary, "boundary_data": bdata,
            "stations": stations, "lines": lines, "snapshots": snapshots,
            "chunk_steps": 10,
        }
        inputs.source = source
        md.rho_to_slow()
        bufs = allocate_device_buffers(inputs, md, params)
        return inputs, md, params, bufs

    def test_abi_and_alloc_shapes(self):
        self.assertEqual(_cuda.ABI_VERSION, ABI_VERSION)
        self.assertEqual(ABI_VERSION, 2)
        inputs, md, params, bufs = self._make_setup()
        siz = int(inputs.nx) * int(inputs.ny) * int(inputs.nz)
        self.assertEqual(tuple(bufs["wave"].shape), (4, 9, siz))
        for name in (
            "jac", "xi_x", "xi_y", "xi_z", "eta_x", "eta_y", "eta_z",
            "zeta_x", "zeta_y", "zeta_z",
        ):
            self.assertEqual(int(bufs[f"metric_{name}"].numel()), siz)
            self.assertEqual(bufs[f"metric_{name}"].dtype, torch.float32)
        for name in ("rho", "lambda", "mu"):
            self.assertIn(f"medium_{name}", bufs)
        self.assertEqual(bufs["source_mask"].dtype, torch.uint8)
        self.assertEqual(bufs["fd_fdx_indx"].dtype, torch.int32)
        self.assertEqual(bufs["fd_fdx_shift"].dtype, torch.int64)
        self.assertGreater(int(bufs["pml_aux"].numel()), 0)
        self.assertEqual(bufs["snapshot_0_frames"].dtype, torch.float32)
        self.assertGreater(int(bufs["snapshot_0_frames"].numel()), 0)

    def test_interface_setup_and_metadata(self):
        inputs, md, params, bufs = self._make_setup()
        vi, vf, ptrs, names = simulation_setup(
            inputs, md, params, bufs
        )
        self.assertEqual(vf[0], 0.001)
        self.assertEqual(vf[1], 0.0)
        self.assertEqual(names[0], "s1")
        self.assertEqual(names[1], "line1")
        self.assertEqual(names[2], "snap")
        # BufferIndex snapshot base is 85 in the C++ layout.
        self.assertEqual(len(ptrs), 85 + 1)
        sim = _cuda.Simulation(inputs, md, params, bufs, ABI_VERSION)
        meta = sim.metadata()
        validate_metadata(meta)
        self.assertEqual(meta["ncmp"], 9)
        self.assertEqual(
            meta["cmp_names"],
            ["Vx", "Vy", "Vz", "Txx", "Tyy", "Tzz",
             "Txy", "Txz", "Tyz"],
        )
        self.assertEqual(meta["medium_type"], 2)
        self.assertEqual(len(meta["receivers"]), 1)
        rec = meta["receivers"][0]
        self.assertTrue(rec["owned"])
        self.assertGreater(rec["lam0"], 0.0)
        self.assertGreater(rec["mu0"], 0.0)
        self.assertEqual(len(meta["lines"]), 1)
        self.assertEqual(meta["snapshots"][0]["ni"], 3)
        self.assertEqual(meta["snapshots"][0]["nj"], 3)
        self.assertEqual(meta["snapshots"][0]["nk"], 2)
        plan = sim.halo_plan()
        validate_halo_plan(plan)
        self.assertFalse(plan["active"])
        self.assertEqual(len(plan["neighbors"]), 6)
        self.assertEqual(
            plan["xcount"], 9 * int(inputs.nz) * int(inputs.ny) * 3
        )
        sim.set_levels(
            bufs["wave"][0], bufs["wave"][1], bufs["wave"][2],
            bufs["wave"][3], bufs["pml_aux"][0], bufs["pml_aux"][1],
            bufs["pml_aux"][2], bufs["pml_aux"][3],
        )
        chunk = sim.finish_chunk()
        self.assertEqual(chunk["nsteps"], 0)
        self.assertEqual(int(chunk["times"].numel()), 0)
        with self.assertRaisesRegex(RuntimeError, "ABI version mismatch"):
            _cuda.Simulation(inputs, md, params, bufs, ABI_VERSION + 1)

    def test_acoustic_interface_metadata(self):
        inputs, md, params, bufs = self._make_setup(kind=1)
        sim = _cuda.Simulation(inputs, md, params, bufs, ABI_VERSION)
        meta = sim.metadata()
        validate_metadata(meta)
        self.assertEqual(meta["ncmp"], 4)
        self.assertTrue(meta["is_acoustic"])
        self.assertEqual(meta["medium_type"], 1)
        self.assertEqual(meta["visco_type"], 0)
        self.assertEqual(meta["cmp_names"], ["Vx", "Vy", "Vz", "P"])
        self.assertEqual(meta["receivers"][0]["lam0"], 0.0)
        self.assertEqual(meta["snapshots"][0]["is_acoustic"], 1)


@unittest.skipUnless(CUDA, "CUDA required")
class TestSmallSolverRun(unittest.TestCase):
    def _config(self, tmp):
        source = {
            "event": "small",
            "coordinate_type": "physical",
            "mechanism": "moment",
            "stf": {"type": "analytic", "length": 0.004},
            "sources": [
                {
                    "x": 25.0, "y": 25.0, "z": -25.0,
                    "tstart": 0.0,
                    "wavelet": {
                        "type": "ricker", "coefficients": [20.0, 0.001]
                    },
                    "moment": {
                        "xx": 1.0e6, "yy": 2.0e6, "zz": 3.0e6,
                        "xy": 4.0e5, "xz": 5.0e5, "yz": 6.0e5,
                    },
                }
            ],
        }
        stations = {
            "coordinate_type": "physical",
            "stations": [
                {"name": "s1", "x": 25.0, "y": 25.0, "z": -35.0},
                {"name": "s2", "x": 15.0, "y": 35.0, "z": -25.0},
            ],
        }
        src_path = os.path.join(tmp, "source.json")
        st_path = os.path.join(tmp, "station.json")
        with open(src_path, "w", encoding="utf-8") as f:
            json.dump(source, f)
        with open(st_path, "w", encoding="utf-8") as f:
            json.dump(stations, f)
        return parse_config({
            "grid": {
                "shape": [7, 6, 5], "type": "cartesian",
                "origin": [0.0, 0.0, -50.0],
                "spacing": [10.0, 10.0, 10.0],
            },
            "metric": {"type": "calculate"},
            "time": {
                "dt": 0.001, "steps": 4, "start": 0.0,
                "check_stability": True,
            },
            "boundaries": {
                "x_left": {"type": "cfspml", "number_of_layers": 1,
                           "alpha_max": 3.0, "beta_max": 2.5,
                           "ref_vel": 5000.0},
                "x_right": {"type": "cfspml", "number_of_layers": 1,
                            "alpha_max": 3.0, "beta_max": 2.5,
                            "ref_vel": 5000.0},
                "y_front": {"type": "cfspml", "number_of_layers": 1,
                            "alpha_max": 3.0, "beta_max": 2.5,
                            "ref_vel": 5000.0},
                "y_back": {"type": "cfspml", "number_of_layers": 1,
                           "alpha_max": 3.0, "beta_max": 2.5,
                           "ref_vel": 5000.0},
                "z_bottom": {"type": "cfspml", "number_of_layers": 1,
                             "alpha_max": 3.0, "beta_max": 2.5,
                             "ref_vel": 5000.0},
                "z_top": {"type": "free"},
            },
            "medium": {"type": "elastic_iso", "input": "code"},
            "source": {"file": src_path},
            "stations": {"file": st_path},
            "receiver_lines": [
                {"name": "line1", "start": [2, 2, 1],
                 "increment": [1, 1, 0], "count": 3},
            ],
            "snapshots": [
                {"name": "snap", "start": [0, 0, 0], "count": [3, 3, 2],
                 "increment": [2, 2, 1], "time_start": 0,
                 "time_increment": 1, "save_velocity": True,
                 "save_stress": True, "save_strain": True},
            ],
            "output": {
                "directory": os.path.join(tmp, "out"),
                "chunk_steps": 2,
            },
            "parallel": {"process_grid": [1, 1, 1]},
        })

    def test_small_elastic_run_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._config(tmp)
            result = run_simulation(cfg, verbose=1)
            self.assertEqual(result["steps"], 4)
            self.assertEqual(result["ncmp"], 9)
            out = cfg.output.directory
            for name in (
                "snap.nc", "small.stations.nc", "small.line1.nc",
                "PG_V_A_D_px0_py0_pz0.nc",
                "coord_px0_py0_pz0.nc", "metric_px0_py0_pz0.nc",
                "media_px0_py0_pz0.nc",
            ):
                self.assertTrue(
                    os.path.exists(os.path.join(out, name)), name
                )
            with Dataset(os.path.join(out, "snap.nc")) as ds:
                self.assertEqual(len(ds.dimensions["time"]), 4)
                self.assertEqual(len(ds.dimensions["k"]), 2)
                self.assertEqual(len(ds.dimensions["j"]), 3)
                self.assertEqual(len(ds.dimensions["i"]), 3)
                times = ds.variables["time"][:]
                self.assertTrue(np.allclose(
                    times, [0.001, 0.002, 0.003, 0.004], atol=1e-6
                ))
                for name in (
                    "Vx", "Vy", "Vz", "Txx", "Tyy", "Tzz",
                    "Txy", "Txz", "Tyz",
                    "Exx", "Eyy", "Ezz", "Exy", "Exz", "Eyz",
                ):
                    arr = ds.variables[name][:]
                    self.assertTrue(np.isfinite(arr).all(), name)
                self.assertGreater(
                    float(np.max(np.abs(ds.variables["Txx"][:]))), 0.0
                )
            with Dataset(os.path.join(out, "small.stations.nc")) as ds:
                self.assertEqual(len(ds.dimensions["time"]), 4)
                self.assertEqual(len(ds.dimensions["station"]), 2)
                for name in ("Vx", "Vy", "Vz", "Txx", "Exx"):
                    self.assertTrue(
                        np.isfinite(ds.variables[name][:]).all(), name
                    )
            with Dataset(os.path.join(out, "small.line1.nc")) as ds:
                self.assertEqual(len(ds.dimensions["time"]), 4)
                self.assertEqual(len(ds.dimensions["record"]), 3)
                self.assertTrue(
                    np.isfinite(ds.variables["Tzz"][:]).all()
                )
            with Dataset(os.path.join(
                out, "PG_V_A_D_px0_py0_pz0.nc"
            )) as ds:
                self.assertEqual(len(ds.dimensions["j"]), 12)
                self.assertEqual(len(ds.dimensions["i"]), 13)
                for name in ("PGV", "PGA", "PGD", "PGVz"):
                    self.assertTrue(
                        np.isfinite(ds.variables[name][:]).all(), name
                    )


if __name__ == "__main__":
    unittest.main()
