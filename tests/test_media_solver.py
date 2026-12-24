"""End-to-end media tests for the 3D acoustic/elastic/anisotropic/visco solver."""

import json
import os
import tempfile
import unittest

import numpy as np
import torch
from netCDF4 import Dataset

from cgfd3d.config.parser import parse_config
from cgfd3d.io.media import ANISO_COMPONENT_NAMES, write_media_file
from cgfd3d.solver.runner import run_simulation

CUDA = torch.cuda.is_available()


def _write_inputs(tmp: str, event: str = "evt"):
    source = {
        "event": event,
        "coordinate_type": "physical",
        "mechanism": "moment",
        "stf": {"type": "analytic", "length": 0.004},
        "sources": [{
            "x": 25.0, "y": 25.0, "z": -25.0, "tstart": 0.0,
            "wavelet": {"type": "ricker", "coefficients": [20.0, 0.001]},
            "moment": {
                "xx": 1.0e6, "yy": 2.0e6, "zz": 3.0e6,
                "xy": 4.0e5, "xz": 5.0e5, "yz": 6.0e5,
            },
        }],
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
    return src_path, st_path


def _base_config(tmp: str, medium, src_path: str, st_path: str):
    pml = {
        "type": "cfspml", "number_of_layers": 1,
        "alpha_max": 3.0, "beta_max": 2.5, "ref_vel": 5000.0,
    }
    return {
        "grid": {
            "shape": [7, 6, 5], "type": "cartesian",
            "origin": [0.0, 0.0, -50.0],
            "spacing": [10.0, 10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {"dt": 0.001, "steps": 2, "start": 0.0},
        "boundaries": {
            "x_left": dict(pml), "x_right": dict(pml),
            "y_front": dict(pml), "y_back": dict(pml),
            "z_bottom": dict(pml), "z_top": {"type": "free"},
        },
        "medium": medium,
        "source": {"file": src_path},
        "stations": {"file": st_path},
        "receiver_lines": [
            {"name": "line1", "start": [2, 2, 1],
             "increment": [1, 1, 0], "count": 3},
        ],
        "snapshots": [
            {"name": "snap", "start": [0, 0, 1], "count": [2, 2, 2],
             "increment": [1, 1, 1], "time_start": 0,
             "time_increment": 1, "save_velocity": True,
             "save_stress": True, "save_strain": True},
        ],
        "output": {
            "directory": os.path.join(tmp, "out"),
            "chunk_steps": 2,
        },
        "parallel": {"process_grid": [1, 1, 1]},
    }


def _run(tmp: str, medium, event: str = "evt"):
    src_path, st_path = _write_inputs(tmp, event)
    cfg = parse_config(_base_config(tmp, medium, src_path, st_path))
    result = run_simulation(cfg, verbose=0)
    return cfg, result


@unittest.skipUnless(CUDA, "CUDA required")
class TestMediaSolver(unittest.TestCase):
    def _check_snapshot_stress_vel(self, path, stress_names, strain=True):
        with Dataset(path) as ds:
            names = set(ds.variables)
            for name in ("Vx", "Vy", "Vz"):
                self.assertIn(name, names)
                arr = ds.variables[name][:]
                self.assertTrue(np.isfinite(arr).all(), name)
                self.assertGreater(float(np.max(np.abs(arr))), 0.0)
            for name in stress_names:
                self.assertIn(name, names)
                self.assertTrue(
                    np.isfinite(ds.variables[name][:]).all(), name
                )
            if strain:
                for name in ("Exx", "Eyy", "Ezz", "Exy", "Exz", "Eyz"):
                    self.assertIn(name, names)
                    self.assertTrue(
                        np.isfinite(ds.variables[name][:]).all(), name
                    )

    def test_acoustic_iso(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg, res = _run(tmp, {"type": "acoustic_iso",
                                  "input": "code"})
            self.assertEqual(res["ncmp"], 4)
            self.assertTrue(res["is_acoustic"])
            self.assertEqual(res["medium_type"], 1)
            self.assertEqual(
                res["cmp_names"], ["Vx", "Vy", "Vz", "P"]
            )
            snap = os.path.join(cfg.output.directory, "snap.nc")
            self._check_snapshot_stress_vel(snap, ("Tii",), strain=False)
            with Dataset(snap) as ds:
                self.assertIn("Eii", ds.variables)
                self.assertNotIn("Txx", ds.variables)
            with Dataset(os.path.join(
                cfg.output.directory, "evt.stations.nc"
            )) as ds:
                self.assertIn("P", ds.variables)
                self.assertTrue(
                    np.isfinite(ds.variables["P"][:]).all()
                )

    def test_vti_and_aniso(self):
        for mtype, kind in (("elastic_vti", 3), ("elastic_aniso", 4)):
            with self.subTest(medium=mtype):
                with tempfile.TemporaryDirectory() as tmp:
                    cfg, res = _run(tmp, {"type": mtype, "input": "code"})
                    self.assertEqual(res["ncmp"], 9)
                    self.assertEqual(res["medium_type"], kind)
                    self._check_snapshot_stress_vel(
                        os.path.join(cfg.output.directory, "snap.nc"),
                        ("Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"),
                    )

    def test_tti_bond_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            ni, nj, nk = 7, 6, 5
            shape = (nk, nj, ni)
            from cgfd3d._medium_common import bond_transform
            from cgfd3d.numeric import f32
            c11, c13, c33 = f32(25.2e9), f32(10.9620e9), f32(18.0e9)
            c55, c66 = f32(5.12e9), f32(7.1680e9)
            c12 = f32(float(torch.tensor(c11, dtype=torch.float32))
                      - 2.0 * float(torch.tensor(c66, dtype=torch.float32)))
            zeros = torch.zeros(shape, dtype=torch.float32)
            base = {
                "rho": torch.full(shape, f32(1500.0)),
                "c11": torch.full(shape, c11),
                "c12": torch.full(shape, c12),
                "c13": torch.full(shape, c13),
                "c14": zeros, "c15": zeros, "c16": zeros,
                "c22": torch.full(shape, c11),
                "c23": torch.full(shape, c13),
                "c24": zeros, "c25": zeros, "c26": zeros,
                "c33": torch.full(shape, c33),
                "c34": zeros, "c35": zeros, "c36": zeros,
                "c44": torch.full(shape, c55),
                "c45": zeros, "c46": zeros,
                "c55": torch.full(shape, c55),
                "c56": zeros, "c66": torch.full(shape, c66),
            }
            flat = {k: v.reshape(-1) for k, v in base.items()}
            n = ni * nj * nk
            rot = bond_transform(
                flat, torch.full((n,), f32(25.0)),
                torch.full((n,), f32(40.0)),
            )
            comps = {"rho": base["rho"]}
            for name in ANISO_COMPONENT_NAMES:
                if name != "rho":
                    comps[name] = rot[name].reshape(shape).contiguous()
            mdir = os.path.join(tmp, "media")
            write_media_file(
                mdir, comps, ni, nj, nk, names=ANISO_COMPONENT_NAMES
            )
            cfg, res = _run(
                tmp, {"type": "elastic_aniso", "input": "import",
                      "directory": mdir}
            )
            self.assertEqual(res["medium_type"], 4)
            self._check_snapshot_stress_vel(
                os.path.join(cfg.output.directory, "snap.nc"),
                ("Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"),
            )

    def test_viscoelastic_gmb(self):
        with tempfile.TemporaryDirectory() as tmp:
            medium = {
                "type": "viscoelastic_iso", "input": "code",
                "viscoelastic": {
                    "type": "gmb", "Qs_freq": 1.0,
                    "number_of_maxwell": 2,
                    "reference_frequency": 5.0,
                    "min_frequency": 1.0,
                    "max_frequency": 15.0,
                },
            }
            cfg, res = _run(tmp, medium)
            self.assertEqual(res["ncmp"], 9 + 6 * 2)
            self.assertEqual(res["visco_type"], 2)
            self.assertIn("Jxx0", res["cmp_names"])
            self.assertIn("Jyz1", res["cmp_names"])
            self._check_snapshot_stress_vel(
                os.path.join(cfg.output.directory, "snap.nc"),
                ("Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"),
            )
            with Dataset(os.path.join(
                cfg.output.directory, "evt.stations.nc"
            )) as ds:
                for name in ("Vx", "Txx", "Jxx0", "Jyz1"):
                    self.assertIn(name, ds.variables)
                    self.assertTrue(
                        np.isfinite(ds.variables[name][:]).all()
                    )

    def test_viscoelastic_graves(self):
        with tempfile.TemporaryDirectory() as tmp:
            medium = {
                "type": "viscoelastic_iso", "input": "code",
                "viscoelastic": {"type": "graves", "Qs_freq": 2.0},
            }
            cfg, res = _run(tmp, medium)
            self.assertEqual(res["ncmp"], 9)
            self.assertEqual(res["visco_type"], 1)
            self._check_snapshot_stress_vel(
                os.path.join(cfg.output.directory, "snap.nc"),
                ("Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"),
            )
            with Dataset(os.path.join(
                cfg.output.directory, "evt.stations.nc"
            )) as ds:
                self.assertIn("Txx", ds.variables)
                self.assertTrue(
                    np.isfinite(ds.variables["Txx"][:]).all()
                )


if __name__ == "__main__":
    unittest.main()
