"""Tests for preprocess generators (grid, medium, source, station, points)."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import numpy as np
import torch
from netCDF4 import Dataset

from cgfd3d.io.media import (
    MEDIA_FIELDS,
    MEDIA_TYPE_CODES,
    read_grid_media_file,
    read_layer_media_file,
    read_media_file,
)
from cgfd3d.io.source import parse_source_file
from cgfd3d.io.station import parse_station_file
from preprocess.prep_grid import gdlay_io
from preprocess.prep_medium import import_models, media_io
from preprocess.prep_medium.gen_eliso_lay import build_model as build_eliso
from preprocess.prep_medium.model_common import (
    make_grid_model, make_layer_model, xy_grid,
)
from preprocess.prep_source import source_io, wavelets
from preprocess.prep_source.gen_src_stfname import build_source as build_analytic
from preprocess.prep_source.gen_src_stfvalue import build_source as build_seismic
from preprocess.prep_station.gen_station import build_stations as build_sta
from preprocess import prepare_physical_coordinates as ppc


class TestSourcePreprocess(unittest.TestCase):
    def test_wavelets_and_analytic_json(self):
        t = np.array([0.0, 0.01, 0.02])
        vals = wavelets.evaluate("ricker", t, [8.0, 0.01])
        self.assertEqual(vals.shape, t.shape)
        self.assertTrue(np.isfinite(vals).all())
        self.assertLess(vals[1], vals[0])
        self.assertEqual(int(np.argmax(np.abs(vals))), 1)
        self.assertEqual(
            wavelets.evaluate("ricker_deriv", t, [8.0, 0.01]).shape,
            t.shape,
        )
        self.assertEqual(
            wavelets.evaluate("gaussian", t, [0.01, 0.01]).shape,
            t.shape,
        )
        src = build_analytic()
        self.assertEqual(len(src["sources"]), 1)
        self.assertIn("y", src["sources"][0])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "source.json")
            source_io.write_source_json(path, src)
            parsed = parse_source_file(path)
            self.assertEqual(parsed.evtnm, src["event"])
            self.assertEqual(parsed.in_num_source, 1)
            self.assertEqual(parsed.stf_given, 0)
            self.assertAlmostEqual(parsed.sources[0]["y"], 4900.0)
            # Also test original .src conversion.
            src_path = os.path.join(tmp, "source.src")
            source_io.write_src_text(src_path, src)
            with open(src_path, encoding="utf-8") as fh:
                text = fh.read().splitlines()
            self.assertEqual(text[0], src["event"])
            self.assertEqual(text[2], "0 0.1")
            self.assertEqual(text[3], "2 0")
            self.assertEqual(text[4], "1 0")

    def test_discrete_source_json_and_src(self):
        src = build_seismic()
        self.assertEqual(src["stf"]["type"], "discrete")
        nt = src["stf"]["nt"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "disc.json")
            source_io.write_source_json(path, src)
            parsed = parse_source_file(path)
            self.assertEqual(parsed.stf_given, 1)
            self.assertEqual(parsed.stf_nt, nt)
            self.assertEqual(parsed.sources[0]["m11"].numel(), nt)
            src_path = os.path.join(tmp, "disc.src")
            source_io.write_src_text(src_path, src)
            with open(src_path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
            self.assertEqual(lines[2], f"1 {src['stf']['dt']:.10g} {nt}")
            # Discrete block has tstart line plus nt sample lines.
            self.assertEqual(len(lines), 7 + nt)

    def test_force_moment_both_src_order(self):
        raw = {
            "event": "evt_both",
            "coordinate_type": "physical",
            "mechanism": "both",
            "stf": {"type": "analytic", "length": 0.02},
            "sources": [{
                "x": 1.0, "y": 2.0, "z": 3.0, "tstart": 0.0,
                "wavelet": {"type": "ricker", "coefficients": [5.0, 0.01]},
                "force": {"x": 1.0, "y": 2.0, "z": 3.0},
                "moment": {"xx": 11.0, "yy": 22.0, "zz": 33.0,
                           "xy": 44.0, "xz": 55.0, "yz": 66.0},
            }],
        }
        text = source_io.json_to_src_text(raw).splitlines()
        self.assertEqual(text[3], "3 0")
        self.assertEqual(
            text[7],
            "1 2 3 11 22 33 66 55 44",
        )


class TestMediumPreprocess(unittest.TestCase):
    def test_layer_roundtrip_and_c_reader(self):
        x2d, y2d, x1d, y1d = xy_grid(4, 3, 0.0, 0.0, 10.0, 10.0)
        elevs = [torch.zeros_like(x2d), -20.0 - 5.0 * x2d / 30.0,
                 torch.full_like(x2d, -100.0)]
        layers = [
            {"rho": (1500.0, 0.0, 1.0), "vp": (1800.0, 0.0, 1.0),
             "vs": (1000.0, 0.0, 1.0)},
            {"rho": (2000.0, 0.0, 1.0), "vp": (3000.0, 0.0, 1.0),
             "vs": (1600.0, 0.0, 1.0)},
            {"rho": (2500.0, 0.0, 1.0), "vp": (4000.0, 0.0, 1.0),
             "vs": (2200.0, 0.0, 1.0)},
        ]
        model = make_layer_model("elastic_isotropic", elevs, layers)
        model.update({"nx": 4, "ny": 3, "x0": 0.0, "y0": 0.0,
                      "dx": 10.0, "dy": 10.0})
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.md3lay")
            media_io.export_md3lay(path, model)
            imported = media_io.import_md3lay(path)
            self.assertEqual(imported["num_of_intfce"], 3)
            self.assertEqual(imported["nx"], 4)
            self.assertTrue(torch.allclose(
                imported["fields"]["vp"], model["fields"]["vp"]
            ))
            raw = read_layer_media_file(path)
            self.assertEqual(raw["media_type"], "elastic_isotropic")
            self.assertEqual(raw["NI"], 3)
            self.assertEqual(tuple(raw["fields"]["elevation"].shape),
                             (3, 3, 4))

    def test_grid_roundtrip_and_c_reader(self):
        nx, ny = 4, 3
        ngz = [2, 2]
        total = sum(ngz)
        elev = torch.zeros((total, ny, nx), dtype=torch.float32)
        e0 = torch.zeros((ny, nx))
        e1 = torch.full((ny, nx), -50.0)
        e2 = torch.full((ny, nx), -120.0)
        elev[0] = e0
        elev[1] = e1
        elev[2] = e1
        elev[3] = e2
        props = {
            "rho": torch.full((total, ny, nx), 1500.0),
            "vp": torch.full((total, ny, nx), 2000.0),
            "vs": torch.full((total, ny, nx), 1100.0),
        }
        model = make_grid_model(
            "elastic_isotropic", ngz, elev, props,
            nx, ny, -10.0, -10.0, 10.0, 10.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.md3grd")
            media_io.export_md3grd(path, model)
            imported = media_io.import_md3grd(path)
            self.assertEqual(imported["ngz"], ngz)
            self.assertTrue(torch.equal(
                imported["fields"]["elevation"], elev
            ))
            raw = read_grid_media_file(path, 0.0, 20.0, 0.0, 10.0)
            self.assertEqual(raw["media_type"], "elastic_isotropic")
            self.assertEqual(raw["NI"], total)
            self.assertEqual(raw["NX"], 3)
            self.assertEqual(raw["NY"], 2)

    def test_basin_generator_and_import_models(self):
        model = build_eliso(nx=8, ny=6)
        self.assertEqual(model["media_type"], "elastic_isotropic")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "basin.md3lay")
            media_io.export_md3lay(path, model)
            self.assertTrue(os.path.getsize(path) > 0)
            raw = read_layer_media_file(path)
            self.assertEqual(raw["NI"], 4)
            # Import media helper blocks.
            shape = (2, 3, 4)  # nz, ny, nx
            comps, names = import_models.acoustic_components(shape)
            path_nc = import_models.write_import_components(
                tmp, comps, names, 4, 3, 2
            )
            back = read_media_file(tmp, names, 4, 3, 2)
            self.assertEqual(tuple(back["rho"].shape), shape)
            gc, gnames = import_models.visco_gmb_components(
                shape, nmaxwell=2
            )
            self.assertIn("Ylam1", gnames)
            self.assertIn("Ymu2", gnames)
            ac, anames = import_models.aniso_components(shape, dip=20.0,
                                                        azimuth=30.0)
            self.assertEqual(len(anames), 22)
            self.assertIn("c45", ac)
            self.assertTrue(os.path.exists(path_nc))


class TestGridPreprocess(unittest.TestCase):
    def test_single_and_multi_lay_generation(self):
        single = gdlay_io.build_gdlay_model(
            nx=8, ny=7, dx=100.0, dy=100.0, x0=300.0, y0=300.0,
            num_of_cell_per_layer=[3],
            avg_dz_of_layer=[100.0],
            smooth_length=[2, 1],
            free_topo=gdlay_io.random_topography(
                8, 7, filter_width=2.0, scale=5.0, seed=0
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "single.gdlay")
            gdlay_io.gdlay_export(
                path, single["x3d"], single["y3d"], single["z3d"],
                single["num_of_cell_per_layer"],
                single["dz_is_equal_of_layer"],
            )
            back = gdlay_io.gdlay_import(path)
            self.assertEqual(back["num_of_interfaces"], 2)
            self.assertEqual(back["nx"], 8)
            self.assertTrue(torch.allclose(back["z3d"], single["z3d"]))
            x, y, z = gdlay_io.write_coord_from_gdlay(back, tmp)
            self.assertEqual(tuple(x.shape), (4, 7, 8))
            dz = z[1:] - z[:-1]
            self.assertTrue(bool((dz > 0).all()))
            with Dataset(os.path.join(
                tmp, "coord_px0_py0_pz0.nc"
            )) as ds:
                self.assertEqual(tuple(ds.variables["x"].shape), (4, 7, 8))
        multi = gdlay_io.build_gdlay_model(
            nx=8, ny=7, dx=100.0, dy=100.0, x0=300.0, y0=300.0,
            num_of_cell_per_layer=[2, 2],
            avg_dz_of_layer=[100.0, 80.0],
            smooth_length=[2, 1, 1],
            free_topo=gdlay_io.random_topography(
                8, 7, filter_width=2.0, scale=5.0, seed=1
            ),
        )
        gx, gy, gz = gdlay_io.interpolate_grid_from_gdlay(multi)
        self.assertEqual(tuple(gx.shape), (5, 7, 8))
        self.assertTrue(bool(((gz[1:] - gz[:-1]) > 0).all()))

    def test_smooth2_preserves_shape_and_mean(self):
        from preprocess.prep_grid.smooth2 import smooth2
        arr = np.arange(20, dtype=np.float64).reshape(4, 5)
        out = smooth2(arr, 1)
        self.assertEqual(out.shape, arr.shape)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_allclose(out[1:3, 1:4], [
            [6.0, 7.0, 8.0],
            [11.0, 12.0, 13.0],
        ])


class TestStationAndPointsPreprocess(unittest.TestCase):
    def test_station_generation(self):
        data = build_sta()
        self.assertGreater(len(data["stations"]), 0)
        for st in data["stations"]:
            self.assertIn("y", st)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "station.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            parsed = parse_station_file(path)
            self.assertEqual(len(parsed), len(data["stations"]))

    def test_prepare_physical_coordinates(self):
        cfg = {
            "grid": {
                "shape": [8, 6, 5], "type": "cartesian",
                "origin": [0.0, 0.0, -20.0], "spacing": [10.0, 10.0, 10.0],
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = os.path.join(tmp, "grid.json")
            with open(cfg_path, "w", encoding="utf-8") as fh:
                json.dump(cfg, fh)
            text = "# x y z flag\n35 25 5 1\n35 25 -5 0\n500 500 0 0\n"
            conv, outside = ppc.prepare_points(cfg_path, text)
            self.assertEqual(len(conv), 1)
            parts = conv[0].split()
            self.assertEqual(parts[0], "1")
            self.assertAlmostEqual(float(parts[3]), 15.0, places=5)
            self.assertEqual(len(outside), 1)
            self.assertEqual(outside[0][0], 3)
            pts = os.path.join(tmp, "points.dat")
            with open(pts, "w", encoding="utf-8") as fh:
                fh.write(text)
            out_txt = StringIO()
            err_txt = StringIO()
            with redirect_stdout(out_txt), redirect_stderr(err_txt):
                rc = ppc.main([
                    "--grid", cfg_path, pts,
                    "--converted-out", os.path.join(tmp, "conv.dat"),
                    "--log-out", os.path.join(tmp, "log.txt"),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.exists(os.path.join(tmp, "conv.dat")))
            self.assertIn("outside grid point", err_txt.getvalue())


if __name__ == "__main__":
    unittest.main()
