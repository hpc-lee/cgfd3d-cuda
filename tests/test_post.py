"""Tests for 3-D post-processing readers and plotting helpers."""

import json
import os
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from netCDF4 import Dataset

from cgfd3d.io.media import write_media_file
from cgfd3d.io.netcdf import (
    METRIC_VAR_NAMES,
    write_coord_file,
    write_metric_file,
)
from cgfd3d.solver.outputs import write_pgvad_file
from post import (
    draw_grid_coord,
    draw_media,
    draw_metric,
    draw_seismo_recv,
    draw_slice,
    draw_snap,
    gather_coord,
    gather_media,
    gather_metric,
    gather_pgvad,
    gather_slice,
    gather_snap,
)


def _make_output(tmp: str, ni=5, nj=4, nk=3):
    out = os.path.join(tmp, "out")
    os.makedirs(out, exist_ok=True)
    x = torch.arange(ni, dtype=torch.float32).view(1, 1, ni).expand(
        nk, nj, ni
    ).contiguous() * 10.0
    y = torch.arange(nj, dtype=torch.float32).view(1, nj, 1).expand(
        nk, nj, ni
    ).contiguous() * 10.0
    z = (torch.arange(nk, dtype=torch.float32).view(nk, 1, 1).expand(
        nk, nj, ni
    ).contiguous() - 2.0) * 10.0
    write_coord_file(out, x, y, z, ni, nj, nk)
    metric = {
        name: torch.full((nk, nj, ni), float(i + 1), dtype=torch.float32)
        for i, name in enumerate(METRIC_VAR_NAMES)
    }
    write_metric_file(out, metric, ni, nj, nk)
    write_media_file(
        out,
        {
            "rho": torch.full((nk, nj, ni), 2000.0),
            "lambda": torch.full((nk, nj, ni), 6.0e9),
            "mu": torch.full((nk, nj, ni), 4.0e9),
        },
        ni, nj, nk, names=["rho", "lambda", "mu"],
    )
    # Snapshot file with two frames.
    snap_path = os.path.join(out, "snap.nc")
    with Dataset(snap_path, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("time", None)
        ds.createDimension("k", nk)
        ds.createDimension("j", nj)
        ds.createDimension("i", ni)
        tvar = ds.createVariable("time", "f4", ("time",))
        tvar[:] = np.array([0.1, 0.2], dtype=np.float32)
        base = np.arange(nk * nj * ni, dtype=np.float32).reshape(
            nk, nj, ni
        )
        for name in ("Vx", "Vy", "Vz", "Txx", "Tyy", "Tzz",
                     "Txy", "Txz", "Tyz"):
            var = ds.createVariable(
                name, "f4", ("time", "k", "j", "i")
            )
            var[0] = base
            var[1] = base * 2.0
    # Station file.
    src = {
        "event": "evt",
        "coordinate_type": "physical",
        "mechanism": "moment",
        "stf": {"type": "analytic", "length": 0.01},
        "sources": [{
            "x": 10.0, "y": 10.0, "z": -10.0, "tstart": 0.0,
            "wavelet": {"type": "ricker", "coefficients": [5.0, 0.01]},
            "moment": {"xx": 1.0, "yy": 1.0, "zz": 1.0,
                       "xy": 0.0, "xz": 0.0, "yz": 0.0},
        }],
    }
    src_path = os.path.join(tmp, "source.json")
    with open(src_path, "w", encoding="utf-8") as fh:
        json.dump(src, fh)
    sta = {
        "coordinate_type": "physical",
        "stations": [
            {"name": "s1", "x": 10.0, "y": 10.0, "z": -10.0},
            {"name": "s2", "x": 20.0, "y": 10.0, "z": -10.0},
        ],
    }
    sta_path = os.path.join(tmp, "station.json")
    with open(sta_path, "w", encoding="utf-8") as fh:
        json.dump(sta, fh)
    sta_nc = os.path.join(out, "evt.stations.nc")
    max_len = 4
    with Dataset(sta_nc, "w", format="NETCDF3_64BIT_OFFSET") as ds:
        ds.createDimension("time", None)
        ds.createDimension("station", 2)
        ds.createDimension("name_len", max_len)
        ds.createVariable("time", "f4", ("time",))[:] = np.array(
            [0.1, 0.2], dtype=np.float32
        )
        names = ds.createVariable(
            "station_name", "S1", ("station", "name_len")
        )
        names[:] = [
            [b"s", b"1", b" ", b" "],
            [b"s", b"2", b" ", b" "],
        ]
        for name, vals in (
            ("x", [10.0, 20.0]), ("y", [10.0, 10.0]),
            ("z", [-10.0, -10.0]),
        ):
            ds.createVariable(name, "f4", ("station",))[:] = np.array(
                vals, dtype=np.float32
            )
        for name, scale in (("Vx", 1.0), ("Vy", 2.0), ("Vz", 3.0)):
            var = ds.createVariable(name, "f4", ("time", "station"))
            var[:] = np.array(
                [[scale, 2.0 * scale], [1.5 * scale, 3.0 * scale]],
                dtype=np.float32,
            )
    # PGVAD file (ghost-inclusive plane).
    pg = torch.zeros((15, nj + 6, ni + 6), dtype=torch.float32)
    pg[0, 3:3 + nj, 3:3 + ni] = 7.0
    write_pgvad_file(out, pg, ni + 6, nj + 6, ni, nj)
    cfg = {
        "grid": {
            "shape": [ni, nj, nk], "type": "cartesian",
            "origin": [0.0, 0.0, -20.0], "spacing": [10.0, 10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {"dt": 0.1, "steps": 2, "start": 0.0,
                 "check_stability": False},
        "boundaries": {"z_top": {"type": "free"}},
        "medium": {"type": "elastic_iso", "input": "code"},
        "source": {"file": src_path},
        "stations": {"file": sta_path},
        "snapshots": [{
            "name": "snap", "start": [0, 0, 0], "count": [ni, nj, nk],
            "increment": [1, 1, 1], "time_start": 0, "time_increment": 1,
            "save_velocity": True, "save_stress": True,
            "save_strain": False,
        }],
        "output": {"directory": out},
        "parallel": {"process_grid": [1, 1, 1]},
    }
    cfg_path = os.path.join(tmp, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    return out, cfg_path


class TestPostIO(unittest.TestCase):
    def test_gather_functions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, cfg_path = _make_output(tmp)
            x, y, z = gather_coord(out)
            self.assertEqual(tuple(x.shape), (3, 4, 5))
            self.assertAlmostEqual(float(x[0, 0, -1]), 40.0)
            # Subsampling in (i, j, k) order.
            xs, ys, zs = gather_coord(
                out, subs=(2, 2, 2), subc=(2, 2, 2), subt=(2, 2, 1)
            )
            self.assertEqual(tuple(xs.shape), (2, 2, 2))
            self.assertAlmostEqual(float(xs[0, 0, 0]), 10.0)
            jac = gather_metric(out, "jac")
            self.assertEqual(tuple(jac.shape), (3, 4, 5))
            mu = gather_media(out, "mu")
            self.assertAlmostEqual(float(mu[0, 0, 0]), 4.0e9)
            v0, t0 = gather_snap(cfg_path, out, 0, "Vx")
            self.assertTrue(bool((v0 == 0).all()))
            self.assertAlmostEqual(t0, 0.0)
            v1, t1 = gather_snap(cfg_path, out, 2, "Vx")
            self.assertAlmostEqual(t1, 0.2)
            self.assertAlmostEqual(float(v1[0, 0, 1]), 2.0 * 1.0)
            vs, ts = gather_snap(
                cfg_path, out, 1, "Vx", subc=(-1, -1, 1)
            )
            self.assertEqual(tuple(vs.shape), (1, 4, 5))
            # Slices along x/y/z.
            vz, cx, cy, tz = gather_slice(
                cfg_path, out, 1, "Vx", "z", 2
            )
            self.assertEqual(tuple(vz.shape), (4, 5))
            self.assertAlmostEqual(float(cx[-1, -1]), 40.0)
            self.assertAlmostEqual(float(cy[-1, -1]), 30.0)
            self.assertAlmostEqual(tz, 0.1)
            vx, c1, c2, _ = gather_slice(cfg_path, out, 1, "Vx", "x", 1)
            self.assertEqual(tuple(vx.shape), (3, 4))
            vy, c1, c2, _ = gather_slice(cfg_path, out, 1, "Vx", "y", 2)
            self.assertEqual(tuple(vy.shape), (3, 5))
            pgv = gather_pgvad(out, "PGV")
            self.assertEqual(tuple(pgv.shape), (4, 5))
            self.assertTrue(bool((pgv == 7.0).all()))
            with self.assertRaises(ValueError):
                gather_slice(cfg_path, out, 1, "Vx", "z", 99)
            with self.assertRaises(FileNotFoundError):
                gather_coord(os.path.join(tmp, "missing"))


class TestPostDraw(unittest.TestCase):
    def test_draw_functions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, cfg_path = _make_output(tmp)
            save = os.path.join(tmp, "figs")
            os.makedirs(save, exist_ok=True)
            fig, ax = draw_grid_coord(out)
            self.assertIsNotNone(fig)
            plt.close(fig)
            fig, ax = draw_metric(out, varnm="jac")
            plt.close(fig)
            fig, ax = draw_media(out, varnm="Vs")
            plt.close(fig)
            fig, ax = draw_media(out, varnm="Vp")
            plt.close(fig)
            fig, ax, frames = draw_snap(
                cfg_path, out, id=1, varnm="Vx", ns=1, ne=2,
                savegif=1, save_dir=save,
            )
            self.assertEqual(len(frames), 2)
            self.assertTrue(os.path.exists(os.path.join(save, "Vx.gif")))
            plt.close(fig)
            fig, ax, frames = draw_slice(
                cfg_path, out, id=1, varnm="Vx", axis="z", index=2,
                ns=1, ne=2, savegif=1, save_dir=save,
            )
            self.assertEqual(len(frames), 2)
            self.assertTrue(os.path.exists(
                os.path.join(save, "Vx_slice_z.gif")
            ))
            plt.close(fig)
            figs, data, time = draw_seismo_recv(
                cfg_path, out, varnm="Vx", flag_print=1, out_dir=save
            )
            self.assertEqual(len(figs), 2)
            self.assertEqual(tuple(data.shape), (2, 2))
            self.assertTrue(os.path.exists(
                os.path.join(save, "Vx_rec_no1.png")
            ))
            for fig in figs:
                plt.close(fig)


if __name__ == "__main__":
    unittest.main()
