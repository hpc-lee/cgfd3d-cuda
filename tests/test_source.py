"""Tests for 3D source parsing, wavelets, localization, and injection."""

import json
import os
import re
import struct
import tempfile
import unittest

import torch

from cgfd3d.grid import generate_cartesian, import_coords
from cgfd3d.io.netcdf import read_coord_file
from cgfd3d.io.source import parse_source_file
from cgfd3d.numeric import f32
from cgfd3d.source import (
    build_local_source_data,
    cal_wavelet,
    gather_source_claims,
    lag_interp_piecewise_1d,
    localize_sources_index,
    localize_sources_local,
    source_time_range,
)

_REF_DEFAULT = "/home/lihl/.hermes/cache/scratch/cgfd3d_ref"


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _from_bits(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]


def _parse_dict(raw):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "source.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        return parse_source_file(path)


def analytic_source(mechanism="force", **overrides):
    source = {
        "x": 550.0,
        "y": 610.0,
        "z": -400.0,
        "tstart": 0.0,
        "wavelet": {"type": "ricker", "coefficients": [2.0, 1.0]},
    }
    if mechanism in ("force", "both"):
        source["force"] = {"x": 1.0, "y": 2.0, "z": 3.0}
    if mechanism in ("moment", "both"):
        source["moment"] = {
            "xx": 1.0e10, "yy": 2.0e10, "zz": 3.0e10,
            "xy": 4.0e10, "xz": 5.0e10, "yz": 6.0e10,
        }
    source.update(overrides)
    return {
        "event": "event_test",
        "coordinate_type": "physical",
        "mechanism": mechanism,
        "stf": {"type": "analytic", "length": 0.002},
        "sources": [source],
    }


def discrete_source(mechanism="both", nt=4, source_overrides=None):
    samples = {
        "force_x": [float(i + 1) for i in range(nt)],
        "force_y": [float(10 * (i + 1)) for i in range(nt)],
        "force_z": [-float(i + 1) for i in range(nt)],
        "moment_xx": [float(i + 2) for i in range(nt)],
        "moment_yy": [float(2 * (i + 2)) for i in range(nt)],
        "moment_zz": [float(3 * (i + 2)) for i in range(nt)],
        "moment_xy": [float(4 * (i + 2)) for i in range(nt)],
        "moment_xz": [float(5 * (i + 2)) for i in range(nt)],
        "moment_yz": [float(6 * (i + 2)) for i in range(nt)],
    }
    allowed = {
        "force": ("force_x", "force_y", "force_z"),
        "moment": (
            "moment_xx", "moment_yy", "moment_zz",
            "moment_xy", "moment_xz", "moment_yz",
        ),
        "both": tuple(samples),
    }[mechanism]
    source = {
        "x": 550.0,
        "y": 610.0,
        "z": -400.0,
        "tstart": 0.0,
        "samples": {key: samples[key] for key in allowed},
    }
    if source_overrides:
        source.update(source_overrides)
    return {
        "event": "discrete_event",
        "coordinate_type": "physical",
        "mechanism": mechanism,
        "stf": {"type": "discrete", "dt": 0.001, "nt": nt},
        "sources": [source],
    }


def flat_grid():
    return generate_cartesian(
        10, 8, 6, 100.0, 100.0, 100.0, 0.0, 0.0, -500.0
    )


def cart_grid():
    return generate_cartesian(
        12, 10, 9, 100.0, 120.0, 150.0, 0.0, 0.0, -1200.0
    )


def _ref_dir():
    ref = os.environ.get("CGFD3D_REF_DIR", "")
    if ref:
        return ref if os.path.isdir(ref) else ""
    return _REF_DEFAULT if os.path.isdir(_REF_DEFAULT) else ""


class TestWavelets(unittest.TestCase):
    def test_wavelets_match_original_fp32_bits(self):
        # Values computed by the original C src_t.cu expressions.
        cases = [
            (-0.01, 0xA5946C1B, 0xA8B44A2C, 0x3F106B08, 0x3C38DAEB),
            (0.0, 0xA620D156, 0xA9414F97, 0x3F106EBA, 0x80000000),
            (0.013, 0xA6D91B1B, 0xAA00B2D8, 0x3F10687B, 0xBC704B8D),
            (0.25, 0xB2293689, 0xB5155B0F, 0x3F07AE8B, 0xBE87AE8B),
            (0.5, 0xBA7E1556, 0xBD0C00F5, 0x3EE0F7E5, 0xBEE0F7E5),
        ]
        for t, br, brd, bg, bgd in cases:
            self.assertEqual(
                _bits(cal_wavelet(t, "ricker", [2.0, 1.0])), br
            )
            self.assertEqual(
                _bits(cal_wavelet(t, "ricker_deriv", [2.0, 1.0])), brd
            )
            self.assertEqual(
                _bits(cal_wavelet(t, "gaussian", [1.0, 0.0])), bg
            )
            self.assertEqual(
                _bits(cal_wavelet(t, "gaussian_deriv", [1.0, 0.0])), bgd
            )

    def test_wavelet_time_series_and_unknown(self):
        self.assertEqual(
            _bits(cal_wavelet(0.0005, "ricker", [2.0, 1.0])), 0xA6271F9B
        )
        self.assertEqual(
            _bits(cal_wavelet(0.0015, "ricker", [2.0, 1.0])), 0xA634791C
        )
        self.assertEqual(
            _bits(cal_wavelet(0.002, "gaussian", [1.0, 0.0])), 0x3F106E94
        )
        with self.assertRaisesRegex(RuntimeError, "wavelet_name"):
            cal_wavelet(0.1, "unknown", [1.0, 0.0])

    def test_lag_interp_piecewise_1d_matches_original_bits(self):
        t_arr = [0.0, 0.01, 0.02, 0.03]
        z_arr = [0.1, 0.4, 0.9, 1.6]
        expected = {
            -0.001: 0x3DA5E353,
            0.005: 0x3E666664,
            0.015: 0x3F1FFFFF,
            0.025: 0x3F9CCCCE,
            0.029: 0x3FC2B020,
            0.035: 0x4001999C,
            0.04: 0x40200002,
        }
        for ti, bits in expected.items():
            value = lag_interp_piecewise_1d(
                t_arr, z_arr, 3, 0.0, 0.01, ti
            )
            self.assertEqual(_bits(value), bits, f"ti={ti}")
        # Uniformly sampled quadratic endpoint / interior check.
        self.assertAlmostEqual(
            lag_interp_piecewise_1d(t_arr, z_arr, 3, 0.0, 0.01, 0.015),
            0.625, places=6,
        )


class TestSourceParser(unittest.TestCase):
    def test_analytic_force_and_moment_and_both(self):
        cfg = _parse_dict(analytic_source("force"))
        self.assertEqual(cfg.evtnm, "event_test")
        self.assertEqual(cfg.in_num_source, 1)
        self.assertEqual(cfg.stf_given, 0)
        self.assertAlmostEqual(cfg.stf_length, 0.002, places=7)
        self.assertEqual(cfg.cmp_type, 1)
        self.assertEqual(cfg.is_coord, 1)
        rec = cfg.sources[0]
        self.assertEqual((rec["fx"], rec["fy"], rec["fz"]), (1.0, 2.0, 3.0))
        self.assertEqual(rec["coefs"], [2.0, 1.0] + [0.0] * 8)
        self.assertEqual((rec["x"], rec["y"], rec["z"]),
                         (550.0, 610.0, -400.0))

        cfg_m = _parse_dict(analytic_source("moment"))
        self.assertEqual(cfg_m.cmp_type, 2)
        rec_m = cfg_m.sources[0]
        self.assertEqual(
            (rec_m["mxx"], rec_m["myy"], rec_m["mzz"],
             rec_m["mxy"], rec_m["mxz"], rec_m["myz"]),
            tuple(f32(v) for v in
                  (1.0e10, 2.0e10, 3.0e10, 4.0e10, 5.0e10, 6.0e10)),
        )
        self.assertEqual((rec_m["fx"], rec_m["fy"], rec_m["fz"]),
                         (0.0, 0.0, 0.0))

        cfg_b = _parse_dict(analytic_source("both"))
        self.assertEqual(cfg_b.cmp_type, 3)
        self.assertEqual(cfg_b.sources[0]["fx"], 1.0)
        self.assertEqual(cfg_b.sources[0]["myz"], f32(6.0e10))

    def test_analytic_index_and_default_tstart(self):
        raw = analytic_source("force")
        raw["coordinate_type"] = "index"
        del raw["sources"][0]["tstart"]
        cfg = _parse_dict(raw)
        self.assertEqual(cfg.is_coord, 0)
        self.assertEqual(cfg.sources[0]["tstart"], 0.0)

    def test_discrete_force_moment_both(self):
        cfg_f = _parse_dict(discrete_source("force"))
        rec = cfg_f.sources[0]
        self.assertEqual(cfg_f.stf_given, 1)
        self.assertEqual(cfg_f.stf_dt, float(_from_bits(_bits(0.001))))
        self.assertEqual(cfg_f.stf_nt, 4)
        self.assertEqual(cfg_f.cmp_type, 1)
        self.assertEqual(rec["f1"].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(rec["f2"].tolist(), [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(rec["f3"].tolist(), [-1.0, -2.0, -3.0, -4.0])
        self.assertEqual(rec["m11"].numel(), 4)
        self.assertTrue(torch.all(rec["m11"] == 0.0))

        cfg_m = _parse_dict(discrete_source("moment"))
        rec_m = cfg_m.sources[0]
        self.assertEqual(cfg_m.cmp_type, 2)
        self.assertEqual(rec_m["m11"].tolist(), [2.0, 3.0, 4.0, 5.0])
        self.assertEqual(rec_m["m22"].tolist(), [4.0, 6.0, 8.0, 10.0])
        self.assertEqual(rec_m["m33"].tolist(), [6.0, 9.0, 12.0, 15.0])
        self.assertEqual(rec_m["m12"].tolist(), [8.0, 12.0, 16.0, 20.0])
        self.assertEqual(rec_m["m13"].tolist(), [10.0, 15.0, 20.0, 25.0])
        self.assertEqual(rec_m["m23"].tolist(), [12.0, 18.0, 24.0, 30.0])

        cfg_b = _parse_dict(discrete_source("both"))
        rec_b = cfg_b.sources[0]
        self.assertEqual(cfg_b.cmp_type, 3)
        self.assertEqual(rec_b["f1"].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(rec_b["m23"].tolist(), [12.0, 18.0, 24.0, 30.0])

    def test_parser_validation_errors(self):
        raw = analytic_source()
        raw["coordinate_type"] = "bad"
        with self.assertRaisesRegex(ValueError, "coordinate_type"):
            _parse_dict(raw)

        raw = analytic_source()
        raw["mechanism"] = "unknown"
        with self.assertRaisesRegex(ValueError, "mechanism"):
            _parse_dict(raw)

        raw = analytic_source()
        raw["stf"] = {"type": "bad", "length": 1.0}
        with self.assertRaisesRegex(ValueError, "stf.type"):
            _parse_dict(raw)

        raw = analytic_source()
        raw["stf"]["length"] = 0.0
        with self.assertRaisesRegex(ValueError, "length"):
            _parse_dict(raw)

        raw = analytic_source()
        del raw["sources"][0]["y"]
        with self.assertRaisesRegex(ValueError, "y"):
            _parse_dict(raw)

        raw = analytic_source()
        raw["sources"][0]["extra"] = 1
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            _parse_dict(raw)

        raw = analytic_source()
        raw["sources"][0]["wavelet"]["coefficients"] = [1.0] * 11
        with self.assertRaisesRegex(ValueError, "at most 10"):
            _parse_dict(raw)

        raw = analytic_source()
        raw["sources"] = []
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            _parse_dict(raw)

        raw = discrete_source("moment")
        raw["sources"][0]["samples"]["moment_xx"] = [1.0, 2.0]
        with self.assertRaisesRegex(ValueError, "expected 4 samples"):
            _parse_dict(raw)

        raw = discrete_source("force")
        del raw["sources"][0]["samples"]["force_y"]
        with self.assertRaisesRegex(ValueError, "force_y"):
            _parse_dict(raw)

        raw = discrete_source()
        raw["sources"][0]["samples"]["extra"] = [1.0] * 4
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            _parse_dict(raw)

        raw = discrete_source()
        raw["stf"]["dt"] = 0.0
        with self.assertRaisesRegex(ValueError, "stf.dt"):
            _parse_dict(raw)

        raw = discrete_source()
        raw["stf"]["nt"] = 0
        with self.assertRaisesRegex(ValueError, "stf.nt"):
            _parse_dict(raw)


class TestSourceLocalization(unittest.TestCase):
    def test_physical_localize_and_footprint(self):
        cfg = _parse_dict(analytic_source("both"))
        grid = cart_grid()
        claims = localize_sources_local(grid, cfg)
        self.assertEqual(len(claims), 1)
        isrc, si, sj, sk, di, dj, dk = claims[0]
        self.assertEqual((isrc, si, sj, sk), (0, 8, 8, 8))
        self.assertAlmostEqual(di, 0.5, places=6)
        self.assertAlmostEqual(dj, 0.08, places=6)
        self.assertAlmostEqual(dk, 0.33, places=6)
        locs = gather_source_claims([claims], 1)
        self.assertEqual(locs["inside"], [1])
        self.assertEqual(locs["si"], [8])
        self.assertEqual(locs["sj"], [8])
        self.assertEqual(locs["sk"], [8])

        rk = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
        data = build_local_source_data(
            grid, (12, 10, 9), locs, cfg, 0.0, 0.001, rk
        )
        self.assertEqual(data.total_number, 1)
        self.assertEqual(data.max_nt, 2)
        self.assertEqual(data.max_stage, 4)
        self.assertEqual(data.max_ext, 343)
        self.assertEqual(int(data.ext_num[0]), 343)
        self.assertEqual(int(data.it_begin[0]), 0)
        self.assertEqual(int(data.it_end[0]), 1)
        self.assertEqual(data.skipped_source_indices, [])
        self.assertEqual(data.si, [8])
        self.assertEqual(data.sj, [8])
        self.assertEqual(data.sk, [8])
        # Source footprint coefficients match original host FP32 order.
        self.assertEqual(_bits(data.ext_coef[0]), 0x32D39DCB)
        self.assertEqual(_bits(data.ext_coef[1]), 0x34BE5910)
        self.assertEqual(_bits(data.ext_coef[170]), 0x3C98DF8F)
        self.assertAlmostEqual(
            float(data.ext_coef[:343].sum()), 1.0, places=6
        )
        # First footprint pointer: local array index of (si-3, sj-3, sk-3)
        grid_obj = grid
        expected_ptr = (
            (8 - 3) + (8 - 3) * grid_obj.siz_iy
            + (8 - 3) * grid_obj.siz_iz
        )
        self.assertEqual(int(data.ext_indx[0]), expected_ptr)

    def test_analytic_injection_values_and_mechanisms(self):
        rk = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
        for mechanism, cmp_type in (("force", 1), ("moment", 2),
                                    ("both", 3)):
            cfg = _parse_dict(analytic_source(mechanism))
            grid = cart_grid()
            locs = gather_source_claims(
                [localize_sources_local(grid, cfg)], 1
            )
            data = build_local_source_data(
                grid, (12, 10, 9), locs, cfg, 0.0, 0.001, rk
            )
            self.assertEqual(data.force_actived, int(cmp_type in (1, 3)))
            self.assertEqual(data.moment_actived, int(cmp_type in (2, 3)))
            shape = (data.total_number, data.max_nt, 4)
            for tensor in (data.Fx, data.Fy, data.Fz, data.Mxx, data.Myy,
                           data.Mzz, data.Mxy, data.Mxz, data.Myz):
                self.assertEqual(
                    tuple(tensor.shape),
                    (shape[0] * shape[1] * shape[2],),
                )
            def scaled(stf, weight):
                return float(
                    torch.tensor(stf, dtype=torch.float32)
                    * torch.tensor(weight, dtype=torch.float32)
                )

            if cmp_type == 1:
                self.assertEqual(_bits(data.Fx[0]), 0xA620D156)
                self.assertEqual(
                    _bits(data.Fy[1]),
                    _bits(scaled(cal_wavelet(0.0005, "ricker", [2.0, 1.0]),
                                 2.0)),
                )
                self.assertEqual(
                    _bits(data.Fz[7]),
                    _bits(scaled(cal_wavelet(0.002, "ricker", [2.0, 1.0]),
                                 3.0)),
                )
                self.assertTrue(torch.all(data.Mxx == 0.0))
                self.assertTrue(torch.all(data.Myz == 0.0))
            elif cmp_type == 2:
                self.assertTrue(torch.all(data.Fx == 0.0))
                self.assertEqual(
                    _bits(data.Mxx[0]),
                    _bits(scaled(cal_wavelet(0.0, "ricker", [2.0, 1.0]),
                                 1.0e10)),
                )
                self.assertEqual(
                    _bits(data.Myz[7]),
                    _bits(scaled(cal_wavelet(0.002, "ricker", [2.0, 1.0]),
                                 6.0e10)),
                )
            else:
                self.assertEqual(_bits(data.Fx[0]), 0xA620D156)
                self.assertEqual(
                    _bits(data.Mxx[0]),
                    _bits(scaled(cal_wavelet(0.0, "ricker", [2.0, 1.0]),
                                 1.0e10)),
                )
                self.assertEqual(
                    _bits(data.Myz[7]),
                    _bits(scaled(cal_wavelet(0.002, "ricker", [2.0, 1.0]),
                                 6.0e10)),
                )

    def test_analytic_force_scaling(self):
        raw = analytic_source("force")
        raw["sources"][0]["force"] = {"x": 2.0, "y": 0.0, "z": -4.0}
        cfg = _parse_dict(raw)
        grid = cart_grid()
        locs = gather_source_claims(
            [localize_sources_local(grid, cfg)], 1
        )
        rk = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
        data = build_local_source_data(
            grid, (12, 10, 9), locs, cfg, 0.0, 0.001, rk
        )
        self.assertTrue(torch.all(data.Fy == 0.0))
        fx = data.Fx.reshape(data.total_number, data.max_nt, 4)
        fz = data.Fz.reshape(data.total_number, data.max_nt, 4)
        self.assertTrue(torch.equal(fx, -0.5 * fz))
        stf = cal_wavelet(0.0005, "ricker", [2.0, 1.0])
        expected = float(torch.tensor(stf, dtype=torch.float32)
                         * torch.tensor(2.0, dtype=torch.float32))
        self.assertEqual(float(fx[0, 0, 1]), expected)

    def test_index_source_localization(self):
        raw = analytic_source("force")
        raw["coordinate_type"] = "index"
        raw["sources"][0].update(
            {"x": 5.4, "y": 5.3, "z": 4.75}
        )
        cfg = _parse_dict(raw)
        locs = localize_sources_index(cfg, (12, 10, 9))
        self.assertEqual(locs["inside"], [1])
        self.assertEqual(locs["si"], [8])
        self.assertEqual(locs["sj"], [8])
        self.assertEqual(locs["sk"], [8])
        self.assertAlmostEqual(locs["sx_inc"][0], 0.4, places=6)
        self.assertAlmostEqual(locs["sy_inc"][0], 0.3, places=6)
        self.assertAlmostEqual(locs["sz_inc"][0], -0.25, places=6)

        raw2 = analytic_source("force")
        raw2["coordinate_type"] = "index"
        raw2["sources"].append(dict(raw2["sources"][0]))
        raw2["sources"][1].update({"x": -2.0, "y": 5.0, "z": 5.0})
        raw2["sources"][0].update({"x": 11.0, "y": 9.0, "z": 8.0})
        cfg2 = _parse_dict(raw2)
        locs2 = localize_sources_index(cfg2, (12, 10, 9))
        self.assertEqual(locs2["inside"], [1, 0])
        self.assertEqual(locs2["si"][0], 14)
        self.assertEqual(locs2["sj"][0], 12)
        self.assertEqual(locs2["sk"][0], 11)

    def test_index_source_build_and_outside_skip(self):
        raw = analytic_source("force")
        raw["coordinate_type"] = "index"
        raw["sources"][0].update({"x": 5.4, "y": 5.3, "z": 4.75})
        raw["sources"].append(dict(raw["sources"][0]))
        raw["sources"][1].update({"x": -5.0, "y": 5.0, "z": 5.0})
        raw["stf"]["length"] = 0.002
        cfg = _parse_dict(raw)
        grid = cart_grid()
        locs = localize_sources_index(cfg, (12, 10, 9))
        self.assertEqual(locs["inside"], [1, 0])
        rk = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
        data = build_local_source_data(
            grid, (12, 10, 9), locs, cfg, 0.0, 0.001, rk
        )
        self.assertEqual(data.total_number, 1)
        self.assertEqual(data.skipped_source_indices, [1])
        self.assertEqual(data.si, [8])

    def test_local_block_claims_and_limited_footprint(self):
        block = generate_cartesian(
            4, 4, 4, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0,
            gi0=2, gj0=2, gk0=2, global_shape=(8, 8, 8),
        )
        raw = analytic_source("force")
        raw["sources"][0].update({"x": 300.0, "y": 300.0, "z": 300.0})
        cfg = _parse_dict(raw)
        claims = localize_sources_local(block, cfg)
        self.assertEqual(len(claims), 1)
        _, si, sj, sk, _, _, _ = claims[0]
        self.assertEqual((si, sj, sk), (6, 6, 6))
        locs = gather_source_claims([claims], 1)
        # Duplicate identical claim is accepted.
        locs_dup = gather_source_claims([claims, claims], 1)
        self.assertEqual(locs_dup, locs)
        bad = [(0, 6, 6, 7, 0.0, 0.0, 0.0)]
        with self.assertRaisesRegex(RuntimeError, "inconsistent"):
            gather_source_claims([claims, bad], 1)

        rk = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
        data = build_local_source_data(
            block, (8, 8, 8), locs, cfg, 0.0, 0.001, rk
        )
        # Block owns global physical nodes 2..5 in each direction, i.e.
        # global array indices 5..8, intersecting the 3..9 footprint gives
        # 4x4x4 points with the same coefficients as the full grid.
        self.assertEqual(int(data.ext_num[0]), 64)
        local_indices = data.ext_indx[:64].tolist()
        block_coefs = {}
        for idx, ptr in enumerate(local_indices):
            i = ptr % block.nx
            j = (ptr // block.nx) % block.ny
            k = ptr // block.siz_iz
            self.assertTrue(block.ni1 <= i <= block.ni2)
            self.assertTrue(block.nj1 <= j <= block.nj2)
            self.assertTrue(block.nk1 <= k <= block.nk2)
            gi = i + block.gi0
            gj = j + block.gj0
            gk = k + block.gk0
            block_coefs[(gi, gj, gk)] = float(data.ext_coef[idx])

        full = generate_cartesian(
            8, 8, 8, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0
        )
        full_claims = localize_sources_local(full, cfg)
        self.assertEqual(len(full_claims), 1)
        full_locs = gather_source_claims([full_claims], 1)
        full_data = build_local_source_data(
            full, (8, 8, 8), full_locs, cfg, 0.0, 0.001, rk
        )
        self.assertEqual(int(full_data.ext_num[0]), 343)
        full_coefs = {}
        for idx in range(343):
            ptr = int(full_data.ext_indx[idx])
            i = ptr % full.nx
            j = (ptr // full.nx) % full.ny
            k = ptr // full.siz_iz
            full_coefs[(i, j, k)] = float(full_data.ext_coef[idx])
        for key, value in block_coefs.items():
            self.assertEqual(value, full_coefs[key], f"node {key}")

    def test_source_outside_and_source_time_range(self):
        raw = analytic_source("force")
        raw["sources"][0].update({"x": -500.0, "y": 0.0, "z": 0.0})
        cfg = _parse_dict(raw)
        grid = cart_grid()
        self.assertEqual(localize_sources_local(grid, cfg), [])
        locs = gather_source_claims([[]], 1)
        self.assertEqual(locs["inside"], [0])
        with self.assertRaisesRegex(RuntimeError, "no source inside"):
            build_local_source_data(
                grid, (12, 10, 9), locs, cfg, 0.0, 0.001,
                torch.tensor([0.0, 0.5, 0.5, 1.0]),
            )
        rec = cfg.sources[0]
        self.assertEqual(source_time_range(rec, 0.0, 0.001, 2), (0, 1))
        rec2 = dict(rec, tstart=0.01)
        # 0.01f / 0.001f rounds just below 10 in FP32, so int() gives 9,
        # matching the original C truncation.
        self.assertEqual(source_time_range(rec2, 0.0, 0.001, 2), (9, 10))

    def test_discrete_injection_force_moment_both(self):
        rk = torch.tensor([0.0, 0.5, 0.5, 1.0], dtype=torch.float32)
        for mechanism, cmp_type in (("force", 1), ("moment", 2),
                                    ("both", 3)):
            cfg = _parse_dict(discrete_source(mechanism, nt=4))
            grid = cart_grid()
            locs = gather_source_claims(
                [localize_sources_local(grid, cfg)], 1
            )
            data = build_local_source_data(
                grid, (12, 10, 9), locs, cfg, 0.0, 0.001, rk
            )
            self.assertEqual(data.max_nt, 4)
            self.assertEqual(int(data.it_begin[0]), 0)
            self.assertEqual(int(data.it_end[0]), 3)
            rec = cfg.sources[0]
            t_in = []
            for it in range(4):
                t_in.append(float(
                    torch.tensor(0.0, dtype=torch.float32)
                    + torch.tensor(it, dtype=torch.float32)
                    * torch.tensor(0.001, dtype=torch.float32)
                ))
            dt_f = float(torch.tensor(0.001, dtype=torch.float32))
            nsrc, nt, nstage = data.total_number, data.max_nt, 4
            if cmp_type == 1:
                self.assertTrue(torch.all(data.Mxx == 0.0))
                self.assertTrue(torch.all(data.Myz == 0.0))
            elif cmp_type == 2:
                self.assertTrue(torch.all(data.Fx == 0.0))
            expected_keys = {
                1: (("Fx", "f1"), ("Fy", "f2"), ("Fz", "f3")),
                2: (("Mxx", "m11"), ("Myy", "m22"), ("Mzz", "m33"),
                    ("Mxy", "m12"), ("Mxz", "m13"), ("Myz", "m23")),
                3: (("Fx", "f1"), ("Fy", "f2"), ("Fz", "f3"),
                    ("Mxx", "m11"), ("Myy", "m22"), ("Mzz", "m33"),
                    ("Mxy", "m12"), ("Mxz", "m13"), ("Myz", "m23")),
            }[cmp_type]
            for tensor_name, rec_key in expected_keys:
                got = getattr(data, tensor_name).reshape(
                    nsrc, nt, nstage
                )
                z = rec[rec_key].tolist()
                for it in range(4):
                    for stage in range(4):
                        rk_t = float(rk[stage])
                        t = float(
                            torch.tensor(it, dtype=torch.float32) * dt_f
                            + torch.tensor(rk_t, dtype=torch.float32)
                            * dt_f
                        )
                        expected = lag_interp_piecewise_1d(
                            t_in, z, 3, 0.0, dt_f, t
                        )
                        self.assertEqual(
                            float(got[0, it, stage]), expected,
                            f"{tensor_name} it={it} stage={stage}",
                        )

    def test_discrete_nonzero_tstart_and_dt(self):
        raw = discrete_source("force", nt=5)
        raw["stf"] = {"type": "discrete", "dt": 0.01, "nt": 5}
        raw["sources"][0]["tstart"] = 0.02
        grid = cart_grid()
        # index source at a deterministic location
        raw_idx = dict(raw)
        raw_idx["coordinate_type"] = "index"
        raw_idx["sources"] = [dict(raw["sources"][0], x=5.0, y=5.0, z=5.0)]
        cfg_idx = _parse_dict(raw_idx)
        locs = localize_sources_index(cfg_idx, (12, 10, 9))
        rk = torch.tensor([0.0, 0.5, 0.5, 1.0])
        data = build_local_source_data(
            grid, (12, 10, 9), locs, cfg_idx, 0.0, 0.001, rk
        )
        self.assertEqual(data.max_nt, 41)
        self.assertEqual(int(data.it_begin[0]), 19)
        self.assertEqual(int(data.it_end[0]), 59)
        # Original C src_t.cu + LagInterp_Piecewise_1d bits.
        self.assertEqual(
            [_bits(data.Fx[i]) for i in range(4)],
            [0x3F4CCCD4, 0x3F59999C, 0x3F59999C, 0x3F66666E],
        )


def _legacy_source_to_config(path):
    """Read the analytic single-source text capture used by cgfd3d_ref."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    event = lines[0]
    num = int(lines[1])
    stf_parts = lines[2].split()
    stf_given = int(stf_parts[0])
    flags = [int(v) for v in lines[4].split()]
    coord_type = "physical" if flags[0] == 1 else "index"
    if stf_given == 0:
        stf = {"type": "analytic", "length": float(stf_parts[1])}
        sources = []
        base = 5
        for isrc in range(num):
            coords = [float(v) for v in lines[base + 3 * isrc].split()]
            wav = lines[base + 3 * isrc + 1].split()
            tstart = float(wav[0])
            wname = wav[1]
            coefs = [float(v) for v in wav[2:12]]
            vals = [float(v) for v in lines[base + 3 * isrc + 2].split()]
            cmp_type = int(lines[3].split()[0])
            rec = {
                "x": coords[0], "y": coords[1], "z": coords[2],
                "tstart": tstart,
                "wavelet": {"type": wname, "coefficients": coefs},
            }
            if cmp_type in (1, 3):
                rec["force"] = {"x": vals[0], "y": vals[1], "z": vals[2]}
            if cmp_type in (2, 3):
                m = vals[3:] if cmp_type == 3 else vals
                rec["moment"] = {
                    "xx": m[0], "yy": m[1], "zz": m[2],
                    "yz": m[3], "xz": m[4], "xy": m[5],
                }
            sources.append(rec)
    else:
        raise unittest.SkipTest("legacy discrete capture not handled")
    mechanism = {1: "force", 2: "moment", 3: "both"}[
        int(lines[3].split()[0])
    ]
    return {
        "event": event,
        "coordinate_type": coord_type,
        "mechanism": mechanism,
        "stf": stf,
        "sources": sources,
    }


class TestSourceReference(unittest.TestCase):
    def _require(self, *parts):
        ref = _ref_dir()
        if not ref:
            self.skipTest("CGFD3D_REF_DIR is not set")
        for part in parts:
            path = os.path.join(ref, part)
            if not os.path.exists(path):
                self.skipTest(f"reference data not found: {path}")
        return ref

    def _check_source_log(self, grid, cfg, log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            text = f.read()
        match = re.search(
            r"-- 0: indx=\((-?\d+),(-?\d+),(-?\d+)\), "
            r"inc=\(([-\d.]+),([-\d.]+),([-\d.]+)\)",
            text,
        )
        self.assertIsNotNone(match, f"source line not found in {log_path}")
        si, sj, sk = (int(match.group(i)) + 3 for i in (1, 2, 3))
        inc = tuple(float(match.group(i)) for i in (4, 5, 6))
        claims = localize_sources_local(grid, cfg)
        self.assertEqual(len(claims), 1)
        isrc, gsi, gsj, gsk, di, dj, dk = claims[0]
        self.assertEqual(isrc, 0)
        self.assertEqual((gsi, gsj, gsk), (si, sj, sk))
        for got, expected in zip((di, dj, dk), inc):
            self.assertEqual(round(got, 6), expected)

    def test_cartesian_source_localization_reference(self):
        ref = self._require(
            "cart.json", "cart.log", "source.src", "cart_out"
        )
        with open(os.path.join(ref, "cart.json"), "r",
                  encoding="utf-8") as f:
            raw = json.load(f)
        ni = int(raw["number_of_total_grid_points_x"])
        nj = int(raw["number_of_total_grid_points_y"])
        nk = int(raw["number_of_total_grid_points_z"])
        cart = raw["grid_generation_method"]["cartesian"]
        x0, y0, z0 = cart["origin"]
        dx, dy, dz = cart["inteval"]
        grid = generate_cartesian(ni, nj, nk, dx, dy, dz, x0, y0, z0)
        cfg = _parse_dict(
            _legacy_source_to_config(os.path.join(ref, "source.src"))
        )
        self._check_source_log(
            grid, cfg, os.path.join(ref, "cart.log")
        )

    def test_curved_source_localization_reference(self):
        ref = self._require(
            "curved_calc.json", "curved_calc.log", "source.src",
            "curved_input",
        )
        with open(os.path.join(ref, "curved_calc.json"), "r",
                  encoding="utf-8") as f:
            raw = json.load(f)
        ni = int(raw["number_of_total_grid_points_x"])
        nj = int(raw["number_of_total_grid_points_y"])
        nk = int(raw["number_of_total_grid_points_z"])
        x, y, z = read_coord_file(os.path.join(ref, "curved_input"))
        grid = import_coords(ni, nj, nk, x, y, z)
        cfg = _parse_dict(
            _legacy_source_to_config(os.path.join(ref, "source.src"))
        )
        self._check_source_log(
            grid, cfg, os.path.join(ref, "curved_calc.log")
        )


if __name__ == "__main__":
    unittest.main()
