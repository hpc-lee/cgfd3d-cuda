"""Tests for 3D station parsing/resolution and output localization helpers."""

import copy
import json
import os
import re
import struct
import tempfile
import unittest

from cgfd3d.config.models import ReceiverLineConfig, SnapshotConfig
from cgfd3d.grid import generate_cartesian, import_coords
from cgfd3d.io.netcdf import read_coord_file
from cgfd3d.io.station import (
    claim_stations,
    localize_receiver_lines,
    localize_snapshots,
    merge_station_claims,
    parse_station_file,
    receiver_line_params,
    resolve_stations,
    station_stencil_indices,
)
from cgfd3d.numeric import f32
import torch

_REF_DEFAULT = "/home/lihl/.hermes/cache/scratch/cgfd3d_ref"


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _parse_dict(raw, name="station.json"):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        return parse_station_file(path)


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


class TestStationParser(unittest.TestCase):
    def test_physical_and_depth_fields(self):
        raw = {
            "coordinate_type": "physical",
            "stations": [
                {"name": "a", "x": 225.0, "y": 350.0, "z": -25.0},
                {"name": "b", "x": 300.0, "y": 360.0, "z": 300.0,
                 "is_depth": True},
                {"name": "c", "x": 0.0, "y": 0.0, "z": 0.0,
                 "is_depth": 1},
            ],
        }
        st = _parse_dict(raw)
        self.assertEqual(len(st), 3)
        self.assertEqual(st[0], {
            "name": "a", "is_coord": 1, "x": 225.0, "y": 350.0,
            "z": -25.0, "is_depth": 0,
        })
        self.assertEqual(st[1]["is_depth"], 1)
        self.assertEqual(st[2]["is_depth"], 1)
        self.assertEqual((st[1]["x"], st[1]["y"], st[1]["z"]),
                         (300.0, 360.0, 300.0))

    def test_index_coordinates(self):
        raw = {
            "coordinate_type": "index",
            "stations": [
                {"name": "idx", "x": 2.25, "y": 3.5, "z": 4.0},
                {"name": "idxd", "x": 2.0, "y": 3.0, "z": 1.0,
                 "is_depth": 1},
            ],
        }
        st = _parse_dict(raw)
        self.assertEqual(st[0]["is_coord"], 0)
        self.assertEqual(st[0]["is_depth"], 0)
        self.assertEqual(st[1]["is_depth"], 1)

    def test_station_file_path_errors(self):
        with self.assertRaises(FileNotFoundError):
            parse_station_file("/no/such/station.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{bad json")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                parse_station_file(path)
            with open(path, "w", encoding="utf-8") as f:
                f.write("[]")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                parse_station_file(path)

    def test_validation_errors(self):
        base = {
            "coordinate_type": "physical",
            "stations": [{"name": "a", "x": 0.0, "y": 0.0, "z": 0.0}],
        }

        def fresh():
            return copy.deepcopy(base)

        raw = fresh()
        raw["coordinate_type"] = "bad"
        with self.assertRaisesRegex(ValueError, "coordinate_type"):
            _parse_dict(raw)

        raw = fresh()
        raw["stations"] = []
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            _parse_dict(raw)

        raw = fresh()
        raw["extra"] = 1
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            _parse_dict(raw)

        raw = fresh()
        del raw["stations"][0]["y"]
        with self.assertRaisesRegex(ValueError, "y"):
            _parse_dict(raw)

        raw = fresh()
        raw["stations"][0]["x"] = True
        with self.assertRaisesRegex(ValueError, "expected a number"):
            _parse_dict(raw)

        raw = fresh()
        raw["stations"][0]["is_depth"] = 2
        with self.assertRaisesRegex(ValueError, "is_depth"):
            _parse_dict(raw)

        raw = fresh()
        raw["stations"][0]["extra"] = 1
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            _parse_dict(raw)

        raw = fresh()
        raw["stations"].append({"name": "a", "x": 1.0, "y": 1.0, "z": 1.0})
        with self.assertRaisesRegex(ValueError, "duplicate station name"):
            _parse_dict(raw)

        raw = fresh()
        raw["stations"][0]["name"] = ""
        with self.assertRaisesRegex(ValueError, "non-empty string"):
            _parse_dict(raw)


class TestStationResolution(unittest.TestCase):
    def test_resolve_physical_index_depth(self):
        grid = flat_grid()
        stations = [
            {"name": "frac", "x": 225.0, "y": 350.0, "z": -25.0,
             "is_coord": 1, "is_depth": 0},
            {"name": "node", "x": 300.0, "y": 200.0, "z": -100.0,
             "is_coord": 1},
            {"name": "index", "x": 2.25, "y": 3.5, "z": 4.0,
             "is_coord": 0},
            {"name": "index_depth", "x": 2.0, "y": 3.0, "z": 1.0,
             "is_coord": 0, "is_depth": 1},
            {"name": "phys_depth", "x": 225.0, "y": 350.0, "z": 75.0,
             "is_coord": 1, "is_depth": 1},
            {"name": "outside", "x": -500.0, "y": 0.0, "z": 0.0,
             "is_coord": 1},
        ]
        res = resolve_stations(grid, stations)
        self.assertEqual(res["skipped"], ["outside"])
        by_name = {s["name"]: s for s in res["stations"]}
        frac = by_name["frac"]
        self.assertEqual((frac["i"], frac["j"], frac["k"]), (5, 6, 7))
        self.assertAlmostEqual(frac["di"], 0.25, places=6)
        self.assertAlmostEqual(frac["dj"], 0.5, places=6)
        self.assertAlmostEqual(frac["dk"], 0.75, places=6)
        node = by_name["node"]
        self.assertEqual((node["i"], node["j"], node["k"]), (6, 5, 7))
        self.assertEqual((node["di"], node["dj"], node["dk"]),
                         (0.0, 0.0, 0.0))
        idx = by_name["index"]
        self.assertEqual((idx["i"], idx["j"], idx["k"]), (5, 6, 7))
        self.assertAlmostEqual(idx["di"], 0.25, places=6)
        self.assertAlmostEqual(idx["dj"], 0.5, places=6)
        self.assertEqual((idx["x"], idx["y"], idx["z"]),
                         (200.0, 300.0, -100.0))
        idxd = by_name["index_depth"]
        self.assertEqual((idxd["i"], idxd["j"], idxd["k"]), (5, 6, 7))
        self.assertEqual((idxd["x"], idxd["y"], idxd["z"]),
                         (200.0, 300.0, -100.0))
        pd = by_name["phys_depth"]
        self.assertEqual((pd["i"], pd["j"], pd["k"]), (5, 6, 7))
        self.assertAlmostEqual(pd["di"], 0.25, places=6)
        self.assertAlmostEqual(pd["dj"], 0.5, places=6)
        self.assertAlmostEqual(pd["dk"], 0.25, places=6)
        self.assertAlmostEqual(pd["z"], -75.0, places=4)

    def test_index_station_fp32_operation_order(self):
        # Matches the original index-station integer/fraction extraction
        # observed in the 3D program (index 5.4 -> [5,...,0.400000]).
        grid = cart_grid()
        stations = [
            {"name": "idx", "is_coord": 0, "is_depth": 0,
             "x": 5.4, "y": 5.3, "z": 4.75},
            {"name": "idxd", "is_coord": 0, "is_depth": 1,
             "x": 5.0, "y": 4.0, "z": 2.0},
        ]
        res = resolve_stations(grid, stations)["stations"]
        st = res[0]
        self.assertEqual((st["i"] - 3, st["j"] - 3, st["k"] - 3),
                         (5, 5, 4))
        self.assertEqual(
            st["di"],
            float(torch.tensor(5.4, dtype=torch.float32)
                  - torch.tensor(5.0, dtype=torch.float32)),
        )
        self.assertAlmostEqual(st["di"], 0.4, places=6)
        self.assertAlmostEqual(st["dj"], 0.3, places=6)
        self.assertAlmostEqual(st["dk"], 0.75, places=6)
        st2 = res[1]
        self.assertEqual((st2["i"] - 3, st2["j"] - 3, st2["k"] - 3),
                         (5, 4, 6))
        self.assertEqual((st2["di"], st2["dj"], st2["dk"]),
                         (0.0, 0.0, 0.0))

    def test_station_stencil_indices(self):
        grid = flat_grid()
        stations = [
            {"name": "frac", "x": 225.0, "y": 350.0, "z": -25.0,
             "is_coord": 1},
        ]
        st = resolve_stations(grid, stations)["stations"][0]
        stencil = station_stencil_indices(grid, st)
        self.assertEqual(stencil["name"], "frac")
        i, j, k = stencil["i"], stencil["j"], stencil["k"]
        self.assertEqual((i, j, k), (st["i"], st["j"], st["k"]))
        base = i + j * grid.siz_iy + k * grid.siz_iz
        self.assertEqual(stencil["indx1d"], [
            base,
            base + 1,
            base + grid.siz_iy,
            base + 1 + grid.siz_iy,
            base + grid.siz_iz,
            base + 1 + grid.siz_iz,
            base + grid.siz_iy + grid.siz_iz,
            base + 1 + grid.siz_iy + grid.siz_iz,
        ])
        self.assertEqual((stencil["di"], stencil["dj"], stencil["dk"]),
                         (st["di"], st["dj"], st["dk"]))
        with self.assertRaisesRegex(ValueError, "outside"):
            station_stencil_indices(
                grid, {"name": "bad", "i": grid.nx - 1, "j": 0, "k": 0,
                       "di": 0.0, "dj": 0.0, "dk": 0.0}
            )

    def test_claim_and_merge_station_claims(self):
        block_a = generate_cartesian(
            4, 4, 4, 100.0, 100.0, 100.0, 0.0, 0.0, -400.0,
            gi0=0, gj0=0, gk0=0, global_shape=(8, 8, 8),
        )
        block_b = generate_cartesian(
            4, 4, 4, 100.0, 100.0, 100.0, 0.0, 0.0, -400.0,
            gi0=4, gj0=4, gk0=4, global_shape=(8, 8, 8),
        )
        stations = [
            {"name": "s1", "is_coord": 1, "x": 100.0, "y": 100.0,
             "z": -300.0},
            {"name": "s2", "is_coord": 1, "x": 500.0, "y": 500.0,
             "z": 100.0},
            {"name": "s3", "is_coord": 0, "x": 5.0, "y": 5.0, "z": 5.0},
            {"name": "s4", "is_coord": 1, "x": -500.0, "y": 0.0,
             "z": 0.0},
        ]
        res_a = claim_stations(
            block_a, stations, local_claim=True, global_shape=(8, 8, 8)
        )
        res_b = claim_stations(
            block_b, stations, local_claim=True, global_shape=(8, 8, 8)
        )
        self.assertEqual([s["name"] for s in res_a["stations"]], ["s1"])
        self.assertEqual([s["name"] for s in res_b["stations"]],
                         ["s2", "s3"])
        self.assertEqual(res_a["skipped"], ["s2", "s3", "s4"])
        merged = merge_station_claims(
            [res_a["stations"], res_b["stations"]], stations
        )
        self.assertEqual([s["name"] for s in merged["stations"]],
                         ["s1", "s2", "s3"])
        self.assertEqual(merged["skipped"], ["s4"])
        # s1 resolved at global array index (1+3,1+3,...) from block A.
        self.assertEqual((merged["stations"][0]["i"] - 3,
                          merged["stations"][0]["j"] - 3,
                          merged["stations"][0]["k"] - 3), (1, 1, 1))
        with self.assertRaisesRegex(RuntimeError, "multiple processes"):
            merge_station_claims(
                [res_a["stations"], res_a["stations"]], stations
            )


class TestReceiverLines(unittest.TestCase):
    def test_localize_receiver_lines_full_and_partial(self):
        grid = flat_grid()
        lines = [
            ReceiverLineConfig(
                name="line_a", start=(1, 2, 1), increment=(2, 1, 0),
                count=4,
            ),
            {
                "name": "line_b", "start": [9, 0, 0],
                "increment": [2, 0, 0], "count": 3,
            },
            {"name": "line_c", "start": [20, 0, 0],
             "increment": [1, 0, 0], "count": 2},
            {"name": "line_d", "start": [6, 5, 0],
             "increment": [-2, -1, 0], "count": 4},
        ]
        located = localize_receiver_lines(grid, lines)
        self.assertEqual([e["name"] for e in located],
                         ["line_a", "line_b", "line_d"])
        a = located[0]
        self.assertEqual(a["line_index"], 0)
        self.assertEqual(a["count"], 4)
        self.assertEqual(a["recv_seq"], [0, 1, 2, 3])
        self.assertEqual(a["recv_i"], [4, 6, 8, 10])
        self.assertEqual(a["recv_j"], [5, 6, 7, 8])
        self.assertEqual(a["recv_k"], [4, 4, 4, 4])
        for ipt, i, j, k in zip(
            a["recv_seq"], a["recv_i"], a["recv_j"], a["recv_k"]
        ):
            self.assertEqual(
                a["recv_iptr"][ipt],
                i + j * grid.siz_iy + k * grid.siz_iz,
            )
        self.assertEqual(a["coords"], [
            [0, 100.0, 200.0, -400.0],
            [1, 300.0, 300.0, -400.0],
            [2, 500.0, 400.0, -400.0],
            [3, 700.0, 500.0, -400.0],
        ])
        b = located[1]
        self.assertEqual(b["recv_seq"], [0])
        self.assertEqual(b["count"], 1)
        d = located[2]
        self.assertEqual(d["recv_seq"], [0, 1, 2, 3])
        self.assertEqual(d["recv_i"], [9, 7, 5, 3])
        self.assertEqual(d["recv_j"], [8, 7, 6, 5])
        params = receiver_line_params(grid, lines)
        self.assertEqual(len(params), 4)
        self.assertEqual([p["name"] for p in params],
                         ["line_a", "line_b", "line_c", "line_d"])
        self.assertEqual(params[0]["start_i"], 1)
        self.assertEqual(params[0]["count"], 4)
        self.assertEqual(params[0]["coords"], a["coords"])
        self.assertEqual(params[2]["coords"], [])
        self.assertEqual(params[3]["inc_i"], -2)

    def test_localize_receiver_lines_local_block(self):
        grid = generate_cartesian(
            4, 3, 3, 100.0, 100.0, 100.0, 0.0, 0.0, 0.0,
            gi0=2, gj0=1, gk0=1, global_shape=(10, 8, 8),
        )
        line = {
            "name": "diag", "start": [0, 0, 0],
            "increment": [1, 1, 1], "count": 8,
        }
        located = localize_receiver_lines(grid, [line])
        self.assertEqual(len(located), 1)
        e = located[0]
        self.assertEqual(e["recv_seq"], [2, 3])
        self.assertEqual(e["recv_i"], [3, 4])
        self.assertEqual(e["recv_j"], [4, 5])
        self.assertEqual(e["recv_k"], [4, 5])
        self.assertEqual(e["coords"], [
            [2, 200.0, 200.0, 200.0],
            [3, 300.0, 300.0, 300.0],
        ])
        for ipt, ptr in enumerate(e["recv_iptr"]):
            i = e["recv_i"][ipt]
            j = e["recv_j"][ipt]
            k = e["recv_k"][ipt]
            self.assertEqual(ptr, i + j * grid.siz_iy + k * grid.siz_iz)


class TestSnapshots(unittest.TestCase):
    def test_full_grid_snapshot(self):
        grid = flat_grid()
        snap = SnapshotConfig(
            name="volume", start=(2, 1, 1), count=(4, 3, 2),
            increment=(2, 2, 1), time_start=5, time_increment=7,
            save_velocity=True, save_stress=False, save_strain=True,
        )
        located = localize_snapshots(grid, [snap])
        self.assertEqual(len(located), 1)
        s = located[0]
        self.assertEqual(s["name"], "volume")
        self.assertEqual(s["i1"], 5)
        self.assertEqual(s["j1"], 4)
        self.assertEqual(s["k1"], 4)
        self.assertEqual((s["ni"], s["nj"], s["nk"]), (4, 3, 2))
        self.assertEqual((s["di"], s["dj"], s["dk"]), (2, 2, 1))
        self.assertEqual((s["it1"], s["dit"]), (5, 7))
        self.assertEqual((s["out_vel"], s["out_stress"], s["out_strain"]),
                         (1, 0, 1))
        self.assertEqual((s["i1_to_glob"], s["j1_to_glob"],
                          s["k1_to_glob"]), (0, 0, 0))
        self.assertEqual(s["siz_max_wrk"], 24)

    def test_dict_and_to_dict_style_snapshots(self):
        grid = flat_grid()
        raw = {
            "name": "volume", "start": [2, 1, 1],
            "count": [4, 3, 2], "increment": [2, 2, 1],
            "time_start": 5, "time_increment": 7,
            "save_velocity": True, "save_stress": False,
            "save_strain": True,
        }
        flat = SnapshotConfig(
            name="volume", start=(2, 1, 1), count=(4, 3, 2),
            increment=(2, 2, 1), time_start=5, time_increment=7,
            save_velocity=True, save_stress=False, save_strain=True,
        ).to_dict()
        for item in (raw, flat):
            s = localize_snapshots(grid, [item])[0]
            self.assertEqual((s["i1"], s["j1"], s["k1"]), (5, 4, 4))
            self.assertEqual((s["ni"], s["nj"], s["nk"]), (4, 3, 2))
            self.assertEqual((s["it1"], s["dit"]), (5, 7))
            self.assertEqual((s["out_vel"], s["out_stress"],
                              s["out_strain"]), (1, 0, 1))

    def test_local_block_partial_snapshots(self):
        grid = generate_cartesian(
            4, 3, 3, 100.0, 100.0, 100.0, 0.0, 0.0, -500.0,
            gi0=2, gj0=1, gk0=1, global_shape=(10, 8, 6),
        )
        # Block physical nodes: i=2..5, j=1..3, k=1..3.
        snap = {
            "name": "all", "start": [0, 0, 0], "count": [10, 8, 6],
            "increment": [1, 1, 1], "time_start": 0, "time_increment": 1,
            "save_velocity": True, "save_stress": True,
            "save_strain": False,
        }
        s = localize_snapshots(grid, [snap])[0]
        self.assertEqual((s["i1"], s["j1"], s["k1"]), (3, 3, 3))
        self.assertEqual((s["ni"], s["nj"], s["nk"]), (4, 3, 3))
        self.assertEqual((s["i1_to_glob"], s["j1_to_glob"],
                          s["k1_to_glob"]), (2, 1, 1))
        self.assertEqual(s["siz_max_wrk"], 36)

        # Stride-2 snapshot starting before the block.
        snap2 = {
            "name": "strided", "start": [0, 0, 0], "count": [10, 8, 6],
            "increment": [2, 2, 2],
        }
        s2 = localize_snapshots(grid, [snap2])[0]
        # i global indices 2,4 lie in 2..5 => 2 points; j/k ranges 1..3
        # contain only strided index 2 => 1 point each.
        self.assertEqual((s2["i1"], s2["ni"], s2["i1_to_glob"]),
                         (3, 2, 1))
        self.assertEqual((s2["j1"], s2["nj"], s2["j1_to_glob"]),
                         (4, 1, 1))
        self.assertEqual((s2["k1"], s2["nk"], s2["k1_to_glob"]),
                         (4, 1, 1))
        self.assertEqual(s2["di"], 2)
        self.assertEqual(s2["out_vel"], 0)

        # Snapshot box outside this block is omitted.
        snap3 = {
            "name": "outside", "start": [8, 6, 4],
            "count": [2, 2, 2], "increment": [1, 1, 1],
        }
        self.assertEqual(localize_snapshots(grid, [snap3]), [])
        snap4 = {
            "name": "zero", "start": [0, 0, 0],
            "count": [0, 2, 2], "increment": [1, 1, 1],
        }
        self.assertEqual(localize_snapshots(grid, [snap4]), [])


def _ref_station_list(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    num = int(lines[0])
    stations = []
    for line in lines[1:1 + num]:
        parts = line.split()
        stations.append({
            "name": parts[0],
            "is_coord": int(parts[1]),
            "is_depth": int(parts[2]),
            "x": f32(float(parts[3])),
            "y": f32(float(parts[4])),
            "z": f32(float(parts[5])),
        })
    return stations


class TestStationReference(unittest.TestCase):
    def _require(self, *parts):
        ref = _ref_dir()
        if not ref:
            self.skipTest("CGFD3D_REF_DIR is not set")
        for part in parts:
            path = os.path.join(ref, part)
            if not os.path.exists(path):
                self.skipTest(f"reference data not found: {path}")
        return ref

    def _check_station_log(self, grid, stations, log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            text = f.read()
        matches = re.findall(
            r"ir is \d+, index is \[(-?\d+),(-?\d+),(-?\d+)\] "
            r"inc is \[([-\d.]+),([-\d.]+),([-\d.]+)\]",
            text,
        )
        self.assertEqual(len(matches), len(stations))
        res = resolve_stations(grid, stations)
        self.assertEqual(res["skipped"], [])
        self.assertEqual(len(res["stations"]), len(stations))
        for st, match in zip(res["stations"], matches):
            gi, gj, gk = (int(match[i]) for i in (0, 1, 2))
            inc = tuple(float(match[i]) for i in (3, 4, 5))
            self.assertEqual(
                (st["i"] - 3, st["j"] - 3, st["k"] - 3),
                (gi, gj, gk),
                st["name"],
            )
            for got, expected in zip((st["di"], st["dj"], st["dk"]),
                                     inc):
                self.assertEqual(round(got, 6), expected, st["name"])

    def test_cartesian_station_localization_reference(self):
        ref = self._require(
            "cart.json", "cart.log", "station.list", "cart_out"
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
        stations = _ref_station_list(os.path.join(ref, "station.list"))
        self._check_station_log(
            grid, stations, os.path.join(ref, "cart.log")
        )

    def test_curved_station_localization_reference(self):
        ref = self._require(
            "curved_calc.json", "curved_calc.log", "station.list",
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
        stations = _ref_station_list(os.path.join(ref, "station.list"))
        self._check_station_log(
            grid, stations, os.path.join(ref, "curved_calc.log")
        )


if __name__ == "__main__":
    unittest.main()
