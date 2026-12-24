import math
import unittest

import torch

from cgfd3d.grid import generate_cartesian, import_coords
from cgfd3d.locate import (
    coord_to_local_index,
    depth_to_axis_values,
    resolve_stations,
)
from cgfd3d.numeric import f32


def flat_grid():
    return generate_cartesian(
        10, 8, 6, 100.0, 100.0, 100.0, 0.0, 0.0, -500.0
    )


def sheared_grid():
    ni, nj, nk = 8, 7, 6
    ii = torch.arange(ni, dtype=torch.float32)[None, None, :]
    jj = torch.arange(nj, dtype=torch.float32)[None, :, None]
    kk = torch.arange(nk, dtype=torch.float32)[:, None, None]
    X = ii * 100.0
    Y = jj * 100.0
    Z = -500.0 + kk * 100.0
    shape = (nk, nj, ni)
    x = (X + 0.2 * Y).expand(shape).contiguous()
    y = (Y + 0.1 * Z).expand(shape).contiguous()
    z = (Z + 0.05 * X).expand(shape).contiguous()
    return import_coords(ni, nj, nk, x, y, z)


class TestLocate(unittest.TestCase):
    def test_coord_to_local_index_exact_node(self):
        g = flat_grid()
        inside, i, j, k, di, dj, dk = coord_to_local_index(
            g, 300.0, 200.0, -100.0
        )
        self.assertEqual(inside, 1)
        self.assertEqual((i, j, k), (6, 5, 7))
        self.assertEqual((di, dj, dk), (0.0, 0.0, 0.0))

    def test_coord_to_local_index_fractional(self):
        g = flat_grid()
        inside, i, j, k, di, dj, dk = coord_to_local_index(
            g, 225.0, 350.0, -25.0
        )
        self.assertEqual(inside, 1)
        self.assertEqual((i, j, k), (5, 6, 8))
        self.assertAlmostEqual(di, 0.25, places=6)
        self.assertAlmostEqual(dj, 0.5, places=6)
        self.assertAlmostEqual(dk, -0.25, places=6)

    def test_coord_to_local_index_high_fraction(self):
        g = flat_grid()
        inside, i, j, k, di, dj, dk = coord_to_local_index(
            g, 280.0, 340.0, -50.0
        )
        self.assertEqual(inside, 1)
        self.assertEqual((i, j, k), (6, 6, 7))
        self.assertAlmostEqual(di, -0.2, places=6)
        self.assertAlmostEqual(dj, 0.4, places=6)
        self.assertAlmostEqual(dk, 0.5, places=6)

    def test_coord_to_local_index_outside(self):
        g = flat_grid()
        self.assertEqual(
            coord_to_local_index(g, -1000.0, 0.0, 0.0),
            (0, -1000, -1000, -1000, 0.0, 0.0, 0.0),
        )
        self.assertEqual(
            coord_to_local_index(g, 100.0, 100.0, 1000.0),
            (0, -1000, -1000, -1000, 0.0, 0.0, 0.0),
        )
        # Inside the ghost bounding box but left of the first physical cell.
        self.assertEqual(
            coord_to_local_index(g, -100.0, 100.0, -100.0),
            (0, -1000, -1000, -1000, 0.0, 0.0, 0.0),
        )

    def test_coord_to_local_index_sheared(self):
        g = sheared_grid()
        # Centroid of cell with lower global index (1, 1, 1).
        corners = []
        for n3 in range(2):
            for n2 in range(2):
                for n1 in range(2):
                    corners.append((
                        float(g.x[3 + 1 + n3, 3 + 1 + n2, 3 + 1 + n1]),
                        float(g.y[3 + 1 + n3, 3 + 1 + n2, 3 + 1 + n1]),
                        float(g.z[3 + 1 + n3, 3 + 1 + n2, 3 + 1 + n1]),
                    ))
        sx = sum(c[0] for c in corners) / 8.0
        sy = sum(c[1] for c in corners) / 8.0
        sz = sum(c[2] for c in corners) / 8.0
        inside, i, j, k, di, dj, dk = coord_to_local_index(g, sx, sy, sz)
        self.assertEqual(inside, 1)
        self.assertEqual((i, j, k), (4, 4, 4))
        self.assertAlmostEqual(di, 0.5, places=2)
        self.assertAlmostEqual(dj, 0.5, places=2)
        self.assertAlmostEqual(dk, 0.5, places=2)

    def test_resolve_stations_physical_and_index(self):
        g = flat_grid()
        stations = [
            {"name": "frac", "x": 225.0, "y": 350.0, "z": -25.0,
             "is_coord": 1},
            {"name": "node", "x": 300.0, "y": 200.0, "z": -100.0,
             "is_coord": 1},
            {"name": "index", "x": 2.25, "y": 3.5, "z": 4.0,
             "is_coord": 0},
            {"name": "index_depth", "x": 2.0, "y": 3.0, "z": 1.0,
             "is_coord": 0, "is_depth": 1},
            {"name": "outside", "x": -500.0, "y": 0.0, "z": 0.0,
             "is_coord": 1},
        ]
        res = resolve_stations(g, stations)
        self.assertEqual(res["skipped"], ["outside"])
        by_name = {s["name"]: s for s in res["stations"]}
        frac = by_name["frac"]
        self.assertEqual((frac["i"], frac["j"], frac["k"]), (5, 6, 7))
        self.assertAlmostEqual(frac["di"], 0.25, places=6)
        self.assertAlmostEqual(frac["dj"], 0.5, places=6)
        self.assertAlmostEqual(frac["dk"], 0.75, places=6)
        self.assertEqual((frac["x"], frac["y"], frac["z"]),
                         (225.0, 350.0, -25.0))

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

        idx_depth = by_name["index_depth"]
        self.assertEqual((idx_depth["i"], idx_depth["j"], idx_depth["k"]),
                         (5, 6, 7))
        self.assertEqual((idx_depth["x"], idx_depth["y"], idx_depth["z"]),
                         (200.0, 300.0, -100.0))

    def test_resolve_stations_physical_depth(self):
        g = flat_grid()
        res = resolve_stations(g, [
            {"name": "d", "x": 225.0, "y": 350.0, "z": 75.0,
             "is_coord": 1, "is_depth": 1},
        ])
        st = res["stations"][0]
        self.assertEqual((st["i"], st["j"], st["k"]), (5, 6, 7))
        self.assertAlmostEqual(st["di"], 0.25, places=6)
        self.assertAlmostEqual(st["dj"], 0.5, places=6)
        self.assertAlmostEqual(st["dk"], 0.25, places=6)
        self.assertAlmostEqual(st["z"], -75.0, places=4)

    def test_resolve_stations_local_claim(self):
        g = generate_cartesian(
            6, 5, 5, 100.0, 100.0, 100.0, 0.0, 0.0, -500.0,
            gi0=2, gj0=1, gk0=0, global_shape=(10, 8, 6),
        )
        stations = [
            {"name": "phys", "x": 400.0, "y": 300.0, "z": -300.0,
             "is_coord": 1},
            {"name": "index", "x": 4.0, "y": 3.0, "z": 2.0, "is_coord": 0},
            {"name": "far", "x": 50.0, "y": 50.0, "z": -300.0,
             "is_coord": 1},
        ]
        res = resolve_stations(
            g, stations, local_claim=True, global_shape=(10, 8, 6)
        )
        self.assertEqual(res["skipped"], ["far"])
        by_name = {s["name"]: s for s in res["stations"]}
        phys = by_name["phys"]
        self.assertEqual((phys["i"], phys["j"], phys["k"]), (7, 6, 5))
        self.assertEqual((phys["di"], phys["dj"], phys["dk"]),
                         (0.0, 0.0, 0.0))
        idx = by_name["index"]
        self.assertEqual((idx["i"], idx["j"], idx["k"]), (7, 6, 5))
        self.assertEqual((idx["x"], idx["y"], idx["z"]),
                         (400.0, 300.0, -300.0))

    def test_depth_flat_surface(self):
        g = flat_grid()
        self.assertAlmostEqual(
            depth_to_axis_values(g, 225.0, 350.0, 100.0),
            -100.0, places=5,
        )
        self.assertAlmostEqual(
            depth_to_axis_values(g, 300.0, 200.0, 100.0),
            -100.0, places=5,
        )
        self.assertEqual(
            depth_to_axis_values(g, -1000.0, 0.0, 10.0),
            float(f32(1.0e10)),
        )

    def test_depth_tilted_surface(self):
        ni, nj, nk = 5, 5, 4
        X = torch.arange(ni, dtype=torch.float32)[None, None, :] * 100.0
        Y = torch.arange(nj, dtype=torch.float32)[None, :, None] * 100.0
        Z = -300.0 + torch.arange(nk, dtype=torch.float32)[:, None, None] * 100.0
        x = X.expand(nk, nj, ni).contiguous()
        y = Y.expand(nk, nj, ni).contiguous()
        z = (Z + 0.1 * X + 0.2 * Y).contiguous()
        g = import_coords(ni, nj, nk, x, y, z)
        # Top surface at (150, 150) is 45; inverse-distance interpolation of
        # the four corners is exact for equal corner distances.
        self.assertAlmostEqual(
            depth_to_axis_values(g, 150.0, 150.0, 10.0),
            35.0, places=3,
        )
        self.assertAlmostEqual(
            depth_to_axis_values(g, 250.0, 150.0, 10.0),
            45.0, places=3,
        )
        # Point at top corner (200, 200) has surface z = 60.
        self.assertAlmostEqual(
            depth_to_axis_values(g, 200.0, 200.0, 5.0),
            55.0, places=5,
        )


if __name__ == "__main__":
    unittest.main()
