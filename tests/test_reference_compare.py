"""Optional bitwise comparison against original gpu-CGFD3D-elastic output.

Set ``CGFD3D_REF_DIR`` to a directory containing the reference captures
produced by the original solver to run these checks; otherwise they are
skipped.  Reference outputs are not stored in this repository.
"""

import json
import os
import unittest

import torch

from cgfd3d.grid import (
    calc_metric,
    export_coord_x,
    export_coord_y,
    export_coord_z,
    export_metric,
    generate_cartesian,
    import_coords,
    import_metric,
)
from cgfd3d.io.netcdf import read_coord_file, read_metric_file


def _ref_dir():
    return os.environ.get("CGFD3D_REF_DIR", "")


class TestReferenceCompare(unittest.TestCase):
    def _require(self, *parts):
        ref = _ref_dir()
        if not ref:
            self.skipTest("CGFD3D_REF_DIR is not set")
        for part in parts:
            path = os.path.join(ref, part)
            if not os.path.exists(path):
                self.skipTest(f"reference data not found: {path}")
        return ref

    def test_cartesian_coord_and_metric_bitwise(self):
        ref = self._require("cart.json", "cart_out")
        with open(os.path.join(ref, "cart.json"), "r", encoding="utf-8") as f:
            raw = json.load(f)
        ni = int(raw["number_of_total_grid_points_x"])
        nj = int(raw["number_of_total_grid_points_y"])
        nk = int(raw["number_of_total_grid_points_z"])
        cart = raw["grid_generation_method"]["cartesian"]
        x0, y0, z0 = cart["origin"]
        dx, dy, dz = cart["inteval"]
        g = generate_cartesian(ni, nj, nk, dx, dy, dz, x0, y0, z0)
        calc_metric(g)

        rx, ry, rz = read_coord_file(
            os.path.join(ref, "cart_out")
        )
        self.assertTrue(torch.equal(export_coord_x(g), rx))
        self.assertTrue(torch.equal(export_coord_y(g), ry))
        self.assertTrue(torch.equal(export_coord_z(g), rz))
        rmetric = read_metric_file(os.path.join(ref, "cart_out"))
        expected = export_metric(g)
        self.assertEqual(set(expected), set(rmetric))
        for name in expected:
            self.assertTrue(
                torch.equal(expected[name], rmetric[name]),
                f"Cartesian metric {name} differs from reference",
            )

    def test_curved_coord_and_metric_bitwise(self):
        ref = self._require("curved_calc.json", "curved_calc_out",
                            "curved_input")
        with open(os.path.join(ref, "curved_calc.json"), "r",
                  encoding="utf-8") as f:
            raw = json.load(f)
        ni = int(raw["number_of_total_grid_points_x"])
        nj = int(raw["number_of_total_grid_points_y"])
        nk = int(raw["number_of_total_grid_points_z"])
        x, y, z = read_coord_file(os.path.join(ref, "curved_input"))
        g = import_coords(ni, nj, nk, x, y, z)
        calc_metric(g)

        rx, ry, rz = read_coord_file(os.path.join(ref, "curved_calc_out"))
        self.assertTrue(torch.equal(export_coord_x(g), rx))
        self.assertTrue(torch.equal(export_coord_y(g), ry))
        self.assertTrue(torch.equal(export_coord_z(g), rz))
        rmetric = read_metric_file(os.path.join(ref, "curved_calc_out"))
        expected = export_metric(g)
        for name in expected:
            self.assertTrue(
                torch.equal(expected[name], rmetric[name]),
                f"curved calculated metric {name} differs from reference",
            )

        imported = read_metric_file(os.path.join(ref, "curved_metric_in"))
        g2 = import_coords(ni, nj, nk, x, y, z)
        import_metric(g2, imported)
        expected2 = export_metric(g2)
        rmetric2 = read_metric_file(os.path.join(ref, "curved_metric_out"))
        for name in expected2:
            self.assertTrue(
                torch.equal(expected2[name], rmetric2[name]),
                f"curved imported metric {name} differs from reference",
            )


if __name__ == "__main__":
    unittest.main()
