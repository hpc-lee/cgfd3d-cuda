import unittest
import torch
from cgfd3d import grid
from cgfd3d.medium import build_medium


class TestMedium(unittest.TestCase):
    def setUp(self):
        self.gd = grid.generate_cartesian(9, 7, 6, 10.0, 10.0, 10.0,
                                          0.0, 0.0, 0.0)
        grid.calc_metric(self.gd)

    def test_code_media(self):
        for kind, names in (
            (1, ["rho", "kappa"]),
            (2, ["rho", "lambda", "mu"]),
            (3, ["rho", "c11", "c13", "c33", "c55", "c66"]),
        ):
            md = build_medium(self.gd, {"kind": kind, "input": "code"})
            self.assertEqual(md.component_names(), names)
            for name in names:
                self.assertEqual(md.export()[name].shape, (6, 7, 9))
            self.assertGreater(md.estimate_dtmax(self.gd)["dtmax"], 0.0)

    def test_code_aniso(self):
        md = build_medium(self.gd, {"kind": 4, "input": "code"})
        self.assertEqual(len(md.component_names()), 22)
        self.assertTrue(bool(torch.isfinite(md.raw_component("c66")).all()))

    def test_visco_code(self):
        gmb = build_medium(self.gd, {
            "kind": 5, "visco_kind": 2, "nmaxwell": 2, "Qs_freq": 1.0,
            "refer_freq": 5.0, "min_freq": 1.0, "max_freq": 15.0,
            "input": "code",
        })
        for name in ("Ylam1", "Ymu1", "Ylam2", "Ymu2", "wl"):
            self.assertIn(name, gmb.components)
        self.assertTrue(bool(torch.isfinite(gmb.raw_component("Ylam1")).all()))
        graves = build_medium(self.gd, {
            "kind": 5, "visco_kind": 1, "Qs_freq": 1.0, "input": "code",
        })
        self.assertEqual(graves.component_names(), ["rho", "lambda", "mu", "Qs"])

    def test_rho_to_slow(self):
        md = build_medium(self.gd, {"kind": 2, "input": "code"})
        md.rho_to_slow()
        self.assertAlmostEqual(float(md.raw_component("rho")[0, 0, 0]),
                               1.0 / 1500.0, places=6)


if __name__ == "__main__":
    unittest.main()
