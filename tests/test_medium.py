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

class TestLayerInterfaceAveraging(unittest.TestCase):
    def test_har_ari_interface_cells_match_original(self):
        import json
        import os
        from cgfd3d import config as cfg_mod
        from cgfd3d.medium_layer import evaluate_layer
        from cgfd3d.io.media import read_layer_media_file

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg_path = os.path.join(root, "benchmark", "cases", "b05",
                                "config_har.json")
        with open(cfg_path) as fh:
            cfg = cfg_mod.parse_config(json.load(fh))
        gd = grid.build_grid(cfg.grid)
        grid.calc_metric(gd)
        model = read_layer_media_file(cfg.medium.layer_file)
        loc = evaluate_layer(gd, model, 2, "loc")
        har = evaluate_layer(gd, model, 2, "har")
        ari = evaluate_layer(gd, model, 2, "ari")
        # Exported physical points in mixed interface cells; values match the
        # original layer har/ari implementation.
        expected = {
            (1, 6, 3): (2171.218505859375, 11379278848.0, 5744183296.0),
            (1, 6, 4): (2160.623046875, 8702929920.0, 5424709632.0),
            (1, 6, 5): (2183.385009765625, 9570869248.0, 5655325696.0),
            (1, 7, 3): (2201.2998046875, 9962827776.0, 5807284224.0),
            (1, 7, 4): (2146.784423828125, 5691962880.0, 4901376512.0),
        }
        for pt, vals in expected.items():
            k, j, i = pt
            full = (k + 3, j + 3, i + 3)
            self.assertEqual(float(har["rho"][full]), vals[0])
            self.assertEqual(float(har["lambda"][full]), vals[1])
            self.assertEqual(float(har["mu"][full]), vals[2])
            # interface cells differ from pointwise loc and between har/ari
            self.assertNotEqual(float(loc["rho"][full]), vals[0])
            self.assertNotEqual(float(ari["lambda"][full]), vals[1])
        self.assertGreater(int((loc["rho"] != har["rho"]).sum().item()), 0)
        self.assertGreater(int((har["lambda"] != ari["lambda"]).sum().item()), 0)
