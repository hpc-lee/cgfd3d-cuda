import copy
import json
import os
import tempfile
import unittest
import warnings

from cgfd3d.config import (
    BoundaryConfig,
    GridConfig,
    load_config,
    parse_config,
)
from cgfd3d.config.sections import (
    parse_boundaries,
    parse_grid,
    parse_medium,
    parse_metric,
    parse_output,
    parse_parallel,
    parse_receiver_lines,
    parse_snapshots,
    parse_time,
)


def base_config():
    return {
        "grid": {
            "shape": [12, 10, 9],
            "type": "cartesian",
            "origin": [0.0, 0.0, -1200.0],
            "spacing": [100.0, 120.0, 150.0],
        },
        "metric": {"type": "calculate"},
        "time": {
            "dt": 0.001,
            "steps": 10,
            "start": 0.0,
            "check_stability": True,
        },
        "boundaries": {
            "x_left": {
                "type": "cfspml",
                "number_of_layers": 2,
                "alpha_max": 3.0,
                "beta_max": 2.5,
                "ref_vel": 5000.0,
            },
            "x_right": {
                "type": "ablexp",
                "number_of_layers": 3,
                "ref_vel": 6000.0,
            },
            "y_front": {"type": "none"},
            "y_back": {"type": "none"},
            "z_bottom": {"type": "none"},
            "z_top": {"type": "free"},
        },
        "medium": {"type": "elastic_iso", "input": "code"},
        "source": {"file": "source.json"},
        "stations": {"file": "station.json"},
        "receiver_lines": [
            {
                "name": "line_x",
                "start": [1, 2, 3],
                "increment": [1, 0, 0],
                "count": 4,
            }
        ],
        "snapshots": [
            {
                "name": "volume",
                "start": [0, 0, 0],
                "count": [12, 10, 9],
                "increment": [1, 1, 1],
                "time_start": 0,
                "time_increment": 5,
                "save_velocity": True,
                "save_stress": False,
                "save_strain": False,
            }
        ],
        "output": {"directory": "out"},
        "parallel": {"process_grid": [2, 2, 1]},
    }


class TestConfig(unittest.TestCase):
    def test_full_cartesian_config(self):
        cfg = parse_config(base_config())
        self.assertEqual(cfg.grid.shape, (12, 10, 9))
        self.assertEqual(cfg.grid.type, "cartesian")
        self.assertEqual(cfg.grid.origin, (0.0, 0.0, -1200.0))
        self.assertEqual(cfg.grid.spacing, (100.0, 120.0, 150.0))
        self.assertEqual(cfg.metric.type, "calculate")
        self.assertEqual(cfg.metric.directory, "")
        self.assertAlmostEqual(cfg.time.dt, 0.001, places=9)
        self.assertEqual(cfg.time.steps, 10)
        self.assertAlmostEqual(cfg.time.duration, 0.01, places=7)

        self.assertEqual(cfg.boundaries.x_left.type, "cfspml")
        self.assertEqual(cfg.boundaries.x_left.number_of_layers, 2)
        self.assertEqual(cfg.boundaries.x_right.type, "ablexp")
        self.assertEqual(cfg.boundaries.z_top.type, "free")
        self.assertEqual(cfg.boundaries.y_front.type, "none")
        bdict = cfg.boundaries.to_dict()
        self.assertEqual(
            set(bdict),
            {"x_left", "x_right", "y_front", "y_back", "z_bottom", "z_top"},
        )
        self.assertEqual(bdict["z_top"]["free_surf"], 1)
        self.assertEqual(bdict["x_left"]["pml"], 1)
        self.assertEqual(bdict["x_right"]["ablexp"], 1)

        self.assertEqual(cfg.medium.type, "elastic_iso")
        self.assertEqual(cfg.medium.kind, 2)
        self.assertEqual(cfg.medium.input, "code")
        self.assertEqual(cfg.source_file, "source.json")
        self.assertEqual(cfg.station_file, "station.json")
        self.assertEqual(len(cfg.receiver_lines), 1)
        line = cfg.receiver_lines[0]
        self.assertEqual(line.start, (1, 2, 3))
        self.assertEqual(line.increment, (1, 0, 0))
        self.assertEqual(line.count, 4)
        self.assertEqual(
            line.to_dict(),
            {
                "name": "line_x",
                "start_i": 1,
                "start_j": 2,
                "start_k": 3,
                "inc_i": 1,
                "inc_j": 0,
                "inc_k": 0,
                "count": 4,
            },
        )
        self.assertEqual(len(cfg.snapshots), 1)
        snap = cfg.snapshots[0]
        self.assertEqual(snap.start, (0, 0, 0))
        self.assertEqual(snap.count, (12, 10, 9))
        sdict = snap.to_dict()
        self.assertEqual(sdict["start_k"], 0)
        self.assertEqual(sdict["count_j"], 10)
        self.assertEqual(sdict["inc_k"], 1)
        self.assertEqual(sdict["time_incre"], 5)
        self.assertEqual(sdict["save_velocity"], 1)
        self.assertEqual(cfg.output.directory, "out")
        self.assertEqual(cfg.output.grid_directory, "out")
        self.assertEqual(cfg.output.medium_directory, "out")
        self.assertEqual(cfg.output.chunk_steps, 10)
        self.assertEqual(cfg.parallel.process_grid, (2, 2, 1))
        self.assertEqual(
            cfg.summary(),
            "medium=elastic_iso grid=12x10x9 dt=0.001 steps=10",
        )

    def test_minimal_defaults(self):
        raw = {
            "grid": {
                "shape": [4, 4, 4],
                "type": "cartesian",
                "spacing": [10.0, 10.0, 10.0],
            },
            "metric": {"type": "calculate"},
            "time": {"dt": 0.01, "steps": 1},
            "boundaries": {},
            "medium": {"type": "acoustic_iso", "input": "code"},
            "source": {"file": "s.json"},
            "output": {"directory": "out"},
        }
        cfg = parse_config(raw)
        self.assertEqual(cfg.grid.origin, (0.0, 0.0, 0.0))
        self.assertEqual(cfg.station_file, "")
        self.assertEqual(cfg.receiver_lines, [])
        self.assertEqual(cfg.snapshots, [])
        self.assertIsNone(cfg.parallel)
        self.assertEqual(cfg.boundaries, BoundaryConfig())
        self.assertEqual(cfg.output.chunk_steps, 10)
        self.assertTrue(cfg.output.export_grid)
        self.assertTrue(cfg.output.export_metric)
        self.assertTrue(cfg.output.export_medium)

    def test_grid_import_and_errors(self):
        g = parse_grid(
            {"shape": [5, 6, 7], "type": "import", "directory": "griddir"}
        )
        self.assertEqual(g.shape, (5, 6, 7))
        self.assertEqual(g.directory, "griddir")
        self.assertIsInstance(g, GridConfig)

        with self.assertRaisesRegex(ValueError, "three-element"):
            parse_grid(
                {"shape": [5, 6], "type": "cartesian", "spacing": [1, 1, 1]}
            )
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_grid(
                {"shape": [5, 0, 7], "type": "cartesian",
                 "spacing": [1, 1, 1]}
            )
        with self.assertRaisesRegex(ValueError, "invalid value"):
            parse_grid({"shape": [5, 6, 7], "type": "unstructured"})
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_grid(
                {"shape": [5, 6, 7], "type": "cartesian",
                 "spacing": [1, 1, 1], "directory": "d"}
            )
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_grid(
                {"shape": [5, 6, 7], "type": "import", "directory": "d",
                 "origin": [0, 0, 0]}
            )
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_grid(
                {"shape": [5, 6, 7], "type": "cartesian",
                 "spacing": [1, -1, 1]}
            )
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_grid({"shape": [5, 6, 7], "type": "import"})

    def test_metric_import(self):
        m = parse_metric({"type": "import", "directory": "mdir"})
        self.assertEqual(m.type, "import")
        self.assertEqual(m.directory, "mdir")
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_metric({"type": "calculate", "directory": "mdir"})
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_metric({"type": "import"})
        with self.assertRaisesRegex(ValueError, "invalid value"):
            parse_metric({"type": "other"})

    def test_time_validation(self):
        t = parse_time({"duration": 0.05, "check_stability": True})
        self.assertIsNone(t.dt)
        self.assertIsNone(t.steps)
        self.assertAlmostEqual(t.duration, 0.05, places=7)
        t2 = parse_time({"dt": 0.01, "duration": 0.05})
        self.assertEqual(t2.steps, 5)
        self.assertAlmostEqual(t2.duration, 0.05, places=7)
        with self.assertRaisesRegex(ValueError, "check_stability"):
            parse_time({"duration": 0.05, "check_stability": False})
        with self.assertRaisesRegex(ValueError, "cannot be specified"):
            parse_time({"steps": 5, "duration": 0.05})
        with self.assertRaisesRegex(ValueError, "only one of steps"):
            parse_time({"dt": 0.01, "steps": 5, "duration": 0.05})
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_time({"dt": -0.01, "steps": 5})
        with self.assertRaisesRegex(ValueError, "must be >= 0"):
            parse_time({"dt": 0.01, "steps": -1})
        with self.assertRaisesRegex(ValueError, "at least one time step"):
            parse_time({"dt": 0.01, "duration": 0.001})

    def test_boundaries(self):
        b = parse_boundaries({
            "x_left": {"type": "none"},
            "x_right": {"type": "none"},
        })
        self.assertEqual(b.x_left.type, "none")
        self.assertEqual(b.x_right.type, "none")
        self.assertEqual(b.y_front.type, "none")
        self.assertEqual(b.z_top.type, "none")

        with self.assertRaisesRegex(ValueError, "only supported"):
            parse_boundaries({"x_left": {"type": "free"}})
        with self.assertRaisesRegex(ValueError, "invalid value"):
            parse_boundaries({"z_top": {"type": "magic"}})
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            parse_boundaries({"z_top": {"type": "free", "alpha_max": 1.0}})
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_boundaries({
                "x_left": {"type": "cfspml", "number_of_layers": 2,
                           "alpha_max": 3.0, "beta_max": 2.0}
            })
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_boundaries({"x_left": {"type": "ablexp",
                                         "number_of_layers": 0,
                                         "ref_vel": 5000.0}})
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            parse_boundaries({"z_top": {"type": "none", "extra": 1}})
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            parse_boundaries({"w_left": {"type": "none"}})

    def test_medium_variants(self):
        m = parse_medium({
            "type": "elastic_vti",
            "input": "layer",
            "layer_file": "model.md3lay",
            "equivalent_method": "har",
        })
        self.assertEqual(m.kind, 3)
        self.assertEqual(m.layer_file, "model.md3lay")
        self.assertEqual(m.equivalent_method, "har")

        m2 = parse_medium({
            "type": "acoustic_iso",
            "input": "grid",
            "grid_file": "model.md3grd",
        })
        self.assertEqual(m2.equivalent_method, "loc")

        m3 = parse_medium({
            "type": "elastic_aniso",
            "input": "import",
            "directory": "media",
        })
        self.assertEqual(m3.kind, 4)
        self.assertEqual(m3.directory, "media")

        vis = parse_medium({
            "type": "viscoelastic_iso",
            "input": "code",
            "viscoelastic": {
                "type": "gmb",
                "Qs_freq": 1.0,
                "number_of_maxwell": 3,
                "reference_frequency": 1.0,
                "min_frequency": 0.1,
                "max_frequency": 10.0,
            },
        })
        self.assertEqual(vis.viscoelastic.kind, 2)
        self.assertEqual(vis.viscoelastic.number_of_maxwell, 3)

        vis2 = parse_medium({
            "type": "viscoelastic_iso",
            "input": "code",
            "viscoelastic": {"type": "graves", "Qs_freq": 2.0},
        })
        self.assertEqual(vis2.viscoelastic.kind, 1)
        self.assertEqual(vis2.viscoelastic.Qs_freq, 2.0)

        with self.assertRaisesRegex(ValueError, "required for viscoelastic_iso"):
            parse_medium({"type": "viscoelastic_iso", "input": "code"})
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_medium({
                "type": "elastic_iso",
                "input": "code",
                "viscoelastic": {"type": "graves", "Qs_freq": 2.0},
            })
        with self.assertRaisesRegex(ValueError, "has been removed"):
            parse_medium({
                "type": "elastic_iso",
                "input": "grid",
                "grid_file": "x",
                "equivalent_method": "tti",
            })
        with self.assertRaisesRegex(ValueError, "invalid value"):
            parse_medium({
                "type": "elastic_iso",
                "input": "grid",
                "grid_file": "x",
                "equivalent_method": "unknown",
            })
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_medium({"type": "elastic_iso", "input": "layer"})
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_medium({
                "type": "elastic_iso",
                "input": "layer",
                "layer_file": "x",
                "directory": "d",
            })
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_medium({
                "type": "elastic_iso",
                "input": "layer",
                "layer_file": "x",
                "grid_file": "y",
            })
        with self.assertRaisesRegex(ValueError, "only valid"):
            parse_medium({
                "type": "elastic_iso",
                "input": "code",
                "directory": "d",
            })
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_medium({
                "type": "viscoelastic_iso",
                "input": "code",
                "viscoelastic": {"type": "gmb", "Qs_freq": 1.0},
            })
        with self.assertRaisesRegex(ValueError, "must be <= max_frequency"):
            parse_medium({
                "type": "viscoelastic_iso",
                "input": "code",
                "viscoelastic": {
                    "type": "gmb",
                    "Qs_freq": 1.0,
                    "number_of_maxwell": 2,
                    "reference_frequency": 1.0,
                    "min_frequency": 5.0,
                    "max_frequency": 1.0,
                },
            })

    def test_anisotropic_requires_explicit_dt(self):
        raw = base_config()
        raw["time"] = {"duration": 1.0, "check_stability": True}
        raw["medium"] = {"type": "elastic_aniso", "input": "code"}
        with self.assertRaisesRegex(ValueError, "explicit time.dt"):
            parse_config(raw)

    def test_receiver_lines_and_snapshots(self):
        self.assertEqual(parse_receiver_lines(None), [])
        self.assertEqual(parse_snapshots(None), [])
        with self.assertRaisesRegex(ValueError, "expected a list"):
            parse_receiver_lines({"name": "x"})
        with self.assertRaisesRegex(ValueError, "three-element"):
            parse_receiver_lines([
                {"name": "l", "start": [1, 2], "increment": [1, 0, 0],
                 "count": 1}
            ])
        with self.assertRaisesRegex(ValueError, "indices must be >= 0"):
            parse_receiver_lines([
                {"name": "l", "start": [1, -2, 0], "increment": [1, 0, 0],
                 "count": 1}
            ])
        with self.assertRaisesRegex(ValueError, "must be >= 0"):
            parse_receiver_lines([
                {"name": "l", "start": [0, 0, 0], "increment": [1, 0, 0],
                 "count": -1}
            ])
        with self.assertRaisesRegex(ValueError, "unsupported field"):
            parse_receiver_lines([
                {"name": "l", "start": [0, 0, 0], "increment": [1, 0, 0],
                 "count": 1, "extra": 2}
            ])
        snap = {
            "name": "s", "start": [0, 0, 0], "count": [1, 1, 1],
            "increment": [1, 1, 1], "save_stress": True,
        }
        parsed = parse_snapshots([snap])
        self.assertTrue(parsed[0].save_stress)
        self.assertFalse(parsed[0].save_velocity)
        bad = copy.deepcopy(snap)
        bad["increment"] = [1, 1, 0]
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_snapshots([bad])
        bad = copy.deepcopy(snap)
        bad["save_stress"] = False
        with self.assertRaisesRegex(ValueError, "at least one"):
            parse_snapshots([bad])
        bad = copy.deepcopy(snap)
        bad["start"] = [0, 0, -1]
        with self.assertRaisesRegex(ValueError, "indices must be >= 0"):
            parse_snapshots([bad])
        bad = copy.deepcopy(snap)
        bad["count"] = [1, -1, 1]
        with self.assertRaisesRegex(ValueError, "elements must be >= 0"):
            parse_snapshots([bad])
        bad = copy.deepcopy(snap)
        bad["time_increment"] = 0
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_snapshots([bad])

    def test_parallel_and_output(self):
        p = parse_parallel({"process_grid": [2, 3, 1]})
        self.assertEqual(p.process_grid, (2, 3, 1))
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_parallel({})
        with self.assertRaisesRegex(ValueError, "three-element"):
            parse_parallel({"process_grid": [1, 1]})
        with self.assertRaisesRegex(ValueError, "must be > 0"):
            parse_parallel({"process_grid": [1, 0, 1]})

        o = parse_output({
            "directory": "out", "grid_directory": "gdir",
            "medium_directory": "mdir", "export_grid": False,
            "export_metric": False, "export_medium": False,
            "chunk_steps": 4,
        })
        self.assertEqual(o.grid_directory, "gdir")
        self.assertEqual(o.medium_directory, "mdir")
        self.assertFalse(o.export_grid)
        self.assertEqual(o.chunk_steps, 4)
        with self.assertRaisesRegex(ValueError, "must be >= 1"):
            parse_output({"directory": "out", "chunk_steps": 0})
        with self.assertRaisesRegex(ValueError, "required field"):
            parse_output({})

    def test_unknown_keys_warn(self):
        raw = base_config()
        raw["extra"] = 1
        raw["grid"]["extra_grid"] = 2
        raw["medium"]["extra_medium"] = 4
        raw["output"]["extra_output"] = 5
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            parse_config(raw)
        messages = " ".join(str(w.message) for w in caught)
        self.assertIn("config.extra", messages)
        self.assertIn("config.grid.extra_grid", messages)
        self.assertIn("config.medium.extra_medium", messages)
        self.assertIn("config.output.extra_output", messages)

    def test_load_config_file_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(base_config(), f)
            cfg = load_config(path)
            self.assertEqual(cfg.grid.shape, (12, 10, 9))

            missing = os.path.join(tmp, "missing.json")
            with self.assertRaisesRegex(FileNotFoundError, "not found"):
                load_config(missing)

            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w", encoding="utf-8") as f:
                f.write("{not json")
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_config(bad)

            arr = os.path.join(tmp, "array.json")
            with open(arr, "w", encoding="utf-8") as f:
                f.write("[]")
            with self.assertRaisesRegex(ValueError, "JSON object"):
                load_config(arr)

    def test_missing_sections(self):
        raw = base_config()
        del raw["grid"]
        with self.assertRaisesRegex(ValueError, "required section"):
            parse_config(raw)
        with self.assertRaisesRegex(ValueError, "expected a JSON object"):
            parse_config([])


if __name__ == "__main__":
    unittest.main()
