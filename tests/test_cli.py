import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from cgfd3d.__main__ import main


def valid_config():
    return {
        "grid": {
            "shape": [6, 5, 4],
            "type": "cartesian",
            "origin": [0.0, 0.0, -300.0],
            "spacing": [10.0, 10.0, 10.0],
        },
        "metric": {"type": "calculate"},
        "time": {"dt": 0.001, "steps": 5},
        "boundaries": {"z_top": {"type": "free"}},
        "medium": {"type": "elastic_iso", "input": "code"},
        "source": {"file": "source.json"},
        "output": {"directory": "out"},
        "parallel": {"process_grid": [1, 1, 1]},
    }


class TestCli(unittest.TestCase):
    def test_valid_config_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(valid_config(), f)
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main([path, "--verbose", "2"])
            self.assertEqual(code, 0)
            self.assertIn("configuration valid", out.getvalue())
            self.assertIn("grid=6x5x4", out.getvalue())
            self.assertEqual(err.getvalue(), "")

    def test_invalid_config_returns_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("{}")
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main([path])
            self.assertEqual(code, 1)
            self.assertIn("cgfd3d: error:", err.getvalue())
            self.assertIn("required section", err.getvalue())

    def test_missing_config_argument(self):
        err = io.StringIO()
        with redirect_stderr(err):
            with self.assertRaises(SystemExit) as ctx:
                main([])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("required", err.getvalue())

    def test_module_entry_point(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(valid_config(), f)
            proc = subprocess.run(
                [sys.executable, "-m", "cgfd3d", path, "--verbose", "1"],
                cwd=root, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("configuration valid", proc.stdout)


if __name__ == "__main__":
    unittest.main()
