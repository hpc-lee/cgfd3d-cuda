"""MPI halo-exchange corner test launched under mpirun."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import unittest

import torch

from cgfd3d.parallel import mpi_launched


def _have_mpi4py() -> bool:
    try:
        import mpi4py  # noqa: F401
    except Exception:
        return False
    return True


CUDA = torch.cuda.is_available()


@unittest.skipUnless(CUDA, "CUDA required")
@unittest.skipUnless(_have_mpi4py(), "mpi4py required")
@unittest.skipUnless(shutil.which("mpirun"), "mpirun required")
@unittest.skipIf(mpi_launched(), "already running under an MPI launcher")
class TestMpiHaloCorner(unittest.TestCase):
    def _run_worker(self, ranks: int, process_grid):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        worker = os.path.join(root, "tests", "mpi_halo_worker.py")
        env = os.environ.copy()
        old_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            root + (os.pathsep + old_path if old_path else "")
        )
        cmd = [shutil.which("mpirun")]
        if os.geteuid() == 0:
            cmd.append("--allow-run-as-root")
        cmd += ["-np", str(ranks), sys.executable, worker]
        cmd += ["12", "12", "12"] + [str(v) for v in process_grid]
        proc = subprocess.run(
            cmd, cwd=root, env=env, capture_output=True, text=True,
            timeout=180, check=False,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"mpirun failed\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
        )
        self.assertIn(f"halo-ok ranks={ranks}", proc.stdout)

    def test_halo_faces_edges_and_corners(self):
        devices = torch.cuda.device_count()
        if devices >= 4:
            cases = [(4, (2, 2, 1)), (8, (2, 2, 2))]
        elif devices >= 2:
            cases = [(2, (2, 1, 1)), (4, (2, 2, 1))]
        else:
            cases = [(2, (2, 1, 1))]
        for ranks, grid in cases:
            with self.subTest(ranks=ranks, process_grid=grid):
                self._run_worker(ranks, grid)


if __name__ == "__main__":
    unittest.main()
