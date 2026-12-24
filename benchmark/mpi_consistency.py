#!/usr/bin/env python3
"""Verify 4-process MPI output consistency against the serial b01 run."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.common import (
    abspath,
    display_path,
    load_json,
    prepare_case,
    run_ours,
    write_json,
)

CONFIG = "benchmark/cases/b01/config.json"


def _compare_nc(path_a: str, path_b: str, skip=("station_name",)):
    result = {"equal": True, "max_abs": 0.0, "variables": {},
              "missing_a": [], "missing_b": []}
    with Dataset(path_a, "r") as da, Dataset(path_b, "r") as db:
        da.set_auto_mask(False)
        db.set_auto_mask(False)
        va = set(da.variables)
        vb = set(db.variables)
        result["missing_a"] = sorted(vb - va)
        result["missing_b"] = sorted(va - vb)
        if result["missing_a"] or result["missing_b"]:
            result["equal"] = False
        for name in sorted(va & vb):
            if name in skip:
                continue
            a = np.asarray(da.variables[name][:])
            b = np.asarray(db.variables[name][:])
            if a.shape != b.shape:
                result["variables"][name] = {"equal": False,
                                             "reason": "shape"}
                result["equal"] = False
                continue
            if a.dtype.kind in ("S", "U", "O"):
                eq = bool(np.array_equal(a, b))
                max_abs = 0.0
            else:
                diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
                max_abs = float(diff.max()) if diff.size else 0.0
                eq = bool(np.array_equal(a, b))
            result["variables"][name] = {"equal": eq,
                                         "max_abs": max_abs}
            result["max_abs"] = max(result["max_abs"], max_abs)
            result["equal"] = result["equal"] and eq
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-list", default="0,1,2,3")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    prepare_case(str(REPO_ROOT / "benchmark" / "cases" / "b01"))
    raw = load_json(abspath(CONFIG))
    event = load_json(abspath(raw["source"]["file"]))["event"]
    serial_out = raw["output"]["directory"]
    serial = run_ours(CONFIG, serial_out, gpu_index=int(
        args.gpu_list.split(",")[0]
    ), timeout=args.timeout)
    mpi_cfg = json.loads(json.dumps(raw))
    mpi_cfg["parallel"]["process_grid"] = [2, 2, 1]
    mpi_cfg["output"]["directory"] = "benchmark/output/run/b01_mpi/ours"
    mpi_cfg["output"]["export_grid"] = False
    mpi_cfg["output"]["export_metric"] = False
    mpi_cfg["output"]["export_medium"] = False
    mpi_out = abspath(mpi_cfg["output"]["directory"])
    if os.path.isdir(mpi_out):
        shutil.rmtree(mpi_out)
    os.makedirs(os.path.dirname(mpi_out), exist_ok=True)
    mpi_cfg_path = os.path.join(
        os.path.dirname(mpi_out), "config_mpi.json"
    )
    write_json(mpi_cfg_path, mpi_cfg)
    mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
    if not mpirun:
        raise RuntimeError("mpirun/mpiexec not found")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get(
        "PYTHONPATH", ""
    )
    env["CUDA_VISIBLE_DEVICES"] = args.gpu_list
    cmd = [mpirun]
    if os.geteuid() == 0:
        cmd.append("--allow-run-as-root")
    cmd += ["-np", "4", sys.executable, "-m", "cgfd3d", mpi_cfg_path,
            "--verbose", "1"]
    import time
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=args.timeout, check=False,
    )
    wall = time.perf_counter() - t0
    log_path = os.path.join(os.path.dirname(mpi_out), "mpi_run.log")
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"MPI run failed:\n{proc.stdout}\n{proc.stderr}"
        )
    files = [
        f"{raw['snapshots'][0]['name']}.nc",
        f"{event}.stations.nc",
        f"{event}.{raw['receiver_lines'][0]['name']}.nc",
        "PG_V_A_D_px0_py0_pz0.nc",
    ]
    comparison = {}
    ok = True
    for name in files:
        res = _compare_nc(
            os.path.join(abspath(serial_out), name),
            os.path.join(mpi_out, name),
        )
        comparison[name] = res
        ok = ok and res["equal"]
    report = {
        "case": "b01",
        "process_grid": [2, 2, 1],
        "ranks": 4,
        "bitwise_equal": ok,
        "serial": serial,
        "mpi_wall": wall,
        "mpi_log": display_path(log_path),
        "comparison": comparison,
    }
    report_path = str(
        REPO_ROOT / "benchmark" / "output" / "reports"
        / "b01_mpi_consistency.json"
    )
    write_json(report_path, report)
    print(
        f"MPI 2x2x1 vs serial: bitwise_equal={ok} "
        f"max_abs={max(v['max_abs'] for v in comparison.values()):.3e} "
        f"mpi_wall={wall:.3f}s"
    )
    print(f"report: {os.path.relpath(report_path, REPO_ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
