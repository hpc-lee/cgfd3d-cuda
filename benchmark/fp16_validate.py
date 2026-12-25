#!/usr/bin/env python3
"""Validate FP16 low-memory accuracy on benchmark cases b01-b06.

Each case/variant is run twice (FP32 and CGFD3D_LOWMEM=fp16).  Strong
traces are traces whose peak exceeds 10% of the maximum trace peak for the
same case and component category (velocity, stress, strain, memory).  The
acceptance limits are relative L2 error <= 1% for velocity and <= 3% for
stress and strain.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("b01", "default", "benchmark/cases/b01/config.json"),
    ("b02", "default", "benchmark/cases/b02/config.json"),
    ("b03", "default", "benchmark/cases/b03/config.json"),
    ("b04", "default", "benchmark/cases/b04/config.json"),
    ("b05", "loc", "benchmark/cases/b05/config.json"),
    ("b05", "har", "benchmark/cases/b05/config_har.json"),
    ("b05", "ari", "benchmark/cases/b05/config_ari.json"),
    ("b06", "acoustic", "benchmark/cases/b06/config_acoustic.json"),
    ("b06", "vti", "benchmark/cases/b06/config_vti.json"),
    ("b06", "aniso", "benchmark/cases/b06/config_aniso.json"),
    ("b06", "gmb", "benchmark/cases/b06/config_gmb.json"),
    ("b06", "graves", "benchmark/cases/b06/config_graves.json"),
]
SKIP_VARS = {"time", "station_name", "station", "seq", "x", "y", "z"}


def _category(name: str) -> str:
    if name.startswith("V"):
        return "velocity"
    if name.startswith("T"):
        return "stress"
    if name.startswith("E"):
        return "strain"
    if name.startswith("J"):
        return "memory"
    return "other"


def _run_case(case, variant, cfg_rel, work_dir, mode, gpu):
    raw = json.loads((REPO_ROOT / cfg_rel).read_text())
    outdir = work_dir / mode / case / variant
    raw["output"]["directory"] = str(outdir)
    raw["output"]["export_grid"] = False
    raw["output"]["export_metric"] = False
    raw["output"]["export_medium"] = False
    cfg = work_dir / f"{case}_{variant}_{mode}.json"
    cfg.write_text(json.dumps(raw, indent=2) + "\n")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["CUBENCH_GPU_INDEX"] = str(gpu)
    if mode == "fp16":
        env["CGFD3D_LOWMEM"] = "fp16"
    else:
        env.pop("CGFD3D_LOWMEM", None)
    proc = subprocess.run(
        [sys.executable, "-m", "cgfd3d", str(cfg), "--verbose", "0"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{case}/{variant} {mode} failed:\n{proc.stdout[-2000:]}\n"
            f"{proc.stderr[-2000:]}"
        )
    return outdir


def _compare_file(ref_path: Path, got_path: Path, label: str):
    rows = []
    with Dataset(ref_path) as dr, Dataset(got_path) as df:
        dr.set_auto_mask(False)
        df.set_auto_mask(False)
        for name in dr.variables:
            if name in SKIP_VARS:
                continue
            ref = np.asarray(dr.variables[name][:], dtype=np.float64)
            got = np.asarray(df.variables[name][:], dtype=np.float64)
            if not np.isfinite(got).all():
                raise RuntimeError(f"non-finite output: {label}/{name}")
            if ref.ndim == 1:
                ref = ref[:, None]
                got = got[:, None]
            cls = _category(name)
            for tr in range(ref.shape[1]):
                r = ref[:, tr]
                d = got[:, tr] - r
                peak = float(np.max(np.abs(r)))
                if peak <= 0.0:
                    continue
                rel = float(np.linalg.norm(d) / np.linalg.norm(r))
                rows.append({
                    "case": label.split("/")[0],
                    "category": cls, "peak": peak, "rel": rel,
                })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--work-dir", default="",
                        help="directory for temporary outputs")
    parser.add_argument("--keep", action="store_true",
                        help="keep generated outputs")
    args = parser.parse_args(argv)
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="cgfd3d_fp16_"))
    try:
        rows = []
        for case, variant, cfg in CASES:
            ref = _run_case(case, variant, cfg, work_dir, "fp32", args.gpu)
            got = _run_case(case, variant, cfg, work_dir, "fp16", args.gpu)
            for path in sorted(ref.glob("*.nc")):
                name = path.name
                if not (".stations." in name or ".line" in name):
                    continue
                rows += _compare_file(
                    path, got / name, f"{case}/{variant}/{name}"
                )
            print(f"{case}/{variant}: compared")
        groups = {}
        for row in rows:
            groups.setdefault((row["case"], row["category"]), []).append(row)
        maxima = {}
        for cls in ("velocity", "stress", "strain", "memory"):
            vals = []
            for (case, cat), grp in groups.items():
                if cat != cls:
                    continue
                peak_max = max(r["peak"] for r in grp)
                strong = [
                    r["rel"] for r in grp if r["peak"] >= 0.1 * peak_max
                ]
                if strong:
                    vals.append((max(strong), case))
            if vals:
                worst, case = max(vals)
                maxima[cls] = (worst, case)
                print(f"strong-trace max {cls}: {worst:.4%} ({case})")
        ok = True
        limits = {"velocity": 0.01, "stress": 0.03, "strain": 0.03}
        for cls, limit in limits.items():
            if cls in maxima and maxima[cls][0] > limit:
                print(f"FAIL: {cls} error exceeds {limit:.0%}")
                ok = False
        print("RESULT:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        if not args.keep and not args.work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
