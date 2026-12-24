"""Shared benchmark helpers: reference generation, running, and comparison."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from netCDF4 import Dataset

from preprocess.prep_source.source_io import write_src_from_json

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TARGET_REL = 5.0e-5
LIMIT_REL = 1.0e-4
DEFAULT_ORIG_BIN = os.environ.get("CGFD3D_ORIG_BIN", "")
DEFAULT_GRAVES_BIN = os.environ.get("CGFD3D_GRAVES_BIN", "")


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str, data: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")


def abspath(path: str) -> str:
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(str(REPO_ROOT / path))


def display_path(path: str) -> str:
    """Return a repository-relative path (or basename) for saved reports."""
    abs_path = os.path.abspath(path)
    rel = os.path.relpath(abs_path, str(REPO_ROOT))
    if rel == ".." or rel.startswith(".." + os.sep):
        return os.path.basename(os.path.normpath(path))
    return rel.replace(os.sep, "/")


def binary_label(path: str) -> str:
    """Return a host-independent label for a solver binary."""
    norm = os.path.normpath(path)
    parent = os.path.basename(os.path.dirname(norm))
    name = os.path.basename(norm)
    return f"{parent}/{name}" if parent else name


def prepare_case(case_dir: str, verbose: bool = True) -> None:
    script = os.path.join(case_dir, "prepare.py")
    if not os.path.exists(script):
        return
    proc = subprocess.run(
        [sys.executable, script], cwd=str(REPO_ROOT),
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"prepare failed for {case_dir}:\n{proc.stdout}\n{proc.stderr}"
        )
    if verbose and proc.stdout.strip():
        print(proc.stdout.strip())


def _gpu_peak_used(gpu_index: int) -> int:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi", "--query-gpu=memory.used",
                "--format=csv,noheader,nounits", "-i", str(gpu_index),
            ],
            text=True, stderr=subprocess.DEVNULL,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def _run_monitored(cmd, cwd, env, timeout=None):
    """Run a command, returning ``(returncode, wall_seconds, peak_gpu_mib, output)``."""
    gpu = int(env.get("CUBENCH_GPU_INDEX", "0"))
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    peak = 0
    while proc.poll() is None:
        peak = max(peak, _gpu_peak_used(gpu))
        if timeout is not None and time.perf_counter() - t0 > timeout:
            proc.kill()
            out, _ = proc.communicate()
            raise RuntimeError(f"timeout after {timeout}s: {' '.join(cmd)}\n{out}")
        time.sleep(0.05)
    out, _ = proc.communicate()
    wall = time.perf_counter() - t0
    return proc.returncode, wall, peak, out


def _parse_our_timing(log_text: str) -> Dict[str, Optional[float]]:
    m = re.search(
        r"timing:\s*preprocess=([0-9.]+)s,\s*solve=([0-9.]+)s,\s*"
        r"total=([0-9.]+)s", log_text
    )
    if not m:
        return {"preprocess": None, "solve": None, "total": None}
    return {
        "preprocess": float(m.group(1)),
        "solve": float(m.group(2)),
        "total": float(m.group(3)),
    }


def run_ours(config_path: str, output_dir: str, gpu_index: int = 0,
             timeout: float | None = None, verbose: bool = False):
    out_abs = abspath(output_dir)
    if os.path.isdir(out_abs):
        shutil.rmtree(out_abs)
    log_dir = os.path.dirname(out_abs)
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["CUBENCH_GPU_INDEX"] = str(gpu_index)
    if str(REPO_ROOT) not in env.get("PYTHONPATH", "").split(os.pathsep):
        env["PYTHONPATH"] = (
            str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        )
    rc, wall, peak, out = _run_monitored(
        [sys.executable, "-m", "cgfd3d", abspath(config_path), "--verbose", "1"],
        cwd=str(REPO_ROOT), env=env, timeout=timeout,
    )
    log_path = os.path.join(log_dir, "ours_run.log")
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(out)
    if verbose:
        print(out)
    timing = _parse_our_timing(out)
    result = {
        "wall": wall,
        "gpu_peak_mib": peak,
        "timing": timing,
        "log": display_path(log_path),
        "returncode": rc,
    }
    if rc != 0 or not os.path.isdir(out_abs) or "timing:" not in out:
        raise RuntimeError(f"our solver failed for {config_path}:\n{out[-3000:]}")
    return result


def _write_station_list(station_json: str, path: str) -> None:
    raw = load_json(station_json)
    coord_flag = 1 if raw.get("coordinate_type", "physical") == "physical" else 0
    stations = raw["stations"]
    lines = [str(len(stations))]
    for st in stations:
        lines.append(
            f"{st['name']} {coord_flag} {int(st.get('is_depth', 0))} "
            f"{float(st['x']):.10g} {float(st['y']):.10g} "
            f"{float(st['z']):.10g}"
        )
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_original_config(config_path: str, work_dir: str,
                          gpu_id_start: int = 0) -> Tuple[str, str, str]:
    """Write and return ``(orig_config_path, source_src, orig_output_dir)``."""
    raw = load_json(config_path)
    work_dir = abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)
    orig_out = os.path.join(work_dir, "out")
    os.makedirs(orig_out, exist_ok=True)
    source_json = abspath(raw["source"]["file"])
    source_src = os.path.join(work_dir, "source.src")
    write_src_from_json(source_json, source_src)
    station_list = ""
    if raw.get("stations", {}).get("file"):
        station_list = os.path.join(work_dir, "station.list")
        _write_station_list(abspath(raw["stations"]["file"]), station_list)

    grid = raw["grid"]
    shape = grid["shape"]
    orig: Dict[str, Any] = {
        "number_of_total_grid_points_x": int(shape[0]),
        "number_of_total_grid_points_y": int(shape[1]),
        "number_of_total_grid_points_z": int(shape[2]),
        "number_of_mpiprocs_x": 1,
        "number_of_mpiprocs_y": 1,
        "size_of_time_step": float(raw["time"].get("dt", -1.0)),
        "number_of_time_steps": int(raw["time"].get("steps", -1)),
        "check_stability": int(bool(raw["time"].get("check_stability", False))),
        "is_export_grid": 0,
        "is_export_metric": 0,
        "is_export_media": 0,
        "grid_export_dir": orig_out,
        "output_dir": orig_out,
        "media_export_dir": orig_out,
    }
    if grid["type"] == "cartesian":
        orig["grid_generation_method"] = {
            "cartesian": {
                "origin": [float(v) for v in grid.get("origin", [0, 0, 0])],
                "inteval": [float(v) for v in grid["spacing"]],
            }
        }
    else:
        orig["grid_generation_method"] = {
            "import": abspath(grid["directory"])
        }
    if raw.get("metric", {}).get("type", "calculate") == "calculate":
        orig["metric_calculation_method"] = {"calculate": 1}
    else:
        orig["metric_calculation_method"] = {
            "import": abspath(raw["metric"]["directory"])
        }

    bmap = {
        "cfspml": lambda side: {"cfspml": {
            "number_of_layers": int(side["number_of_layers"]),
            "alpha_max": float(side["alpha_max"]),
            "beta_max": float(side["beta_max"]),
            "ref_vel": float(side["ref_vel"]),
        }},
        "ablexp": lambda side: {"ablexp": {
            "number_of_layers": int(side["number_of_layers"]),
            "ref_vel": float(side["ref_vel"]),
        }},
        "free": lambda side: {"free": "timg"},
    }
    for side_name in (
        "x_left", "x_right", "y_front", "y_back", "z_bottom", "z_top"
    ):
        side = raw.get("boundaries", {}).get(side_name)
        if not side or side.get("type", "none") == "none":
            continue
        orig[f"boundary_{side_name}"] = bmap[side["type"]](side)

    medium = raw["medium"]
    mtype_map = {
        "acoustic_iso": "acoustic_iso",
        "elastic_iso": "elastic_iso",
        "elastic_vti": "elastic_vti",
        "elastic_aniso": "elastic_aniso",
        "viscoelastic_iso": "viscoelastic_iso",
    }
    input_map = {
        "code": "code",
        "import": "import",
        "layer": "infile_layer",
        "grid": "infile_grid",
    }
    om = {
        "type": mtype_map[medium["type"]],
        "input_way": input_map[medium["input"]],
    }
    if medium["input"] == "import":
        om["import"] = abspath(medium["directory"])
    elif medium["input"] == "layer":
        om["infile_layer"] = abspath(medium["layer_file"])
        om["equivalent_medium_method"] = medium.get(
            "equivalent_method", "loc"
        )
    elif medium["input"] == "grid":
        om["infile_grid"] = abspath(medium["grid_file"])
        om["equivalent_medium_method"] = medium.get(
            "equivalent_method", "loc"
        )
    orig["medium"] = om
    if medium["type"] == "viscoelastic_iso":
        vc = medium["viscoelastic"]
        if vc["type"] == "gmb":
            orig["visco_config"] = {
                "visco_type": "gmb",
                "Qs_freq": float(vc["Qs_freq"]),
                "number_of_maxwell": int(vc["number_of_maxwell"]),
                "refer_freq": float(vc["reference_frequency"]),
                "min_freq": float(vc["min_frequency"]),
                "max_freq": float(vc["max_frequency"]),
            }
        else:
            orig["visco_config"] = {
                "visco_type": "graves_Qs",
                "Qs_freq": float(vc["Qs_freq"]),
                "number_of_maxwell": 0,
            }

    orig["in_source_file"] = source_src
    orig["is_export_source"] = 0
    orig["source_export_dir"] = orig_out
    if station_list:
        orig["in_station_file"] = station_list
    lines = []
    for line in raw.get("receiver_lines", []) or []:
        lines.append({
            "name": line["name"],
            "grid_index_start": list(line["start"]),
            "grid_index_incre": list(line["increment"]),
            "grid_index_count": int(line["count"]),
        })
    if lines:
        orig["receiver_line"] = lines
    snaps = []
    for snap in raw.get("snapshots", []) or []:
        snaps.append({
            "name": snap["name"],
            "grid_index_start": list(snap["start"]),
            "grid_index_count": list(snap["count"]),
            "grid_index_incre": list(snap["increment"]),
            "time_index_start": int(snap.get("time_start", 0)) + 1,
            "time_index_incre": int(snap.get("time_increment", 1)),
            "save_velocity": int(bool(snap.get("save_velocity", False))),
            "save_stress": int(bool(snap.get("save_stress", False))),
            "save_strain": int(bool(snap.get("save_strain", False))),
        })
    if snaps:
        orig["snapshot"] = snaps
    orig["check_nan_every_nummber_of_steps"] = 0
    orig["output_all"] = 0
    orig_path = os.path.join(work_dir, "orig_config.json")
    write_json(orig_path, orig)
    return orig_path, source_src, orig_out


def run_original(config_path: str, work_dir: str, bin_path: str,
                 gpu_index: int = 0, timeout: float | None = None,
                 verbose: bool = False, gpu_id_start: int = 0):
    orig_cfg, _, orig_out = build_original_config(config_path, work_dir)
    if os.path.isdir(orig_out):
        shutil.rmtree(orig_out)
    os.makedirs(orig_out, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    env["CUBENCH_GPU_INDEX"] = str(gpu_index)
    rc, wall, peak, out = _run_monitored(
        [bin_path, orig_cfg, str(gpu_id_start)],
        cwd=abspath(work_dir), env=env, timeout=timeout,
    )
    log_path = os.path.join(abspath(work_dir), "orig_run.log")
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(out)
    if verbose:
        print(out)
    if rc != 0 or "Simulation fail" in out or not os.listdir(orig_out):
        raise RuntimeError(
            f"original solver failed for {config_path}:\n{out[-3000:]}"
        )
    m = re.search(r"Runing Time of time\s*:\s*([0-9.]+)\s*s", out)
    timeloop = float(m.group(1)) if m else None
    return {
        "wall": wall,
        "gpu_peak_mib": peak,
        "timeloop": timeloop,
        "log": log_path,
        "orig_out": orig_out,
        "orig_config": orig_cfg,
        "bin": bin_path,
    }


def copy_reference(orig_out: str, ref_dir: str, meta: Dict[str, Any]) -> None:
    ref_abs = abspath(ref_dir)
    if os.path.isdir(ref_abs):
        shutil.rmtree(ref_abs)
    os.makedirs(ref_abs, exist_ok=True)
    for name in os.listdir(orig_out):
        src = os.path.join(orig_out, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(ref_abs, name))
    write_json(os.path.join(ref_abs, "reference_meta.json"), meta)


def _read_sac_parts(path: str):
    with open(path, "rb") as fh:
        raw = fh.read()
    npts = int(np.frombuffer(raw[79 * 4:80 * 4], dtype=np.int32)[0])
    header = raw[:158 * 4]
    data = np.frombuffer(
        raw[158 * 4:158 * 4 + npts * 4], dtype=np.float32
    )
    return header, np.asarray(data, dtype=np.float64)


def _sum_sac_files(paths, out_path: str) -> None:
    present = [p for p in paths if os.path.exists(p)]
    if not present:
        return
    header = None
    total = None
    for path in present:
        h, data = _read_sac_parts(path)
        if header is None:
            header = h
            total = data.copy()
        else:
            if data.shape != total.shape:
                raise ValueError(
                    f"SAC length mismatch combining {paths}: "
                    f"{data.shape} vs {total.shape}"
                )
            total = total + data
    with open(out_path, "wb") as fh:
        fh.write(header)
        fh.write(np.asarray(total, dtype="<f4").tobytes())


def _sum_snapshot_files(paths, out_path: str) -> None:
    present = [p for p in paths if os.path.exists(p)]
    if not present:
        return
    with Dataset(present[0], "r") as first:
        first.set_auto_mask(False)
        dims = [(d, len(first.dimensions[d])) for d in first.dimensions]
        var_names = list(first.variables)
        var_dims = {name: first.variables[name].dimensions
                    for name in var_names}
        attrs = {a: first.getncattr(a) for a in first.ncattrs()}
        first_data = {
            name: first.variables[name][:] for name in var_names
        }
    others = []
    for path in present[1:]:
        with Dataset(path, "r") as ds:
            ds.set_auto_mask(False)
            others.append({
                name: ds.variables[name][:] for name in var_names
            })
    with Dataset(out_path, "w", format="NETCDF3_64BIT_OFFSET") as out:
        for name, length in dims:
            out.createDimension(name, length)
        for key, value in attrs.items():
            out.setncattr(key, value)
        for name in var_names:
            var = out.createVariable(name, "f4", var_dims[name])
            if name == "time":
                var[:] = first_data[name]
                continue
            total = np.asarray(first_data[name], dtype=np.float64)
            for other in others:
                total = total + np.asarray(other[name], dtype=np.float64)
            var[:] = total.astype(np.float32)


def generate_superposed_reference(config_path: str, work_dir: str,
                                  ref_dir: str, bin_path: str,
                                  gpu_index: int = 0,
                                  timeout: float | None = None,
                                  verbose: bool = False):
    """Generate a linear force+moment reference from two original runs.

    The legacy 3-D source reader uses ``else if`` when activating force and
    moment for ``cmp_fi_mij == 3``, so it only activates the force source.
    For a true both-mechanism reference we run the original once with the
    force-only source and once with the moment-only source and sum their
    linear elastic outputs (snapshots, stations and receiver lines).
    """
    raw = load_json(config_path)
    source_json = abspath(raw["source"]["file"])
    source_raw = load_json(source_json)
    base = abspath(work_dir)
    os.makedirs(base, exist_ok=True)
    runs = {}
    for mech in ("force", "moment"):
        split = json.loads(json.dumps(source_raw))
        split["mechanism"] = mech
        src_path = os.path.join(base, f"source_{mech}.json")
        write_json(src_path, split)
        cfg = json.loads(json.dumps(raw))
        cfg["source"]["file"] = src_path
        cfg_path = os.path.join(base, f"config_{mech}.json")
        write_json(cfg_path, cfg)
        sub_work = os.path.join(base, f"orig_{mech}")
        runs[mech] = run_original(
            cfg_path, sub_work, bin_path, gpu_index=gpu_index,
            timeout=timeout, verbose=verbose,
        )
    ref_abs = abspath(ref_dir)
    if os.path.isdir(ref_abs):
        shutil.rmtree(ref_abs)
    os.makedirs(ref_abs, exist_ok=True)
    for snap in raw.get("snapshots", []) or []:
        name = f"{snap['name']}_px0_py0_pz0.nc"
        _sum_snapshot_files(
            [
                os.path.join(runs["force"]["orig_out"], name),
                os.path.join(runs["moment"]["orig_out"], name),
            ],
            os.path.join(ref_abs, name),
        )
    names = set()
    for run in runs.values():
        for name in os.listdir(run["orig_out"]):
            if name.endswith(".sac"):
                names.add(name)
    for name in sorted(names):
        _sum_sac_files(
            [
                os.path.join(runs["force"]["orig_out"], name),
                os.path.join(runs["moment"]["orig_out"], name),
            ],
            os.path.join(ref_abs, name),
        )
    meta = {
        "case": "b04",
        "variant": "default",
        "config": config_path,
        "original_bin": binary_label(bin_path),
        "method": "linear superposition of force-only and moment-only runs",
        "note": (
            "legacy cmp_fi_mij=3 activates force only (else-if); this "
            "reference sums independent force-only and moment-only original "
            "runs for snapshots, stations and receiver lines"
        ),
        "runs": {
            key: {
                "wall_seconds": run["wall"],
                "gpu_peak_mib": run["gpu_peak_mib"],
                "orig_out": display_path(run["orig_out"]),
            }
            for key, run in runs.items()
        },
        "cuda_visible_devices": str(gpu_index),
    }
    write_json(os.path.join(ref_abs, "reference_meta.json"), meta)
    return ref_abs, meta


def _read_sac(path: str) -> np.ndarray:
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 158 * 4:
        raise ValueError(f"short SAC file: {path}")
    npts = int(np.frombuffer(raw[79 * 4:80 * 4], dtype=np.int32)[0])
    data = np.frombuffer(
        raw[158 * 4:158 * 4 + npts * 4], dtype=np.float32
    )
    return np.asarray(data, dtype=np.float64)


def _compare_arrays(ours: np.ndarray, ref: np.ndarray):
    ours = np.asarray(ours, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if ours.shape != ref.shape:
        return None, f"shape mismatch ours={ours.shape} ref={ref.shape}"
    if ours.size == 0:
        return {"max_abs": 0.0, "rel_max": 0.0, "max_ref": 0.0}, None
    diff = np.abs(ours - ref)
    max_abs = float(diff.max())
    max_ref = float(np.abs(ref).max())
    rel = max_abs / max(max_ref, 1e-30)
    return {"max_abs": max_abs, "rel_max": rel, "max_ref": max_ref}, None


def compare_outputs(orig_dir: str, our_dir: str, config_path: str) -> Dict[str, Any]:
    """Compare our NetCDF/SAC-equivalent outputs against original outputs."""
    raw = load_json(config_path)
    event = load_json(abspath(raw["source"]["file"]))["event"]
    report: Dict[str, Any] = {
        "config": str(config_path),
        "components": {},
        "info": {},
        "errors": [],
    }
    comps: Dict[str, Any] = report["components"]
    errors = report["errors"]

    def record(key: str, ours, ref):
        res, err = _compare_arrays(ours, ref)
        if err:
            errors.append(f"{key}: {err}")
            return
        comps[key] = res

    # Snapshots
    for snap in raw.get("snapshots", []) or []:
        name = snap["name"]
        our_file = os.path.join(abspath(our_dir), f"{name}.nc")
        orig_file = os.path.join(
            abspath(orig_dir), f"{name}_px0_py0_pz0.nc"
        )
        if not os.path.exists(our_file):
            errors.append(f"missing our snapshot {our_file}")
            continue
        if not os.path.exists(orig_file):
            errors.append(f"missing reference snapshot {orig_file}")
            continue
        with Dataset(orig_file, "r") as ods, Dataset(our_file, "r") as mds:
            ods.set_auto_mask(False)
            mds.set_auto_mask(False)
            ot = np.asarray(ods.variables["time"][:], dtype=np.float64)
            mt = np.asarray(mds.variables["time"][:], dtype=np.float64)
            if ot.shape != mt.shape or not np.allclose(
                ot, mt, rtol=0.0, atol=1e-6
            ):
                errors.append(
                    f"snapshot {name}: time mismatch ours={mt[:3]} ref={ot[:3]}"
                )
            info = report["info"].setdefault("snapshots", {})
            info[name] = {
                "orig_vars": sorted(ods.variables),
                "our_vars": sorted(mds.variables),
                "frames": int(len(ot)),
            }
            for var in sorted(set(ods.variables) & set(mds.variables)):
                if var == "time":
                    continue
                oa = np.asarray(ods.variables[var][:], dtype=np.float64)
                ma = np.asarray(mds.variables[var][:], dtype=np.float64)
                record(f"snap.{name}.{var}", ma, oa)
            missing_orig = sorted(set(mds.variables) - set(ods.variables))
            missing_our = sorted(set(ods.variables) - set(mds.variables))
            if missing_orig or missing_our:
                report["info"][f"snapshot_{name}_var_diff"] = {
                    "only_ours": missing_orig, "only_orig": missing_our
                }

    # Stations
    station_file = raw.get("stations", {}).get("file")
    if station_file:
        our_file = os.path.join(abspath(our_dir), f"{event}.stations.nc")
        if not os.path.exists(our_file):
            errors.append(f"missing our station file {our_file}")
        else:
            with Dataset(our_file, "r") as mds:
                mds.set_auto_mask(False)
                raw_names = mds.variables["station_name"][:]
                names = [
                    row.tobytes().decode("utf-8").rstrip("\x00 ")
                    for row in raw_names
                ]
                vars_ = [
                    v for v in mds.variables
                    if v not in ("time", "station_name", "x", "y", "z")
                ]
                nsta = len(names)
                info = report["info"].setdefault("stations", {})
                for ist, name in enumerate(names):
                    compared = 0
                    for var in vars_:
                        sac = os.path.join(
                            abspath(orig_dir), f"{name}.{var}.sac"
                        )
                        if not os.path.exists(sac):
                            continue
                        ref = _read_sac(sac)
                        ours = np.asarray(
                            mds.variables[var][:, ist], dtype=np.float64
                        )
                        n = min(len(ref) - 1, len(ours))
                        if n <= 0:
                            errors.append(
                                f"station {name}.{var}: empty time series"
                            )
                            continue
                        record(f"sta.{name}.{var}", ours[:n], ref[1:1 + n])
                        compared += 1
                    info[name] = {"compared_vars": compared, "vars": vars_}
                    if compared == 0:
                        errors.append(
                            f"station {name}: no matching SAC variables found"
                        )

    # Receiver lines
    for line in raw.get("receiver_lines", []) or []:
        lname = line["name"]
        our_file = os.path.join(abspath(our_dir), f"{event}.{lname}.nc")
        if not os.path.exists(our_file):
            errors.append(f"missing our line file {our_file}")
            continue
        with Dataset(our_file, "r") as mds:
            mds.set_auto_mask(False)
            seqs = [int(v) for v in mds.variables["seq"][:]]
            vars_ = [
                v for v in mds.variables
                if v not in ("time", "seq", "x", "y", "z")
            ]
            info = report["info"].setdefault("lines", {})
            l_info = info.setdefault(lname, {"records": len(seqs), "vars": vars_})
            for rec, seq in enumerate(seqs):
                compared = 0
                for var in vars_:
                    sac = os.path.join(
                        abspath(orig_dir), f"{lname}.no{seq}.{var}.sac"
                    )
                    if not os.path.exists(sac):
                        continue
                    ref = _read_sac(sac)
                    ours = np.asarray(
                        mds.variables[var][:, rec], dtype=np.float64
                    )
                    n = min(len(ref) - 1, len(ours))
                    if n <= 0:
                        errors.append(
                            f"line {lname}.{seq}.{var}: empty time series"
                        )
                        continue
                    record(f"line.{lname}.{seq}.{var}", ours[:n], ref[1:1 + n])
                    compared += 1
                if compared == 0:
                    errors.append(
                        f"line {lname} seq {seq}: no matching SAC variables found"
                    )

    # PGVAD is reported separately: the legacy 3-D program runs nt_total =
    # steps + 1 post-step updates, so its surface PGV/PGA/PGD includes one
    # additional advance beyond the configured output steps.  Our PGVAD covers
    # exactly the configured steps; values are recorded for reference only.
    our_pg = os.path.join(
        abspath(our_dir), "PG_V_A_D_px0_py0_pz0.nc"
    )
    orig_pg = os.path.join(
        abspath(orig_dir), "PG_V_A_D_px0_py0_pz0.nc"
    )
    if os.path.exists(our_pg) and os.path.exists(orig_pg):
        pg_components: Dict[str, Any] = {}
        with Dataset(orig_pg, "r") as ods, Dataset(our_pg, "r") as mds:
            ods.set_auto_mask(False)
            mds.set_auto_mask(False)
            def _phys(ds, var):
                arr = np.asarray(ds.variables[var][:], dtype=np.float64)
                counts = list(ds.getncattr("count_index_of_physical_points"))
                gstart = list(ds.getncattr("global_index_of_first_physical_points"))
                ni, nj = int(counts[0]), int(counts[1])
                gi0, gj0 = int(gstart[0]), int(gstart[1])
                return arr[3 + gj0:3 + gj0 + nj, 3 + gi0:3 + gi0 + ni]
            for var in sorted(set(ods.variables) & set(mds.variables)):
                try:
                    oa = _phys(ods, var)
                    ma = _phys(mds, var)
                except Exception as exc:
                    report["info"].setdefault("pgvad", {})[var] = str(exc)
                    continue
                res, err = _compare_arrays(ma, oa)
                if not err:
                    pg_components[var] = res
        report["pgvad_components"] = pg_components
        report["info"]["pgvad_note"] = (
            "reported separately: legacy PGVAD includes one extra post-step "
            "advance (nt_total = steps + 1)"
        )

    # Normalize each component error by the largest reference value of the
    # same physical variable in this case.  This avoids inflating relative
    # errors for traces/components that are near zero by symmetry, while the
    # per-trace relative error is still reported in rel_trace.
    global_scale: Dict[str, float] = {}
    for key, val in comps.items():
        var = key.rsplit(".", 1)[-1]
        global_scale[var] = max(global_scale.get(var, 0.0), val["max_ref"])
    for key, val in comps.items():
        var = key.rsplit(".", 1)[-1]
        val["rel_trace"] = val["rel_max"]
        val["rel_max"] = val["max_abs"] / max(global_scale[var], 1e-30)
    for key, val in report.get("pgvad_components", {}).items():
        var = key
        val["rel_trace"] = val["rel_max"]
    pg_scales = {
        k: v["max_ref"] for k, v in report.get("pgvad_components", {}).items()
    }
    for key, val in report.get("pgvad_components", {}).items():
        val["rel_max"] = val["max_abs"] / max(pg_scales[key], 1e-30)

    values = [v["rel_max"] for v in comps.values()]
    trace_values = [v["rel_trace"] for v in comps.values()]
    max_rel = max(values) if values else float("inf")
    max_trace_rel = max(trace_values) if trace_values else float("inf")
    max_abs = max((v["max_abs"] for v in comps.values()), default=0.0)
    report["max_rel"] = max_rel
    report["max_trace_rel"] = max_trace_rel
    report["max_abs"] = max_abs
    report["n_components"] = len(comps)
    report["target"] = TARGET_REL
    report["limit"] = LIMIT_REL
    report["target_met"] = bool(comps and max_rel <= TARGET_REL)
    report["status"] = (
        "pass" if (comps and max_rel <= LIMIT_REL and not errors) else "fail"
    )
    return report
