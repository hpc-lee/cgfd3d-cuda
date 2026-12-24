#!/usr/bin/env python3
"""Run cgfd3d benchmark cases, compare against reference outputs, and time large.

Examples::

    python3 benchmark/run_cases.py --list
    python3 benchmark/run_cases.py --case b01
    python3 benchmark/run_cases.py --all
    python3 benchmark/run_cases.py --case b05 --variant har
    python3 benchmark/run_cases.py --case b01 --generate-reference
    python3 benchmark/run_cases.py --case large --gpu 1
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.common import (
    DEFAULT_GRAVES_BIN,
    DEFAULT_ORIG_BIN,
    abspath,
    binary_label,
    compare_outputs,
    copy_reference,
    display_path,
    generate_superposed_reference,
    load_json,
    prepare_case,
    run_original,
    run_ours,
    write_json,
)

CASES = [
    {
        "case": "b01", "variant": "default",
        "config": "benchmark/cases/b01/config.json",
        "diff": "Cartesian CFSPML + free top, elastic_iso code, analytic moment",
    },
    {
        "case": "b02", "variant": "default",
        "config": "benchmark/cases/b02/config.json",
        "diff": "Cartesian ABLEXP + free top, elastic_iso code, analytic moment",
    },
    {
        "case": "b03", "variant": "default",
        "config": "benchmark/cases/b03/config.json",
        "diff": "Imported curvilinear grid, CFSPML, elastic_iso code",
    },
    {
        "case": "b04", "variant": "default",
        "config": "benchmark/cases/b04/config.json",
        "diff": "Force + moment source with discrete STF samples",
    },
    {
        "case": "b05", "variant": "loc",
        "config": "benchmark/cases/b05/config.json",
        "diff": "Layered basin medium, equivalent method loc",
    },
    {
        "case": "b05", "variant": "har",
        "config": "benchmark/cases/b05/config_har.json",
        "diff": "Layered basin medium, equivalent method har",
    },
    {
        "case": "b05", "variant": "ari",
        "config": "benchmark/cases/b05/config_ari.json",
        "diff": "Layered basin medium, equivalent method ari",
    },
    {
        "case": "b06", "variant": "acoustic",
        "config": "benchmark/cases/b06/config_acoustic.json",
        "diff": "Imported acoustic-isotropic medium block",
    },
    {
        "case": "b06", "variant": "vti",
        "config": "benchmark/cases/b06/config_vti.json",
        "diff": "Imported VTI medium block",
    },
    {
        "case": "b06", "variant": "aniso",
        "config": "benchmark/cases/b06/config_aniso.json",
        "diff": "Imported rotated anisotropic (TTI) medium block",
    },
    {
        "case": "b06", "variant": "gmb",
        "config": "benchmark/cases/b06/config_gmb.json",
        "diff": "Imported viscoelastic GMB medium block",
    },
    {
        "case": "b06", "variant": "graves",
        "config": "benchmark/cases/b06/config_graves.json",
        "diff": "Imported viscoelastic Graves-Q medium block",
    },
]

LARGE_CASE = {
    "case": "large", "variant": "default",
    "config": "benchmark/cases/large/config.json",
    "diff": "300x200x200 CFSPML elastic_iso, 100 steps, performance case",
}


def _case_prepare_dir(config_rel: str) -> str:
    return str(Path(abspath(config_rel)).parent)


def _ref_dir(case: str, variant: str) -> str:
    return str(REPO_ROOT / "benchmark" / "output" / "reference" / case
               / variant)


def _report_dir() -> str:
    return str(REPO_ROOT / "benchmark" / "output" / "reports")


def _work_dir(case: str, variant: str) -> str:
    return str(REPO_ROOT / "benchmark" / "output" / "run" / case / variant)


def _select_cases(args):
    if args.list:
        for entry in CASES + [LARGE_CASE]:
            print(
                f"{entry['case']:5s} {entry['variant']:8s} "
                f"{entry['config']}  - {entry['diff']}"
            )
        return []
    if args.all:
        selected = list(CASES)
        if args.include_large:
            selected.append(LARGE_CASE)
        return selected
    if not args.case:
        raise SystemExit("specify --all, --list or --case NAME")
    wanted = set(args.case)
    selected = []
    for entry in CASES + [LARGE_CASE]:
        if entry["case"] not in wanted:
            continue
        if args.variant and entry["variant"] not in set(args.variant):
            continue
        selected.append(entry)
    if not selected:
        raise SystemExit(f"no matching cases for {args.case}")
    return selected


def _generate_ref(entry, args, bin_path: str):
    case, variant = entry["case"], entry["variant"]
    config = entry["config"]
    work = os.path.join(_work_dir(case, variant), "orig_work")
    if os.path.isdir(work):
        shutil.rmtree(work)
    res = run_original(
        config, work, bin_path, gpu_index=args.gpu,
        timeout=args.timeout, verbose=args.verbose,
    )
    ref = _ref_dir(case, variant)
    meta = {
        "case": case,
        "variant": variant,
        "config": config,
        "original_bin": binary_label(bin_path),
        "command": (
            f"{binary_label(bin_path)} {display_path(res['orig_config'])} 0"
        ),
        "cuda_visible_devices": str(args.gpu),
        "wall_seconds": res["wall"],
        "gpu_peak_mib": res["gpu_peak_mib"],
    }
    copy_reference(res["orig_out"], ref, meta)
    print(f"  reference saved: {os.path.relpath(ref, REPO_ROOT)}")
    return ref, meta


def run_small_case(entry, args, default_bin: str):
    case, variant = entry["case"], entry["variant"]
    config = entry["config"]
    print(f"=== {case}/{variant}: {entry['diff']} ===")
    if not args.skip_prepare:
        prepare_case(_case_prepare_dir(config), verbose=args.verbose)
    raw = load_json(abspath(config))
    our_out = raw["output"]["directory"]
    ours = run_ours(
        config, our_out, gpu_index=args.gpu, timeout=args.timeout,
        verbose=args.verbose,
    )
    print(
        f"  ours: wall={ours['wall']:.3f}s "
        f"preprocess={ours['timing']['preprocess']} "
        f"solve={ours['timing']['solve']} "
        f"gpu_peak={ours['gpu_peak_mib']} MiB"
    )
    ref_dir = _ref_dir(case, variant)
    bin_path = default_bin
    if case == "b06" and variant == "graves":
        bin_path = args.orig_graves_bin
    ref_meta = None
    if args.generate_reference:
        if not bin_path:
            raise RuntimeError(
                "original binary not set; pass --orig-bin/--orig-graves-bin "
                "or set CGFD3D_ORIG_BIN/CGFD3D_GRAVES_BIN"
            )
        if not os.path.exists(bin_path):
            raise RuntimeError(f"original binary not found: {bin_path}")
        if case == "b04":
            ref_dir, ref_meta = generate_superposed_reference(
                config, os.path.join(_work_dir(case, variant), "orig_work"),
                _ref_dir(case, variant), bin_path,
                gpu_index=args.gpu, timeout=args.timeout,
                verbose=args.verbose,
            )
            print(f"  reference saved: {os.path.relpath(ref_dir, REPO_ROOT)}")
        else:
            ref_dir, ref_meta = _generate_ref(entry, args, bin_path)
    elif not os.path.isdir(ref_dir):
        raise RuntimeError(
            f"reference directory missing: {ref_dir}; rerun with "
            "--generate-reference or add the saved reference outputs"
        )
    compare_config = config
    report = compare_outputs(ref_dir, our_out, compare_config)
    meta_path = os.path.join(ref_dir, "reference_meta.json")
    if os.path.exists(meta_path):
        ref_meta = load_json(meta_path)
    rep = {
        "case": case,
        "variant": variant,
        "config": config,
        "description": entry["diff"],
        "ours": ours,
        "reference": ref_meta,
        "comparison": report,
    }
    os.makedirs(_report_dir(), exist_ok=True)
    report_path = os.path.join(
        _report_dir(), f"{case}_{variant}.json"
    )
    write_json(report_path, rep)
    worst = sorted(
        report["components"].items(),
        key=lambda kv: kv[1]["rel_max"], reverse=True,
    )[:5]
    print(
        f"  compare: status={report['status']} "
        f"max_rel={report['max_rel']:.3e} "
        f"max_trace_rel={report.get('max_trace_rel', 0.0):.3e} "
        f"max_abs={report['max_abs']:.3e} "
        f"components={report['n_components']} "
        f"target_met={report['target_met']}"
    )
    for key, val in worst:
        print(f"    {key}: rel={val['rel_max']:.3e} abs={val['max_abs']:.3e}")
    if report.get("errors"):
        print(f"  errors: {report['errors'][:5]}")
    print(f"  report: {os.path.relpath(report_path, REPO_ROOT)}")
    return report


def run_large_case(entry, args):
    case, variant = entry["case"], entry["variant"]
    config = entry["config"]
    print(f"=== {case}/{variant}: {entry['diff']} ===")
    if not args.skip_prepare:
        prepare_case(_case_prepare_dir(config), verbose=args.verbose)
    raw = load_json(abspath(config))
    our_out = raw["output"]["directory"]
    ours = run_ours(
        config, our_out, gpu_index=args.gpu, timeout=args.timeout,
        verbose=args.verbose,
    )
    print(
        f"  ours: wall={ours['wall']:.3f}s "
        f"preprocess={ours['timing']['preprocess']} "
        f"solve={ours['timing']['solve']} "
        f"gpu_peak={ours['gpu_peak_mib']} MiB"
    )
    orig = None
    if not args.no_original:
        bin_path = args.orig_bin
        if not bin_path:
            raise RuntimeError(
                "original binary not set; pass --orig-bin "
                "or set CGFD3D_ORIG_BIN"
            )
        if not os.path.exists(bin_path):
            raise RuntimeError(f"original binary not found: {bin_path}")
        work = os.path.join(_work_dir(case, variant), "orig_work")
        if os.path.isdir(work):
            shutil.rmtree(work)
        print("  running original ...")
        orig = run_original(
            config, work, bin_path, gpu_index=args.gpu,
            timeout=args.timeout, verbose=args.verbose,
        )
        print(
            f"  orig: wall={orig['wall']:.3f}s "
            f"timeloop={orig.get('timeloop')} "
            f"gpu_peak={orig['gpu_peak_mib']} MiB"
        )
    orig_report = None
    if orig is not None:
        orig_report = dict(orig)
        orig_report["log"] = display_path(orig["log"])
        orig_report["orig_out"] = display_path(orig["orig_out"])
        orig_report["orig_config"] = display_path(orig["orig_config"])
        orig_report["bin"] = binary_label(orig["bin"])
    summary = {
        "case": case,
        "variant": variant,
        "config": config,
        "grid": raw["grid"]["shape"],
        "steps": raw["time"]["steps"],
        "dt": raw["time"]["dt"],
        "medium": raw["medium"],
        "ours": ours,
        "original": orig_report,
        "speedup_wall": (
            orig["wall"] / ours["wall"] if orig is not None else None
        ),
        "speedup_solve": (
            (
                orig["wall"] / ours["timing"]["solve"]
                if orig is not None and ours["timing"]["solve"]
                else None
            )
        ),
    }
    os.makedirs(_report_dir(), exist_ok=True)
    report_path = os.path.join(_report_dir(), "large_performance.json")
    write_json(report_path, summary)
    print(f"  report: {os.path.relpath(report_path, REPO_ROOT)}")
    if not args.keep_large_output:
        if os.path.isdir(our_out):
            shutil.rmtree(our_out)
        orig_work_out = os.path.join(
            _work_dir(case, variant), "orig_work", "out"
        )
        if os.path.isdir(orig_work_out):
            shutil.rmtree(orig_work_out)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", default=[],
                        help="case name (b01..b06, large); repeatable")
    parser.add_argument("--variant", action="append", default=[],
                        help="subset variant name; repeatable")
    parser.add_argument("--all", action="store_true",
                        help="run all small cases b01-b06")
    parser.add_argument("--include-large", action="store_true",
                        help="include the large case with --all")
    parser.add_argument("--list", action="store_true", help="list cases")
    parser.add_argument("--generate-reference", action="store_true",
                        help="run the original program and save references")
    parser.add_argument(
        "--orig-bin", default=DEFAULT_ORIG_BIN,
        help="original solver binary (default: $CGFD3D_ORIG_BIN)",
    )
    parser.add_argument(
        "--orig-graves-bin", default=DEFAULT_GRAVES_BIN,
        help="original Graves-Q solver binary "
             "(default: $CGFD3D_GRAVES_BIN)",
    )
    parser.add_argument("--gpu", type=int, default=0,
                        help="idle GPU index for CUDA_VISIBLE_DEVICES")
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--no-original", action="store_true",
                        help="skip original run for the large case")
    parser.add_argument("--keep-large-output", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    selected = _select_cases(args)
    if not selected:
        return 0
    failures = []
    for entry in selected:
        if entry["case"] == "large":
            run_large_case(entry, args)
            continue
        try:
            report = run_small_case(entry, args, args.orig_bin)
            if report["status"] != "pass":
                failures.append(f"{entry['case']}/{entry['variant']}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
            failures.append(f"{entry['case']}/{entry['variant']}")
    if failures:
        print("FAILED: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
