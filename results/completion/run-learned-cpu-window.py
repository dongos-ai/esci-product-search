"""Run the original learned CPU campaign within an explicit host admission window."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import types
from ctypes import wintypes
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = ROOT / "results/completion/retriever-cpu-20261116"
CONTROLLER = ROOT / "scripts/run_retriever_cpu_block.py"
CONTROLLER_SHA = "1b9a9c0937499300973f74f97e23c38bf8c13bd49fbe239620434d50f7165924"
SOURCE_PIN = ROOT / "results/completion/recovery-20261031/one-field-tbcb-s1-resource17-resume-request-v1.json"
SOURCE_PIN_SHA = "d81aabedba9203cd6e9b7024113b85947a0d7ddce30a4d61a9b9dc41cb6f0d31"
HEAD = "f5b70329dce8d1d05256e977194f08d2756a895e"
GIB = 1024**3
CHILD_MINUTES = 8
WINDOW_CLEANUP_SECONDS = 120


class Performance(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in (
        "commit_total", "commit_limit", "commit_peak", "physical_total", "physical_available",
        "system_cache", "kernel_total", "kernel_paged", "kernel_nonpaged", "page_size",
    )] + [(name, wintypes.DWORD) for name in ("handles", "processes", "threads")]


def commit_available_bytes():
    query = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
    query.argtypes = [ctypes.POINTER(Performance), wintypes.DWORD]
    query.restype = wintypes.BOOL
    info = Performance()
    info.cb = ctypes.sizeof(info)
    if not query(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    if not info.page_size or info.commit_total > info.commit_limit:
        raise OSError("invalid Windows system commit counters")
    return (info.commit_limit - info.commit_total) * info.page_size


def checked_source(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"frozen source changed: {path}")
    return raw


def utc_cutoff(value):
    try:
        cutoff = datetime.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("provide an explicit UTC timestamp") from error
    if cutoff.utcoffset() != timedelta(0):
        raise argparse.ArgumentTypeError("provide an explicit UTC timestamp")
    return cutoff


def admitted_worker(core, until_utc, task, snapshot, directory, minutes):
    resources = core.resources(task.stage)
    admission = {"utc": datetime.now(UTC).isoformat(), "minimum_bytes": resources["memory_gib"] * GIB}
    try:
        admission["available_bytes"] = commit_available_bytes()
    except OSError as error:
        admission["probe_error"] = str(error)
    now = datetime.now(UTC)
    available = (until_utc - now).total_seconds()
    required = minutes * 60 + WINDOW_CLEANUP_SECONDS
    window = {"checked_utc": now.isoformat(), "until_utc": until_utc.isoformat(),
              "available_seconds": available, "required_seconds": required}
    evidence = {"global_commit_admission": admission, "window_admission": window}
    if available < required:
        status = "waiting_window"
    elif admission.get("available_bytes", -1) < admission["minimum_bytes"]:
        status = "waiting_memory"
    else:
        result = core.launch_worker(task, snapshot, directory, minutes)
        return {**result, **evidence, "worker_launched": True}
    return {"status": status, "task": task.key, "source_identity": snapshot["identity"],
            "resources": resources, **evidence, "worker_launched": False}


def run(max_children, until_utc):
    if os.name != "nt" or Path(sys.executable).resolve() != (ROOT / ".venv/Scripts/python.exe").resolve():
        raise ValueError("use the original Windows virtual environment")
    if DIRECTORY.resolve() != DIRECTORY:
        raise ValueError("fixed campaign directory resolves outside its original namespace")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5).strip()
    if head != HEAD:
        raise ValueError("original HEAD changed")
    frozen = json.loads(checked_source(SOURCE_PIN, SOURCE_PIN_SHA))
    for relative, expected in frozen["source_hashes"].items():
        checked_source(ROOT / relative, expected)
    data = frozen["path_bindings"]["ESCI_DATA"]
    if "ESCI_DATA" in os.environ and Path(os.environ["ESCI_DATA"]).resolve() != Path(data).resolve():
        raise ValueError("unexpected original ESCI_DATA binding")
    os.chdir(ROOT)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update(ESCI_DATA=data, PYTHONPATH=str(ROOT / "src"))
    core = types.ModuleType("_esci_original_cpu_controller")
    core.__file__ = str(CONTROLLER)
    sys.modules[core.__name__] = core
    raw = checked_source(CONTROLLER, CONTROLLER_SHA)
    exec(compile(raw, str(CONTROLLER), "exec"), core.__dict__)  # noqa: S102 - exact original source.
    run_block = core.run_block
    runner = partial(admitted_worker, core, until_utc)

    def guarded_block(plan, snapshot, directory, **kwargs):
        return run_block(plan, snapshot, directory, runner=runner, **kwargs)

    core.run_block = guarded_block
    return core.main(["--directory", str(DIRECTORY), "--child-minutes", str(CHILD_MINUTES),
                      "--max-children", str(max_children), "--wait-minutes", "0"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-children", type=int, choices=range(1, 65), default=1, metavar="1..64")
    parser.add_argument("--until-utc", type=utc_cutoff,
                        help="UTC host cutoff for new admits, e.g. 2026-11-17T15:14:26Z")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "prepared-only", "directory": str(DIRECTORY),
                          "child_minutes": CHILD_MINUTES, "max_children": args.max_children,
                          "minimum_commit_gib": {"index_calibrate": 12, "other": 8},
                          "until_utc": args.until_utc.isoformat() if args.until_utc else None,
                          "window_cleanup_seconds": WINDOW_CLEANUP_SECONDS}))
        return 0
    if args.until_utc is None:
        parser.error("--execute requires --until-utc")
    return run(args.max_children, args.until_utc)


if __name__ == "__main__":
    raise SystemExit(main())
