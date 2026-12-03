"""Run the six original field fits and canonical score pairs in one bounded reservation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECOVERY = ROOT / "results/completion/recovery-20261031"
SUPPORT = RECOVERY / "run-one-field-tbcb-s1-resource17-resume-v1.py"
SUPPORT_SHA = "25e2b71653389830e2680a88aecfbc1ea4dea7539b989fb378b8f5e10ebabf63"
PRIOR = RECOVERY / "field17-tbcb-s1-step5000-20261117T022640Z"
PRIOR_SHA = "a3d2ccdba79d8f1cca193d58eff26253dd897b5c0737457356f3fb781d9f1cda"
TERMINAL = PRIOR.with_name(PRIOR.name + "-parent") / "terminal.json"
TERMINAL_SHA = "3047d44a178c1405673b864ed4ccd7b69f453e643f01ae7fbc5d83a4042ccab1"
FINGERPRINT = "829c9f93f4a4ba04380bdefd0ebba0730a654986dfb25a7ea1841b33cd7f897c"
CPUS = list(range(14))
FIELDS = {f"distilled-s{seed}-original-hybrid-{template}" for template in ("tbcb", "tbcd")
          for seed in (1, 2, 3)}
TASK_KEYS = {(stage, name) for stage in ("student-matrix", "student-scores") for name in FIELDS}


def checked_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"frozen bytes changed: {path}")
    return raw


def module_from(path, raw):
    name = "_esci_field_operator_" + path.stem.replace("-", "_")
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)  # noqa: S102 - exact pinned inputs.
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def wait_for_drain(native, job_members):
    interrupted = False
    last_error = None
    while True:
        try:
            try:
                members = set(job_members(native))
            except (OSError, RuntimeError) as error:
                # An unreadable census cannot prove drain. Keep the existing lease.
                detail = repr(error)
                if detail != last_error:
                    last_error = detail
                    try:
                        print(f"[field drain] waiting for private Job census: {detail}", flush=True)
                    except OSError:
                        pass
            else:
                if members == {os.getpid()}:
                    break
            time.sleep(0.2)
        except KeyboardInterrupt:
            interrupted = True
    if interrupted:
        raise KeyboardInterrupt


def run(directory, block_minutes, wait_minutes):
    own_path = Path(__file__).resolve()
    own_raw = own_path.read_bytes()
    support = module_from(SUPPORT, checked_bytes(SUPPORT, SUPPORT_SHA))
    pieces = support.PIECES
    prior = json.loads(checked_bytes(PRIOR / "result.json", PRIOR_SHA))
    terminal = json.loads(checked_bytes(TERMINAL, TERMINAL_SHA))
    if (prior["status"] != "partial" or prior["exit_code"] != 1 or terminal["os_exit"] != 1
            or prior["worker"]["marker"] != "PARTIAL" or prior["integrity"] != "unchanged"
            or prior["observer"]["drain_status"] != "own-job-empty-after-natural-drain"
            or prior["observer"]["observation_complete"] is not True):
        raise ValueError("closed original native17 PARTIAL receipt required")
    sources = prior["source_hashes"]
    if len(sources) != 105:
        raise ValueError("original 105-file closure required")
    for relative, expected in sources.items():
        checked_bytes(ROOT / relative, expected)
    os.chdir(ROOT)
    if Path(sys.executable).resolve() != (ROOT / ".venv/Scripts/python.exe").resolve():
        raise ValueError("use the original Windows virtual environment")
    for key, value in pieces.BINDINGS.items():
        if key in os.environ and Path(os.environ[key]).resolve() != Path(value).resolve():
            raise ValueError(f"original path binding differs: {key}")
        os.environ[key] = value
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise ValueError("CUDA is hidden")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update(PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", RAYON_NUM_THREADS="2")
    from esci_search import loadtest

    loadtest.thread_environment(2)
    support.inherited_job()
    cap, affinity = loadtest.cap_memory(17), loadtest.pin(CPUS)
    native = pieces.Native(loadtest)
    job = {"flags": 0x100, "process_limit_bytes": 17 * 1024**3}
    if not cap["enforced"] or affinity != CPUS or native.job_info() != job:
        raise RuntimeError("native17 process cap or CPU affinity readback failed")
    if not native.member(native.k.GetCurrentProcess()):
        raise RuntimeError("operator is outside its private Windows Job")
    support.require_headroom(native.global_memory())

    progress_path = Path(pieces.BINDINGS["ESCI_DATA"]) / "models/L7/distilled-s1-original-hybrid-tbcb/progress.json"
    progress = json.loads(progress_path.read_bytes())
    if (progress["status"] not in ("partial", "complete") or progress["fingerprint"] != FINGERPRINT
            or not 10464 <= progress["step"] <= progress["stop_at"] == 16820):
        raise ValueError("TBCB S1 no longer matches the accepted step-10464 continuation")

    controller = ROOT / "scripts/run_research_block.py"
    core = module_from(controller, checked_bytes(controller, sources["scripts/run_research_block.py"]))
    capture, plan, execute, run_tasks = core.capture_sources, core.planned_tasks, core.execute, core.run_tasks
    job_members = support.job_members
    resources = {"cap": cap, "affinity": affinity, "numeric_threads": 2,
                 "minimum_physical_and_commit_gib": 19, "initial_tbcb_s1_step": progress["step"],
                 "root_resume_result_sha256": PRIOR_SHA, "operator_sha256": hashlib.sha256(own_raw).hexdigest()}

    def capture_frozen(target, *, include_student_scores):
        archived, policy = capture(target, include_student_scores=include_student_scores)
        if archived != sources:
            raise ValueError("original campaign source membership changed")
        (target / "operator.py.txt").write_bytes(own_raw)
        return archived, policy

    def field_tasks(policy, *, include_student_scores):
        originals = plan(policy, include_student_scores=include_student_scores)
        selected = [task for task in originals if (task.stage, task.name) in TASK_KEYS]
        if len(originals) != 70 or len(selected) != 12 or {(t.stage, t.name) for t in selected} != TASK_KEYS:
            raise ValueError("original six field fits and their score tasks are required")
        return selected

    def guard():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5)
        if head.strip() != pieces.HEAD or own_path.read_bytes() != own_raw:
            raise ValueError("frozen HEAD or operator bytes changed")
        checked_bytes(SUPPORT, SUPPORT_SHA)
        if set(job_members(native)) != {os.getpid()} or native.job_info() != job:
            raise RuntimeError("private Job contains earlier descendants or cap changed")

    def admitted_execute(task, minutes, log):
        if (task.stage, task.name) not in TASK_KEYS or not 0 < minutes <= 5:
            raise ValueError("original field-only task with a five-minute maximum is required")
        guard()
        admission = support.require_headroom(native.global_memory())
        try:
            measurement = execute(task, minutes, log)
        finally:
            wait_for_drain(native, job_members)
        measurement["operator_admission"] = admission
        measurement["private_job_naturally_drained"] = True
        return measurement

    def run_field_tasks(tasks, **kwargs):
        report = kwargs["report"]
        report["completion_scope"] = "Six fixed TBCB/TBCD fits and their canonical CUDA-FP32 dev/test score pairs"
        report["operator_resources"] = resources
        return run_tasks(tasks, **kwargs)

    guard()
    core.capture_sources, core.planned_tasks = capture_frozen, field_tasks
    core.execute, core.run_tasks = admitted_execute, run_field_tasks
    return core.main(directory=directory, block_minutes=block_minutes, wait_minutes=wait_minutes,
                     child_minutes=5, include_student_scores=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--block-minutes", type=int, choices=range(60, 91), default=60,
                        metavar="60..90")
    parser.add_argument("--wait-minutes", type=int, choices=range(1, 91), default=5,
                        metavar="1..90")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory.exists() or not directory.is_relative_to(RECOVERY):
        raise ValueError("use a fresh directory under recovery-20261031")
    if not args.execute:
        print(json.dumps({"status": "prepared-only", "task_keys": sorted(TASK_KEYS),
                          "native_gib": 17, "minimum_physical_and_commit_gib": 19, "child_minutes": 5,
                          "block_minutes": args.block_minutes, "wait_minutes": args.wait_minutes}))
        return 0
    return run(directory, args.block_minutes, args.wait_minutes)


if __name__ == "__main__":
    raise SystemExit(main())
