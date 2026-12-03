"""Run the original field tasks with a native18 process cap after measured pilot acceptance."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import types
from contextlib import contextmanager, redirect_stdout
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECOVERY = ROOT / "results/completion/recovery-20261031"
GENERAL17 = Path(__file__).with_name("run-field-campaign-resource17.py")
GENERAL17_SHA = "b78613cc2d8400db18aa173d2a78ddc3a3fea91874712a1dd2cd90d5c2de83f3"
PILOT = RECOVERY / "run-one-field-tbcb-s2-resource18-resume.py"
PILOT_SHA = "7cde92f41069201277c945f8097f1aead8ec6aa4bed92fac0f61d7d0108601ec"
JOB = {"flags": 0x100, "process_limit_bytes": 18 * 1024**3}
CHILD_MINUTES = 3
# The native18 pilot recorded an 11.55 GiB lower bound on peak resident memory.
# Keep the separate commit floor above the 18 GiB native limit.
MIN_PHYSICAL_GIB = 17
MIN_GLOBAL_COMMIT_GIB = 20


def instant(value):
    parsed = datetime.fromisoformat(value)
    if parsed.utcoffset() is None:
        raise ValueError("pilot and terminal timestamps must be timezone-aware")
    return parsed


def pilot_evidence(args, operations, pilot):
    result_path, terminal_path = args.pilot_result.resolve(), args.pilot_terminal.resolve()
    pilot_dir = result_path.parent
    if (result_path.name != "result.json" or not pilot_dir.is_relative_to(RECOVERY)
            or terminal_path != pilot_dir.with_name(pilot_dir.name + "-parent") / "terminal.json"):
        raise ValueError("use the pilot result and its sibling closed parent terminal under recovery")
    pins = {result_path: args.pilot_result_sha256, terminal_path: args.pilot_terminal_sha256,
            pilot_dir / "launcher.py.txt": PILOT_SHA}
    result = json.loads(operations.checked_bytes(result_path, pins[result_path]))
    terminal = json.loads(operations.checked_bytes(terminal_path, pins[terminal_path]))
    worker, observer = result["worker"], result["observer"]
    status, code = result["status"], result["exit_code"]
    outcome = (status, code, worker["marker"], worker["returncode"])
    if outcome not in {("partial", 1, "PARTIAL", 0), ("partial", 1, "PARTIAL", 1),
                       ("complete", 0, "DONE", 0), ("complete", 0, "PARTIAL", 0),
                       ("complete", 0, "PARTIAL", 1)}:
        raise ValueError("a clean measured native18 fit or advancing PARTIAL is required")
    out = Path(terminal["out"])
    if (out.is_absolute() or (ROOT / out).resolve() != pilot_dir or terminal["os_exit"] != code
            or not (instant(worker["started_utc"]) <= instant(worker["ended_utc"])
                    <= instant(result["finished_utc"]) <= instant(terminal["terminal"]))):
        raise ValueError("parent terminal does not prove natural closure of the pinned pilot result")
    cap = result["resources"]
    before = result["resume_before_execute"]
    parents, _ = pilot.prior_failure()
    if (result["format"] != "esci-one-field-tbcb-s2-resource18-resume-v1"
            or result["helper_sha256"] != PILOT_SHA or result["integrity"] != "unchanged"
            or result["original_execute_calls"] != 1 or result["source_hashes"] != parents["sources"]
            or len(result["source_hashes"]) != 105 or worker["stage"] != "student-matrix"
            or worker["name"] != pilot.NAME or worker["argv"][-2:] != ["--max-minutes", "5"]
            or (before["step"], before["stop_at"], before["fingerprint"])
            != (pilot.STEP, pilot.STOP_AT, pilot.FINGERPRINT)
            or before["checkpoint_sha256"] != pilot.CHECKPOINT_SHA
            or before["progress_sha256"] != pilot.PROGRESS_SHA
            or cap["cap"]["enforced"] is not True or cap["cap"]["bytes"] != JOB["process_limit_bytes"]
            or cap["cpus"] != operations.CPUS or cap["threads"] != 2
            or cap["minimum_physical_gib"] != 19 or cap["minimum_global_commit_gib"] != 20):
        raise ValueError("pilot worker, resource settings, source closure or starting checkpoint differs")
    for key in ("preclaim_admission", "last_admission"):
        memory = result[key]
        if (memory["physical_available_bytes"] < 19 * pilot.GIB
                or memory["commit_available_bytes"] < 20 * pilot.GIB):
            raise ValueError("pilot admission proof is below its required resource gates")
    if (observer["observation_complete"] is not True or observer["errors"]
            or observer["needs_inspection"] is not False or observer.get("deferred_signals")
            or observer["drain_status"] != "own-job-empty-after-natural-drain"
            or observer["final_job_members"] != [result["pid"]] or len(observer["lineage"]) != 4
            or observer["explicit_job_member"] is not True or observer["job_flags"] != JOB["flags"]
            or observer["job_process_limit_bytes"] != JOB["process_limit_bytes"]
            or observer["observed_peak_commit_bytes_lower_bound"] <= 0
            or observer["campaign_peak_commit_bytes_lower_bound"] <= 0):
        raise ValueError("pilot lacks clean explicit-Job lineage, drain or peak evidence")
    log = pilot_dir / f"0000-student-matrix-{pilot.NAME}.log"
    if Path(worker["log"]).resolve() != log:
        raise ValueError("pilot worker log path differs")
    pins[log] = worker["log_sha256"]
    for path, expected in pins.items():
        operations.checked_bytes(path, expected)
    return result, pins


def checked_progress(model, result, pilot):
    path = model / "progress.json"
    if path.resolve() != path:
        raise ValueError("pilot progress escaped its original model directory")
    progress = json.loads(path.read_bytes())
    worker = result["worker"]
    lower, upper = instant(worker["started_utc"]), instant(worker["ended_utc"])
    sessions = [s for s in progress["execution_sessions"] if s["started_step"] == pilot.STEP
                and lower <= instant(s["started_utc"]) <= upper and s["ended_step"] > pilot.STEP
                and s["device"] == "cuda" and s["threads"] == 2]
    status, step = progress["status"], progress["step"]
    if (len(sessions) != 1 or progress["fingerprint"] != pilot.FINGERPRINT
            or progress["stop_at"] != pilot.STOP_AT or not sessions[0]["ended_step"] <= step <= pilot.STOP_AT
            or status not in {"complete", "partial"}
            or (status == "complete" and step != pilot.STOP_AT)
            or (result["status"] == "complete" and status != "complete")):
        raise ValueError("current original fit does not contain the pilot's advancing execution session")
    if status == "partial":
        checkpoint = model / "checkpoint.pt"
        if checkpoint.resolve() != checkpoint or checkpoint.stat().st_size <= 0:
            raise ValueError("current original partial checkpoint is missing or redirected")
    return {"current_status": status, "current_step": step, "pilot_ended_step": sessions[0]["ended_step"]}


def job_peaks(native, pieces):
    info = pieces.Extended()
    if not native.k.QueryInformationJobObject(native.job, 9, ctypes.byref(info), ctypes.sizeof(info), None):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"PeakProcessMemoryUsed": int(info.peak_process), "PeakJobMemoryUsed": int(info.peak_job),
            "scope": "Job-lifetime peak member-process and aggregate committed bytes, respectively"}


def load_operations():
    general_raw = GENERAL17.read_bytes()
    if hashlib.sha256(general_raw).hexdigest() != GENERAL17_SHA:
        raise ValueError("reviewed general17 helper differs")
    operations = types.ModuleType("_esci_field_operations17")
    operations.__file__ = str(GENERAL17)
    exec(compile(general_raw, str(GENERAL17), "exec"), operations.__dict__)  # noqa: S102 - exact pinned source only.
    return operations


def readiness_status(core, request, policy):
    sources = request["sources"]
    core.check_sources(sources)
    original = core.planned_tasks(policy, include_student_scores=True)
    matches = [task for task in original if (task.stage, task.name) == (request["stage"], request["name"])]
    if len(original) != 70 or len(matches) != 1:
        raise ValueError("expected exactly one original readiness task")
    task = matches[0]
    if task.argv != request["argv"] or task.campaign is not request["campaign"]:
        raise ValueError("original readiness task arguments or campaign flag changed")
    ready = task.ready()
    if type(ready) is not bool:
        raise TypeError("original task readiness must return a boolean")
    core.check_sources(sources)
    return ready


def readiness_main():
    if (Path(sys.executable).resolve() != (ROOT / ".venv/Scripts/python.exe").resolve()
            or Path.cwd() != ROOT or os.environ.get("PYTHONPATH") != str(ROOT / "src")
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("HF_HUB_OFFLINE") != "1"):
        raise ValueError("readiness requires the original venv/root with CUDA hidden and offline mode")
    request = json.load(sys.stdin)
    operations = load_operations()
    if (request["stage"], request["name"]) not in operations.TASK_KEYS or len(request["sources"]) != 105:
        raise ValueError("readiness requires a fixed field task and original source closure")
    sources = request["sources"]
    with redirect_stdout(sys.stderr):
        path = ROOT / "scripts/run_research_block.py"
        core = operations.module_from(path, operations.checked_bytes(path, sources["scripts/run_research_block.py"]))
        policy = json.loads(operations.checked_bytes(ROOT / core.POLICY_PATH, sources[core.POLICY_PATH]))
        ready = readiness_status(core, request, policy)
    print(json.dumps(ready))
    return 0


@contextmanager
def deferred_signals():
    interrupted, handlers = [], {}

    def defer(number, _frame):
        interrupted.append(number)

    try:
        for sig in (signal.SIGINT, signal.SIGBREAK):
            handlers[sig] = signal.signal(sig, defer)
        yield interrupted
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def readiness_process(request, drain, evidence):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--check-readiness"]
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    with deferred_signals() as interrupted:
        try:
            with subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                  encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW) as process:
                evidence["launcher_pid"] = process.pid
                stdout, stderr = process.communicate(json.dumps(request))
                evidence["exit_code"] = process.returncode
        finally:
            drain()
            evidence["private_job_naturally_drained"] = True
        if interrupted:
            raise KeyboardInterrupt
    if process.returncode != 0:
        raise RuntimeError(f"isolated readiness failed ({process.returncode}): {stderr[-2000:].strip()}")
    ready = json.loads(stdout)
    if type(ready) is not bool:
        raise TypeError("isolated readiness response must be a boolean")
    evidence["ready"] = ready
    return ready


def run(args):
    raw = Path(__file__).read_bytes()
    operator_sha = hashlib.sha256(raw).hexdigest()
    operations = load_operations()
    pilot = operations.module_from(PILOT, operations.checked_bytes(PILOT, PILOT_SHA))
    result, pins = pilot_evidence(args, operations, pilot)
    support = operations.module_from(operations.SUPPORT, operations.checked_bytes(operations.SUPPORT, operations.SUPPORT_SHA))
    pieces = support.PIECES
    pins.update({GENERAL17: GENERAL17_SHA, PILOT: PILOT_SHA, Path(__file__).resolve(): operator_sha,
                 operations.SUPPORT: operations.SUPPORT_SHA, support.BASE: support.BASE_SHA,
                 support.BASE_REQUEST: support.BASE_REQUEST_SHA})
    directory = args.directory
    directory.mkdir(parents=True, exist_ok=False)
    audit = {"format": "esci-field-campaign-resource18-v1", "status": "failed", "exit_code": 3,
             "pid": os.getpid(), "operator_sha256": operator_sha, "original_execute_calls": 0,
             "pins": {str(path): digest for path, digest in pins.items()}, "reservation_anchors": [], "readiness_checks": [],
             "pilot_status": result["status"], "pilot_train_peak_commit_lower_bound":
             result["observer"]["observed_peak_commit_bytes_lower_bound"]}
    sources, native, core = result["source_hashes"], None, None
    deadline, pilot_task = None, None

    def guard():
        for path, expected in pins.items():
            operations.checked_bytes(path, expected)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=5)
        if head.strip() != pieces.HEAD:
            raise ValueError("original frozen HEAD differs")
        if core is None:
            for relative, expected in sources.items():
                operations.checked_bytes(ROOT / relative, expected)
        else:
            core.check_sources(sources)
        if native is not None and (set(support.job_members(native)) != {os.getpid()}
                                   or native.job_info() != JOB):
            raise RuntimeError("private Job contains descendants or its limit changed")

    def admitted(hard_deadline=None, interrupted=()):
        started = time.monotonic()
        limit = started + 90
        if hard_deadline is not None:
            limit = min(limit, hard_deadline)
        initial_error = None
        while True:
            if interrupted:
                raise KeyboardInterrupt
            try:
                sample = native.global_memory()
                if (sample["physical_available_bytes"] < MIN_PHYSICAL_GIB * pilot.GIB
                        or sample["commit_available_bytes"] < MIN_GLOBAL_COMMIT_GIB * pilot.GIB):
                    raise pilot.WaitingMemory(
                        f"requires PHYSICAL{MIN_PHYSICAL_GIB} GiB and GLOBAL{MIN_GLOBAL_COMMIT_GIB} GiB: "
                        + json.dumps(sample)
                    )
            except pilot.WaitingMemory as error:
                if initial_error is None:
                    initial_error = str(error)
                remaining = limit - time.monotonic()
                if remaining <= 0:
                    audit.update(status="waiting-memory", admission_error=str(error),
                                 admission_wait_seconds=time.monotonic() - started)
                    raise
                time.sleep(min(3, remaining))
            else:
                if initial_error is not None:
                    audit.setdefault("memory_recovery_waits", []).append({
                        "initial_error": initial_error, "admission": sample,
                        "wall_seconds": time.monotonic() - started,
                    })
                return sample

    try:
        guard()
        if Path(sys.executable).resolve() != (ROOT / ".venv/Scripts/python.exe").resolve():
            raise ValueError("use the original Windows virtual environment")
        os.chdir(ROOT)
        for key, value in pieces.BINDINGS.items():
            if key in os.environ and Path(os.environ[key]).resolve() != Path(value).resolve():
                raise ValueError(f"original path binding differs: {key}")
            os.environ[key] = value
        if os.environ.get("CUDA_VISIBLE_DEVICES", "x").strip() in {"", "-1"}:
            raise ValueError("CUDA is hidden")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(ROOT / "src"))
        os.environ.update(PYTHONPATH=str(ROOT / "src"), HF_HUB_OFFLINE="1", RAYON_NUM_THREADS="2")
        from esci_search import loadtest

        loadtest.thread_environment(2)
        audit["inherited_immediate_job"] = support.inherited_job()
        cap, affinity = loadtest.cap_memory(18), loadtest.pin(operations.CPUS)
        native = pieces.Native(loadtest)
        if not cap["enforced"] or affinity != operations.CPUS or not native.member(native.k.GetCurrentProcess()):
            raise RuntimeError("native18 process cap, CPU affinity or private Job membership failed")
        audit["resources"] = {"cap": cap, "affinity": affinity, "threads": 2,
                              "minimum_physical_gib": MIN_PHYSICAL_GIB,
                              "minimum_global_commit_gib": MIN_GLOBAL_COMMIT_GIB}
        path = ROOT / "scripts/run_research_block.py"
        core = operations.module_from(path, operations.checked_bytes(path, sources["scripts/run_research_block.py"]))
        capture, plan, execute, reserve = core.capture_sources, core.planned_tasks, core.execute, core.reservation
        model = Path(pieces.BINDINGS["ESCI_DATA"]) / "models/L7" / pilot.NAME
        audit["pilot_progress_before_queue"] = checked_progress(model, result, pilot)

        def drain():
            operations.wait_for_drain(native, support.job_members)

        def check_readiness(task):
            guard()
            evidence = {"stage": task.stage, "name": task.name, "started_utc": pieces.now(),
                        "physical_and_commit_before": native.global_memory()}
            audit["readiness_checks"].append(evidence)
            request = {"sources": sources, "stage": task.stage, "name": task.name,
                       "argv": task.argv, "campaign": task.campaign}
            ready = readiness_process(request, drain, evidence)
            evidence["physical_and_commit_after"] = native.global_memory()
            return ready

        def capture_frozen(target, *, include_student_scores):
            archived, policy = capture(target, include_student_scores=include_student_scores)
            if archived != sources:
                raise ValueError("original campaign source membership changed")
            (target / "operator.py.txt").write_bytes(raw)
            return archived, policy

        def field_tasks(policy, *, include_student_scores):
            nonlocal pilot_task
            original = plan(policy, include_student_scores=include_student_scores)
            tasks = [task for task in original if (task.stage, task.name) in operations.TASK_KEYS]
            if len(original) != 70 or len(tasks) != 12 or {(t.stage, t.name) for t in tasks} != operations.TASK_KEYS:
                raise ValueError("original six field fits and their score tasks are required")
            pilot_task = next(task for task in tasks if task.stage == "student-matrix" and task.name == pilot.NAME)
            if (not pilot_task.campaign or pilot_task.argv != result["actual_original_task_argv"]
                    or pilot_task.argv != result["worker"]["argv"][:-2]):
                raise ValueError("original S2 task arguments differ from the pilot")
            if args.only:
                tasks = [task for task in tasks if task.name in args.only]
                if len(tasks) != 2 * len(args.only) or {task.name for task in tasks} != set(args.only):
                    raise ValueError("each selected field name must have one original fit and one score task")
            for task in tasks:
                task.ready = lambda task=task: check_readiness(task)
            return tasks

        def anchor(stage):
            audit["reservation_anchors"].append({"stage": stage, "utc": pieces.now(), "monotonic": time.monotonic()})

        @contextmanager
        def reservation(*, minutes, job):
            nonlocal deadline
            guard()
            audit["preclaim_admission"] = admitted()
            anchor("before_canonical_context_call")
            try:
                with reserve(minutes=minutes, job=job) as deadline:
                    anchor("inside_after_claim")
                    audit["pilot_progress"] = checked_progress(model, result, pilot)
                    if ((not args.only or pilot.NAME in args.only)
                            and audit["pilot_progress"]["current_status"] == "complete" and not pilot_task.ready()):
                        raise ValueError("the completed S2 fit no longer passes original readiness")
                    yield deadline
            finally:
                anchor("after_canonical_context_end")

        def admitted_execute(task, minutes, log):
            if (task.stage, task.name) not in operations.TASK_KEYS or not 0 < minutes <= CHILD_MINUTES:
                raise ValueError(f"original field-only task with a {CHILD_MINUTES}-minute maximum is required")
            guard()
            with deferred_signals() as interrupted:
                admission = admitted(deadline, interrupted)
                remaining = min(minutes, (deadline - time.monotonic()) / 60)
                if remaining <= 0:
                    audit["status"] = "budget-exhausted-before-execute"
                    raise TimeoutError("remaining canonical budget expired before original execute")
                if interrupted:
                    raise KeyboardInterrupt
                audit["original_execute_calls"] += 1
                try:
                    measurement = execute(task, remaining, log)
                finally:
                    drain()
            measurement["operator_admission"] = admission
            measurement["private_job_naturally_drained"] = True
            audit["uncommitted_worker"] = measurement
            measurement["operator_job_lifetime_peaks"] = job_peaks(native, pieces)
            if interrupted:
                raise KeyboardInterrupt
            del audit["uncommitted_worker"]
            return measurement

        core.capture_sources, core.planned_tasks = capture_frozen, field_tasks
        core.execute, core.reservation = admitted_execute, reservation
        guard()
        code = core.main(directory=directory, block_minutes=args.block_minutes, wait_minutes=args.wait_minutes,
                         child_minutes=CHILD_MINUTES, include_student_scores=True)
        block_raw = (directory / "block.json").read_bytes()
        block = json.loads(block_raw)
        audit.update(core_status=block["status"], core_exit_code=code, exit_code=code,
                     core_block_sha256=hashlib.sha256(block_raw).hexdigest())
        if audit["status"] == "failed":
            audit["status"] = block["status"]
    except KeyboardInterrupt:
        audit.update(status="interrupted", exit_code=130)
    except Exception as error:  # noqa: BLE001 - persist causal failures; no retry.
        audit.update(error=repr(error))
    finally:
        try:
            guard()
            audit["integrity"] = "unchanged"
            if native is not None:
                audit["job_lifetime_peaks"] = job_peaks(native, pieces)
        except Exception as error:  # noqa: BLE001 - keep closed original evidence and refuse operator acceptance.
            audit.update(status="failed", exit_code=3, final_guard_error=repr(error))
        audit["finished_utc"] = pieces.now()
        pieces.write(directory / "operator-result.json", audit)
    return audit["exit_code"]


def main():
    if sys.argv[1:] == ["--check-readiness"]:
        return readiness_main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--block-minutes", type=int, choices=range(1, 91), default=60, metavar="1..90")
    parser.add_argument("--only", action="append", default=[], metavar="FIELD_FIT",
                        help="bound the reservation to this original field fit and canonical scorer; repeat if needed")
    parser.add_argument("--wait-minutes", type=int, choices=range(1, 91), default=5, metavar="1..90")
    parser.add_argument("--pilot-result", type=Path)
    parser.add_argument("--pilot-result-sha256")
    parser.add_argument("--pilot-terminal", type=Path)
    parser.add_argument("--pilot-terminal-sha256")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "prepared-only", "task_count": 2 * len(args.only) if args.only else 12,
                          "selected_field_fits": args.only, "native_process_gib": 18,
                          "minimum_physical_gib": MIN_PHYSICAL_GIB,
                          "minimum_global_commit_gib": MIN_GLOBAL_COMMIT_GIB,
                          "child_minutes": CHILD_MINUTES, "pilot_required": True}))
        return 0
    if not args.pilot_result or not args.pilot_terminal or any(
        not value or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
        for value in (args.pilot_result_sha256, args.pilot_terminal_sha256)
    ):
        parser.error("--execute requires both pilot receipt paths and their lowercase raw SHA256 pins")
    args.directory = args.directory.resolve()
    if args.directory.exists() or not args.directory.is_relative_to(RECOVERY):
        parser.error("use a fresh directory under recovery-20261031")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
