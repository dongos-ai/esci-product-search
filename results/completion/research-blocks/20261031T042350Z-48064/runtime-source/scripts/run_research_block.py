"""Queue one <=6-hour cooperative research reservation; never run evaluation or ANN jobs.

Children remain the existing checkpointed commands, each bounded to <=8 minutes. Repeat this
controller after PARTIAL. A refusal, hard error or changed source closure stops immediately.
Completion describes only the declared training/embedding artifacts, never the whole project.
Example: uv run python scripts/run_research_block.py --wait-minutes 90 --block-minutes 360
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import types
from pathlib import Path

from esci_search import config, gpu

PINNED_SOURCES = {
    "src/esci_search/student.py": "7fd04221d2b6128b4811703f87e78c586c1da8d3c64fd6cd2abdc4d29b54350c",
    "src/esci_search/retriever_finetune.py": "e1e1570182a0bcabdaddc599a4810bcaaccb1f279ef76fae4a7d66ea02a0ddee",
    "results/student_prospective_selection.json": "90606f7e6cab3869b37ecf5c99ad8c128b935601d55935f04663cf6fbb0289a0",
}
POLICY_PATH = "results/retriever_prospective_selection.json"
POLICY_SHA256 = "ea3c235cae2793971fdb2203101017b61bea60c064e59d2d5ed5d13aa941b618"
POLICY_IDENTITY = "50db943a2dc2d00a1dc5df5a74e1be623f457e3300e61c7583e2dc0049f18fd8"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _script(name):
    path = Path(__file__).with_name(name)
    raw = path.read_bytes()
    module = types.ModuleType(path.stem)
    module.__file__ = str(path)
    # Trusted repository runner, executed from the same captured buffer later archived.
    exec(compile(raw, str(path), "exec"), module.__dict__)  # noqa: S102
    return raw, module


# Execute exactly the helper bytes subsequently compared with the archived closure.
_HELPER_BEFORE_IMPORT, _helper = _script("run_teacher_block.py")
reservation = _helper.reservation
_campaign_module = None
_campaign_bytes = None


def _campaign():
    global _campaign_module, _campaign_bytes
    if _campaign_module is None:
        _campaign_bytes, _campaign_module = _script("run_student_campaign.py")
    if Path(__file__).with_name("run_student_campaign.py").read_bytes() != _campaign_bytes:
        raise RuntimeError("student campaign runner changed after import")
    return _campaign_module


def _json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def source_paths():
    root = config.REPO_ROOT
    paths = [
        p
        for p in (root / "src").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]
    paths += [
        p
        for p in (root / "scripts").rglob("*")
        if p.is_file() and p.suffix.lower() in {".py", ".ps1", ".sh", ".bat", ".cmd"}
    ]
    return sorted({*paths, root / POLICY_PATH, *(root / name for name in PINNED_SOURCES)})


def _current_sources():
    return {p.relative_to(config.REPO_ROOT).as_posix(): sha(p.read_bytes()) for p in source_paths()}


def check_sources(sources):
    if _current_sources() != sources:
        raise RuntimeError("research source closure changed; no further worker permitted")


def capture_sources(directory):
    """Capture exact bytes before queueing; additions and deletions are part of the closure."""
    captured = {p.relative_to(config.REPO_ROOT).as_posix(): p.read_bytes() for p in source_paths()}
    sources = {name: sha(raw) for name, raw in captured.items()}
    for name, checksum in PINNED_SOURCES.items():
        if sources.get(name) != checksum:
            raise RuntimeError(f"trainer differs from approved frozen source: {name}")
    policy = json.loads(captured[POLICY_PATH])
    if sources[POLICY_PATH] != POLICY_SHA256 or policy.get("identity") != POLICY_IDENTITY:
        raise RuntimeError("prospective retriever policy differs from approved bytes/identity")
    if captured["scripts/run_teacher_block.py"] != _HELPER_BEFORE_IMPORT:
        raise RuntimeError("reservation helper changed after import")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, raw in captured.items():
        target = directory / "runtime-source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != raw:
            raise RuntimeError("refusing to replace a different archived source")
        target.write_bytes(raw)
    check_sources(sources)
    _json(directory / "queued-sources.json", sources)
    return sources, policy


class Task:
    def __init__(self, stage, name, argv, ready, *, campaign=False):
        self.stage, self.name, self.argv, self.ready = stage, name, argv, ready
        self.campaign = campaign


def _retriever_ready(arm, seed, *, profile=False):
    from esci_search import retriever_finetune as retriever

    directory = (
        config.models_dir()
        / "retriever-finetuned"
        / (f"profile-{arm}-s{seed}" if profile else f"{arm}-s{seed}")
    )
    path = directory / "training.json"
    if not path.exists():
        return False
    metadata = json.loads(path.read_bytes())
    expected_status = "profile-complete" if profile else "complete"
    if metadata.get("status") == "partial":
        return False  # Existing worker validates the complete checkpoint/resume recipe.
    if metadata.get("status") != expected_status:
        raise RuntimeError(f"unexpected retriever artifact status: {directory}")
    if not profile:
        from esci_search.retriever_evaluation import fit_context

        context = fit_context(directory)
        if (
            context["arm"] != arm
            or context["seed"] != seed
            or context["plan_identity"] != POLICY_IDENTITY
        ):
            raise RuntimeError("retriever full-fit readiness disagrees with fixed grid")
        return True
    recipe = metadata["recipe"]
    plan = json.loads((config.REPO_ROOT / POLICY_PATH).read_bytes())
    preparation = plan["training_preparation"]
    schedule = next(s for s in preparation["batch_schedules"] if s["seed"] == seed)
    if (
        retriever._identity(recipe) != metadata.get("fingerprint")
        or recipe.get("arm") != arm
        or recipe.get("seed") != seed
        or recipe.get("profile_steps") != 10
        or metadata.get("global_step") != 10
        or metadata.get("planned_steps") != 10
        or recipe.get("device") != "cuda"
        or recipe.get("float32_matmul_precision") != "highest"
        or recipe.get("batch_size") != 64
        or recipe.get("mini_batch_size") != 16
        or recipe.get("epochs") != 1
        or recipe.get("learning_rate") != 2e-5
        or recipe.get("code_sha256") != plan["training_algorithm_sha256"]
        or recipe.get("pool_identity") != preparation["identity"]
        or recipe.get("batch_schedule_sha256") != schedule["schedule_sha256"]
        or recipe.get("full_positive_batches") != schedule["batches"]
        or recipe.get("matched_positive_examples") != preparation["positive_examples_per_arm"]
        or recipe.get("encoder_package_identity")
        != preparation["data_sources"]["query_package_identity"]
        or retriever._identity(metadata["model_files"]) != metadata.get("checkpoint_identity")
    ):
        raise RuntimeError(
            "retriever timing profile is not the registered nondeployable10-step recipe"
        )
    model = (directory / "model").resolve()
    if not metadata["model_files"]:
        raise RuntimeError("retriever timing profile has no model files")
    for name, checksum in metadata["model_files"].items():
        path = (model / name).resolve()
        if not path.is_relative_to(model) or retriever._sha(path) != checksum:
            raise RuntimeError("retriever timing profile model checksum changed")
    return True


def _pool_ready():
    from esci_search import student

    directory = config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200"
    path = directory / "teacher-e1/targets.json"
    if not path.exists():
        return False
    metadata = json.loads(path.read_bytes())
    if metadata["contract"]["shard_size"] != 8192:
        raise RuntimeError("teacher pseudo-target shard recipe differs from declared8192")
    frame, _ = student.load_pool(directory, columns=["query_id", "product_id", "query_norm"])
    student.augmented_targets(directory, frame, epochs=1)
    return True


def _embeddings_ready(arm, seed):
    from esci_search import dense_query
    from esci_search import retrieval_dense as dense
    from esci_search import retriever_finetune as retriever

    if not _retriever_ready(arm, seed):
        return False
    training = config.models_dir() / "retriever-finetuned" / f"{arm}-s{seed}"
    directory = retriever.trained_dense_directory(training)
    path = directory / "embeddings.json"
    if not path.exists() or not json.loads(path.read_bytes()).get("complete"):
        return False
    package = training / "query-encoder"
    expected = retriever.encoder_contract_from_package(package)
    dense._validate_embedding_manifest(directory, expected_encoder=expected)
    source = json.loads((directory / "encoder-source.json").read_bytes())
    manifest = dense_query.validate_local_package(package)
    if (
        source.get("files_identity") != expected["source_identity"]
        or source.get("encoder_contract") != expected
        or source.get("query_package_identity") != manifest["identity"]
    ):
        raise RuntimeError("learned catalog embeddings have another source package")
    return True


def planned_tasks(policy):
    """Only the approved fixed fits and CUDA embeddings; no labels, ANN, ONNX or evaluation."""
    common = [sys.executable, "-m", "esci_search.cli"]
    train = common + ["retriever", "train"]
    recipe = [
        "--device",
        "cuda",
        "--batch-size",
        "64",
        "--mini-batch-size",
        "16",
        "--epochs",
        "1",
        "--learning-rate",
        "2e-5",
    ]
    tasks = [
        Task(
            "retriever-profile",
            "profile-mined-s1",
            train + ["--arm", "mined", "--seed", "1", "--profile-steps", "10"] + recipe,
            lambda: _retriever_ready("mined", 1, profile=True),
        )
    ]
    specs = _campaign().specifications()
    twins = [
        s for s in specs if s["variant"] == "label" and s["experiment"] == "original-hybrid-aug"
    ]
    for stage, selected in (
        ("label-twins", twins),
        ("student-matrix", [s for s in specs if s not in twins]),
    ):
        if stage == "student-matrix":
            tasks.append(
                Task(
                    "pool-targets",
                    "cross-fit-fp32-pool-targets",
                    common
                    + [
                        "student",
                        "pool-score",
                        "--pool",
                        str(config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200"),
                        "--device",
                        "cuda",
                        "--threads",
                        "2",
                        "--epochs",
                        "1",
                        "--shard-size",
                        "8192",
                    ],
                    _pool_ready,
                )
            )
        for spec in selected:
            name = f"{spec['variant']}-s{spec['seed']}-{spec['experiment']}"
            tasks.append(
                Task(
                    stage,
                    name,
                    [
                        sys.executable,
                        str(config.REPO_ROOT / "scripts/run_student_campaign.py"),
                        "--device",
                        "cuda",
                        "--max-jobs",
                        "1",
                        "--only",
                        name,
                    ],
                    lambda s=spec: _campaign().completed(s),
                    campaign=True,
                )
            )
    for stage in ("retriever-fits", "catalog-embeddings"):
        for arm in ("in-batch", "labeled-i", "mined"):
            for seed in (1, 2, 3):
                name = f"{arm}-s{seed}"
                if stage == "retriever-fits":
                    argv = train + ["--arm", arm, "--seed", str(seed)] + recipe
                    ready = lambda a=arm, s=seed: _retriever_ready(a, s)
                else:
                    argv = common + [
                        "retriever",
                        "embed",
                        str(config.models_dir() / "retriever-finetuned" / name),
                        "--device",
                        "cuda",
                        "--batch-size",
                        "256",
                        "--shard-size",
                        "8192",
                    ]
                    ready = lambda a=arm, s=seed: _embeddings_ready(a, s)
                tasks.append(Task(stage, name, argv, ready))
    return tasks


def runtime_versions():
    versions = {"python": sys.version, "platform": platform.platform()}
    for name in (
        "torch",
        "transformers",
        "sentence-transformers",
        "numpy",
        "polars",
        "pyarrow",
        "filelock",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def execute(task, minutes, log):
    argv = [*task.argv, "--max-minutes", str(minutes)]
    environment = os.environ.copy()
    for name in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ):
        environment[name] = "2"
    started = time.monotonic()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with Path(log).open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            argv, cwd=config.REPO_ROOT, env=environment, stdout=output, stderr=subprocess.STDOUT
        )
        try:
            returncode = process.wait()
        finally:
            # Do not leave a child still doing setup (before taking gpu.lock) behind an
            # interrupted parent. The enclosing reservation is released only after exit.
            if process.poll() is None:
                process.wait()
    raw = Path(log).read_bytes()
    markers = [
        line.split()[0]
        for line in raw.decode("utf-8", errors="replace").splitlines()
        if line.startswith(("DONE ", "PARTIAL ")) or line in ("DONE", "PARTIAL")
    ]
    return {
        "name": task.name,
        "stage": task.stage,
        "argv": argv,
        "returncode": returncode,
        "marker": markers[-1] if markers else None,
        "started_utc": started_utc,
        "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": time.monotonic() - started,
        "log": str(log),
        "log_sha256": sha(raw),
        "runtime_versions": runtime_versions(),
    }


def run_tasks(tasks, *, deadline, child_minutes, directory, sources, report):
    states = [{"stage": task.stage, "name": task.name, "status": "pending"} for task in tasks]
    report["tasks"].extend(states)
    for task, state in zip(tasks, states, strict=True):
        while True:
            check_sources(sources)
            if task.ready():
                check_sources(sources)
                state["status"] = "complete"
                break
            # Readiness can hash large artifact sets. Recheck the source and then the
            # remaining budget immediately before spawning the actual worker.
            check_sources(sources)
            remaining = (deadline - time.monotonic()) / 60
            if remaining <= 0:
                state["status"] = "partial" if state.get("attempts") else "pending"
                return 1
            state["attempts"] = state.get("attempts", 0) + 1
            log = Path(directory) / f"{len(report['workers']):04d}-{task.stage}-{task.name}.log"
            measurement = execute(task, min(child_minutes, remaining), log)
            report["workers"].append(measurement)
            _json(Path(directory) / "block.json", report)
            check_sources(sources)
            code, marker = measurement["returncode"], measurement["marker"]
            if code and not (task.campaign and code == 1 and marker == "PARTIAL"):
                raise RuntimeError(f"worker refused or failed ({code}): {task.name}; no retry")
            if task.ready():
                check_sources(sources)
                state.clear()
                state.update(stage=task.stage, name=task.name, status="complete")
                break
            if marker == "DONE":
                raise RuntimeError(f"DONE worker lacks a checked finished artifact: {task.name}")
            if marker != "PARTIAL":
                raise RuntimeError(
                    f"worker exited without recognized completion state: {task.name}"
                )
            state["status"] = "partial"
    check_sources(sources)
    return 0


def main(*, wait_minutes=90, block_minutes=360, child_minutes=8, directory=None):
    for value, upper in ((wait_minutes, None), (block_minutes, 360), (child_minutes, 8)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            or (upper and value > upper)
        ):
            raise ValueError("positive finite budgets required; reservation<=360min, child<=8min")
    directory = (
        Path(directory)
        if directory
        else config.results_dir()
        / "completion/research-blocks"
        / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{os.getpid()}")
    )
    if (directory / "block.json").exists():
        raise ValueError("use a new output directory; prior reservation reports are immutable")
    sources, policy = capture_sources(directory)
    report = {
        "format": "esci-research-block-v1",
        "status": "queued",
        "sources": sources,
        "policy_identity": policy["identity"],
        "runtime_versions": runtime_versions(),
        "requested_minutes": block_minutes,
        "child_minutes": child_minutes,
        "completion_scope": "declared checked training/profile/embedding artifacts only; no held-label reads, evaluation, ANN or ONNX jobs; not final-project completion",
        "cost_scope": "one mixed-operation cooperative reservation wall interval; do not add overlapping child operation durations to reservation wall cost",
        "tasks": [],
        "workers": [],
    }
    _json(directory / "block.json", report)
    wait_end, previous = time.monotonic() + wait_minutes * 60, None
    reservation_started = None
    try:
        while time.monotonic() < wait_end:
            holder = gpu.ledger_holder()
            if holder != previous:
                print(f"[research queue] {holder}", flush=True)
                previous = holder
            if holder is not None and holder.lower() == "nobody":
                break
            time.sleep(min(5, max(0, wait_end - time.monotonic())))
        else:
            report["status"] = "wait-expired"
            return 4
        check_sources(sources)
        tasks = planned_tasks(policy)
        report["declared_tasks"] = [{"stage": t.stage, "name": t.name} for t in tasks]
        check_sources(sources)
        with reservation(
            minutes=block_minutes,
            job="fixed student/retriever research campaign; serial bounded workers",
        ) as deadline:
            reservation_started = deadline - block_minutes * 60
            report["status"] = "running"
            started = time.monotonic()
            try:
                code = run_tasks(
                    tasks,
                    deadline=deadline,
                    child_minutes=child_minutes,
                    directory=directory,
                    sources=sources,
                    report=report,
                )
                report["status"] = "complete" if code == 0 else "partial"
                return code
            finally:
                report["reservation_work_wall_seconds"] = time.monotonic() - started
    except KeyboardInterrupt:
        report["status"], report["error"] = (
            "interrupted",
            "controller interrupted; active child awaited before release",
        )
        return 130
    except Exception as error:  # noqa: BLE001 - persist all hard failures, never retry them
        report["status"], report["error"] = "stopped", str(error)
        print(f"[research stopped] {error}", flush=True)
        return 3
    finally:
        if reservation_started is not None:
            report["reservation_wall_seconds"] = time.monotonic() - reservation_started
        _json(directory / "block.json", report)
        print(f"[research {report['status']}] {directory / 'block.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=float, default=90)
    parser.add_argument("--block-minutes", type=float, default=360)
    parser.add_argument("--child-minutes", type=float, default=8)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    sys.exit(
        main(
            wait_minutes=args.wait_minutes,
            block_minutes=args.block_minutes,
            child_minutes=args.child_minutes,
            directory=args.directory,
        )
    )
