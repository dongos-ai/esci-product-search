"""Queue one <=6-hour cooperative research reservation; never read labels or run ANN jobs.

Children remain the existing checkpointed commands, each bounded to <=8 minutes. Repeat this
controller after PARTIAL. A refusal, hard error or changed source closure stops immediately.
Opt in to interleaved canonical CUDA-FP32 score artifacts and their numeric parity gates.
Completion describes only the declared checked artifacts, never the whole project.
Example: uv run python scripts/run_research_block.py --wait-minutes 90 --block-minutes 360
Add --include-student-scores only after review/integration of the separate score producer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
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
SCORE_POLICY_PATH = "results/student_scoring_prospective_policy.json"
SCORE_PINNED_SOURCES = {
    "src/esci_search/student_gpu_scores.py": "24583771622cf1220d36348d603e34ab094dc0cf9bc77f9e17541d487e3b6f1a",
    "src/esci_search/commands/student_gpu_scores.py": "2823bea0b5a9e470f12759d3ae31b85c73840b81bba8509a98bc027d141d856b",
    "results/operating_point_prospective_policy.json": "3611c8f5a665dc4dbf8103229494d304bc841d60132a8e415dd8fa5eaa7a6e03",
    SCORE_POLICY_PATH: "3f79a303a6960021e5f934c6e5584ce8237107a0200465d85630087676846282",
}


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


def source_paths(*, include_student_scores=False):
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
    pins = PINNED_SOURCES | (SCORE_PINNED_SOURCES if include_student_scores else {})
    return sorted({*paths, root / POLICY_PATH, *(root / name for name in pins)})


def _current_sources(*, include_student_scores=False):
    return {
        p.relative_to(config.REPO_ROOT).as_posix(): sha(p.read_bytes())
        for p in source_paths(include_student_scores=include_student_scores)
    }


def check_sources(sources):
    if _current_sources(include_student_scores=SCORE_POLICY_PATH in sources) != sources:
        raise RuntimeError("research source closure changed; no further worker permitted")


def capture_sources(directory, *, include_student_scores=False):
    """Capture exact bytes before queueing; additions and deletions are part of the closure."""
    captured = {
        p.relative_to(config.REPO_ROOT).as_posix(): p.read_bytes()
        for p in source_paths(include_student_scores=include_student_scores)
    }
    sources = {name: sha(raw) for name, raw in captured.items()}
    pins = PINNED_SOURCES | (SCORE_PINNED_SOURCES if include_student_scores else {})
    for name, checksum in pins.items():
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


def _student_parity_path(score_kind):
    if score_kind not in ("raw_scalar", "expected_gain"):
        raise ValueError("unknown fixed student score kind")
    return (
        config.results_dir()
        / "completion/student-cuda-parity"
        / ("class-ce64.json" if score_kind == "expected_gain" else "scalar64.json")
    )


def _student_parity_context(score_kind, path=None, *, policy_path=None):
    """Verify on CPU, using recorded device identity; actual workers recheck their device."""
    from esci_search import student_gpu_scores as scores

    path = Path(path or _student_parity_path(score_kind))
    if not path.exists():
        return None
    snapshot = scores.Snapshot()
    report = json.loads(snapshot.capture(path))
    if report.get("format") != "esci-student-cuda-parity-v1" or report.get("status") not in (
        "complete",
        "partial",
    ):
        raise ValueError("unexpected parity report format/status")
    expected = (
        "original-hybrid-class-ce" if score_kind == "expected_gain" else "original-hybrid-aug"
    )
    model = report["contract"]["model"]
    if any(
        model.get(k) != v
        for k, v in {
            "variant": "label",
            "seed": 1,
            "experiment": expected,
            "score_kind": score_kind,
        }.items()
    ):
        raise ValueError("parity must use the declared actual seed1 label checkpoint/score kind")
    runtime = scores.runtime_identity(report["contract"]["runtime_identity"]["gpu"], snapshot, 2)
    policy_sha = scores._policy(policy_path, snapshot)
    contract = report["contract"]
    if (
        contract.get("runtime_identity") != runtime
        or contract.get("policy_sha256") != policy_sha
        or contract.get("backend") != scores.BACKEND
        or contract.get("n_queries") != 64
    ):
        raise ValueError("parity source/runtime/policy contract differs from fixed gate")
    if report["status"] == "partial":
        summary, _ = scores._training("label", 1, expected, snapshot)
        if scores._model_record(summary) != model:
            raise ValueError("partial parity checkpoint provenance changed")
        current_inputs = {k: snapshot.pin(p) for k, p in scores._input_paths("dev").items()}
        if current_inputs != contract.get("inputs"):
            raise ValueError("partial parity dev input snapshot changed")
        if scores.parity_summary(report["records"]) != report.get("comparison"):
            raise ValueError("partial parity numeric report is inconsistent")
        snapshot.check()
        return None
    parity_sha = scores._require_parity(path, runtime, policy_sha, score_kind, snapshot)
    snapshot.check()
    return scores, snapshot, runtime, policy_sha, parity_sha


def _student_parity_ready(score_kind, path=None, *, policy_path=None):
    return _student_parity_context(score_kind, path, policy_path=policy_path) is not None


def _student_scores_ready(spec, *, parity_path=None, policy_path=None):
    """Validate complete A dev+test score bytes and provenance without a model/CUDA context."""
    if not _campaign().completed(spec):
        return False
    kind = "expected_gain" if spec["objective"] == "class-ce" else "raw_scalar"
    context = _student_parity_context(kind, parity_path, policy_path=policy_path)
    if context is None:
        return False
    scores, snapshot, runtime, policy_sha, parity_sha = context
    variant, seed, experiment = (spec[k] for k in ("variant", "seed", "experiment"))
    summary, _ = scores._training(variant, seed, experiment, snapshot)
    model = scores._model_record(summary)
    if model["score_kind"] != kind:
        raise ValueError("score kind differs from the fixed student objective")
    # This is the frozen score() metadata recipe, exercised against its actual synthetic
    # publication in tests. No runtime/device discovery or inference is used here.
    shared = {
        "training": summary["recipe"],
        "backend": scores.BACKEND,
        "runtime_identity": runtime,
        "scoring_closure_sha256": scores._digest(runtime),
        "policy_sha256": policy_sha,
        "parity_sha256": parity_sha,
        "batch_size": scores.BATCH_SIZE,
        "threads": 2,
        "template": model["template"],
        "max_length": 64,
        "quantized": False,
        "batching": "one query at a time, product_id order",
        "score_kind": kind,
    }
    system = scores.student.score_system_name(
        variant, seed, experiment=experiment, score_tag=scores.TAG
    )
    complete = True
    for split in ("dev", "test"):
        path = scores.runs.run_path("A", split, system)
        sidecar, pending = path.with_suffix(".json"), path.with_suffix(".json.pending")
        if not path.exists() and not sidecar.exists() and not pending.exists():
            complete = False
            continue
        if (sidecar.exists() and not path.exists()) or (
            not sidecar.exists() and not pending.exists()
        ):
            raise ValueError("completed student score run/sidecar is incomplete")
        frame, inputs = scores.load_inputs(split, model["template"])
        scores._pin_inputs(split, inputs, snapshot)
        contract = {
            **shared,
            "model": model,
            "inputs": inputs,
            "pairs_sha256": scores.teacher.pairs_sha256(frame),
            "texts_sha256": scores.teacher.texts_sha256(frame["query"], frame["doc"]),
        }
        expected = {
            "system": system,
            "protocol": "A",
            "split": split,
            "rung": "L7",
            "seed": seed,
            "n_rows": frame.height,
            "n_queries": frame["query_id"].n_unique(),
            "description": f"{variant} original student, eager CUDA FP32, {model['template']}/64",
            "config": {
                **shared,
                "score_identity": scores._digest(contract),
                "score_inputs": inputs,
            },
            "model_ids": {
                "checkpoint_sha256": summary["source_final"]["sha256"],
                "training_fingerprint": summary["fingerprint"],
            },
        }
        saved = json.loads(snapshot.capture(sidecar if sidecar.exists() else pending))
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError("student score run provenance/contract differs from fixed campaign")
        if path.exists():
            raw = snapshot.capture(path)
            if sha(raw) != saved.get("sha256"):
                raise ValueError("student score run checksum differs from sidecar")
            import polars as pl

            scores._validate_output(pl.read_parquet(io.BytesIO(raw)), frame)
        if not path.exists() or not sidecar.exists():
            complete = False  # Only the locked worker recovers a valid pending publication.
    snapshot.check()
    return complete


def _student_score_tasks(specs):
    common = [sys.executable, "-m", "esci_search.cli", "student-gpu-scores"]
    tasks = []
    for spec in specs:
        kind = "expected_gain" if spec["objective"] == "class-ce" else "raw_scalar"
        name = f"{spec['variant']}-s{spec['seed']}-{spec['experiment']}"
        path = _student_parity_path(kind)
        tasks.append(
            Task(
                "student-scores",
                name,
                common
                + [
                    "score",
                    "--variant",
                    spec["variant"],
                    "--seed",
                    str(spec["seed"]),
                    "--experiment",
                    spec["experiment"],
                    "--threads",
                    "2",
                    "--policy",
                    str(config.REPO_ROOT / SCORE_POLICY_PATH),
                    "--parity",
                    str(path),
                    "--splits",
                    "dev,test",
                ],
                lambda s=spec: _student_scores_ready(s),
            )
        )
    return tasks


def _student_parity_task(score_kind):
    expected = (
        "original-hybrid-class-ce" if score_kind == "expected_gain" else "original-hybrid-aug"
    )
    return Task(
        "student-parity",
        "class-ce64" if score_kind == "expected_gain" else "scalar64",
        [
            sys.executable,
            "-m",
            "esci_search.cli",
            "student-gpu-scores",
            "parity",
            "--variant",
            "label",
            "--seed",
            "1",
            "--experiment",
            expected,
            "--threads",
            "2",
            "--queries",
            "64",
            "--policy",
            str(config.REPO_ROOT / SCORE_POLICY_PATH),
            "--out",
            str(_student_parity_path(score_kind)),
        ],
        lambda: _student_parity_ready(score_kind),
    )


def planned_tasks(policy, *, include_student_scores=False):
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
            if include_student_scores and stage == "student-matrix":
                if spec["experiment"] == "original-hybrid-class-ce" and spec["seed"] == 1:
                    tasks.append(_student_parity_task("expected_gain"))
                tasks.extend(_student_score_tasks([spec]))
        if include_student_scores and stage == "label-twins":
            tasks.append(_student_parity_task("raw_scalar"))
            tasks.extend(_student_score_tasks(twins))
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
        "tokenizers",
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


def main(
    *,
    wait_minutes=90,
    block_minutes=360,
    child_minutes=8,
    directory=None,
    include_student_scores=False,
):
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
    sources, policy = capture_sources(directory, include_student_scores=include_student_scores)
    report = {
        "format": "esci-research-block-v1",
        "status": "queued",
        "sources": sources,
        "policy_identity": policy["identity"],
        "runtime_versions": runtime_versions(),
        "requested_minutes": block_minutes,
        "child_minutes": child_minutes,
        "include_student_scores": include_student_scores,
        "completion_scope": "declared checked training/profile/embedding artifacts"
        + (
            " plus canonical CUDA-FP32 dev/test scores and numeric gates"
            if include_student_scores
            else ""
        )
        + "; no held-label reads, relevance metrics, ANN or ONNX jobs; not final-project completion",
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
        tasks = (
            planned_tasks(policy, include_student_scores=True)
            if include_student_scores
            else planned_tasks(policy)
        )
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
    parser.add_argument(
        "--include-student-scores",
        action="store_true",
        help="interleave checked CUDA-FP32 dev/test scores and both numeric gates",
    )
    args = parser.parse_args()
    sys.exit(
        main(
            wait_minutes=args.wait_minutes,
            block_minutes=args.block_minutes,
            child_minutes=args.child_minutes,
            directory=args.directory,
            include_student_scores=args.include_student_scores,
        )
    )
