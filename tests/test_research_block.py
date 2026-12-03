"""Synthetic serial research reservations; never CUDA, real training or label reads."""

import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture
def runner():
    path = Path(__file__).parents[1] / "scripts/run_research_block.py"
    assert path.exists(), "the reviewed research controller has not been implemented"
    spec = importlib.util.spec_from_file_location("research_block_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def snapshot(runner, tmp_path, monkeypatch):
    root = tmp_path / "repo"
    files = {
        "src/esci_search/student.py": b"student frozen",
        "src/esci_search/retriever_finetune.py": b"retriever frozen",
        "src/esci_search/nested/extra.json": b'{"runtime":"asset"}',
        "scripts/run_research_block.py": b"controller",
        "scripts/run_teacher_block.py": b"reservation",
        "scripts/run_student_campaign.py": b"campaign",
        "scripts/another_runner.ps1": b"other runner",
    }
    for relative, raw in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    policy = {"format": "synthetic", "identity": "frozen identity"}
    policy_raw = json.dumps(policy).encode()
    policy_path = root / "results/retriever_prospective_selection.json"
    policy_path.parent.mkdir(parents=True)
    policy_path.write_bytes(policy_raw)
    monkeypatch.setattr(runner.config, "REPO_ROOT", root)
    monkeypatch.setattr(
        runner,
        "PINNED_SOURCES",
        {
            key: runner.sha(raw)
            for key, raw in files.items()
            if key.startswith("src/") and key.endswith(".py")
        },
    )
    monkeypatch.setattr(runner, "POLICY_SHA256", runner.sha(policy_raw))
    monkeypatch.setattr(runner, "POLICY_IDENTITY", policy["identity"])
    monkeypatch.setattr(runner, "_HELPER_BEFORE_IMPORT", files["scripts/run_teacher_block.py"])
    directory = tmp_path / "block"
    directory.mkdir()
    sources, captured_policy = runner.capture_sources(directory)
    assert captured_policy == policy
    return root, directory, sources, files


def test_full_source_and_actual_runners_are_archived_before_wait(runner, snapshot):
    _, directory, sources, files = snapshot
    for relative, raw in files.items():
        assert (directory / "runtime-source" / relative).read_bytes() == raw
        assert sources[relative] == runner.sha(raw)
    assert "results/retriever_prospective_selection.json" in sources
    runner.check_sources(sources)


def test_additional_pinned_student_policy_is_archived_and_guarded(runner, snapshot, monkeypatch):
    root, directory, _, _ = snapshot
    relative = "results/student_prospective_selection.json"
    path = root / relative
    raw = b'{"selected_seed_rule":"matched S"}'
    path.write_bytes(raw)
    monkeypatch.setattr(
        runner, "PINNED_SOURCES", {**runner.PINNED_SOURCES, relative: runner.sha(raw)}
    )
    sources, _ = runner.capture_sources(directory / "with-student-policy")
    assert sources[relative] == runner.sha(raw)
    assert (directory / "with-student-policy/runtime-source" / relative).read_bytes() == raw
    path.write_bytes(raw + b" ")
    with pytest.raises(RuntimeError, match="source closure changed"):
        runner.check_sources(sources)


@pytest.mark.parametrize("change", ["edit", "add", "delete"])
def test_source_closure_drift_refuses_existing_snapshot(runner, snapshot, change):
    root, _, sources, _ = snapshot
    path = root / "src/esci_search/nested/extra.json"
    if change == "edit":
        path.write_text("changed")
    elif change == "delete":
        path.unlink()
    else:
        (root / "scripts/new_runner.py").write_text("new execution surface")
    with pytest.raises(RuntimeError, match="source closure changed"):
        runner.check_sources(sources)


def test_unapproved_trainer_and_policy_refuse_before_queue(runner, snapshot):
    root, directory, _, _ = snapshot
    (root / "src/esci_search/student.py").write_text("not frozen")
    with pytest.raises(RuntimeError, match="approved"):
        runner.capture_sources(directory / "retry")


def test_policy_byte_change_refuses_before_queue_even_with_same_identity(runner, snapshot):
    root, directory, _, _ = snapshot
    path = root / runner.POLICY_PATH
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="policy"):
        runner.capture_sources(directory / "changed-policy")


def test_exact_stage_order_fixed_grid_and_bounded_cuda_only_commands(runner):
    tasks = runner.planned_tasks({})
    stages = [task.stage for task in tasks]
    assert list(dict.fromkeys(stages)) == [
        "retriever-profile",
        "label-twins",
        "pool-targets",
        "student-matrix",
        "retriever-fits",
        "catalog-embeddings",
    ]
    assert len(tasks) == 44
    assert stages.count("label-twins") == 3
    assert stages.count("student-matrix") == 21
    assert stages.count("retriever-fits") == stages.count("catalog-embeddings") == 9
    assert all("--max-minutes" not in task.argv for task in tasks)
    assert all("index" not in task.argv and "export" not in task.argv for task in tasks)
    assert "--profile-steps" in tasks[0].argv
    assert all("--profile-steps" not in task.argv for task in tasks[1:])
    twins = tasks[1:4]
    for seed, task in enumerate(twins, 1):
        assert task.argv[task.argv.index("--only") + 1] == f"label-s{seed}-original-hybrid-aug"
        assert task.campaign


@pytest.fixture
def execution(runner, snapshot, monkeypatch):
    _, directory, sources, _ = snapshot
    clock = [0.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    state = {"ready": False, "calls": []}
    task = runner.Task("stage", "fit", ["fake-worker"], lambda: state["ready"])
    report = {"tasks": [], "workers": []}
    return directory, sources, clock, state, task, report


def test_partial_zero_exit_resumes_same_task_and_only_checked_artifact_completes(
    runner, execution, monkeypatch
):
    directory, sources, clock, state, task, report = execution

    def worker(task, budget, log):
        state["calls"].append((task.name, budget))
        clock[0] += 1
        state["ready"] = len(state["calls"]) == 2
        return {"returncode": 0, "marker": "DONE" if state["ready"] else "PARTIAL"}

    monkeypatch.setattr(runner, "execute", worker)
    assert (
        runner.run_tasks(
            [task],
            deadline=1000,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
        == 0
    )
    assert state["calls"] == [("fit", 8), ("fit", 8)]
    assert report["tasks"] == [{"stage": "stage", "name": "fit", "status": "complete"}]


def test_done_marker_with_missing_artifact_is_not_completion(runner, execution, monkeypatch):
    directory, sources, _, _, task, report = execution
    monkeypatch.setattr(runner, "execute", lambda *args: {"returncode": 0, "marker": "DONE"})
    with pytest.raises(RuntimeError, match="finished artifact"):
        runner.run_tasks(
            [task],
            deadline=1000,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )


def test_campaign_exit_one_only_resumes_with_explicit_partial_marker(
    runner, execution, monkeypatch
):
    directory, sources, clock, state, task, report = execution
    task.campaign = True

    def worker(*args):
        clock[0] = 60
        state["calls"].append(1)
        return {"returncode": 1, "marker": "PARTIAL"}

    monkeypatch.setattr(runner, "execute", worker)
    assert (
        runner.run_tasks(
            [task],
            deadline=60,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
        == 1
    )
    assert len(state["calls"]) == 1
    assert report["tasks"][0]["status"] == "partial"


@pytest.mark.parametrize("code,marker", [(3, "PARTIAL"), (1, None), (0, None)])
def test_refusal_hard_error_or_missing_marker_never_retries(
    runner, execution, monkeypatch, code, marker
):
    directory, sources, _, state, task, report = execution
    task.campaign = True

    def worker(*args):
        state["calls"].append(1)
        return {"returncode": code, "marker": marker}

    monkeypatch.setattr(runner, "execute", worker)
    with pytest.raises(RuntimeError, match="refused|failed|state"):
        runner.run_tasks(
            [task],
            deadline=1000,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
    assert len(state["calls"]) == 1


def test_remaining_budget_and_deadline_are_checked_between_children(runner, execution, monkeypatch):
    directory, sources, clock, state, task, report = execution

    def worker(task, budget, log):
        state["calls"].append(budget)
        clock[0] = 30
        return {"returncode": 0, "marker": "PARTIAL"}

    monkeypatch.setattr(runner, "execute", worker)
    assert (
        runner.run_tasks(
            [task],
            deadline=30,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
        == 1
    )
    assert state["calls"] == [0.5]


def test_unstarted_later_stage_stays_explicitly_pending(runner, execution, monkeypatch):
    directory, sources, clock, _, task, report = execution
    later = runner.Task("later", "not-started", ["never"], lambda: False)

    def worker(*args):
        clock[0] = 60
        return {"returncode": 0, "marker": "PARTIAL"}

    monkeypatch.setattr(runner, "execute", worker)
    assert (
        runner.run_tasks(
            [task, later],
            deadline=60,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
        == 1
    )
    assert [row["status"] for row in report["tasks"]] == ["partial", "pending"]


def test_source_change_during_child_prevents_resume(runner, execution, monkeypatch):
    directory, sources, _, state, task, report = execution

    def worker(*args):
        state["calls"].append(1)
        (runner.config.REPO_ROOT / "src/esci_search/student.py").write_text("changed during worker")
        return {"returncode": 0, "marker": "PARTIAL"}

    monkeypatch.setattr(runner, "execute", worker)
    with pytest.raises(RuntimeError, match="source closure changed"):
        runner.run_tasks(
            [task],
            deadline=1000,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
    assert len(state["calls"]) == 1


def test_source_change_during_readiness_prevents_any_worker(runner, execution, monkeypatch):
    directory, sources, _, state, task, report = execution

    def readiness():
        (runner.config.REPO_ROOT / "src/esci_search/student.py").write_text(
            "changed during readiness"
        )
        return False

    task.ready = readiness
    monkeypatch.setattr(
        runner,
        "execute",
        lambda *args: state["calls"].append(1) or {"returncode": 3, "marker": None},
    )
    with pytest.raises(RuntimeError, match="source closure changed"):
        runner.run_tasks(
            [task],
            deadline=1000,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
    assert state["calls"] == []


def test_deadline_expires_during_final_source_check_without_launch(runner, execution, monkeypatch):
    directory, sources, clock, state, task, report = execution

    def slow_check(sources):
        clock[0] += 15

    monkeypatch.setattr(runner, "check_sources", slow_check)
    monkeypatch.setattr(
        runner,
        "execute",
        lambda *args: state["calls"].append(1) or {"returncode": 3, "marker": None},
    )
    assert (
        runner.run_tasks(
            [task],
            deadline=30,
            child_minutes=8,
            directory=directory,
            sources=sources,
            report=report,
        )
        == 1
    )
    assert state["calls"] == []


def test_reservation_preflight_refusal_attempted_once_after_archival(runner, snapshot, monkeypatch):
    _, directory, _, _ = snapshot
    attempts = []
    monkeypatch.setattr(runner.gpu, "ledger_holder", lambda: "nobody")
    monkeypatch.setattr(runner, "planned_tasks", lambda policy: [])

    @contextmanager
    def refuse(**kwargs):
        attempts.append(kwargs)
        assert (directory / "queued-sources.json").exists()
        raise RuntimeError("GPU memory preflight is not clear")
        yield  # pragma: no cover

    monkeypatch.setattr(runner, "reservation", refuse)
    assert runner.main(wait_minutes=1, block_minutes=360, directory=directory) == 3
    assert len(attempts) == 1
    assert json.loads((directory / "block.json").read_text())["status"] == "stopped"


def test_foreign_queue_wait_expires_without_any_claim_or_worker(runner, snapshot, monkeypatch):
    _, directory, _, _ = snapshot
    clock = [0.0]
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        runner.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(runner.gpu, "ledger_holder", lambda: "foreign project")
    monkeypatch.setattr(runner, "reservation", lambda **kwargs: pytest.fail("must never claim"))
    assert runner.main(wait_minutes=0.1, directory=directory) == 4
    assert json.loads((directory / "block.json").read_text())["status"] == "wait-expired"


def test_execute_waits_for_interrupted_setup_child_before_releasing_parent(
    runner, tmp_path, monkeypatch
):
    class Child:
        calls = 0

        def wait(self):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt
            return 0

        def poll(self):
            return None if self.calls < 2 else 0

    child = Child()
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: child)
    task = runner.Task("stage", "fit", ["no-real-process"], lambda: False)
    with pytest.raises(KeyboardInterrupt):
        runner.execute(task, 1, tmp_path / "synthetic.log")
    assert child.calls == 2


def test_refuses_replacing_prior_reservation_report(runner, tmp_path):
    (tmp_path / "block.json").write_text('{"status":"complete"}')
    with pytest.raises(ValueError, match="new output directory"):
        runner.main(directory=tmp_path)
    assert json.loads((tmp_path / "block.json").read_text())["status"] == "complete"


def test_real_tiny_cpu_subprocess_records_marker_budget_environment_and_log(runner, tmp_path):
    import sys

    task = runner.Task(
        "synthetic",
        "cpu-only",
        [
            sys.executable,
            "-c",
            "import os,sys; print(os.environ['OMP_NUM_THREADS']); print(sys.argv[1:]); print('PARTIAL fixture')",
        ],
        lambda: False,
    )
    log = tmp_path / "worker.log"
    result = runner.execute(task, 0.5, log)
    assert result["returncode"] == 0 and result["marker"] == "PARTIAL"
    assert result["argv"][-2:] == ["--max-minutes", "0.5"]
    assert log.read_text().splitlines()[0] == "2"
    assert result["log_sha256"] == runner.sha(log.read_bytes())
    assert result["wall_seconds"] > 0
    assert result["runtime_versions"]["python"]


@pytest.fixture
def profile_artifact(runner, tmp_path, monkeypatch):
    from esci_search import retriever_finetune as retriever

    models = tmp_path / "models"
    monkeypatch.setattr(runner.config, "models_dir", lambda: models)
    root = tmp_path / "repo"
    monkeypatch.setattr(runner.config, "REPO_ROOT", root)
    plan = {
        "training_algorithm_sha256": "fixed algorithm",
        "training_preparation": {
            "identity": "fixed pool",
            "positive_examples_per_arm": 20,
            "data_sources": {"query_package_identity": "fixed package"},
            "batch_schedules": [{"seed": 1, "schedule_sha256": "fixed order", "batches": 100}],
        },
    }
    policy = root / runner.POLICY_PATH
    policy.parent.mkdir(parents=True)
    policy.write_text(json.dumps(plan))
    recipe = {
        "arm": "mined",
        "seed": 1,
        "profile_steps": 10,
        "device": "cuda",
        "float32_matmul_precision": "highest",
        "batch_size": 64,
        "mini_batch_size": 16,
        "epochs": 1,
        "learning_rate": 2e-5,
        "code_sha256": "fixed algorithm",
        "pool_identity": "fixed pool",
        "batch_schedule_sha256": "fixed order",
        "full_positive_batches": 100,
        "matched_positive_examples": 20,
        "encoder_package_identity": "fixed package",
    }
    directory = models / "retriever-finetuned/profile-mined-s1"
    (directory / "model").mkdir(parents=True)
    (directory / "model/weights.bin").write_bytes(b"fake weights; no model load")
    files = {"weights.bin": runner.sha((directory / "model/weights.bin").read_bytes())}
    metadata = {
        "status": "profile-complete",
        "recipe": recipe,
        "fingerprint": retriever._identity(recipe),
        "global_step": 10,
        "planned_steps": 10,
        "model_files": files,
        "checkpoint_identity": retriever._identity(files),
    }
    path = directory / "training.json"
    path.write_text(json.dumps(metadata))
    return path, metadata, retriever


def test_profile_completed_requires_exact_ten_steps_and_checksum(runner, profile_artifact):
    path, metadata, retriever = profile_artifact
    assert runner._retriever_ready("mined", 1, profile=True)
    metadata["global_step"] = 9
    path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="10-step"):
        runner._retriever_ready("mined", 1, profile=True)
    metadata["global_step"] = 10
    metadata["recipe"]["pool_identity"] = "another pool"
    metadata["fingerprint"] = retriever._identity(metadata["recipe"])
    path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="10-step"):
        runner._retriever_ready("mined", 1, profile=True)


def test_profile_model_tampering_refuses_even_with_complete_metadata(runner, profile_artifact):
    path, _, _ = profile_artifact
    (path.parent / "model/weights.bin").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="checksum"):
        runner._retriever_ready("mined", 1, profile=True)


@pytest.mark.parametrize("minutes", [0, -1, 361, float("nan"), float("inf")])
def test_invalid_reservation_budget_is_rejected_before_any_queue(runner, minutes):
    with pytest.raises(ValueError):
        runner.main(block_minutes=minutes)
