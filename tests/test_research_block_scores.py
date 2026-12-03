"""Opt-in controller scoring, using synthetic artifacts and no CUDA/model execution."""

import builtins
import json
from types import SimpleNamespace

import polars as pl
import pytest
import test_research_block as controller_fixtures
import test_student_gpu_scores as score_fixtures

from esci_search import runs

# Reuse the existing synthetic publications and resource-free controller fixtures.
runner = controller_fixtures.runner
snapshot = controller_fixtures.snapshot
execution = controller_fixtures.execution
prepared = score_fixtures.prepared
scoring = score_fixtures.scoring


def spec():
    return {
        "variant": "label",
        "seed": 1,
        "experiment": "original-hybrid-aug",
        "objective": "margin-mse",
        "template": "tbc",
        "augmented": True,
    }


def test_opt_in_preserves_all_44_legacy_commands_and_interleaves_24_score_jobs(runner):
    legacy = runner.planned_tasks({})
    tasks = runner.planned_tasks({}, include_student_scores=True)
    assert len(legacy) == 44 and len(tasks) == 70
    assert [
        (t.stage, t.name, t.argv)
        for t in tasks
        if t.stage not in ("student-parity", "student-scores")
    ] == [(t.stage, t.name, t.argv) for t in legacy]
    assert [t.stage for t in tasks[:8]] == [
        "retriever-profile",
        "label-twins",
        "label-twins",
        "label-twins",
        "student-parity",
        "student-scores",
        "student-scores",
        "student-scores",
    ]
    assert [t.name for t in tasks if t.stage == "student-parity"] == ["scalar64", "class-ce64"]
    assert len([t for t in tasks if t.stage == "student-scores"]) == 24
    for i, task in enumerate(tasks):
        if task.stage != "student-matrix":
            continue
        after = tasks[i + 1 : i + 3]
        if task.name == "label-s1-original-hybrid-class-ce":
            assert [t.stage for t in after] == ["student-parity", "student-scores"]
        else:
            assert after[0].stage == "student-scores"
            assert after[0].name == task.name
    for task in tasks:
        if task.stage not in ("student-parity", "student-scores"):
            continue
        assert task.argv[1:4] == ["-m", "esci_search.cli", "student-gpu-scores"]
        assert "--max-minutes" not in task.argv
        assert task.argv[task.argv.index("--threads") + 1] == "2"
        if task.stage == "student-scores":
            assert task.argv[task.argv.index("--splits") + 1] == "dev,test"
            assert "--parity" in task.argv
        else:
            assert task.argv[task.argv.index("--seed") + 1] == "1"
            assert task.argv[task.argv.index("--queries") + 1] == "64"


@pytest.fixture
def score_sources(runner, snapshot, monkeypatch):
    root, directory, _, _ = snapshot
    relative = "results/student_prospective_selection.json"
    raw = b'{"seed_rule":"synthetic matched seed"}'
    (root / relative).write_bytes(raw)
    monkeypatch.setattr(
        runner,
        "PINNED_SOURCES",
        {
            **runner.PINNED_SOURCES,
            relative: runner.sha(raw),
        },
    )
    pins = {}
    for name in runner.SCORE_PINNED_SOURCES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = ("synthetic frozen " + name).encode()
        path.write_bytes(raw)
        pins[name] = runner.sha(raw)
    monkeypatch.setattr(runner, "SCORE_PINNED_SOURCES", pins)
    return root, directory


def test_opt_in_archives_all_four_policies_and_actual_scorer_before_wait(runner, score_sources):
    root, directory = score_sources
    sources, _ = runner.capture_sources(directory / "scores", include_student_scores=True)
    expected = {
        runner.POLICY_PATH,
        "results/student_prospective_selection.json",
        "results/operating_point_prospective_policy.json",
        "results/student_scoring_prospective_policy.json",
    }
    assert expected <= set(sources)
    for name in runner.SCORE_PINNED_SOURCES:
        assert (directory / "scores/runtime-source" / name).read_bytes() == (
            root / name
        ).read_bytes()
    runner.check_sources(sources)


@pytest.mark.parametrize(
    "name",
    [
        "results/operating_point_prospective_policy.json",
        "results/student_scoring_prospective_policy.json",
        "src/esci_search/student_gpu_scores.py",
    ],
)
def test_score_source_or_policy_change_refuses_before_queue_and_after_archive(
    runner, score_sources, monkeypatch, name
):
    root, directory = score_sources
    sources, _ = runner.capture_sources(directory / "scores", include_student_scores=True)
    path = root / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(RuntimeError, match="source closure changed"):
        runner.check_sources(sources)
    monkeypatch.setattr(runner.gpu, "ledger_holder", lambda: pytest.fail("queued stale source"))
    with pytest.raises(RuntimeError, match="approved|frozen"):
        runner.main(directory=directory / "refusal", include_student_scores=True)


@pytest.fixture
def score_artifacts(runner, scoring, tmp_path, monkeypatch):
    m, state, _, policy = scoring
    gate = tmp_path / "scalar64.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    assert m.score(
        "label", 1, experiment="original-hybrid-aug", parity_path=gate, policy_path=policy
    )
    monkeypatch.setattr(runner, "_campaign", lambda: SimpleNamespace(completed=lambda s: True))
    monkeypatch.setattr(m, "cuda_info", lambda: pytest.fail("parent touched CUDA"))
    monkeypatch.setattr(m, "gpu_session", lambda *_: pytest.fail("parent acquired GPU"))
    monkeypatch.setattr(m, "TorchScorer", lambda *a, **k: pytest.fail("parent loaded model"))
    return m, state, policy, gate


def test_ready_uses_actual_score_and_parity_proofs_without_importing_torch_or_cuda(
    runner, score_artifacts, monkeypatch
):
    _, _, policy, gate = score_artifacts
    original = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            pytest.fail("readiness imported Torch/CUDA")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert runner._student_parity_ready("raw_scalar", gate, policy_path=policy)
    assert runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)


@pytest.mark.parametrize("change", ["backend", "fingerprint", "schedule", "identity", "policy"])
def test_completed_score_with_wrong_sidecar_contract_is_hard_refusal(
    runner, score_artifacts, change
):
    _, _, policy, gate = score_artifacts
    path = runs.run_path("A", "test", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32")
    sidecar = path.with_suffix(".json")
    value = json.loads(sidecar.read_bytes())
    if change == "backend":
        value["config"]["backend"] = "torch-cpu-fp32"
    elif change == "fingerprint":
        value["model_ids"]["training_fingerprint"] = "foreign weights"
    elif change == "schedule":
        value["config"]["training"]["stop_at"] += 1
    elif change == "identity":
        value["config"]["score_identity"] = "another input/order"
    else:
        value["config"]["policy_sha256"] = "another policy"
    sidecar.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="provenance|contract"):
        runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)


@pytest.mark.parametrize("change", ["missing", "wrong_keys", "order", "nonfinite", "hash"])
def test_rehashed_incomplete_or_tampered_full_scores_are_not_ready(runner, score_artifacts, change):
    m, _, policy, gate = score_artifacts
    path = runs.run_path("A", "test", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32")
    sidecar = path.with_suffix(".json")
    frame = pl.read_parquet(path)
    if change == "missing":
        frame = frame.head(frame.height - 1)
    elif change == "wrong_keys":
        frame = frame.with_columns((pl.col("query_id") + 9000).alias("query_id"))
    elif change == "order":
        frame = frame.reverse()
    elif change == "nonfinite":
        frame = frame.with_columns(pl.lit(float("nan")).alias("score"))
    frame.write_parquet(path)
    value = json.loads(sidecar.read_bytes())
    value["sha256"] = "bad hash" if change == "hash" else m.sha256(path)
    sidecar.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="checksum|coverage|finite|order"):
        runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)


def test_partial_report_and_pending_run_resume_but_false_complete_refuses(runner, score_artifacts):
    _, _, policy, gate = score_artifacts
    raw = gate.read_bytes()
    value = json.loads(raw)
    value["status"] = "partial"
    gate.write_text(json.dumps(value))
    assert not runner._student_parity_ready("raw_scalar", gate, policy_path=policy)
    gate.write_bytes(raw)
    path = runs.run_path("A", "test", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32")
    path.with_suffix(".json").rename(path.with_suffix(".json.pending"))
    assert not runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)
    path.with_suffix(".json.pending").unlink()
    with pytest.raises(ValueError, match="incomplete|sidecar"):
        runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)


def test_partial_gate_or_pending_run_with_foreign_provenance_is_not_a_missing_artifact(
    runner, score_artifacts
):
    _, _, policy, gate = score_artifacts
    original = gate.read_bytes()
    value = json.loads(original)
    value["status"] = "partial"
    value["contract"]["policy_sha256"] = "foreign policy"
    gate.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="parity|policy|contract"):
        runner._student_parity_ready("raw_scalar", gate, policy_path=policy)
    gate.write_bytes(original)
    path = runs.run_path("A", "test", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32")
    sidecar = path.with_suffix(".json")
    value = json.loads(sidecar.read_bytes())
    value["config"]["backend"] = "foreign backend"
    path.with_suffix(".json.pending").write_text(json.dumps(value))
    sidecar.unlink()
    with pytest.raises(ValueError, match="provenance|contract"):
        runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)


def test_class_ce_gate_cannot_claim_scalar_or_another_seed_gate(runner, score_artifacts):
    _, _, policy, gate = score_artifacts
    with pytest.raises(ValueError, match="seed1|checkpoint|kind"):
        runner._student_parity_ready("expected_gain", gate, policy_path=policy)
    value = json.loads(gate.read_bytes())
    value["contract"]["model"]["seed"] = 2
    gate.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="seed1|checkpoint"):
        runner._student_parity_ready("raw_scalar", gate, policy_path=policy)


def test_consistently_rehashed_parity_report_cannot_replace_device_cache_evidence(
    runner, score_artifacts
):
    m, _, policy, gate = score_artifacts
    value = json.loads(gate.read_bytes())
    for row in value["records"]:
        row["cpu_scores"] = row["cuda_scores"] = [v + 10 for v in row["cpu_scores"]]
    value["comparison"] = m.parity_summary(value["records"])
    gate.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="parity|cache|proof"):
        runner._student_parity_ready("raw_scalar", gate, policy_path=policy)


def test_complete_fit_is_not_accepted_without_fixed_campaign_recipe(
    runner, score_artifacts, monkeypatch
):
    _, _, policy, gate = score_artifacts

    def foreign_recipe(_):
        raise ValueError("foreign fixed training recipe")

    monkeypatch.setattr(runner, "_campaign", lambda: SimpleNamespace(completed=foreign_recipe))
    with pytest.raises(ValueError, match="training recipe"):
        runner._student_scores_ready(spec(), parity_path=gate, policy_path=policy)


def test_completed_fits_score_before_advancing_and_partial_deadline_has_no_false_done(
    runner, execution, monkeypatch
):
    directory, sources, clock, state, _, report = execution
    original = runner._campaign()
    monkeypatch.setattr(
        runner,
        "_campaign",
        lambda: SimpleNamespace(specifications=original.specifications, completed=lambda s: True),
    )
    monkeypatch.setattr(runner, "_student_parity_ready", lambda *a, **k: True)
    monkeypatch.setattr(runner, "_student_scores_ready", lambda *a, **k: False)
    monkeypatch.setattr(runner, "_retriever_ready", lambda *a, **k: True)
    tasks = runner.planned_tasks({}, include_student_scores=True)

    def child(task, minutes, log):
        state["calls"].append((task.stage, task.name, minutes))
        clock[0] = 30
        return {"returncode": 0, "marker": "PARTIAL"}

    monkeypatch.setattr(runner, "execute", child)
    assert (
        runner.run_tasks(
            tasks, deadline=30, child_minutes=8, directory=directory, sources=sources, report=report
        )
        == 1
    )
    assert state["calls"] == [("student-scores", "label-s1-original-hybrid-aug", 0.5)]
    assert report["tasks"][5]["status"] == "partial"
    assert report["tasks"][6]["status"] == "pending"


def test_score_worker_foreign_refusal_stops_once_and_done_without_proof_refuses(
    runner, execution, monkeypatch
):
    directory, sources, _, state, _, report = execution
    task = runner.Task("student-scores", "label-s1", ["fake"], lambda: False)
    for code, marker in ((3, "PARTIAL"), (0, "DONE")):
        state["calls"].clear()

        def child(*_, code=code, marker=marker):
            state["calls"].append(1)
            return {"returncode": code, "marker": marker}

        monkeypatch.setattr(runner, "execute", child)
        with pytest.raises(RuntimeError, match="refused|finished artifact"):
            runner.run_tasks(
                [task],
                deadline=1000,
                child_minutes=8,
                directory=directory,
                sources=sources,
                report=report,
            )
        assert state["calls"] == [1]
