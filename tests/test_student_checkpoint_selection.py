"""The fixed student choice cannot turn a matched control into a selected winner."""

import importlib.util
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import Timeout


@pytest.fixture
def selector(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    path = scripts / "select_student_checkpoint.py"
    assert path.is_file(), "student checkpoint selection helper is missing"
    spec = importlib.util.spec_from_file_location("student_checkpoint_selection_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_primary_uses_middle_unrounded_value_and_control_keeps_same_seed(selector):
    result = selector.choose_checkpoint(
        {1: 0.81, 2: 0.81000000000001, 3: 0.79},
        {1: 0.80, 2: 0.87, 3: 0.85},
        teacher_ni_passed=True,
    )
    assert result["primary_seed"] == result["matched_control_seed"] == 1
    assert result["label_median_seed"] == 3
    assert result["serving_variant"] == "distilled" and result["serving_seed"] == 1
    assert result["fallback_reason"] is None


@pytest.mark.parametrize(
    "ni_passed,label_median,fallback",
    [(True, 0.85, False), (False, 0.82, False), (False, 0.819, False), (False, 0.821, True)],
)
def test_fallback_requires_both_failed_ni_and_strictly_higher_label_median(
    selector, ni_passed, label_median, fallback
):
    result = selector.choose_checkpoint(
        {1: 0.81, 2: 0.82, 3: 0.83},
        {1: label_median - 0.01, 2: label_median + 0.01, 3: label_median},
        teacher_ni_passed=ni_passed,
    )
    assert (result["serving_variant"] == "label") == fallback
    assert result["matched_control_seed"] == 2
    assert result["serving_seed"] == (3 if fallback else 2)
    assert bool(result["fallback_reason"]) == fallback


def test_exact_tie_uses_prospective_middle_of_value_seed_order(selector):
    result = selector.choose_checkpoint(
        {1: 0.8, 2: 0.8, 3: 0.8}, {1: 0.7, 2: 0.7, 3: 0.7}, teacher_ni_passed=False
    )
    assert result["primary_seed"] == result["label_median_seed"] == 2


@pytest.mark.parametrize(
    "values",
    [
        {1: 0.8, 2: 0.9},
        {1: 0.8, 2: 0.9, 3: math.nan},
        {1: 0.8, 2: 0.9, 3: math.inf},
        {1: 0.8, 2: 0.9, 3: True},
    ],
)
def test_incomplete_or_nonfinite_three_seed_evidence_refuses_selection(selector, values):
    with pytest.raises(ValueError):
        selector.choose_checkpoint(values, {1: 0.7, 2: 0.8, 3: 0.9}, teacher_ni_passed=False)


@pytest.fixture
def actual_dev_fixture(selector, monkeypatch, tmp_path):
    import polars as pl
    import run_research_block as controller

    from esci_search import config, evaluator, runs, student, student_gpu_scores

    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    monkeypatch.setattr(config, "REPO_ROOT", repo)
    monkeypatch.setattr(config, "data_root", lambda: data)
    config.prepared_dir().mkdir(parents=True)
    rows = [
        (q, p, f"query{q}", f"query{q}", "behavioral", "dev", label)
        for q in range(1, 7)
        for p, label in (("a", "E"), ("b", "S"), ("c", "I"))
    ]
    prepared = pl.DataFrame(
        rows,
        schema=["query_id", "product_id", "query", "query_norm", "source", "role", "esci_label"],
        orient="row",
    )
    prepared.write_parquet(config.prepared_dir() / "us_train_dev.parquet")
    prepared.drop("esci_label", "role").write_parquet(
        config.prepared_dir() / "us_test_candidates.parquet"
    )
    qrels = prepared.select("query_id", "product_id", "esci_label")

    def write(system, scores, meta=None):
        frame = prepared.select("query_id", "product_id").with_columns(
            pl.Series("score", scores * 6, dtype=pl.Float64)
        )
        path = runs.write_run(frame, protocol="A", split="dev", system=system, meta=meta)
        return path, float(evaluator.evaluate_frame(frame, qrels)["ndcg"].mean())

    teacher_path, teacher_mean = write("L6-teacher", [3.0, 2.0, 1.0])
    bm25_path, bm25_mean = write("L1-bm25-tuned", [1.0, 2.0, 3.0])
    specs = [
        {"variant": v, "seed": s, "experiment": "original-hybrid-aug"}
        for v in ("distilled", "label")
        for s in (1, 2, 3)
    ]
    for spec in specs:
        system = student.score_system_name(**spec, score_tag=student_gpu_scores.TAG)
        recipe = {"variant": spec["variant"], "seed": spec["seed"]}
        write(
            system,
            [2.0, 3.0, 1.0] if spec["variant"] == "distilled" else [3.0, 2.0, 1.0],
            {
                "seed": spec["seed"],
                "model_ids": {
                    "training_fingerprint": "synthetic-fit",
                    "checkpoint_sha256": "synthetic-weights",
                },
                "config": {"training": recipe},
            },
        )
        dev_path = runs.run_path("A", "dev", system)
        runs.write_run(pl.read_parquet(dev_path), protocol="A", split="test", system=system)
        directory = student.model_dir(**spec)
        directory.mkdir(parents=True)
        (directory / "train_summary.json").write_text(
            json.dumps({"recipe": recipe}), encoding="utf-8"
        )
    budget = {
        "teacher_run_sha256": runs._sha256(teacher_path),
        "bm25_run_sha256": runs._sha256(bm25_path),
    }
    budget_path = repo / "results/compression_budget_dev.json"
    budget_path.parent.mkdir(parents=True)
    budget_path.write_text(json.dumps(budget), encoding="utf-8")
    operating = {
        "inputs": {"results\\compression_budget_dev.json": runs._sha256(budget_path)},
        "margins": {"protocol_A": {"delta_distill": (teacher_mean - bm25_mean) * 0.1 * 0.75}},
    }
    policies = {}
    for relative in selector.POLICIES:
        path = repo / relative
        path.write_text(
            json.dumps(operating if "operating_point" in relative else {}), encoding="utf-8"
        )
        policies[relative] = runs._sha256(path)
    monkeypatch.setattr(selector, "POLICIES", policies)
    monkeypatch.setattr(controller, "source_paths", lambda **kwargs: [])
    monkeypatch.setattr(
        controller, "_campaign", lambda: SimpleNamespace(specifications=lambda: specs)
    )
    monkeypatch.setattr(controller, "_student_scores_ready", lambda spec: True)
    return SimpleNamespace(selector=selector, controller=controller, repo=repo, specs=specs)


def test_actual_synthetic_dev_pipeline_and_immutable_receipt_reuse(actual_dev_fixture, tmp_path):
    selector = actual_dev_fixture.selector
    report = selector.build_report()
    assert report["n_queries"] == 6 and report["test_labels_read"] is False
    assert report["choice"]["primary_seed"] == report["choice"]["matched_control_seed"] == 2
    assert report["choice"]["serving_variant"] == "label"
    target = tmp_path / "selection.json"
    first = selector.publish(report, target)
    assert selector.publish(selector.build_report(), target) == first


def test_actual_pipeline_refuses_missing_canonical_scores_and_modified_policy(
    actual_dev_fixture, monkeypatch
):
    fixture = actual_dev_fixture
    monkeypatch.setattr(fixture.controller, "_student_scores_ready", lambda spec: spec["seed"] != 3)
    with pytest.raises(fixture.selector.MissingPrerequisite):
        fixture.selector.build_report()
    policy = fixture.repo / next(iter(fixture.selector.POLICIES))
    policy.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="policy bytes"):
        fixture.selector.build_report()


def test_training_summary_change_during_final_readiness_refuses_receipt(
    actual_dev_fixture, monkeypatch
):
    from esci_search import student

    fixture = actual_dev_fixture
    calls = 0

    def changed(spec):
        nonlocal calls
        calls += 1
        if calls == 7:
            path = student.model_dir(**fixture.specs[0]) / "train_summary.json"
            path.write_text('{"recipe":{"changed":true}}', encoding="utf-8")
        return True

    monkeypatch.setattr(fixture.controller, "_student_scores_ready", changed)
    with pytest.raises(ValueError, match="changed during preparation"):
        fixture.selector.build_report()


def test_concurrent_publication_cannot_overwrite_an_already_published_choice(
    selector, monkeypatch, tmp_path
):
    target = tmp_path / "selection.json"
    observed_absent, resume_b = threading.Event(), threading.Event()
    original_exists = Path.exists

    def exists(path):
        result = original_exists(path)
        if path == target and threading.current_thread().name == "selection-B" and not result:
            observed_absent.set()
            assert resume_b.wait(3)
        return result

    def report(label):
        body = {"choice": label, "source_hashes": {}}
        body["identity"] = selector.hashlib.sha256(
            json.dumps(body, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        return body

    monkeypatch.setattr(Path, "exists", exists)
    outcomes = {}

    def publish(label):
        try:
            selector.publish(report(label), target)
            outcomes[label] = "published"
        except (ValueError, Timeout) as error:
            outcomes[label] = type(error).__name__

    thread = threading.Thread(target=publish, args=("B",), name="selection-B")
    thread.start()
    assert observed_absent.wait(3)
    publish("A")
    resume_b.set()
    thread.join(3)
    assert not thread.is_alive()
    assert list(outcomes.values()).count("published") == 1


def test_publication_rechecks_source_bytes_and_cannot_replace_a_captured_input(
    actual_dev_fixture, tmp_path
):
    fixture = actual_dev_fixture
    report = fixture.selector.build_report()
    policy = fixture.repo / next(iter(fixture.selector.POLICIES))
    before = policy.read_bytes()
    with pytest.raises(ValueError, match="cannot replace"):
        fixture.selector.publish(report, policy)
    assert policy.read_bytes() == before
    policy.write_bytes(before + b" ")
    output = tmp_path / "changed-source.json"
    with pytest.raises(ValueError, match="source changed"):
        fixture.selector.publish(report, output)
    assert not output.exists()


def test_modified_choice_cannot_reuse_an_old_report_identity(actual_dev_fixture, tmp_path):
    report = actual_dev_fixture.selector.build_report()
    report["choice"]["primary_seed"] = 1
    with pytest.raises(ValueError, match="identity"):
        actual_dev_fixture.selector.publish(report, tmp_path / "forged.json")
