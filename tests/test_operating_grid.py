"""Synthetic prospective-grid selection and captured benchmark evidence; no models or labels."""

import copy
import importlib
import json
from pathlib import Path

import pytest


def module():
    return importlib.import_module("esci_search.operating_grid")


def cells():
    m = module()
    result = []
    for upstream in ("ltr", "no_ltr"):
        for k in (10, 20, 50):
            for length in (32, 64, 128):
                for precision in ("fp32", "int8"):
                    cell = {
                        "upstream": upstream,
                        "k": k,
                        "length": length,
                        "precision": precision,
                        "bundle_id": "a" * 24,
                        "checkpoint": "b" * 64,
                    }
                    cell["cell_id"] = m.cell_id(cell)
                    cell.update(
                        status="measured",
                        failure_reason=None,
                        p95_ms=200.0,
                        protocol_a_ndcg=0.85,
                        clustered_dcg_lower=1.1,
                        clustered_dcg_upper=3.9,
                        timing_scope="in_process",
                        acceptance_rate=None,
                        source_hashes={"proof": "c" * 64},
                        screens={
                            "teacher_distill": True,
                            "teacher_total": True,
                            "l4_total": True,
                            "a_tost": True,
                            "robust_b": True,
                        },
                    )
                    result.append(cell)
    return result


def selected(report):
    return next(c for c in report["cells"] if c["cell_id"] == report["selected_cell_id"])


def test_fixed_grid_selection_prefers_goals_then_exact_tie_order_and_reports_trials():
    m = module()
    report = m.select(cells(), bm25_lower=1.0, bm25_upper=3.8)
    assert report["status"] == "complete" and len(report["cells"]) == 36
    got = selected(report)
    assert (got["upstream"], got["precision"], got["k"], got["length"]) == (
        "no_ltr",
        "fp32",
        10,
        32,
    )
    assert report["selection_kind"] == "quality_and_timing"
    assert report["dev_trials"] == {"grid_cells": 36, "a_inference_conditions": 18}
    assert got["goals"] == {"quality": True, "timing": True, "quantization": None}


def test_int8_unidentified_or_failed_gate_is_excluded_even_from_experimental_fallback():
    m = module()
    table = cells()
    for c in table:
        c["clustered_dcg_lower"] = 2.0 if c["precision"] == "int8" else 0.8
        c["screens"]["robust_b"] = None
        c["p95_ms"] = 400.0
    got = m.select(table, bm25_lower=1.0, bm25_upper=4.0)
    assert selected(got)["precision"] == "fp32"
    assert got["selection_kind"] == "experimental_fp32_timing_failed"
    assert all(c["goals"]["quantization"] is None for c in got["cells"])


def test_int8_requires_corresponding_fp32_goals_and_own_two_catalog_signs():
    m = module()
    table = cells()
    fast = table[1]
    fast["clustered_dcg_lower"] = 2.0
    fast["clustered_dcg_upper"] = 3.7
    report = m.select(table, bm25_lower=1.0, bm25_upper=3.8)
    assert not next(c for c in report["cells"] if c["cell_id"] == fast["cell_id"])["goals"][
        "quality"
    ]
    assert selected(report)["cell_id"] != fast["cell_id"]
    table[1]["clustered_dcg_upper"] = 5.0
    table[0]["screens"]["teacher_distill"] = False
    report = m.select(table, bm25_lower=1.0, bm25_upper=3.8)
    assert selected(report)["cell_id"] != fast["cell_id"]


def test_lower_tolerance_is_relative_to_global_max_not_pairwise_chain():
    m = module()
    table = cells()
    for c in table:
        c["clustered_dcg_lower"] = 0.5
    table[0]["clustered_dcg_lower"] = 1.1
    table[1]["clustered_dcg_lower"] = 1.1 - 0.75e-12
    table[2]["clustered_dcg_lower"] = 1.1 - 1.5e-12
    table[2]["clustered_dcg_upper"] = 10.0
    result = m.select(table, bm25_lower=0.1, bm25_upper=0.2)
    assert selected(result)["cell_id"] in {table[0]["cell_id"], table[1]["cell_id"]}


@pytest.mark.parametrize("change", ["duplicate", "missing", "bad_id", "nan", "boolean", "http"])
def test_incomplete_or_unsafe_grid_cannot_claim_complete(change):
    m = module()
    table = cells()
    if change == "duplicate":
        table[-1] = copy.deepcopy(table[0])
    elif change == "missing":
        table.pop()
    elif change == "bad_id":
        table[0]["cell_id"] = "another point"
    elif change == "nan":
        table[0]["p95_ms"] = float("nan")
    elif change == "boolean":
        table[0]["p95_ms"] = True
    else:
        table[0]["acceptance_rate"] = 1.0
    with pytest.raises(ValueError):
        m.select(table, bm25_lower=1.0, bm25_upper=3.8)


def test_pending_grid_has_no_selected_winner_and_failed_attempts_need_null_metrics():
    m = module()
    table = cells()
    c = table[-1]
    c.update(
        status="pending",
        p95_ms=None,
        protocol_a_ndcg=None,
        clustered_dcg_lower=None,
        clustered_dcg_upper=None,
    )
    result = m.select(table, bm25_lower=1.0, bm25_upper=3.8)
    assert result["status"] == "partial" and result["selected_cell_id"] is None
    c.update(status="failed", failure_reason="actual immutable engine refused")
    result = m.select(table, bm25_lower=1.0, bm25_upper=3.8)
    assert result["status"] == "complete"
    c["p95_ms"] = 0.0
    with pytest.raises(ValueError, match="null"):
        m.select(table, bm25_lower=1.0, bm25_upper=3.8)


def test_delete_ltr_uses_symmetric_observed_gap_common_length_precision_and_no_interpolation():
    m = module()
    table = cells()
    for c in table:
        c["p95_ms"] = (100.0 if c["upstream"] == "ltr" else 130.0) + c["k"]
    result = m.select(table, bm25_lower=1.0, bm25_upper=3.8)
    pairs = result["delete_ltr"]["nearest_observed_pairs"]
    assert len(pairs) == 6
    pair = pairs[0]
    assert pair["relative_p95_gap"] == pytest.approx(
        abs(pair["p95_ltr"] - pair["p95_no_ltr"]) / ((pair["p95_ltr"] + pair["p95_no_ltr"]) / 2)
    )
    assert pair["matched_latency"] == (pair["relative_p95_gap"] <= 0.1)
    assert len(result["delete_ltr"]["same_k_pairs"]) == 18


@pytest.fixture
def benchmark_world(tmp_path, monkeypatch):
    m = module()
    sample = {
        "format": "esci-operating-point-request-sample-v1",
        "split": "dev",
        "population_queries": 4068,
        "warmup": 10,
        "repeats": 1,
        "requests": [{"query_id": i, "query": f"synthetic query {i}"} for i in range(256)],
    }
    sample_path = tmp_path / "sample.json"
    sample_path.write_text(json.dumps(sample))
    policy = json.loads(
        (Path(m.config.REPO_ROOT) / "results/operating_point_prospective_policy.json").read_bytes()
    )
    policy["latency"]["grid_request_sample"]["sha256"] = m.sha(sample_path.read_bytes())
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy))
    monkeypatch.setattr(m, "POLICY_SHA", m.sha(policy_path.read_bytes()))
    monkeypatch.setattr(m, "SAMPLE_SHA", m.sha(sample_path.read_bytes()))
    monkeypatch.setattr(
        m,
        "_resource_scope",
        lambda: {
            "affinity": [14, 15],
            "verified_smt_siblings": [14, 15],
            "threads": 2,
            "memory_limit": {
                "bytes": 12 * 1024**3,
                "kind": "synthetic cap evidence",
                "enforced": True,
            },
        },
    )
    monkeypatch.setattr(m, "runtime_identity", lambda: {"source": "synthetic runtime"})
    cell = cells()[0]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    export = bundle / "student"
    export.mkdir()
    files = {}
    for name in ("model.fp32.onnx", "model.int8.onnx", "tokenizer.json", "tokenizer_config.json"):
        (export / name).write_bytes(b"synthetic asset; never loaded")
        files[name] = m.sha((export / name).read_bytes())
    metadata = {
        "format": "esci-student-onnx-v1",
        "files": files,
        "max_length": cell["length"],
        "training_max_length": 64,
        "template": "tbc",
        "score_kind": "raw_scalar",
        "opset": 17,
        "provenance": {
            "kind": "trained_distilled_student",
            "training_fingerprint": cell["checkpoint"],
            "source_identity": {"sha256": "d" * 64},
        },
        "parity": {"max_abs_error": 1e-6},
        "quantization": {"method": "dynamic", "weight_type": "QInt8", "per_channel": True},
    }
    from esci_search import student

    metadata["contract"] = {
        "source": "d" * 64,
        "provenance_kind": "trained_distilled_student",
        "opset": 17,
        "max_length": cell["length"],
        "reduce_range": False,
        "code_sha256": student._sha256(Path(student.__file__)),
    }
    metadata["export_identity"] = student._digest(metadata["contract"])
    (export / "manifest.json").write_text(json.dumps(metadata))
    (bundle / "ltr").mkdir()
    (bundle / "ltr/model.txt").write_text("synthetic ranker; never loaded")
    assets = {
        p.relative_to(bundle).as_posix(): m.sha(p.read_bytes())
        for p in bundle.rglob("*")
        if p.is_file()
    }
    settings = {"scorer": "student", "scorer_quantized": False, "rerank_k": cell["k"], "ltr": "ltr"}
    identity = m.serving.bundle_identity(assets, settings)
    (bundle / "manifest.json").write_text(
        json.dumps(
            {"schema_version": 1, "bundle_id": identity, "assets": assets, "settings": settings}
        )
    )
    cell["bundle_id"] = identity
    cell["cell_id"] = m.cell_id(cell)
    calls = []

    class Engine:
        bundle_id = cell["bundle_id"]

        def search(self, query):
            calls.append(query)
            return {
                "bundle_id": self.bundle_id,
                "results": [],
                "timing_ms": {"total": float(len(calls))},
                "fallbacks": [],
                "candidates": 0,
            }

    monkeypatch.setattr(m.serving, "load_engine", lambda path: Engine())
    return m, cell, bundle, policy_path, sample_path, calls, tmp_path / "measurement"


def test_benchmark_uses_unmodified_api_archives_all_calls_drops_exactly_ten_warmups(
    benchmark_world,
):
    m, cell, bundle, policy, sample, calls, out = benchmark_world
    result = m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    expected = [f"synthetic query {i}" for i in range(256)]
    assert calls == expected[:10] + expected
    proof = json.loads((out / "calls.json").read_bytes())
    assert len(proof["calls"]) == 266 and sum(r["warmup"] for r in proof["calls"]) == 10
    import numpy as np

    assert result["benchmark"]["p95_ms"] == float(np.percentile(range(11, 267), 95))
    assert result["benchmark"]["requests"] == 256 and result["timing_scope"] == "in_process"
    assert result["acceptance_rate"] is None
    before = (out / "measurement.json").read_bytes()
    m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    assert len(calls) == 266 and (out / "measurement.json").read_bytes() == before


def test_benchmark_rejects_changed_source_and_consistently_rehashed_wrong_call_order(
    benchmark_world, monkeypatch
):
    m, cell, bundle, policy, sample, _, out = benchmark_world
    m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    calls = json.loads((out / "calls.json").read_bytes())
    calls["calls"][10:12] = reversed(calls["calls"][10:12])
    (out / "calls.json").write_text(json.dumps(calls))
    saved = json.loads((out / "measurement.json").read_bytes())
    saved["calls_sha256"] = m.sha((out / "calls.json").read_bytes())
    (out / "measurement.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="order|calls"):
        m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    monkeypatch.setattr(m, "runtime_identity", lambda: {"source": "changed runtime"})
    with pytest.raises(ValueError, match="source|identity"):
        m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)


def test_source_mutation_during_actual_benchmark_never_publishes_measurement(
    benchmark_world, monkeypatch
):
    m, cell, bundle, policy, sample, _, out = benchmark_world
    original = m.serving.benchmark

    def changed(engine, queries, **kwargs):
        result = original(engine, queries, **kwargs)
        policy.write_bytes(policy.read_bytes() + b" ")
        return result

    monkeypatch.setattr(m.serving, "benchmark", changed)
    with pytest.raises(ValueError, match="changed|checksum"):
        m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    assert not (out / "measurement.json").exists()


def test_rehashed_final_timing_report_cannot_replace_actual_per_call_journal(benchmark_world):
    m, cell, bundle, policy, sample, _, out = benchmark_world
    m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    proof = json.loads((out / "calls.json").read_bytes())
    for row in proof["calls"]:
        row["response"]["timing_ms"]["total"] += 1000
    (out / "calls.json").write_text(json.dumps(proof))
    result = json.loads((out / "measurement.json").read_bytes())
    result["calls_sha256"] = m.sha((out / "calls.json").read_bytes())
    result["benchmark"]["p95_ms"] += 1000
    (out / "measurement.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="journal|actual|call"):
        m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)


def test_wrong_k_export_or_precision_refuses_before_loading_engine(benchmark_world, monkeypatch):
    m, cell, bundle, policy, sample, calls, out = benchmark_world
    cell["k"] = 50
    cell["cell_id"] = m.cell_id(cell)
    monkeypatch.setattr(m.serving, "load_engine", lambda *_: pytest.fail("wrong K engine loaded"))
    with pytest.raises(ValueError, match="condition|settings|batch|K"):
        m.benchmark_cell(cell, bundle, out, policy_path=policy, sample_path=sample)
    assert not calls


def test_descriptive_gap_clarification_is_frozen_with_original_policy_and_sample(
    tmp_path, monkeypatch
):
    m = module()
    root = m.config.REPO_ROOT
    names = (
        "results/operating_point_prospective_policy.json",
        "results/completion/operating_point_requests.json",
        "results/operating_point_comparison_clarification.json",
    )
    for name in names:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    monkeypatch.setattr(m.config, "REPO_ROOT", tmp_path)
    m.load_policy()
    target = tmp_path / names[-1]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum|clarification"):
        m.load_policy()
