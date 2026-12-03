"""Small complete artifact roundtrip, with synthetic scorers and synthetic dev labels.

The real frozen A writer, prefix/cache producer, evaluators and stats execute. Timing-reader
unit tests separately exercise all266 real benchmark API calls; this fixture supplies declared
synthetic timing receipts to keep this artifact integration small and model-free.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import test_operating_grid_evidence as fixtures

from esci_search import operating_grid as grid
from esci_search import operating_grid_evidence as evidence
from esci_search import runs, serving, student, text
from esci_search import serving_trace_prefix as prefix

selected_receipt = fixtures.selected_receipt


@pytest.fixture
def complete_artifacts(selected_receipt, tmp_path, monkeypatch):
    _, choice, receipt_record, _, train_path = selected_receipt
    summary = json.loads(train_path.read_bytes())
    prepared = grid.config.prepared_dir()
    prepared.mkdir(parents=True, exist_ok=True)
    pairs = pl.DataFrame(
        {
            "query_id": [q for q in range(4) for _ in range(2)],
            "product_id": ["a", "b"] * 4,
            "query": [f"q{q}" for q in range(4) for _ in range(2)],
            "query_norm": [f"q{q}" for q in range(4) for _ in range(2)],
            "source": ["behavioral"] * 8,
            "role": ["dev"] * 8,
            "esci_label": ["E", "I"] * 4,
        }
    )
    pairs.write_parquet(prepared / "us_train_dev.parquet")
    products = pl.DataFrame(
        {
            "product_id": ["a", "b"],
            "title": ["red", "blue"],
            "brand": ["B", "B"],
            "color": ["red", "blue"],
            "bullets": ["", ""],
            "description": ["", ""],
        }
    )
    products.write_parquet(prepared / "us_products.parquet")
    catalog = text.products_clean_path()
    catalog.parent.mkdir(parents=True, exist_ok=True)
    products.write_parquet(catalog)
    catalog.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_sha256": student._sha256(prepared / "us_products.parquet"),
                "cleaning_sha256": text.cleaning_fingerprint(),
            }
        )
    )
    monkeypatch.setattr(
        student,
        "trace_runtime_identity",
        lambda: {
            "synthetic": "trace-runtime",
            "sources_sha256": {"student.py": student._sha256(Path(student.__file__))},
        },
    )
    monkeypatch.setattr(grid, "runtime_identity", lambda: {"synthetic": "grid-runtime"})
    original_labels = runs.labels
    monkeypatch.setattr(
        runs,
        "labels",
        lambda split: original_labels(split) if split == "dev" else pytest.fail("held labels read"),
    )

    class FakeScorer:
        def __init__(self, directory, *, quantized=True, threads=2):
            self.metadata = student.validate_export(directory)
            self.model_sha256 = self.metadata["files"][
                "model.int8.onnx" if quantized else "model.fp32.onnx"
            ]

        def score_pairs(self, queries, docs, *, batch_size=20):
            assert len(set(queries)) <= 1
            return np.array([1.0 if "red" in doc else 0.0 for doc in docs])

    monkeypatch.setattr(student, "OnnxScorer", FakeScorer)
    exports = {}
    for length in (32, 64, 128):
        path = tmp_path / "exports" / str(length)
        path.mkdir(parents=True)
        for name in (
            "model.fp32.onnx",
            "model.int8.onnx",
            "tokenizer.json",
            "tokenizer_config.json",
        ):
            (path / name).write_bytes(("synthetic " + name).encode())
        metadata = {
            "format": "esci-student-onnx-v1",
            "max_length": length,
            "training_max_length": 64,
            "template": "tbc",
            "score_kind": "raw_scalar",
            "opset": student.OPSET,
            "contract": {
                "source": summary["source_final"]["sha256"],
                "provenance_kind": "trained_distilled_student",
                "opset": student.OPSET,
                "max_length": length,
                "reduce_range": False,
                "code_sha256": student._sha256(Path(student.__file__)),
            },
            "provenance": {
                "kind": "trained_distilled_student",
                "seed": choice["seed"],
                "training_fingerprint": summary["fingerprint"],
                "source_identity": summary["source_final"],
            },
            "files": {p.name: student._sha256(p) for p in path.iterdir()},
            "parity": {"max_abs_error": 1e-6},
            "quantization": {"method": "dynamic", "weight_type": "QInt8", "per_channel": True},
        }
        metadata["export_identity"] = student._digest(metadata["contract"])
        (path / "manifest.json").write_text(json.dumps(metadata))
        exports[length] = path

    def bundle(path, up, k, export=None, precision="fp32"):
        path.mkdir(parents=True)
        shutil.copyfile(catalog, path / "products.parquet")
        settings = {
            "products": "products.parquet",
            "template": "tbc",
            "threads": 2,
            "fuse_k": 200,
            "retrieve_k": 500,
            "rerank_k": k,
        }
        if up == "ltr":
            (path / "ltr").mkdir()
            (path / "ltr/model.txt").write_text("synthetic ranker")
            settings["ltr"] = "ltr"
        if export:
            shutil.copytree(export, path / "scorer")
            settings.update(scorer="scorer", scorer_quantized=precision == "int8")
        assets = {
            p.relative_to(path).as_posix(): student._sha256(p)
            for p in path.rglob("*")
            if p.is_file()
        }
        meta = {
            "schema_version": 1,
            "settings": settings,
            "assets": assets,
            "bundle_id": serving.bundle_identity(assets, settings),
        }
        (path / "manifest.json").write_text(json.dumps(meta))
        return meta

    class PreCE:
        def __init__(self, path):
            meta = json.loads((Path(path) / "manifest.json").read_bytes())
            self.bundle_id = meta["bundle_id"]
            self.ltr = bool(meta["settings"].get("ltr"))

        def rerank_candidates(self, query, k=None):
            if query == "q3":
                return []
            ids = ["a", "b"] if self.ltr else ["b", "a"]
            return [
                {
                    "query": query,
                    "product_id": pid,
                    "doc": text.doc_text(
                        products.filter(pl.col("product_id") == pid).row(0, named=True), "tbc"
                    ),
                    "score": 10.0 - i,
                }
                for i, pid in enumerate(ids[:k])
            ]

    monkeypatch.setattr(serving, "load_engine", lambda path: PreCE(path))
    parents = {}
    traces = {}
    for up in ("ltr", "no_ltr"):
        parent_bundle = tmp_path / "parent-bundles" / up
        bundle(parent_bundle, up, 50)
        parent = tmp_path / "parents" / up
        assert student.freeze_serving_trace(parent_bundle, parent, k=50)
        parents[up] = parent
        for k in (10, 20, 50):
            trace = tmp_path / "prefixes" / f"{up}-{k}"
            prefix.derive(parent, trace, k=k)
            traces[(up, k)] = trace
    a_records = {}
    for k in (10, 20, 50):
        for length in (32, 64, 128):
            for precision in ("fp32", "int8"):
                name = student.score_system_name(
                    choice["variant"],
                    choice["seed"],
                    experiment=choice["experiment"],
                    export_metadata=student.validate_export(exports[length]),
                    quantized=precision == "int8",
                    batch_size=k,
                    score_tag=evidence.export_score_tag(
                        (exports[length] / "manifest.json").read_bytes()
                    ),
                )
                path = runs.run_path("A", "dev", name)
                a_records[(k, length, precision)] = {
                    "system": name,
                    "sha256": None,
                    "sidecar_sha256": None,
                }
    policy = json.loads(
        (grid.config.results_dir() / "operating_point_prospective_policy.json").read_bytes()
    )
    quant = {}
    for up, k, length in sorted({(u, k, l) for u, k, l, _ in grid.COORDINATES}):
        report = tmp_path / "quantization" / f"{up}-{k}-{length}.json"
        report.parent.mkdir(exist_ok=True)
        assert prefix.quantization_gate(
            traces[(up, k)],
            exports[length],
            report,
            raw_dcg_margin=policy["margins"]["catalog_quantization_screen"]["margin"],
            margin=policy["margins"]["endpoint_proxy"]["margin"],
        )
        quant[(up, k, length)] = {
            "trace": str(traces[(up, k)]),
            "parent_trace": str(parents[up]),
            "path": str(report),
            "sha256": student._sha256(report),
        }
    cells = []
    for up, k, length, precision in sorted(grid.COORDINATES):
        path = tmp_path / "bundles" / f"{up}-{k}-{length}-{precision}"
        meta = bundle(path, up, k, exports[length], precision)
        c = {
            "upstream": up,
            "k": k,
            "length": length,
            "precision": precision,
            "bundle_id": meta["bundle_id"],
            "bundle": str(path),
            "bundle_manifest_sha256": student._sha256(path / "manifest.json"),
            "export_manifest_sha256": student._sha256(path / "scorer/manifest.json"),
            "checkpoint": summary["fingerprint"],
            "a": a_records[(k, length, precision)],
            "quantization": quant[(up, k, length)],
        }
        c["cell_id"] = grid.cell_id(c)
        cells.append(c)
    manifest = {
        "format": "esci-operating-grid-inputs-v1",
        "checkpoint": choice,
        "checkpoint_selection": receipt_record,
        "cells": cells,
    }
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(manifest))
    for k in (10, 20, 50):
        for length in (32, 64, 128):
            cell = next(
                c
                for c in cells
                if c["upstream"] == "ltr"
                and c["k"] == k
                and c["length"] == length
                and c["precision"] == "fp32"
            )
            scored = evidence.score_a(path, cell["cell_id"])
            assert scored["status"] == "complete"
            for c in cells:
                if c["k"] == k and c["length"] == length:
                    c["a"] = scored["runs"][c["precision"]]
            path.write_text(json.dumps(manifest))
    out = tmp_path / "result"
    for c in cells:
        target = out / "benchmarks" / c["cell_id"]
        target.mkdir(parents=True)
        (target / "input-manifest.json").write_bytes(path.read_bytes())
        (target / "checkpoint-receipt.json").write_bytes(Path(receipt_record["path"]).read_bytes())
        (target / "measurement.json").write_text(json.dumps({"synthetic": c["cell_id"]}))
    sample = {
        "population_queries": 4,
        "requests": [{"query_id": q, "query": f"q{q}"} for q in range(4)],
    }
    monkeypatch.setattr(grid, "load_policy", lambda *a, **k: (policy, sample))

    def refs(manifest, policy, context, snapshot):
        run = (
            context["qrels"]
            .select("query_id", "product_id")
            .with_columns(pl.Series("score", [1.0, 0.0] * 4))
        )
        clusters = pl.DataFrame({"product_id": ["a", "b"], "cluster_id": ["a", "b"]})
        return run, run, clusters, {"dcg@10_lower": 0.5, "dcg@10_upper": 0.5}

    monkeypatch.setattr(evidence, "frozen_references", refs)

    def measured(target, c, snapshot, sample, **kwargs):
        snapshot.capture(Path(target) / "measurement.json")
        return {
            "benchmark": {"p95_ms": 100.0 + c["k"] + c["length"] / 100},
            "contract": {
                "selection_receipt_sha256": receipt_record["sha256"],
                "resources": {"fixed": "synthetic"},
            },
        }

    monkeypatch.setattr(grid, "read_measurement", measured)
    return path, out, manifest


def test_complete_36_cell_artifact_roundtrip_keeps_empty_queries_and_rejects_changed_verdict(
    complete_artifacts,
):
    path, out, manifest = complete_artifacts
    last = out / "benchmarks" / manifest["cells"][-1]["cell_id"] / "measurement.json"
    paused = last.with_suffix(".paused")
    last.rename(paused)
    incomplete = evidence.aggregate(path, out)
    assert incomplete["status"] == "partial" and incomplete["selected_cell_id"] is None
    paused.rename(last)
    result = evidence.aggregate(path, out)
    assert result["status"] == "complete" and len(result["cells"]) == 36
    assert result["selected_cell_id"] is not None
    assert result["source_proof_sha256"] == grid.sha((out / "sources.json").read_bytes())
    assert all(
        c["quality_evidence"]["B"]["n"] == 4 and c["quality_evidence"]["B"]["n_no_results"] == 1
        for c in result["cells"]
    )
    assert all(
        c["quality_evidence"]["catalog_path"].startswith("exact checked") for c in result["cells"]
    )
    before = (out / "selection.json").read_bytes()
    assert evidence.aggregate(path, out) == result
    assert (out / "selection.json").read_bytes() == before
    report = Path(manifest["cells"][0]["quantization"]["path"])
    bad = json.loads(report.read_bytes())
    bad["robust_catalog_gate"]["passed"] = False
    report.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="checksum|metrics|verdict"):
        evidence.aggregate(path, out)
    assert (out / "selection.json").read_bytes() == before
    # Even if a caller supplies the changed report's new checksum, booleans must agree
    # with freshly recomputed statistics from the untouched actual numeric cache proof.
    c = manifest["cells"][0]
    record = dict(c["quantization"])
    record["sha256"] = student._sha256(report)
    snapshot = grid.Snapshot()
    context = evidence.development(snapshot)
    bundle = grid._checked_bundle(c["bundle"], snapshot)
    export = student.validate_export(Path(c["bundle"]) / bundle["settings"]["scorer"])
    policy = json.loads(
        (grid.config.results_dir() / "operating_point_prospective_policy.json").read_bytes()
    )
    with pytest.raises(ValueError, match="verdict|metrics"):
        evidence.paired_prefix(record, c, bundle, export, context, policy, snapshot)


def test_same_graph_a_run_cannot_masquerade_as_another_length(complete_artifacts):
    _path, _, manifest = complete_artifacts
    cell32 = next(
        c
        for c in manifest["cells"]
        if c["upstream"] == "ltr"
        and c["k"] == 10
        and c["length"] == 32
        and c["precision"] == "fp32"
    )
    cell64 = next(
        c
        for c in manifest["cells"]
        if c["upstream"] == "ltr"
        and c["k"] == 10
        and c["length"] == 64
        and c["precision"] == "fp32"
    )
    snapshot = grid.Snapshot()
    context = evidence.development(snapshot)
    summary = evidence.selected_training(
        manifest["checkpoint"], snapshot, manifest["checkpoint_selection"]
    )
    bundle = grid._checked_bundle(cell64["bundle"], snapshot)
    export = student.validate_export(Path(cell64["bundle"]) / bundle["settings"]["scorer"])
    assert (
        export["files"]["model.fp32.onnx"]
        == student.validate_export(Path(cell32["bundle"]) / bundle["settings"]["scorer"])["files"][
            "model.fp32.onnx"
        ]
    )
    with pytest.raises(ValueError, match="system|length|namespace|export"):
        evidence.checked_a(cell32["a"], cell64, export, summary, context, snapshot)


def test_full_export_namespace_owns_cache_and_partial_resume_before_completion(
    complete_artifacts, monkeypatch
):
    path, out, manifest = complete_artifacts
    original = next(
        c
        for c in manifest["cells"]
        if c["upstream"] == "ltr"
        and c["k"] == 10
        and c["length"] == 64
        and c["precision"] == "fp32"
    )
    before = Path(original["a"]["proof"]).read_bytes()
    replay = evidence.score_a(path, original["cell_id"])
    assert replay["status"] == "complete" and Path(replay["proof"]).read_bytes() == before
    summary = json.loads(
        (
            student.model_dir("distilled", 2, experiment="original-hybrid-aug")
            / "train_summary.json"
        ).read_bytes()
    )
    original_export = student.validate_export(Path(original["bundle"]) / "scorer")
    bad = json.loads(json.dumps(original_export))
    bad["max_length"] = 32
    with pytest.raises(ValueError, match="contract|identity|cap"):
        evidence.check_export_recipe(bad, 32, summary)

    def changed_manifest(pad_id):
        modified = json.loads(json.dumps(manifest))
        cell = json.loads(json.dumps(original))
        target = out.parent / f"padding-change-{pad_id}"
        shutil.copytree(cell["bundle"], target)
        metadata = json.loads((target / "scorer/manifest.json").read_bytes())
        metadata["pad_id"] = pad_id
        (target / "scorer/manifest.json").write_text(json.dumps(metadata))
        raw = (target / "scorer/manifest.json").read_bytes()
        bundle = json.loads((target / "manifest.json").read_bytes())
        bundle["assets"]["scorer/manifest.json"] = grid.sha(raw)
        bundle["bundle_id"] = serving.bundle_identity(bundle["assets"], bundle["settings"])
        (target / "manifest.json").write_text(json.dumps(bundle))
        cell.update(
            bundle=str(target),
            bundle_id=bundle["bundle_id"],
            bundle_manifest_sha256=student._sha256(target / "manifest.json"),
            export_manifest_sha256=grid.sha(raw),
        )
        cell["cell_id"] = grid.cell_id(cell)
        for c in modified["cells"]:
            if c["k"] == 10 and c["length"] == 64:
                c["a"] = {
                    "system": student.score_system_name(
                        "distilled",
                        2,
                        experiment="original-hybrid-aug",
                        export_metadata=metadata,
                        quantized=c["precision"] == "int8",
                        batch_size=10,
                        score_tag=evidence.export_score_tag(raw),
                    ),
                    "sha256": None,
                    "sidecar_sha256": None,
                }
                if c["upstream"] == "ltr" and c["precision"] == "fp32":
                    cell["a"] = c["a"]
        modified["cells"] = [
            cell if c["cell_id"] == original["cell_id"] else c for c in modified["cells"]
        ]
        modified_path = out.parent / f"padding-inputs-{pad_id}.json"
        modified_path.write_text(json.dumps(modified))
        return modified_path, cell, metadata

    modified_path, cell, metadata = changed_manifest(1)
    assert metadata["files"]["model.fp32.onnx"] == original_export["files"]["model.fp32.onnx"]
    snapshot = grid.Snapshot()
    context = evidence.development(snapshot)
    forged = dict(original["a"])
    forged["export_manifest_sha256"] = cell["export_manifest_sha256"]
    with pytest.raises(ValueError, match="system|namespace|export"):
        evidence.checked_a(forged, cell, metadata, summary, context, snapshot)
    cache = grid.config.artifacts_dir() / "student/scores" / f"{cell['a']['system']}-dev"
    cache.mkdir(parents=True)
    with pytest.raises(ValueError, match="untracked"):
        evidence.score_a(modified_path, cell["cell_id"])
    modified_path, cell, _ = changed_manifest(2)
    compute = student.protocol_a_quantization_gate
    monkeypatch.setattr(student, "protocol_a_quantization_gate", lambda *a, **k: False)
    partial = evidence.score_a(modified_path, cell["cell_id"])
    assert partial["status"] == "partial" and not partial["runs"]
    monkeypatch.setattr(student, "protocol_a_quantization_gate", compute)
    complete = evidence.score_a(modified_path, cell["cell_id"])
    assert complete["status"] == "complete" and set(complete["runs"]) == {"fp32", "int8"}


def test_a_proof_cannot_drop_required_sources_and_private_assets(complete_artifacts):
    _, _, manifest = complete_artifacts
    cell = manifest["cells"][0]
    record = dict(cell["a"])
    path = Path(record["proof"])
    original = path.read_bytes()
    proof = json.loads(original)
    proof["source_hashes"] = {}
    grid.write(path, proof)
    record["proof_sha256"] = student._sha256(path)
    export = json.loads((Path(cell["bundle"]) / "scorer/manifest.json").read_bytes())
    snapshot = grid.Snapshot()
    summary = evidence.selected_training(
        manifest["checkpoint"], snapshot, manifest["checkpoint_selection"]
    )
    context = evidence.development(snapshot)
    try:
        with pytest.raises(ValueError, match="mandatory.*source|source.*closure"):
            evidence.checked_a(record, cell, export, summary, context, snapshot)
    finally:
        path.write_bytes(original)


def test_a_proof_refuses_sealed_label_filename_alias_before_pin(complete_artifacts, monkeypatch):
    _, out, manifest = complete_artifacts
    cell = manifest["cells"][0]
    record = dict(cell["a"])
    proof_path = Path(record["proof"])
    original = proof_path.read_bytes()
    alias = out / "fake-copy" / "us_test_qrels.parquet"
    alias.parent.mkdir()
    alias.write_bytes(b"synthetic alias; never decode or hash through source reader")
    proof = json.loads(original)
    proof["source_hashes"][str(alias.resolve())] = "a" * 64
    grid.write(proof_path, proof)
    record["proof_sha256"] = student._sha256(proof_path)
    pin = grid.Snapshot.pin

    def forbid_alias_pin(self, path, checksum):
        if Path(path).resolve() == alias.resolve():
            pytest.fail("sealed filename alias reached hashing/pin")
        return pin(self, path, checksum)

    monkeypatch.setattr(grid.Snapshot, "pin", forbid_alias_pin)
    snapshot = grid.Snapshot()
    summary = evidence.selected_training(
        manifest["checkpoint"], snapshot, manifest["checkpoint_selection"]
    )
    context = evidence.development(snapshot)
    export = json.loads((Path(cell["bundle"]) / "scorer/manifest.json").read_bytes())
    try:
        with pytest.raises(ValueError, match="sealed labels"):
            evidence.checked_a(record, cell, export, summary, context, snapshot)
    finally:
        proof_path.write_bytes(original)


def test_a_private_asset_is_pinned_independently_before_validation_race(
    complete_artifacts, monkeypatch
):
    _, _, manifest = complete_artifacts
    cell = manifest["cells"][0]
    record = cell["a"]
    private = Path(record["proof"]).parent / "export"
    asset = private / "tokenizer.json"
    original = asset.read_bytes()
    validate = student.validate_export

    def mutate_after_validation(directory):
        result = validate(directory)
        if Path(directory).resolve() == private.resolve():
            asset.write_bytes(original + b"changed after validation")
        return result

    monkeypatch.setattr(student, "validate_export", mutate_after_validation)
    snapshot = grid.Snapshot()
    summary = evidence.selected_training(
        manifest["checkpoint"], snapshot, manifest["checkpoint_selection"]
    )
    context = evidence.development(snapshot)
    export = json.loads((Path(cell["bundle"]) / "scorer/manifest.json").read_bytes())
    try:
        with pytest.raises(ValueError, match="source checksum|source changed"):
            evidence.checked_a(record, cell, export, summary, context, snapshot)
            snapshot.check()
    finally:
        asset.write_bytes(original)


def test_partial_a_owner_refuses_changed_initial_copy_and_early_source_drift(
    complete_artifacts, monkeypatch
):
    from esci_search import jobs

    path, _, manifest = complete_artifacts
    cell = manifest["cells"][0]
    owner = Path(cell["a"]["proof"])
    proof = json.loads(owner.read_bytes())
    proof["status"] = "partial"
    grid.write(owner, proof)
    for c in manifest["cells"]:
        if c["k"] == cell["k"] and c["length"] == cell["length"]:
            c["a"]["proof_sha256"] = None
    grid.write(path, manifest)
    copied = owner.parent / "grid-inputs.json"
    initial = copied.read_bytes()
    copied.write_bytes(initial + b" ")
    with pytest.raises(ValueError, match="source checksum"):
        evidence.score_a(path, cell["cell_id"])
    copied.write_bytes(initial)
    prepared = grid.config.prepared_dir() / "us_train_dev.parquet"
    original = prepared.read_bytes()

    class ExpiredDuringPreparation:
        def __init__(self, _minutes):
            pass

        def expired(self):
            prepared.write_bytes(original + b"changed before early PARTIAL")
            return True

    monkeypatch.setattr(jobs, "Budget", ExpiredDuringPreparation)
    try:
        with pytest.raises(ValueError, match="source changed"):
            evidence.score_a(path, cell["cell_id"])
    finally:
        prepared.write_bytes(original)
