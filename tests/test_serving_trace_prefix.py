"""Exact dev pre-CE prefixes; fixtures never load a real model or engine."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from esci_search import config, runs, serving, student


def module():
    assert importlib.util.find_spec("esci_search.serving_trace_prefix") is not None, (
        "checked serving-trace prefix producer missing"
    )
    return importlib.import_module("esci_search.serving_trace_prefix")


@pytest.fixture
def root_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    queries = pl.DataFrame(
        {
            "query_id": [1, 2, 3],
            "query": ["red", "blue", "no retrieval"],
            "query_norm": ["red", "blue", "no retrieval"],
        }
    )
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    prepared.parent.mkdir(parents=True)
    queries.with_columns(pl.lit("dev").alias("role"), pl.lit("E").alias("esci_label")).write_parquet(
        prepared
    )
    monkeypatch.setattr(runs, "candidates", lambda split: queries)
    monkeypatch.setattr(
        student,
        "trace_runtime_identity",
        lambda: {
            "synthetic": "runtime1",
            "sources_sha256": {"student.py": student._sha256(Path(student.__file__))},
        },
    )

    class Engine:
        bundle_id = "synthetic-bundle"

        def rerank_candidates(self, query, k=None):
            count = {"red": 5, "blue": 2, "no retrieval": 0}[query]
            return [
                {
                    "query": query,
                    "product_id": f"{query}-{i}",
                    "doc": f"{query} exact doc {i}",
                    "score": 10.0 - i,
                }
                for i in range(min(count, k))
            ]

    monkeypatch.setattr(serving, "load_engine", lambda bundle: Engine())
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps({"bundle_id": Engine.bundle_id, "settings": {"fuse_k": 200}}),
        encoding="utf-8",
    )
    directory = tmp_path / "parent"
    assert student.freeze_serving_trace(bundle, directory, k=5)
    # Prefix production and evaluation may read metadata, never repeat engine loading.
    monkeypatch.setattr(
        serving, "load_engine", lambda *args: pytest.fail("prefix loaded full engine")
    )
    return directory, queries, bundle


def rewrite_pairs(directory, transform):
    path = directory / "pairs.parquet"
    frame = transform(pl.read_parquet(path))
    frame.write_parquet(path)
    metadata = json.loads((directory / "trace.json").read_text())
    metadata["pairs_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata["n_pairs"] = frame.height
    (directory / "trace.json").write_text(json.dumps(metadata), encoding="utf-8")


def synthetic_export(directory, *, template="tbc"):
    directory.mkdir()
    assets = {
        "model.fp32.onnx": b"synthetic fp32 graph bytes",
        "model.int8.onnx": b"synthetic int8 graph bytes",
        "tokenizer.json": b"synthetic-tokenizer-1",
        "tokenizer_config.json": b"{}",
    }
    for name, raw in assets.items():
        (directory / name).write_bytes(raw)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "format": "esci-student-onnx-v1",
                "template": template,
                "max_length": 64,
                "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in assets.items()},
                "quantization": {"method": "dynamic", "weight_type": "QInt8", "per_channel": True},
                "parity": {"max_abs_error": 0.0},
            }
        ),
        encoding="utf-8",
    )
    return directory


def export_model_sha(directory, quantized):
    return json.loads((directory / "manifest.json").read_bytes())["files"][
        "model.int8.onnx" if quantized else "model.fp32.onnx"
    ]


def test_prefix_preserves_exact_rows_docs_population_and_immutable_replay(root_trace, tmp_path):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    assert prefix.derive(parent, out, k=2)
    frame, metadata = prefix.load(out)
    original, _ = student.load_serving_trace(parent)
    assert frame.equals(original.filter(pl.col("rank") <= 2))
    assert metadata["empty_queries"] == [3]
    assert metadata["contract"]["query_ids"] == [1, 2, 3]
    assert metadata["contract"]["k_override"] == 2
    lineage = metadata["contract"]["prefix"]
    assert lineage["selected_k"] == 2 and lineage["parent_k"] == 5
    assert lineage["parent_manifest_sha256"] == hashlib.sha256(
        (parent / "trace.json").read_bytes()
    ).hexdigest()
    assert lineage["parent_pairs_sha256"] == hashlib.sha256(
        (parent / "pairs.parquet").read_bytes()
    ).hexdigest()
    assert lineage["producer_sha256"] == student._sha256(Path(prefix.__file__))
    student_frame, _ = student.load_serving_trace(out)
    assert frame.equals(student_frame)
    before = (out / "trace.json").read_bytes()
    assert prefix.derive(parent, out, k=2)
    assert (out / "trace.json").read_bytes() == before
    with pytest.raises(student.MismatchError, match="immutable|prefix|operating"):
        prefix.derive(parent, out, k=3)


@pytest.mark.parametrize("kind", ["docs", "order", "omit-query"])
def test_consistently_rehashed_corrupt_child_still_refuses_parent_mismatch(
    root_trace, tmp_path, kind
):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k3"
    prefix.derive(parent, out, k=3)

    def corrupt(frame):
        if kind == "docs":
            return frame.with_columns(pl.lit("wrong text").alias("doc"))
        if kind == "order":
            return frame.with_columns(
                pl.when(pl.col("query_id") == 1)
                .then(4 - pl.col("rank"))
                .otherwise(pl.col("rank"))
                .cast(pl.Int32)
                .alias("rank")
            ).sort("query_id", "rank")
        return frame.filter(pl.col("query_id") != 2)

    rewrite_pairs(out, corrupt)
    if kind == "omit-query":
        metadata = json.loads((out / "trace.json").read_text())
        metadata["empty_queries"] = [2, 3]  # A self-consistent false empty query.
        (out / "trace.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(student.MismatchError, match="parent|prefix"):
        prefix.load(out)


@pytest.mark.parametrize("kind", ["manifest", "pairs", "bundle", "runtime"])
def test_parent_bundle_or_runtime_drift_refuses(root_trace, tmp_path, monkeypatch, kind):
    prefix = module()
    parent, _, bundle = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    if kind == "manifest":
        with (parent / "trace.json").open("a") as stream:
            stream.write(" ")
    elif kind == "pairs":
        rewrite_pairs(parent, lambda frame: frame.with_columns(pl.lit("new").alias("doc")))
    elif kind == "bundle":
        with (bundle / "manifest.json").open("a") as stream:
            stream.write(" ")
    else:
        monkeypatch.setattr(student, "trace_runtime_identity", lambda: {"changed": "runtime"})
    with pytest.raises(student.MismatchError, match="parent|bundle|runtime|upstream"):
        prefix.load(out)


@pytest.mark.parametrize("kind", ["hidden-empty", "pilot", "implicit-k", "invalid-rank", "text-type"])
def test_invalid_or_incomplete_parent_refuses(root_trace, tmp_path, kind):
    prefix = module()
    parent, _, _ = root_trace
    path = parent / "trace.json"
    metadata = json.loads(path.read_text())
    if kind == "hidden-empty":
        metadata["empty_queries"] = []
    elif kind == "pilot":
        metadata["contract"]["scope"] = "pilot-only"
    elif kind == "implicit-k":
        metadata["contract"]["k_override"] = None
    elif kind == "invalid-rank":
        rewrite_pairs(
            parent,
            lambda frame: frame.with_columns((pl.col("rank") + 1).alias("rank")),
        )
        metadata = json.loads(path.read_text())
    else:
        rewrite_pairs(parent, lambda frame: frame.with_columns(pl.lit(123).alias("doc")))
        metadata = json.loads(path.read_text())
    metadata["identity"] = student._digest(metadata["contract"])
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(student.MismatchError, match="population|empty|full|explicit|rank|order|types"):
        prefix.derive(parent, tmp_path / "bad", k=2)
    assert not (tmp_path / "bad" / "trace.json").exists()


def test_all_empty_parent_and_prefix_preserve_complete_population(root_trace, tmp_path):
    prefix = module()
    parent, _, _ = root_trace
    rewrite_pairs(parent, lambda frame: frame.head(0))
    path = parent / "trace.json"
    metadata = json.loads(path.read_text())
    metadata["empty_queries"] = [1, 2, 3]
    path.write_text(json.dumps(metadata), encoding="utf-8")
    out = tmp_path / "empty-k2"
    assert prefix.derive(parent, out, k=2)
    frame, metadata = prefix.load(out)
    assert frame.is_empty()
    assert metadata["empty_queries"] == [1, 2, 3]
    assert metadata["contract"]["query_ids"] == [1, 2, 3]


def test_gate_calls_existing_reader_and_actual_selected_query_batches(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, queries, _ = root_trace
    out = tmp_path / "k3"
    prefix.derive(parent, out, k=3)
    calls, reader_calls = [], []
    original_reader = student.load_serving_trace

    def checked_reader(path):
        reader_calls.append(str(path))
        return original_reader(path)

    monkeypatch.setattr(student, "load_serving_trace", checked_reader)

    class Scorer:
        def __init__(self, export, quantized, threads):
            self.quantized = quantized
            self.model_sha256 = export_model_sha(export, quantized)
            self.metadata = {"max_length": 64, "provenance": "synthetic"}

        def score_pairs(self, query, doc, batch_size):
            calls.append((self.quantized, tuple(doc), batch_size))
            return np.arange(batch_size, dtype=float) + batch_size

    monkeypatch.setattr(student, "OnnxScorer", Scorer)
    monkeypatch.setattr(
        runs,
        "labels",
        lambda split: pl.DataFrame({"query_id": [1], "product_id": ["red-0"], "esci_label": ["E"]}),
    )

    def metrics(scored, qrels, **kwargs):
        assert kwargs["queries"].sort("query_id").equals(queries.select("query_id", "query_norm"))
        assert scored.filter(pl.col("query_id") == 1)["score_fp32"].to_list() == [3, 4, 5]
        return {"synthetic": "gate called"}

    monkeypatch.setattr(student, "quantization_metrics", metrics)
    report = tmp_path / "gate.json"
    export = synthetic_export(tmp_path / "export")
    assert prefix.quantization_gate(
        out, export, report, raw_dcg_margin=0.01, B=20
    )
    assert sorted(call[2] for call in calls) == [2, 2, 3, 3]
    assert all("red exact doc 3" not in call[1] for call in calls)
    assert str(out) in reader_calls
    result = json.loads(report.read_text())
    assert result["empty_queries"] == 1
    assert result["prefix_provenance"]["selected_k"] == 3
    assert result["prefix_provenance"]["parent_identity"]


def test_gate_refuses_export_field_template_before_scorer_or_labels(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export", template="tbcb")
    monkeypatch.setattr(student, "OnnxScorer", lambda *a, **kw: pytest.fail("scorer instantiated"))
    monkeypatch.setattr(runs, "labels", lambda *a: pytest.fail("labels decoded"))
    with pytest.raises(student.MismatchError, match="template|document"):
        prefix.quantization_gate(out, export, tmp_path / "report.json", raw_dcg_margin=0.01)


def test_source_change_during_gate_never_publishes_final_report(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export")

    def gate(trace_dir, export_dir, output, **kwargs):
        _, metadata = student.load_serving_trace(trace_dir)
        student._json(output, {"trace_identity": metadata["identity"], "max_length": 64})
        with (parent / "trace.json").open("a") as stream:
            stream.write(" ")
        return True

    monkeypatch.setattr(student, "quantization_gate", gate)
    report = tmp_path / "report.json"
    with pytest.raises(student.MismatchError, match="parent|prefix|changed"):
        prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    assert not report.exists()


def test_cli_auto_discovers_prefix_derivation(root_trace, tmp_path):
    from esci_search import cli

    parent, _, _ = root_trace
    out = tmp_path / "from-cli"
    assert cli.main(["trace-prefix", "derive", "--parent", str(parent), "--out", str(out), "--k", "2"]) == 0
    assert module().load(out)[0].height == 4


def test_invalid_child_is_refused_before_any_scorer_or_labels(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    rewrite_pairs(out, lambda frame: frame.with_columns(pl.lit("bad").alias("doc")))
    monkeypatch.setattr(student, "OnnxScorer", lambda *a, **kw: pytest.fail("scorer instantiated"))
    monkeypatch.setattr(runs, "labels", lambda *a: pytest.fail("labels decoded before validation"))
    with pytest.raises(student.MismatchError, match="parent|prefix"):
        prefix.quantization_gate(out, tmp_path / "export", tmp_path / "gate", raw_dcg_margin=0.01)


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive file identity")
def test_gate_cannot_overwrite_input_through_case_variant(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export")
    monkeypatch.setattr(student, "quantization_gate", lambda *a, **kw: pytest.fail("gate started"))
    with pytest.raises(student.MismatchError, match="overwrite|input"):
        prefix.quantization_gate(out, export, out / "TRACE.JSON", raw_dcg_margin=0.01)


def test_gate_report_cannot_overwrite_private_input_or_score_cache(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    _, metadata = prefix.load(out)
    protected = out / "prefix-gate-inputs" / metadata["identity"] / "trace.json"
    export = synthetic_export(tmp_path / "export")
    monkeypatch.setattr(student, "quantization_gate", lambda *a, **kw: pytest.fail("gate started"))
    with pytest.raises(student.MismatchError, match="overwrite|input|outside"):
        prefix.quantization_gate(out, export, protected, raw_dcg_margin=0.01)


def test_gate_input_change_cannot_poison_resumed_score_cache(root_trace, tmp_path, monkeypatch):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export")
    original_pairs = (out / "pairs.parquet").read_bytes()
    original_sha, original_gate = student._sha256, student.quantization_gate
    state = {"inside_gate": False, "mutated": False}

    def sha(path):
        digest = original_sha(path)
        if state["inside_gate"] and Path(path).name == "pairs.parquet" and not state["mutated"]:
            state["mutated"] = True
            pl.read_parquet(out / "pairs.parquet").with_columns(
                pl.lit("WRONG INPUT").alias("doc")
            ).write_parquet(out / "pairs.parquet")
        return digest

    def gate(*args, **kwargs):
        state["inside_gate"] = True
        try:
            return original_gate(*args, **kwargs)
        finally:
            state["inside_gate"] = False

    class Scorer:
        def __init__(self, directory, quantized, threads):
            self.model_sha256 = export_model_sha(directory, quantized)
            self.metadata = {"max_length": 64, "provenance": "synthetic"}

        def score_pairs(self, query, doc, batch_size):
            return np.array([99.0 if text == "WRONG INPUT" else 2.0 for text in doc])

    monkeypatch.setattr(student, "_sha256", sha)
    monkeypatch.setattr(student, "quantization_gate", gate)
    monkeypatch.setattr(student, "OnnxScorer", Scorer)
    monkeypatch.setattr(runs, "labels", lambda split: pl.DataFrame())
    monkeypatch.setattr(
        student,
        "quantization_metrics",
        lambda scored, qrels, **kwargs: {"synthetic_seen_scores": scored["score_fp32"].to_list()},
    )
    report = tmp_path / "gate.json"
    with pytest.raises(student.MismatchError, match="checksum|changed|prefix"):
        prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    assert not report.exists()
    (out / "pairs.parquet").write_bytes(original_pairs)
    assert prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    # A refused first attempt must not leave wrong-input scores reusable under the
    # correct original identity after its input is restored.
    assert json.loads(report.read_bytes())["synthetic_seen_scores"] == [2.0] * 4


def test_export_tokenizer_or_recipe_change_cannot_reuse_another_exports_scores(
    root_trace, tmp_path, monkeypatch
):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    exports = [synthetic_export(tmp_path / f"export-{i}") for i in (1, 2)]
    for i, export in enumerate(exports, 1):
        path = export / "manifest.json"
        metadata = json.loads(path.read_text())
        raw = f"synthetic-tokenizer-{i}".encode()
        (export / "tokenizer.json").write_bytes(raw)
        metadata["files"]["tokenizer.json"] = hashlib.sha256(raw).hexdigest()
        path.write_text(json.dumps(metadata), encoding="utf-8")
    calls = []

    class Scorer:
        def __init__(self, directory, quantized, threads):
            self.value = float((directory / "tokenizer.json").read_text()[-1])
            self.model_sha256 = export_model_sha(directory, quantized)
            self.metadata = {"max_length": 64, "provenance": "synthetic"}

        def score_pairs(self, query, doc, batch_size):
            calls.append(self.value)
            return np.full(batch_size, self.value)

    monkeypatch.setattr(student, "OnnxScorer", Scorer)
    monkeypatch.setattr(runs, "labels", lambda split: pl.DataFrame())
    monkeypatch.setattr(
        student,
        "quantization_metrics",
        lambda scored, qrels, **kwargs: {"synthetic_seen_scores": scored["score_fp32"].to_list()},
    )
    reports = []
    for i, export in enumerate(exports, 1):
        report = tmp_path / f"gate-{i}.json"
        assert prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
        reports.append(json.loads(report.read_bytes()))
    assert reports[0]["synthetic_seen_scores"] == [1.0] * 4
    assert reports[1]["synthetic_seen_scores"] == [2.0] * 4
    assert calls == [1.0] * 4 + [2.0] * 4
    assert reports[0]["prefix_gate_input_path"] != reports[1]["prefix_gate_input_path"]


def test_gate_records_prepared_label_source_and_refuses_label_only_change(
    root_trace, tmp_path, monkeypatch
):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export")
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    source_sha = student._sha256(prepared)
    mutate = {"enabled": False}

    def gate(trace_dir, export_dir, output, **kwargs):
        _, trace = student.load_serving_trace(trace_dir)
        student._json(
            output,
            {
                "trace_identity": trace["identity"],
                "max_length": 64,
                "fp32_sha256": export_model_sha(export_dir, False),
                "int8_sha256": export_model_sha(export_dir, True),
            },
        )
        if mutate["enabled"]:
            pl.read_parquet(prepared).with_columns(pl.lit("I").alias("esci_label")).write_parquet(
                prepared
            )
        return True

    monkeypatch.setattr(student, "quantization_gate", gate)
    report = tmp_path / "first.json"
    assert prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    assert json.loads(report.read_bytes())["dev_label_source_sha256"] == source_sha
    mutate["enabled"] = True
    report = tmp_path / "changed.json"
    with pytest.raises(student.MismatchError, match="source|changed|bytes"):
        prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    assert not report.exists()


@pytest.mark.parametrize("target", ["prepared", "frozen-runtime"])
def test_gate_output_cannot_target_label_or_runtime_source(
    root_trace, tmp_path, monkeypatch, target
):
    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export")
    output = (
        config.prepared_dir() / "us_train_dev.parquet"
        if target == "prepared"
        else Path(student.__file__)
    )
    monkeypatch.setattr(student, "quantization_gate", lambda *a, **kw: pytest.fail("gate started"))
    with pytest.raises(student.MismatchError, match="outside|overwrite|input|source"):
        prefix.quantization_gate(out, export, output, raw_dcg_margin=0.01)


@pytest.mark.parametrize("partial", [False, True])
def test_export_change_cannot_poison_cache_on_done_or_partial(
    root_trace, tmp_path, monkeypatch, partial
):
    from esci_search import jobs

    prefix = module()
    parent, _, _ = root_trace
    out = tmp_path / "k2"
    prefix.derive(parent, out, k=2)
    export = synthetic_export(tmp_path / "export")
    original_manifest = (export / "manifest.json").read_bytes()
    original_gate = student.quantization_gate
    state = {"attempt": 0}

    class Budget:
        def __init__(self, max_minutes):
            self.calls = 0
            self.limit = 2 if partial and state["attempt"] == 1 else None

        def expired(self):
            self.calls += 1
            return self.limit is not None and self.calls > self.limit

    class Scorer:
        def __init__(self, directory, quantized, threads):
            metadata = json.loads((directory / "manifest.json").read_bytes())
            self.value = metadata.get("synthetic_tokenizer_variant", 2.0)
            self.model_sha256 = metadata["files"]["model.int8.onnx" if quantized else "model.fp32.onnx"]
            self.metadata = {"max_length": 64, "provenance": "synthetic"}

        def score_pairs(self, query, doc, batch_size):
            return np.full(batch_size, self.value)

    def gate(*args, **kwargs):
        state["attempt"] += 1
        if state["attempt"] == 1:
            changed = json.loads(original_manifest)
            changed["synthetic_tokenizer_variant"] = 99.0
            (export / "manifest.json").write_text(json.dumps(changed), encoding="utf-8")
        return original_gate(*args, **kwargs)

    monkeypatch.setattr(jobs, "Budget", Budget)
    monkeypatch.setattr(student, "quantization_gate", gate)
    monkeypatch.setattr(student, "OnnxScorer", Scorer)
    monkeypatch.setattr(runs, "labels", lambda split: pl.DataFrame())
    monkeypatch.setattr(
        student,
        "quantization_metrics",
        lambda scored, qrels, **kwargs: {"synthetic_seen_scores": scored["score_fp32"].to_list()},
    )
    report = tmp_path / "gate.json"
    with pytest.raises(student.MismatchError, match="source|export|changed|bytes"):
        prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    assert not report.exists()
    (export / "manifest.json").write_bytes(original_manifest)
    assert prefix.quantization_gate(out, export, report, raw_dcg_margin=0.01)
    assert json.loads(report.read_bytes())["synthetic_seen_scores"] == [2.0] * 4
