"""Exact-byte operating-grid evidence tests; synthetic arrays, runs and labels only."""

import importlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from esci_search import student


def module():
    return importlib.import_module("esci_search.operating_grid_evidence")


def test_numeric_cache_reads_one_whole_query_from_the_same_checked_bytes(tmp_path):
    m = module()
    directory = tmp_path / "cache"
    assert student.cached_scores(
        directory, "fixed", 3, lambda rows: np.array([3.0, 2.0, 1.0]), shard_size=3
    )[0]
    snapshot = m.grid.Snapshot()
    assert m.numeric_cache(directory, "fixed", 3, snapshot).tolist() == [3.0, 2.0, 1.0]
    value = json.loads((directory / "cache.json").read_bytes())
    value["shard_size"] = 1
    (directory / "cache.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="batch|contract"):
        m.numeric_cache(directory, "fixed", 3, m.grid.Snapshot())


def test_a_score_tag_binds_raw_export_manifest_not_only_graph_or_cap():
    m = module()
    one = b'{"max_length":64,"files":{"model.fp32.onnx":"same","tokenizer.json":"one"}}'
    two = b'{"max_length":64,"files":{"model.fp32.onnx":"same","tokenizer.json":"two"}}'
    assert m.export_score_tag(one) == "operating-grid-x" + m.grid.sha(one)[:20]
    assert m.export_score_tag(one) != m.export_score_tag(two)
    assert m.export_score_tag(one) != m.export_score_tag(one + b" ")


@pytest.mark.parametrize("change", ["shape", "nonfinite", "extra", "hash"])
def test_consistently_rehashed_wrong_cache_is_rejected(tmp_path, change):
    m = module()
    directory = tmp_path / "cache"
    student.cached_scores(directory, "fixed", 2, lambda rows: np.array([2.0, 1.0]), shard_size=2)
    path = directory / "00000000.npy"
    if change == "shape":
        np.save(path, np.array([1.0]))
    elif change == "nonfinite":
        np.save(path, np.array([np.nan, 1.0]))
    elif change == "extra":
        (directory / "untracked.npy").write_bytes(b"hidden")
    value = json.loads((directory / "cache.json").read_bytes())
    value["shards"][path.name] = "bad" if change == "hash" else m.grid.sha(path.read_bytes())
    (directory / "cache.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="cache|finite|shape|files|checksum"):
        m.numeric_cache(directory, "fixed", 2, m.grid.Snapshot())


def test_upstream_lineage_may_change_only_ce_assets_precision_and_selected_k():
    m = module()
    parent = {
        "settings": {
            "scorer": "student",
            "scorer_quantized": False,
            "rerank_k": 50,
            "ltr": "ltr",
            "dense": "dense",
            "template": "tbc",
        },
        "assets": {
            "student/manifest.json": "old",
            "student/model.onnx": "old",
            "dense/index": "same",
            "ltr/model": "same",
        },
    }
    child = json.loads(json.dumps(parent))
    child["settings"].update(scorer_quantized=True, rerank_k=10)
    child["assets"]["student/model.onnx"] = "new"
    assert m.upstream_identity(parent) == m.upstream_identity(child)
    child["assets"]["dense/index"] = "another index"
    assert m.upstream_identity(parent) != m.upstream_identity(child)
    child = json.loads(json.dumps(parent))
    child["settings"]["template"] = "tbcd"
    assert m.upstream_identity(parent) != m.upstream_identity(child)


def test_no_ce_parent_is_accepted_only_with_exact_non_ce_bytes_and_explicit_template():
    m = module()
    parent = {
        "settings": {"template": "tbc", "rerank_k": 50, "ltr": "ltr", "dense": "dense"},
        "assets": {"dense/index": "same", "ltr/model": "same", "products.parquet": "same"},
    }
    chosen = json.loads(json.dumps(parent))
    chosen["settings"].update(scorer="student", scorer_quantized=False, rerank_k=10)
    chosen["assets"]["student/manifest.json"] = "new CE"
    assert m.upstream_identity(parent) == m.upstream_identity(chosen)
    chosen["assets"]["products.parquet"] = "different hydration bytes"
    assert m.upstream_identity(parent) != m.upstream_identity(chosen)
    chosen = json.loads(json.dumps(parent))
    chosen["settings"].pop("template")
    assert m.upstream_identity(parent) != m.upstream_identity(chosen)


def test_delete_ltr_file_setting_excludes_exact_model_and_sidecar_but_no_unrelated_asset():
    m = module()
    with_ltr = {
        "settings": {"template": "tbc", "ltr": "ltr/lexical-s2.txt"},
        "assets": {
            "products.parquet": "same",
            "ltr/lexical-s2.txt": "model",
            "ltr/lexical-s2.json": "metadata",
        },
    }
    no_ltr = {"settings": {"template": "tbc"}, "assets": {"products.parquet": "same"}}
    assert m.upstream_identity(with_ltr, delete_ltr=True) == m.upstream_identity(
        no_ltr, delete_ltr=True
    )
    with_ltr["assets"]["ltr/unrelated.json"] = "must remain protected"
    assert m.upstream_identity(with_ltr, delete_ltr=True) != m.upstream_identity(
        no_ltr, delete_ltr=True
    )


def test_a_tests_reuse_existing_evaluator_and_exact_batch_k_not_canonical_batch20():
    m = module()
    qrels = pl.DataFrame(
        {
            "query_id": [q for q in range(24) for _ in range(2)],
            "product_id": ["a", "b"] * 24,
            "esci_label": ["E", "I"] * 24,
        }
    )
    run = qrels.select("query_id", "product_id").with_columns(pl.Series("score", [2.0, 1.0] * 24))
    queries = pl.DataFrame({"query_id": list(range(24)), "query_norm": [str(q) for q in range(24)]})
    result = m.a_screens(
        run,
        run,
        run,
        run,
        qrels,
        queries,
        {"delta_distill": 0.01, "delta_total": 0.02, "delta_int8": 0.001},
        B=10000,
    )
    assert result["ndcg"] == 1.0
    assert result["teacher_distill"]["passed"] and result["a_tost"]["passed"]
    meta = {
        "config": {
            "batch_size": 20,
            "batching": "one query at a time, product_id order",
            "threads": 2,
            "quantized": False,
            "training": {"max_length": 64},
        },
        "model_ids": {"training_fingerprint": "fixed", "checkpoint_sha256": "model"},
    }
    with pytest.raises(ValueError, match="batch|provenance"):
        m.check_a_contract(
            meta,
            k=10,
            quantized=False,
            training={"max_length": 64},
            fingerprint="fixed",
            model_sha="model",
            identity="score",
        )


def test_exact_b_head_matches_selected_prefix_and_preserves_cross_cutoff_ties():
    m = module()
    prefix = pl.DataFrame(
        {
            "query_id": [1] * 12,
            "product_id": [f"p{i:02d}" for i in range(12)],
            "rank": list(range(1, 13)),
        }
    )
    scored = prefix.with_columns(
        pl.Series("score_fp32", [1.0] * 12), pl.Series("score_int8", [1.0] * 12)
    )
    run = prefix.with_columns(pl.lit(1.0).alias("score")).select(
        "query_id", "product_id", "score", "rank"
    )
    m.check_scored_head(run, scored, "fp32")
    with pytest.raises(ValueError, match="head|coverage|scores"):
        m.check_scored_head(run.head(10), scored, "fp32")


def test_dev_loader_never_opens_held_labels_or_the_legacy_label_api(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    path = m.grid.config.prepared_dir() / "us_train_dev.parquet"
    path.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "query_id": [1, 2],
            "product_id": ["a", "b"],
            "query": ["q", "train"],
            "query_norm": ["q", "train"],
            "source": ["behavioral"] * 2,
            "role": ["dev", "train"],
            "esci_label": ["E", "I"],
        }
    ).write_parquet(path)
    monkeypatch.setattr(m.runs, "labels", lambda *_: pytest.fail("legacy label API called"))
    got = m.development(m.grid.Snapshot())
    assert got["qrels"]["query_id"].to_list() == [1]
    assert got["queries"]["query_id"].to_list() == [1]


@pytest.fixture
def selected_receipt(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    directory = student.model_dir("distilled", 2, experiment="original-hybrid-aug")
    final = directory / "final"
    final.mkdir(parents=True)
    (final / "config.json").write_text('{"num_labels":1}')
    (final / "model.safetensors").write_bytes(b"synthetic weights never loaded")
    recipe = {
        "variant": "distilled",
        "seed": 2,
        "experiment": "original-hybrid-aug",
        "loss": "margin-mse",
        "max_length": 64,
        "template": "tbc",
        "code_sha256": student._sha256(Path(student.__file__)),
    }
    summary = {
        "status": "complete",
        "smoke": False,
        "variant": "distilled",
        "seed": 2,
        "experiment": "original-hybrid-aug",
        "recipe": recipe,
        "fingerprint": student._digest(recipe),
        "source_final": student._source_identity(final),
    }
    train_path = directory / "train_summary.json"
    train_path.write_text(json.dumps(summary))
    system = student.score_system_name(
        "distilled", 2, experiment="original-hybrid-aug", score_tag="cuda-fp32"
    )
    run_path = m.runs.run_path("A", "dev", system)
    run_path.parent.mkdir(parents=True)
    run_path.write_bytes(b"synthetic canonical bytes; reader only checks source fingerprint")
    run_path.with_suffix(".json").write_text('{"synthetic":"source proof"}')
    source = {
        "training_fingerprint": summary["fingerprint"],
        "checkpoint_sha256": summary["source_final"]["sha256"],
        "recipe": recipe,
        "training_summary_sha256": m.grid.sha(train_path.read_bytes()),
        "run_sha256": m.grid.sha(run_path.read_bytes()),
        "sidecar_sha256": m.grid.sha(run_path.with_suffix(".json").read_bytes()),
    }
    policies = {
        "results/student_prospective_selection.json": "90606f7e6cab3869b37ecf5c99ad8c128b935601d55935f04663cf6fbb0289a0",
        "results/operating_point_prospective_policy.json": m.grid.POLICY_SHA,
        "results/student_scoring_prospective_policy.json": "3f79a303a6960021e5f934c6e5584ce8237107a0200465d85630087676846282",
    }
    receipt = {
        "format": "esci-student-checkpoint-selection-v1",
        "status": "complete",
        "split": "dev",
        "gain_table": "linear_corrected",
        "n_queries": 4068,
        "canonical_backend": "torch-cuda-fp32",
        "canonical_score_tag": "cuda-fp32",
        "policy_sha256": policies,
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 0,
        "test_labels_read": False,
        "choice": {"serving_variant": "distilled", "serving_seed": 2, "fallback_reason": None},
        "sources": {system: source},
        "source_hashes": {
            str(p.resolve()): m.grid.sha(p.read_bytes())
            for p in (train_path, run_path, run_path.with_suffix(".json"))
        },
    }
    receipt["identity"] = m.grid.digest(receipt)
    path = tmp_path / "choice.json"
    path.write_text(json.dumps(receipt))
    record = {"path": str(path), "sha256": m.grid.sha(path.read_bytes())}
    choice = {
        "variant": "distilled",
        "seed": 2,
        "experiment": "original-hybrid-aug",
        "training_fingerprint": summary["fingerprint"],
        "reason": None,
    }
    return m, choice, record, receipt, train_path


def test_selected_training_binds_root_receipt_actual_source_bytes_and_fallback_reason(
    selected_receipt,
):
    m, choice, record, _, _ = selected_receipt
    assert (
        m.selected_training(choice, m.grid.Snapshot(), record)["fingerprint"]
        == choice["training_fingerprint"]
    )
    choice["seed"] = 1
    with pytest.raises(ValueError, match="receipt|declaration"):
        m.selected_training(choice, m.grid.Snapshot(), record)


def test_selected_training_cannot_adopt_current_receipt_with_null_checksum(selected_receipt):
    m, choice, record, _, _ = selected_receipt
    record["sha256"] = None
    with pytest.raises(ValueError, match="receipt.*SHA256"):
        m.selected_training(choice, m.grid.Snapshot(), record)


@pytest.mark.parametrize(
    "checksum", [None, "missing", "", "a" * 63, "a" * 65, "A" * 64, "g" * 64, 64]
)
def test_selected_training_rejects_unfrozen_receipt_checksum_before_read(
    selected_receipt, monkeypatch, checksum
):
    m, choice, record, _, _ = selected_receipt
    if checksum == "missing":
        record.pop("sha256")
    else:
        record["sha256"] = checksum
    capture = m.grid.Snapshot.capture

    def forbid_receipt_read(self, path, expected=None):
        if Path(path).resolve() == Path(record["path"]).resolve():
            pytest.fail("unfrozen selection receipt reached byte capture")
        return capture(self, path, expected)

    monkeypatch.setattr(m.grid.Snapshot, "capture", forbid_receipt_read)
    with pytest.raises(ValueError, match="receipt.*SHA256"):
        m.selected_training(choice, m.grid.Snapshot(), record)


@pytest.mark.parametrize("change", ["reason", "source", "identity", "missing_canonical"])
def test_consistently_rehashed_wrong_choice_receipt_refuses(selected_receipt, change):
    m, choice, record, receipt, train_path = selected_receipt
    if change == "reason":
        receipt["choice"]["fallback_reason"] = "different selection reason"
    elif change == "source":
        train_path.write_bytes(train_path.read_bytes() + b" ")
    elif change == "identity":
        receipt["identity"] = "bad"
    else:
        receipt["source_hashes"].pop(
            next(k for k in receipt["source_hashes"] if k.endswith(".parquet"))
        )
    if change not in ("source", "identity"):
        receipt["identity"] = m.grid.digest({k: v for k, v in receipt.items() if k != "identity"})
    Path(record["path"]).write_text(json.dumps(receipt))
    record["sha256"] = m.grid.sha(Path(record["path"]).read_bytes())
    with pytest.raises(ValueError, match="receipt|source|checksum"):
        m.selected_training(choice, m.grid.Snapshot(), record)


def test_consistently_rehashed_wrong_summary_variant_is_not_the_chosen_arm(selected_receipt):
    m, choice, record, receipt, train_path = selected_receipt
    summary = json.loads(train_path.read_bytes())
    summary["variant"] = "label"
    train_path.write_text(json.dumps(summary))
    checksum = m.grid.sha(train_path.read_bytes())
    receipt["source_hashes"][str(train_path.resolve())] = checksum
    next(iter(receipt["sources"].values()))["training_summary_sha256"] = checksum
    receipt["identity"] = m.grid.digest({k: v for k, v in receipt.items() if k != "identity"})
    Path(record["path"]).write_text(json.dumps(receipt))
    record["sha256"] = m.grid.sha(Path(record["path"]).read_bytes())
    with pytest.raises(ValueError, match="selected|variant|recipe"):
        m.selected_training(choice, m.grid.Snapshot(), record)
