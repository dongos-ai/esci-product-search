"""Synthetic dense retrieval, cache safety and serving fusion contracts."""

from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np
import polars as pl
import pytest

from esci_search import retrieval_dense as dense


def catalog():
    return pl.DataFrame(
        {
            "product_id": ["c", "a", "b"],
            "title": ["coat", "apple", "book"],
            "brand": ["", "", ""],
            "color": ["", "", ""],
        }
    )


class ToyEncoder:
    """A deterministic external-encoder replacement; persistence and FAISS stay real."""

    def encode(self, values, *, queries=False):
        out = np.zeros((len(values), 384), np.float32)
        for i, value in enumerate(values):
            out[i, {"apple.": 0, "book.": 1, "coat.": 2}.get(value.lower(), 0)] = 1
        return out


def test_finetuned_index_requires_explicit_actual_encoder_contract(tmp_path):
    from esci_search.dense_query import REQUIRED

    files = {name: {"sha256": "a" * 64, "bytes": 10} for name in REQUIRED}
    contract = {
        "format": "esci-trained-bge-v1",
        "encoder_id": "esci/train-a-bge/s1",
        "encoder_revision": "b" * 64,
        "source_identity": dense._identity(files),
        "files": files,
    }
    encoder = ToyEncoder()
    encoder.encoder_contract = contract
    args = {
        "directory": tmp_path,
        "products": catalog(),
        "catalog_sha256": "fixture-v1",
        "encoder": encoder,
        "batch_size": 2,
        "shard_size": 2,
    }
    with pytest.raises(ValueError, match="expected_encoder"):
        dense.build_embeddings(**args)
    assert dense.build_embeddings(**args, expected_encoder=contract)
    key = json.loads((tmp_path / "embeddings.json").read_text())["key"]
    assert key["encoder_id"] == contract["encoder_id"]
    assert key["encoder_revision"] == contract["encoder_revision"]
    assert key["encoder_contract"] == contract
    with pytest.raises(ValueError, match="encoder"):
        dense.build_index(tmp_path, threads=1, probe_queries=3)
    assert dense.build_index(tmp_path, threads=1, probe_queries=3, expected_encoder=contract)
    with pytest.raises(ValueError, match="encoder"):
        dense.DenseIndex.load(tmp_path, validate_catalog=False)
    index = dense.DenseIndex.load(tmp_path, validate_catalog=False, expected_encoder=contract)
    with pytest.raises(ValueError, match="encoder"):
        index.search_text("apple", k=3)
    with pytest.raises(ValueError, match="encoder"):
        index.search_text("apple", k=3, encoder=ToyEncoder())
    assert index.search_text("apple", k=3, encoder=encoder)[0] == ("a", 1)
    wrong = {**contract, "encoder_revision": "c" * 64}
    with pytest.raises(ValueError, match="encoder"):
        dense.DenseIndex.load(tmp_path, validate_catalog=False, expected_encoder=wrong)
    with pytest.raises(ValueError, match="source"):
        dense.DenseIndex.load(
            tmp_path,
            validate_catalog=False,
            expected_encoder={**contract, "source_identity": "d" * 64},
        )


def test_rrf_sums_ranks_once_and_breaks_ties_by_product_id():
    # Counting a repeated id twice would put b ahead of a; score magnitudes are irrelevant.
    out = dense.weighted_rrf(
        [[("b", 900), ("b", 800), ("a", 700)], [("a", -5)]], weights=(1, 1), rrf_k=0, k=3
    )
    assert [p for p, _ in out] == ["a", "b"]
    assert out[0][1] == pytest.approx(1.5)
    assert out[1][1] == 1
    assert dense.weighted_rrf([[("z", 1)], [("a", 1)]], rrf_k=60) == [("a", 1 / 61), ("z", 1 / 61)]


def test_rrf_deduplicates_catalog_clusters_after_fusion_without_labels():
    out = dense.weighted_rrf(
        [[("a", 3), ("b", 2), ("c", 1)]], weights=[1], clusters={"a": "same", "b": "same"}, k=3
    )
    assert [p for p, _ in out] == ["a", "c"]


@pytest.mark.parametrize(
    "kwargs",
    [{"weights": [-1]}, {"weights": [float("nan")]}, {"weights": [1, 2]}, {"rrf_k": -1}, {"k": 0}],
)
def test_rrf_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        dense.weighted_rrf([[("a", 1)]], **kwargs)


def test_real_hnsw_matches_exact_and_is_deterministic_on_score_ties():
    vectors = np.asarray([[1, 0], [0, 1], [1, 0], [-1, 0]], np.float32)
    index = dense.DenseIndex.from_vectors(["z", "b", "a", "c"], vectors, threads=1)
    ids, scores = index.search(np.asarray([[1, 0]], np.float32), k=20)
    assert ids.tolist() == [["a", "z", "b", "c"]]
    assert scores.tolist() == [[1, 1, 0, -1]]
    probe = dense.parity_probe(index, np.asarray([[1, 0], [0, 1]], np.float32), k=4)
    assert probe["recall_at_k"] == 1
    assert probe["max_score_error"] <= 1e-6


@pytest.mark.parametrize("vectors", [np.asarray([[0.0, 0.0]]), np.asarray([[float("nan"), 1]])])
def test_dense_rejects_zero_and_nonfinite_embeddings(vectors):
    with pytest.raises(ValueError):
        dense.DenseIndex.from_vectors(["a"], vectors)


def test_dense_rejects_duplicate_ids_and_wrong_query_dimension():
    with pytest.raises(ValueError, match="unique"):
        dense.DenseIndex.from_vectors(["a", "a"], np.eye(2, dtype=np.float32))
    index = dense.DenseIndex.from_vectors(["a"], np.asarray([[1, 0]], np.float32))
    with pytest.raises(ValueError, match="dimension"):
        index.search(np.ones((1, 3), np.float32))


def test_embedding_budget_resume_and_persisted_ann_roundtrip(tmp_path):
    class OneShard:
        def expired(self):
            return any(tmp_path.glob("embeddings-*.npy"))

    args = {
        "directory": tmp_path,
        "products": catalog(),
        "catalog_sha256": "fixture-v1",
        "encoder": ToyEncoder(),
        "shard_size": 2,
        "batch_size": 2,
    }
    assert dense.build_embeddings(**args, budget=OneShard()) is False
    manifest = json.loads((tmp_path / "embeddings.json").read_text())
    assert manifest["completed_rows"] == 2
    first = tmp_path / manifest["shards"][0]["file"]
    original = first.stat().st_mtime_ns
    assert dense.build_embeddings(**args)
    assert first.stat().st_mtime_ns == original
    assert dense.build_index(tmp_path, threads=1, probe_queries=3)
    loaded = dense.DenseIndex.load(tmp_path, threads=1, validate_catalog=False)
    assert loaded.search_text("apple", k=3, encoder=ToyEncoder())[0] == ("a", 1)
    assert loaded.meta["key"]["encoder_revision"] == dense.ENCODER_REVISION
    assert loaded.meta["key"]["catalog_sha256"] == "fixture-v1"
    assert loaded.meta["parity"]["recall_at_k"] == 1


def test_resume_rejects_encoder_template_and_catalog_mismatches(tmp_path):
    args = {
        "directory": tmp_path,
        "products": catalog(),
        "catalog_sha256": "fixture-v1",
        "encoder": ToyEncoder(),
        "shard_size": 2,
        "batch_size": 2,
    }
    dense.build_embeddings(**args)
    with pytest.raises(ValueError, match="identity"):
        dense.build_embeddings(**{**args, "catalog_sha256": "changed"})
    with pytest.raises(ValueError, match="identity"):
        dense.build_embeddings(**args, template="t")
    manifest_path = tmp_path / "embeddings.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["key"]["encoder_revision"] = "another-checkpoint"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        dense.build_embeddings(**args)


def test_corrupt_shard_or_index_is_not_silently_reused(tmp_path):
    dense.build_embeddings(
        directory=tmp_path, products=catalog(), catalog_sha256="fixture", encoder=ToyEncoder()
    )
    dense.build_index(tmp_path, threads=1, probe_queries=2)
    path = tmp_path / "index.faiss"
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="checksum"):
        dense.DenseIndex.load(tmp_path, validate_catalog=False)


def test_index_identity_binds_actual_faiss_bytes_not_only_build_recipe(tmp_path):
    import faiss

    dense.build_embeddings(
        directory=tmp_path, products=catalog(), catalog_sha256="fixture", encoder=ToyEncoder()
    )
    dense.build_index(tmp_path, threads=1)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    index_path = tmp_path / "index.faiss"
    index = faiss.read_index(str(index_path))
    index.hnsw.efSearch += 1
    faiss.write_index(index, str(index_path))
    manifest["index"]["sha256"] = dense._sha(index_path)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        dense.DenseIndex.load(tmp_path, validate_catalog=False)
    with pytest.raises(ValueError, match="identity"):
        dense.build_index(tmp_path, threads=1)


@pytest.mark.parametrize("field,value", [("template", "t"), ("catalog_sha256", "changed")])
def test_load_refuses_modified_manifest_identity(tmp_path, field, value):
    dense.build_embeddings(
        directory=tmp_path, products=catalog(), catalog_sha256="fixture", encoder=ToyEncoder()
    )
    dense.build_index(tmp_path, threads=1)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["key"][field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        dense.DenseIndex.load(tmp_path, validate_catalog=False)


def test_encoder_session_holds_cuda_lock_for_all_batches_and_releases_model(monkeypatch):
    import torch

    from esci_search import gpu

    events = []
    held = False

    @contextmanager
    def lock(*args, **kwargs):
        nonlocal held
        assert not held
        held = True
        events.append("lock")
        try:
            yield
        finally:
            held = False
            events.append("unlock")

    class Model:
        def to(self, device):
            assert held
            events.append(device)

        def encode(self, values, **kwargs):
            assert held
            return np.ones((len(values), 384), np.float32)

    monkeypatch.setattr(gpu, "lock", lock)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    encoder = dense.BGEEncoder(device="cuda")
    encoder.model = Model()
    with encoder.session():
        first = encoder.encode(["a"])
        second = encoder.encode(["b"])
    assert first.shape == second.shape == (1, 384)
    assert events == ["lock", "cuda", "cpu", "unlock"]


def test_text_search_reuses_the_loaded_encoder(monkeypatch):
    created = []

    class Encoder(ToyEncoder):
        def __init__(self, **kwargs):
            created.append(True)

    vectors = np.zeros((1, 384), np.float32)
    vectors[0, 0] = 1
    index = dense.DenseIndex.from_vectors(["a"], vectors)
    monkeypatch.setattr(dense, "BGEEncoder", Encoder)
    assert index.search_text("apple") == [("a", 1)]
    assert index.search_text("apple") == [("a", 1)]
    assert len(created) == 1


def test_offline_thread_override_preserves_two_thread_serving_default():
    assert dense.BGEEncoder().threads == 2
    with pytest.raises(ValueError, match="threads"):
        dense.BGEEncoder(threads=8)
    assert dense.BGEEncoder(offline_threads=8).threads == 8
    with pytest.raises(ValueError, match="offline"):
        dense.BGEEncoder(offline_threads=9)


def test_offline_thread_recipe_cannot_mix_embedding_shards(tmp_path):
    args = {
        "directory": tmp_path,
        "products": catalog(),
        "catalog_sha256": "fixture",
        "encoder": ToyEncoder(),
        "offline_threads": 4,
    }
    assert dense.build_embeddings(**args)
    manifest = json.loads((tmp_path / "embeddings.json").read_text())
    assert manifest["key"]["offline_threads"] == 4
    with pytest.raises(ValueError, match="identity"):
        dense.build_embeddings(**{**args, "offline_threads": 8})
    assert dense.build_index(tmp_path, offline_threads=4)
    loaded = dense.DenseIndex.load(tmp_path, threads=2, validate_catalog=False)
    assert loaded.meta["hnsw"]["build_threads"] == 4
    assert loaded.threads == 2


def test_index_only_cli_uses_bulk_threads_without_reembedding(tmp_path):
    from esci_search.cli import main

    dense.build_embeddings(
        directory=tmp_path, products=catalog(), catalog_sha256="fixture", encoder=ToyEncoder()
    )
    before = json.loads((tmp_path / "embeddings.json").read_text())
    assert (
        main(
            [
                "hybrid",
                "index",
                "--directory",
                str(tmp_path),
                "--offline-threads",
                "8",
                "--max-minutes",
                "1",
            ]
        )
        == 0
    )
    assert json.loads((tmp_path / "embeddings.json").read_text()) == before
    assert (
        dense.DenseIndex.load(tmp_path, validate_catalog=False).meta["hnsw"]["build_threads"] == 8
    )


def test_length_buckets_restore_canonical_vector_mapping_and_change_cache_identity(tmp_path):
    products = pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["book", "coat", "apple"],
            "brand": ["", "", ""],
            "color": ["", "", ""],
        }
    )
    args = {
        "directory": tmp_path,
        "products": products,
        "catalog_sha256": "fixture",
        "encoder": ToyEncoder(),
        "shard_size": 3,
        "batch_size": 2,
    }
    assert dense.build_embeddings(**args, length_buckets=True)
    manifest = json.loads((tmp_path / "embeddings.json").read_text())
    array = np.load(tmp_path / manifest["shards"][0]["file"])
    assert np.argmax(array, axis=1).tolist() == [1, 2, 0]
    assert manifest["key"]["batch_order"] == "length-descending-within-shard"
    with pytest.raises(ValueError, match="identity"):
        dense.build_embeddings(**args, length_buckets=False)


def test_fuse_frames_uses_saved_ranks_and_preserves_unjudged_union():
    lexical = pl.DataFrame(
        {
            "query_id": [1, 1, 2],
            "product_id": ["a", "b", "c"],
            "score": [1.0, 999.0, 2.0],
            "rank": [2, 1, 1],
        }
    )
    semantic = pl.DataFrame(
        {
            "query_id": [1, 1, 2],
            "product_id": ["a", "x", "z"],
            "score": [0.2, 0.1, 0.8],
            "rank": [1, 2, 1],
        }
    )
    fused = dense.fuse_frames([lexical, semantic], weights=(1, 1), k=3)
    first = fused.filter(pl.col("query_id") == 1).sort("rank")
    assert first["product_id"].to_list() == ["a", "b", "x"]
    assert first["score"][0] == pytest.approx(1 / 61 + 1 / 62)
    second = fused.filter(pl.col("query_id") == 2).sort("rank")
    assert second["product_id"].to_list() == ["c", "z"]


def test_fuse_frames_rejects_duplicate_or_gapped_saved_ranks():
    bad = pl.DataFrame(
        {"query_id": [1, 1], "product_id": ["a", "b"], "score": [1.0, 2.0], "rank": [1, 3]}
    )
    with pytest.raises(ValueError, match="ranks"):
        dense.fuse_frames([bad], weights=[1])


def test_fusion_selection_records_all_ten_trials_and_writes_chosen_run(tmp_path, monkeypatch):
    from esci_search import config, runs
    from esci_search import retrieval_lexical as lexical

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    qrels = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2],
            "product_id": ["a", "b", "c", "d"],
            "esci_label": ["E", "I", "E", "I"],
        }
    )
    lexical_run = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2],
            "product_id": ["b", "a", "d", "c"],
            "score": [2.0, 1.0, 2.0, 1.0],
            "rank": [1, 2, 1, 2],
        }
    )
    dense_run = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 2, 2, 2],
            "product_id": ["a", "x", "b", "c", "y", "d"],
            "score": [3.0, 2.0, 1.0, 3.0, 2.0, 1.0],
            "rank": [1, 2, 3, 1, 2, 3],
        }
    )
    runs.write_run(lexical_run, protocol="B", split="dev", system=lexical.SYSTEM)
    runs.write_run(dense_run, protocol="B", split="dev", system=dense.SYSTEM_DENSE)
    cluster_path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    cluster_path.parent.mkdir(parents=True)
    pl.DataFrame(
        {"product_id": ["a", "b"], "cluster_id": ["a", "b"], "cluster_size": [1, 1]}
    ).write_parquet(cluster_path)
    monkeypatch.setattr(
        runs,
        "labels",
        lambda split: qrels if split == "dev" else (_ for _ in ()).throw(AssertionError()),
    )
    monkeypatch.setattr(
        lexical,
        "query_table",
        lambda split: pl.DataFrame({"query_id": [1, 2], "query_norm": ["one", "two"]}),
    )
    output = tmp_path / "selected.json"
    result = dense.tune_fusion(output=output, B=100)
    assert result["trial_count"] == 10
    assert result["selected"]["weights"] == [1.0, 1.0]
    assert result["selected"]["deduplicate"] is False
    assert result["vs_bm25"]["clustered"]["dcg@10_lower"]["diff"] > 0
    assert result["vs_bm25"]["clustered"]["dcg@10_upper"]["diff"] > 0
    chosen = runs.read_run("B", "dev", dense.SYSTEM_HYBRID).sort("query_id", "rank")
    assert chosen["product_id"].to_list() == ["a", "b", "x", "c", "d", "y"]
    assert json.loads(output.read_text())["trial_count"] == 10
    train_lexical = lexical_run.with_columns((pl.col("query_id") + 10).alias("query_id"))
    train_dense = dense_run.with_columns((pl.col("query_id") + 10).alias("query_id"))
    runs.write_run(train_lexical, protocol="B", split="train", system=lexical.SYSTEM)
    runs.write_run(
        train_dense,
        protocol="B",
        split="train",
        system=dense.SYSTEM_DENSE,
        meta={"config": {"dense_ef_search": 999}},
    )
    with pytest.raises(ValueError, match="search"):
        dense.fuse_selected_runs(["train"], result)
    runs.write_run(
        train_dense,
        protocol="B",
        split="train",
        system=dense.SYSTEM_DENSE,
        meta={"config": {"dense_ef_search": 500}},
    )

    class OneBlock:
        def expired(self):
            return any((dense.root() / "fusion" / "train").rglob("block-*.parquet"))

    assert not dense.fuse_selected_runs(["train"], result, query_block=1, budget=OneBlock())
    assert not runs.run_path("B", "train", dense.SYSTEM_HYBRID).exists()
    assert dense.fuse_selected_runs(["train"], result, query_block=1)
    assert runs.read_run("B", "train", dense.SYSTEM_HYBRID).height == 6


def test_ann_calibration_uses_exact_vectors_and_selects_first_passing_breadth(tmp_path):
    vectors = ToyEncoder().encode(["apple.", "book.", "coat."])
    index = dense.DenseIndex.from_vectors(["a", "b", "c"], vectors, threads=1)
    queries = pl.DataFrame({"query_id": [1, 2], "query": ["apple", "book"]})
    report = dense.calibrate_ann(
        index,
        queries,
        encoder=ToyEncoder(),
        ef_values=(500, 750),
        k=3,
        output=tmp_path / "calibration.json",
    )
    assert report["queries"] == 2
    assert report["selected_ef_search"] == 500
    assert report["recall_gate_passed"] is True
    assert [row["recall_at_k"] for row in report["settings"]] == [1.0, 1.0]
    assert all(row["search_p95_ms"] >= 0 for row in report["settings"])
    assert index.index.hnsw.efSearch == 500


def test_dense_run_recipe_records_effective_ann_search_breadth(tmp_path, monkeypatch):
    from esci_search import runs

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    index = dense.DenseIndex.from_vectors(
        ["a", "b", "c"], ToyEncoder().encode(["apple.", "book.", "coat."])
    )
    index.meta = {"index_id": "fixture"}

    class Service:
        candidate_k = 3
        weights = (1.0, 1.0)
        rrf_k = 60
        clusters = None
        lexical = type("Lexical", (), {"meta": {"index_id": "lexical"}})()

        def __init__(self):
            self.dense = index

        def search(self, query, k):
            return [("a", 1.0)]

    queries = {"dev": pl.DataFrame({"query_id": [1], "query": ["apple"]})}
    dense.write_runs(["dev"], retriever=Service(), queries_by_split=queries, k=1, ef_search=500)
    sidecar = runs.run_path("B", "dev", dense.SYSTEM_HYBRID).with_suffix(".json")
    first = json.loads(sidecar.read_text())
    dense.write_runs(["dev"], retriever=Service(), queries_by_split=queries, k=1, ef_search=750)
    second = json.loads(sidecar.read_text())
    assert first["config"]["dense_ef_search"] == 500
    assert second["config"]["dense_ef_search"] == 750
    assert first["config"]["recipe_id"] != second["config"]["recipe_id"]


def test_index_budget_checkpoints_partial_additions_and_resumes(tmp_path):
    dense.build_embeddings(
        directory=tmp_path,
        products=catalog(),
        catalog_sha256="fixture",
        encoder=ToyEncoder(),
        shard_size=1,
    )

    class OneShard:
        def __init__(self):
            self.calls = 0

        def expired(self):
            self.calls += 1
            return self.calls > 1

    assert dense.build_index(tmp_path, threads=1, budget=OneShard()) is False
    assert json.loads((tmp_path / "index-progress.json").read_text())["rows"] == 1
    assert not (tmp_path / "manifest.json").exists()
    assert dense.build_index(tmp_path, threads=1)
    assert dense.DenseIndex.load(tmp_path, validate_catalog=False).num_docs == 3


def test_write_runs_produces_protocol_b_and_resumes_without_reading_judgments(
    tmp_path, monkeypatch
):
    from esci_search import runs

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    queries = pl.DataFrame({"query_id": [1, 2], "query": ["apple", "book"]})

    class Service:
        candidate_k = 3
        weights = (1.0, 1.0)
        rrf_k = 60
        clusters = None
        dense = type("Dense", (), {"meta": {"index_id": "fixture-ann"}})()
        lexical = type("Lexical", (), {"meta": {"index_id": "fixture-bm25"}})()

        def search(self, query, k=500):
            return [("unjudged", 0.02), ("catalog-only", 0.01)]

    def refuse(*args, **kwargs):
        raise AssertionError("serving must not read judgments")

    monkeypatch.setattr(runs, "labels", refuse)
    assert dense.write_runs(
        ["dev"], retriever=Service(), queries_by_split={"dev": queries}, k=2, query_block=1
    )
    run = runs.read_run("B", "dev", dense.SYSTEM_HYBRID)
    assert run["product_id"].n_unique() == 2
    assert run.height == 4
    assert sorted(run.filter(pl.col("query_id") == 1)["rank"].to_list()) == [1, 2]
    sidecar = json.loads(
        runs.run_path("B", "dev", dense.SYSTEM_HYBRID).with_suffix(".json").read_text()
    )
    assert sidecar["protocol"] == "B"
    assert sidecar["config"]["k"] == 2
    assert dense.write_runs(
        ["dev"], retriever=Service(), queries_by_split={"dev": queries}, k=2, query_block=1
    )


def test_hybrid_serving_returns_rrf_union_and_handles_empty_query():
    from esci_search import retrieval_lexical as lex

    postings = lex.postings_from_tokens(["a", "b", "c"], [["appl"], ["book"], ["coat"]])
    lexical = lex.LexicalIndex.from_postings(postings, 0.9, 0.4)
    ann = dense.DenseIndex.from_vectors(["a", "b", "c"], np.eye(3, dtype=np.float32))

    class ThreeEncoder:
        def encode(self, values, *, queries=False):
            return np.asarray([[0, 1, 0]], np.float32)

    service = dense.HybridRetriever(lexical, ann, encoder=ThreeEncoder(), candidate_k=3)
    assert service.search("", k=2) == []
    result = service.search("apple", k=2)
    assert len(result) == 2
    assert result[0][0] == "a"
    assert result[1][0] == "b"
