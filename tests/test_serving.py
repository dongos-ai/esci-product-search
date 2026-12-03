"""Serving contracts on a tiny catalog. Agent-written (2026-10-30)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from esci_search import serving


class Lexical:
    product_ids = pl.Series("product_id", ["a", "b", "c"])

    def token_ids(self, tokens):
        return [] if tokens == ["zzzzzz"] else [1]

    def search_ids(self, tokens, k):
        if len(tokens) == 0:
            return np.array([], dtype=int), np.array([]), 0
        return np.array([0, 1, 2])[:k], np.array([3.0, 2.0, 1.0])[:k], 0


def catalog():
    return pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["red shoes", "blue shoes", "hat"],
            "brand": ["A", "B", "C"],
            "color": ["red", "blue", "black"],
        }
    )


def test_search_empty_oov_and_bounds():
    engine = serving.SearchEngine(Lexical(), catalog(), bundle_id="test")
    for query in ["", "  ", "x" * 257]:
        with pytest.raises(ValueError):
            engine.search(query)
    with pytest.raises(ValueError):
        engine.search("shoes", k=11)
    assert engine.search("zzzzzz")["results"] == []
    assert [r["product_id"] for r in engine.search("shoes", k=2)["results"]] == ["a", "b"]


def test_reranker_receives_serving_template_and_raw_scores():
    class Reranker:
        def score_pairs(self, queries, docs, batch_size):
            assert queries == ["shoes"] * 3
            assert "Brand: A" in docs[0] and "Color: red" in docs[0]
            return np.array([-5.0, 10.0, 2.0])

    engine = serving.SearchEngine(Lexical(), catalog(), scorer=Reranker(), bundle_id="test")
    result = engine.search("shoes", k=2)
    assert [r["product_id"] for r in result["results"]] == ["b", "c"]
    assert result["results"][0]["score"] == 10.0
    assert result["bundle_id"] == "test"
    assert result["timing_ms"]["total"] >= 0


def test_candidate_trace_is_exact_pre_cross_encoder_order_and_never_scores():
    captured = {}

    class Reranker:
        def score_pairs(self, queries, docs, batch_size):
            captured["queries"], captured["docs"] = queries, docs
            return np.arange(len(docs), dtype=float)

    engine = serving.SearchEngine(Lexical(), catalog(), scorer=Reranker(), bundle_id="trace")
    trace = engine.rerank_candidates(" shoes ")
    assert "docs" not in captured
    assert [row["product_id"] for row in trace] == ["a", "b", "c"]
    assert [row["score"] for row in trace] == [3.0, 2.0, 1.0]
    engine.search(" shoes ", k=2)
    assert captured["docs"] == [row["doc"] for row in trace]
    assert captured["queries"] == [row["query"] for row in trace]
    assert engine.rerank_candidates("zzzzzz") == []
    assert len(engine.rerank_candidates("shoes", k=1)) == 1
    with pytest.raises(ValueError):
        engine.rerank_candidates("shoes", k=engine.fuse_k + 1)


def test_exported_field_template_is_shared_by_trace_and_serving():
    class Reranker:
        def __init__(self):
            self.metadata = {"template": "tbcd"}

        def score_pairs(self, queries, docs, batch_size):
            assert all("Description:" in doc for doc in docs)
            return np.arange(len(docs), dtype=float)

    products = catalog().with_columns(pl.lit("description evidence").alias("description"))
    engine = serving.SearchEngine(Lexical(), products, scorer=Reranker(), bundle_id="fields")
    assert all("Description:" in row["doc"] for row in engine.rerank_candidates("shoes"))
    engine.search("shoes")
    with pytest.raises(ValueError, match="field"):
        serving.SearchEngine(Lexical(), catalog(), scorer=Reranker())


def test_engine_uses_frozen_fusion_weights_and_content_clusters():
    class Dense:
        def search_text(self, query, k):
            return [("b", 9.0), ("c", 8.0), ("a", 7.0)]

    engine = serving.SearchEngine(
        Lexical(),
        catalog(),
        dense=Dense(),
        fusion_weights=(0.0, 1.0),
        rrf_k=60.0,
        clusters={"b": "duplicate", "c": "duplicate"},
    )
    assert [row["product_id"] for row in engine.search("shoes")["results"]] == ["b", "a"]
    with pytest.raises(ValueError, match="fusion"):
        serving.SearchEngine(Lexical(), catalog(), fusion_weights=(0.0, 0.0))


def test_evaluation_keeps_full_ce_head_and_cross_cutoff_ties():
    class Tied:
        def score_pairs(self, queries, docs, batch_size):
            assert batch_size == 3 and len(queries) == 3
            return np.ones(3)

    engine = serving.SearchEngine(
        Lexical(), catalog(), scorer=Tied(), retrieve_k=3, fuse_k=3, rerank_k=3
    )
    assert len(engine.search("shoes", k=1)["results"]) == 1
    evaluation = engine.rank_for_evaluation("shoes")
    assert [row["product_id"] for row in evaluation["ranked"]] == ["a", "b", "c"]
    assert [row["score"] for row in evaluation["ranked"]] == [1.0, 1.0, 1.0]
    assert evaluation["timing_ms"]["cross_encoder"] >= 0 and not evaluation["fallbacks"]


def test_bundle_verification_rejects_tampering_and_traversal(tmp_path):
    (tmp_path / "asset").write_text("original", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "assets": {"asset": serving.sha256(tmp_path / "asset")},
        "settings": {"products": "asset"},
    }
    manifest["bundle_id"] = serving.bundle_identity(manifest["assets"], manifest["settings"])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert serving.verify_bundle(tmp_path)["schema_version"] == 1
    (tmp_path / "asset").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        serving.verify_bundle(tmp_path)
    manifest["assets"] = {"../outside": "invalid"}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="path"):
        serving.verify_bundle(tmp_path)


def test_manifest_settings_and_unlisted_files_cannot_bypass_integrity(tmp_path):
    (tmp_path / "products").write_text("pinned", encoding="utf-8")
    assets = {"products": serving.sha256(tmp_path / "products")}
    settings = {"products": "products"}
    manifest = {
        "schema_version": 1,
        "assets": assets,
        "settings": settings,
        "bundle_id": serving.bundle_identity(assets, settings),
    }
    target = tmp_path / "manifest.json"
    target.write_text(json.dumps(manifest), encoding="utf-8")
    assert serving.verify_bundle(tmp_path)
    settings["products"] = "different"
    target.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        serving.verify_bundle(tmp_path)
    settings["products"] = "products"
    target.write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "unlisted").write_text("unchecked", encoding="utf-8")
    with pytest.raises(ValueError, match="unlisted"):
        serving.verify_bundle(tmp_path)


def test_benchmark_records_cpu_cost_and_latency():
    engine = serving.SearchEngine(Lexical(), catalog(), bundle_id="test")
    result = serving.benchmark(engine, ["shoes", "hat"], warmup=1, repeats=2)
    assert result["requests"] == 4
    assert result["p99_ms"] >= result["p50_ms"] >= 0
    assert result["cpu_ms_per_query"] >= 0
    assert result["scope"] == "in-process; no HTTP, queueing or cloud cost"


def test_http_validation_health_and_no_query_logging():
    from fastapi.testclient import TestClient

    engine = serving.SearchEngine(Lexical(), catalog(), bundle_id="api-test")
    with TestClient(serving.create_app(engine)) as client:
        assert client.get("/health").json()["bundle_id"] == "api-test"
        assert client.post("/search", json={"query": "shoes", "k": 2}).status_code == 200
        assert client.post("/search", json={"query": " ", "k": 2}).status_code == 400
        assert client.post("/search", json={"query": "shoes", "k": 2000}).status_code == 422
        assert client.post("/search", json={"query": "shoes", "k": True}).status_code == 422
        metrics = client.get("/metrics").json()
        assert metrics["requests"] == 2 and metrics["errors"] == 1
        assert "query" not in metrics


def test_publication_refuses_incomplete_lexical_component(tmp_path, monkeypatch):
    lexical = tmp_path / "not-an-index"
    lexical.mkdir()
    (lexical / "placeholder.txt").write_text("incomplete", encoding="utf-8")
    monkeypatch.setattr(serving.text, "product_frame", lambda **kwargs: catalog())
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        serving.build_bundle(lexical=lexical, output=tmp_path / "bundles")
    assert not any(
        p.is_dir() and not p.name.startswith(".") for p in (tmp_path / "bundles").iterdir()
    )
