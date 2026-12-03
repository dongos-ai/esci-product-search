import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, runs, student, text
from esci_search.catalog_rerank import rerank_catalog


def test_catalog_reranker_preserves_query_batches_k_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    population = pl.DataFrame(
        {"query_id": [1, 2, 3], "query": ["shoes &amp; boots", "hat", "empty"]}
    )
    monkeypatch.setattr(runs, "candidates", lambda split: population)
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    prepared.parent.mkdir(parents=True)
    population.write_parquet(prepared)
    products = pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["shoes", "boots", "hat"],
            "brand": ["A", "B", "C"],
            "color": ["red", "blue", "black"],
        }
    )
    catalog = tmp_path / "products.parquet"
    products.write_parquet(catalog)
    monkeypatch.setattr(text, "products_clean_path", lambda: catalog)
    monkeypatch.setattr(text, "product_frame", lambda columns: products)
    source = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 2],
            "product_id": ["a", "b", "c", "c"],
            "score": [3.0, 2.0, 1.0, 1.0],
            "rank": [1, 2, 3, 1],
        }
    )
    runs.write_run(source, protocol="B", split="dev", system="B-upstream")
    seen = []

    class Fake:
        model_sha256 = "fake-model"

        def __init__(self, *args, **kwargs):
            self.metadata = {
                "template": "tbc",
                "max_length": 64,
                "provenance": {"kind": "synthetic test"},
            }

        def score_pairs(self, queries, docs, batch_size):
            assert len(set(queries)) == 1 and len(queries) <= 2 and batch_size == 2
            assert "&amp;" not in queries[0]
            assert all("Brand:" in doc for doc in docs)
            seen.append((queries, docs))
            return np.arange(len(docs), dtype=float)

    monkeypatch.setattr(student, "OnnxScorer", Fake)
    export = tmp_path / "export"
    export.mkdir()
    (export / "export.json").write_text("{}")
    args = {"export_dir": export, "system": "B-final", "input_system": "B-upstream", "k": 2}
    assert rerank_catalog(**args)
    run = runs.read_run("B", "dev", "B-final").sort("query_id", "rank")
    assert run["product_id"].to_list() == ["b", "a", "c"]
    assert len(seen) == 2
    meta = json.loads(runs.run_path("B", "dev", "B-final").with_suffix(".json").read_text())
    assert meta["query_population"] == 3 and meta["empty_queries"] == 1
    assert rerank_catalog(**args) and len(seen) == 2
    shard = next((config.artifacts_dir() / "catalog-rerank").glob("*/q1.parquet"))
    shard.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        rerank_catalog(**args)
    assert rerank_catalog(**{**args, "system": "B-pilot-final", "max_queries": 2})
    assert not runs.run_path("B", "dev", "B-pilot-final").exists()
    pilot = next((config.artifacts_dir() / "catalog-rerank").glob("*/pilot.json"))
    assert json.loads(pilot.read_text())["scope"] == "limited exploratory dev pilot"
    from esci_search import catalog_rerank

    original = catalog_rerank.runtime_identity()
    monkeypatch.setattr(
        catalog_rerank, "runtime_identity", lambda: {**original, "host": "new-runtime-host"}
    )
    previous_calls = len(seen)
    assert rerank_catalog(**{**args, "system": "B-pilot-final", "max_queries": 2})
    assert len(seen) > previous_calls


def test_catalog_reranker_refuses_train_and_bad_k_before_loading():
    with pytest.raises(ValueError, match="dev/test"):
        rerank_catalog(
            export_dir="missing", system="B-final", input_system="B-upstream", split="train"
        )
    with pytest.raises(ValueError, match="K"):
        rerank_catalog(export_dir="missing", system="B-final", input_system="B-upstream", k=0)
