"""Learned retrieval caches must preserve their declared query blocks before publication."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from esci_search import retrieval_dense as dense
from esci_search import retriever_evaluation as evaluation
from esci_search import runs


class Encoder:
    source_identity = "synthetic-source"

    def encode(self, values, *, queries=False):
        assert queries
        return np.asarray(
            [[1, 1, 0, 0] if value == "a" else [0, 0, 1, 1] for value in values], np.float32
        )


class AfterFirstPart:
    def __init__(self, directory):
        self.directory = directory

    def expired(self):
        return bool(list(self.directory.rglob("queries-0000000.json")))


def writer(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    queries = pl.DataFrame({"query_id": [1, 2], "query": ["a", "b"]})
    directory = tmp_path / "parts"
    if mode == "dense":
        index = dense.DenseIndex.from_vectors(
            ["a", "b", "c", "d"], np.eye(4, dtype=np.float32), threads=1
        )
        index.meta = {"index_id": "synthetic-graph"}
        kwargs = {
            "index": index,
            "encoder": Encoder(),
            "queries": queries,
            "split": "dev",
            "system": "B-trained-dense-mined-s1",
            "directory": directory,
            "context": {"plan_identity": "synthetic", "training_fingerprint": "synthetic"},
            "k": 2,
            "query_block": 1,
        }
        return evaluation.write_dense_run, kwargs
    inputs = dense._run_frame(
        [(1, "a", 2.0, 1), (1, "b", 1.0, 2), (2, "c", 2.0, 1), (2, "d", 1.0, 2)]
    )
    left = runs.write_run(inputs, protocol="B", split="dev", system="B-bm25")
    right = runs.write_run(inputs, protocol="B", split="dev", system="B-trained-dense-labeled-i-s1")
    kwargs = {
        "split": "dev",
        "lexical_path": left,
        "dense_path": right,
        "system": "B-trained-hybrid-mined-s1",
        "queries": queries,
        "directory": directory,
        "selected": {
            "weights": [1.0, 0.5],
            "rrf_k": 60,
            "k": 2,
            "candidate_k": 2,
            "fuse_k": 2,
            "deduplicate": False,
        },
        "clusters": None,
        "context": {"plan_identity": "synthetic"},
        "query_block": 1,
    }
    return evaluation.write_fused_run, kwargs


@pytest.mark.parametrize("mode", ["dense", "fusion"])
@pytest.mark.parametrize(
    "damage",
    [
        "foreign-query",
        "other-block",
        "missing-query",
        "short-depth",
        "bad-ranks",
        "wrong-query-count",
        "wrong-file",
    ],
)
def test_rehashed_cached_part_cannot_change_declared_query_block(
    tmp_path, monkeypatch, mode, damage
):
    function, kwargs = writer(tmp_path, monkeypatch, mode)
    assert not function(**kwargs, budget=AfterFirstPart(kwargs["directory"]))
    part = next(kwargs["directory"].rglob("queries-0000000.parquet"))
    frame = pl.read_parquet(part)
    if damage in ("foreign-query", "other-block"):
        frame = frame.with_columns(
            pl.lit(9999 if damage == "foreign-query" else 2, dtype=pl.Int64).alias("query_id")
        )
    elif damage == "missing-query":
        frame = frame.head(0)
    elif damage == "short-depth":
        frame = frame.head(1)
    elif damage == "bad-ranks":
        frame = frame.with_columns((pl.col("rank") + 1).alias("rank"))
    frame.write_parquet(part)
    record = json.loads(part.with_suffix(".json").read_bytes())
    record["sha256"] = dense._sha(part)
    if damage == "wrong-query-count":
        record["queries"] = 17
    elif damage == "wrong-file":
        other = part.with_name("another-part.parquet")
        other.write_bytes(part.read_bytes())
        record["file"] = other.name
    part.with_suffix(".json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="query|block|rank|cached|depth|count|coverage"):
        function(**kwargs)
    assert not runs.run_path("B", "dev", kwargs["system"]).exists()


@pytest.mark.parametrize("mode", ["dense", "fusion"])
def test_rehashed_final_run_cannot_bypass_query_population_check(tmp_path, monkeypatch, mode):
    function, kwargs = writer(tmp_path, monkeypatch, mode)
    assert function(**kwargs)
    target = runs.run_path("B", "dev", kwargs["system"])
    frame = pl.read_parquet(target).with_columns(
        pl.when(pl.col("query_id") == 1)
        .then(pl.lit(9999))
        .otherwise(pl.col("query_id"))
        .alias("query_id")
    )
    frame.write_parquet(target)
    meta = json.loads(target.with_suffix(".json").read_bytes())
    meta["sha256"] = dense._sha(target)
    target.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="query|block|cached|coverage"):
        function(**kwargs)


def test_fusion_resume_accepts_empty_zero_weight_and_deduplicated_query_depths(
    tmp_path, monkeypatch
):
    function, kwargs = writer(tmp_path, monkeypatch, "fusion")
    kwargs["queries"] = pl.DataFrame({"query_id": [1, 2, 3, 4], "query": ["a", "", "b", "zero"]})
    left = dense._run_frame(
        [(1, "a", 2.0, 1), (1, "b", 1.0, 2), (3, "c", 2.0, 1), (3, "d", 1.0, 2)]
    )
    right = dense._run_frame([(4, "a", 1.0, 1)])
    runs.write_run(left, protocol="B", split="dev", system="B-bm25")
    runs.write_run(right, protocol="B", split="dev", system="B-trained-dense-labeled-i-s1")
    kwargs.update(query_block=2, clusters={"a": "same", "b": "same"})
    kwargs["selected"].update(weights=[1.0, 0.0], deduplicate=True)
    assert not function(**kwargs, budget=AfterFirstPart(kwargs["directory"]))
    assert function(**kwargs)
    target = runs.run_path("B", "dev", kwargs["system"])
    observed = pl.read_parquet(target).sort("query_id", "rank")
    assert observed.select("query_id", "product_id").rows() == [(1, "a"), (3, "c"), (3, "d")]
    before = target.with_suffix(".json").read_bytes()
    assert function(**kwargs)
    assert target.with_suffix(".json").read_bytes() == before


def test_dense_cached_empty_cleaned_query_is_valid_and_nonempty_cached_query_is_not_reencoded(
    tmp_path, monkeypatch
):
    function, kwargs = writer(tmp_path, monkeypatch, "dense")
    kwargs["queries"] = pl.DataFrame({"query_id": [1, 2, 3], "query": ["a", "<br>", "b"]})
    kwargs["query_block"] = 2
    assert not function(**kwargs, budget=AfterFirstPart(kwargs["directory"]))
    original = kwargs["encoder"].encode

    def only_remaining(values, **options):
        assert values == ["b"]
        return original(values, **options)

    kwargs["encoder"].encode = only_remaining
    assert function(**kwargs)
    run = runs.read_run("B", "dev", kwargs["system"])
    assert run["query_id"].unique().sort().to_list() == [1, 3]


@pytest.mark.parametrize("mode", ["dense", "fusion"])
def test_publication_consumes_the_cached_bytes_that_were_verified(tmp_path, monkeypatch, mode):
    function, kwargs = writer(tmp_path, monkeypatch, mode)
    assert not function(**kwargs, budget=AfterFirstPart(kwargs["directory"]))
    part = next(kwargs["directory"].rglob("queries-0000000.parquet"))
    original_rows = pl.read_parquet(part).sort("rank")

    def alter_earlier_part():
        original_rows.with_columns(pl.lit(999.0).alias("score")).write_parquet(part)

    if mode == "dense":
        original = kwargs["encoder"].encode

        def remaining(values, **options):
            alter_earlier_part()
            return original(values, **options)

        kwargs["encoder"].encode = remaining
    else:
        original = dense.fuse_frames

        def fuse(frames, **options):
            if any(2 in frame["query_id"].to_list() for frame in frames):
                alter_earlier_part()
            return original(frames, **options)

        monkeypatch.setattr(dense, "fuse_frames", fuse)
    assert function(**kwargs)
    observed = (
        runs.read_run("B", "dev", kwargs["system"]).filter(pl.col("query_id") == 1).sort("rank")
    )
    assert observed.equals(original_rows)


def test_fusion_input_replaced_after_hash_cannot_publish_under_old_source_digest(
    tmp_path, monkeypatch
):
    function, kwargs = writer(tmp_path, monkeypatch, "fusion")
    path = kwargs["lexical_path"]
    original = dense._sha
    changed = False

    def replace_after_hash(source):
        nonlocal changed
        result = original(source)
        if source == path and not changed:
            changed = True
            dense._run_frame(
                [(1, "c", 2.0, 1), (1, "d", 1.0, 2), (2, "a", 2.0, 1), (2, "b", 1.0, 2)]
            ).write_parquet(path)
        return result

    monkeypatch.setattr(dense, "_sha", replace_after_hash)
    with pytest.raises(ValueError, match="source|checksum|snapshot"):
        function(**kwargs)
    assert changed
    assert not runs.run_path("B", "dev", kwargs["system"]).exists()
