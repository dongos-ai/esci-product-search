"""Fused-pool LTR provenance, target alignment, bounded caches and real LambdaMART."""

from __future__ import annotations

import hashlib
import importlib
import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, ltr, runs, student, text


def module():
    assert importlib.util.find_spec("esci_search.augmented_ltr") is not None, "fused LTR missing"
    return importlib.import_module("esci_search.augmented_ltr")


@pytest.fixture
def pool(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    keys = [(q, p) for q in range(40) for p in ("exact", "human-i", "unknown")]
    frame = pl.DataFrame(
        {
            "query_id": [q for q, p in keys],
            "product_id": [p for q, p in keys],
            "query": ["red shirt"] * len(keys),
            "query_norm": ["red shirt"] * len(keys),
            "label_gain": [1.0, 0.0, 0.0] * 40,
            "label_weight": [1.0, 1.0, 0.1] * 40,
            "label_origin": ["human", "human", "assumed_irrelevant"] * 40,
            "doc": ["unused doc"] * len(keys),
            "teacher_doc": ["unused teacher doc"] * len(keys),
        }
    ).sort(ltr.KEYS)
    directory = tmp_path / "pool"
    directory.mkdir()
    path = directory / "pairs.parquet"
    frame.write_parquet(path)
    retrieved = frame.select(ltr.KEYS).with_columns(
        pl.lit(1.0).alias("score"),
        pl.col("product_id").cum_count().over("query_id").cast(pl.Int32).alias("rank"),
    )
    source = runs.write_run(retrieved, protocol="B", split="train", system="B-hybrid-rrf")
    contract = {
        "system": "B-hybrid-rrf",
        "top_k": 200,
        "source_sha256": ltr._sha(source),
        "unjudged_label_assumption": {
            "gain": 0.0,
            "weight": 0.1,
            "origin": "assumed_irrelevant; not a human judgment",
        },
    }
    metadata = {
        "format": "esci-student-pool-v1",
        "split": "train",
        "identity": student._digest(contract),
        "contract": contract,
        "pairs_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_pairs": frame.height,
        "n_queries": 40,
    }
    (directory / "pool.json").write_text(json.dumps(metadata), encoding="utf-8")
    judged = (
        frame.filter(pl.col("label_origin") == "human")
        .select(*ltr.KEYS, "query", "query_norm")
        .with_columns(
            pl.Series("esci_label", ["E", "I"] * 40),
            pl.lit("train").alias("role"),
            pl.lit("fixture").alias("source"),
        )
    )
    config.prepared_dir().mkdir(parents=True)
    judged.write_parquet(config.prepared_dir() / "us_train_dev.parquet")
    products = pl.DataFrame(
        {
            "product_id": ["exact", "human-i", "unknown"],
            "title": ["red shirt", "blue hat", "green socks"],
            "brand": [""] * 3,
            "color": ["red", "blue", "green"],
            "bullets": [""] * 3,
        }
    )
    text.products_clean_path().parent.mkdir(parents=True)
    products.write_parquet(text.products_clean_path())
    monkeypatch.setattr(text, "product_frame", lambda **kwargs: products)
    return directory, frame, metadata, judged, products


def test_projected_reader_matches_student_contract_without_loading_documents(pool):
    a = module()
    directory, _frame, _meta, _judged, _products = pool
    full, meta = student.load_pool(directory)
    projected, observed = a.load_projected_pool(directory)
    assert observed == meta
    assert projected.equals(full.select(a.POOL_COLUMNS))
    assert "doc" not in projected.columns and "teacher_doc" not in projected.columns
    payload = json.loads((directory / "pool.json").read_text())
    for key, value in [
        ("split", "dev"),
        ("n_pairs", full.height + 1),
        ("identity", "wrong"),
        ("pairs_sha256", "wrong"),
    ]:
        damaged = {**payload, key: value}
        (directory / "pool.json").write_text(json.dumps(damaged), encoding="utf-8")
        with pytest.raises(ValueError):
            a.load_projected_pool(directory)
    (directory / "pool.json").write_text(json.dumps(payload), encoding="utf-8")


def test_targets_align_exact_keys_and_preserve_human_grades_and_assumption_weights(pool):
    a = module()
    _directory, frame, meta, judged, _products = pool
    frame = frame.reverse()
    queries = judged.select("query_id", "query", "query_norm").unique()
    a.validate_training_pool(frame, meta, queries, judged.select(*ltr.KEYS, "esci_label"))
    targets = a.training_targets(frame)
    assert targets.select(ltr.KEYS).equals(frame.select(ltr.KEYS))
    assert targets["label_index"].to_list()[:3] == [0, 0, 3]
    assert np.allclose(targets["sample_weight"].to_numpy()[:3], [0.1, 1.0, 1.0])
    grades = pl.DataFrame(
        {
            "label_gain": [0.0, 0.01, 0.1, 1.0],
            "label_weight": [1.0] * 4,
            "label_origin": ["human"] * 4,
            "query_id": [0] * 4,
            "product_id": list("abcd"),
        }
    )
    assert a.training_targets(grades)["label_index"].to_list() == [0, 1, 2, 3]
    for damaged in [
        frame.with_columns(pl.lit(1.0).alias("label_weight")),
        frame.with_columns(pl.lit(0.1).alias("label_gain")),
        frame.with_columns(pl.lit("other").alias("label_origin")),
    ]:
        with pytest.raises(ValueError):
            a.training_targets(damaged)


def test_full_train_query_and_judgment_coverage_guards(pool):
    a = module()
    _directory, frame, meta, judged, _products = pool
    queries = judged.select("query_id", "query", "query_norm").unique()
    labels = judged.select(*ltr.KEYS, "esci_label")
    for bad in [
        frame.filter(pl.col("query_id") != 0),
        frame.with_columns(
            pl.when(pl.col("query_id") == 0)
            .then(pl.lit("held out"))
            .otherwise(pl.col("query_norm"))
            .alias("query_norm")
        ),
        frame.filter(~((pl.col("query_id") == 0) & (pl.col("product_id") == "exact"))),
    ]:
        with pytest.raises((ValueError, AssertionError)):
            a.validate_training_pool(bad, meta, queries, labels)
    with pytest.raises(ValueError, match="human"):
        a.validate_training_pool(
            frame, meta, queries, labels.with_columns(pl.lit("S").alias("esci_label"))
        )


def test_float32_student_pool_grades_and_weights_match_canonical_classes(pool):
    a = module()
    _directory, frame, meta, judged, _products = pool
    mixed = frame.with_columns(
        pl.when(pl.col("product_id") == "exact")
        .then(0.1)
        .otherwise(pl.col("label_gain"))
        .cast(pl.Float32)
        .alias("label_gain"),
        pl.col("label_weight").cast(pl.Float32),
    )
    labels = judged.select(*ltr.KEYS, "esci_label").with_columns(
        pl.when(pl.col("product_id") == "exact")
        .then(pl.lit("S"))
        .otherwise(pl.col("esci_label"))
        .alias("esci_label")
    )
    a.validate_training_pool(
        mixed, meta, judged.select("query_id", "query", "query_norm").unique(), labels
    )
    grade_rows = pl.DataFrame(
        {
            "query_id": [0] * 5,
            "product_id": list("abcde"),
            "label_gain": pl.Series([1.0, 0.1, 0.01, 0.0, 0.0], dtype=pl.Float32),
            "label_weight": pl.Series([1.0, 1.0, 1.0, 1.0, 0.1], dtype=pl.Float32),
            "label_origin": ["human"] * 4 + ["assumed_irrelevant"],
        }
    )
    targets = a.training_targets(grade_rows)
    assert targets["label_index"].to_list() == [3, 2, 1, 0, 0]
    assert targets["sample_weight"].to_list()[-1] == float(np.float32(0.1))
    with pytest.raises(ValueError):
        a.training_targets(grade_rows.with_columns(pl.lit(0.1001).alias("label_gain")))


def test_feature_inputs_are_invariant_to_labels_ids_source_and_pool_metadata(pool):
    a = module()
    _directory, frame, _meta, _judged, products = pool
    base = a.pair_features(frame, products)
    perturbed = frame.with_columns(
        pl.lit("I").alias("esci_label"),
        pl.lit(12345.0).alias("label_gain"),
        pl.lit("test-origin").alias("source"),
        pl.lit("fake-teacher").alias("teacher_score"),
        pl.lit(999).alias("rank"),
    )
    other = a.pair_features(perturbed, products)
    assert base.equals(other)
    remapped = frame.with_columns((pl.col("query_id") + 1000).alias("query_id"))
    changed_ids = a.pair_features(remapped, products)
    assert base.select(ltr.FEATURE_NAMES).equals(changed_ids.select(ltr.FEATURE_NAMES))


def test_feature_shards_resume_and_refuse_changed_bytes(pool):
    a = module()
    directory, frame, _meta, _judged, _products = pool
    assert a.prepare_features(directory, shard_rows=17, max_minutes=0) is None
    cache = a.prepare_features(directory, shard_rows=17)
    manifest = json.loads((cache / "features.json").read_text())
    assert manifest["complete"] and sum(s["rows"] for s in manifest["shards"]) == frame.height
    assert a.prepare_features(directory, shard_rows=17) == cache
    shard = cache / manifest["shards"][0]["file"]
    shard.write_bytes(shard.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        a.prepare_features(directory, shard_rows=17)


def test_real_weighted_lambdamart_is_serving_compatible_and_never_exports_train(pool, monkeypatch):
    a = module()
    directory, frame, _meta, _judged, products = pool
    cache = a.prepare_features(directory, shard_rows=30)
    result = a.train(cache, seeds=(1, 2, 3), iterations=20)
    assert len(result) == 3 and all(r["complete"] for r in result)
    assert all(ltr.load_model(a.model_path(seed=s)).metadata["seed"] == s for s in (1, 2, 3))
    model = ltr.load_model(a.model_path(seed=1))
    assert model.feature_names == list(ltr.FEATURE_NAMES)
    predictions = model.predict(a.pair_features(frame, products))
    scored = frame.select(ltr.KEYS).with_columns(pl.Series("score", predictions))
    assert (
        scored.filter(pl.col("product_id") == "exact")["score"].min()
        > scored.filter(pl.col("product_id") == "human-i")["score"].max()
    )
    assert model.metadata["label_gain"] == [0.0, 0.01, 0.1, 1.0]
    assert model.metadata["unjudged_assumption"]["weight"] == 0.1
    assert model.metadata["training_split"] == "train"
    with pytest.raises(ValueError, match="train"):
        a.score(split="train", seeds=(1,))
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    train_rows = pl.read_parquet(prepared)
    pl.concat([train_rows, train_rows.with_columns(pl.lit("dev").alias("role"))]).write_parquet(
        prepared
    )
    retrieved = frame.select(ltr.KEYS).with_columns(
        pl.lit(1.0).alias("score"),
        pl.col("product_id").cum_count().over("query_id").cast(pl.Int32).alias("rank"),
    )
    runs.write_run(retrieved, protocol="B", split="dev", system="B-hybrid-rrf")
    monkeypatch.setattr(runs, "labels", lambda *args: pytest.fail("scoring read labels"))
    assert not a.score(split="dev", protocol="B", seeds=(1,), max_minutes=0)
    assert a.score(
        split="dev", protocol="B", seeds=(1, 2, 3), input_k=2, output_k=1, query_shard_size=17
    )
    for seed in (1, 2, 3):
        output = runs.read_run("B", "dev", f"B-fused-ltr-s{seed}")
        assert output.height == 40 and output["product_id"].unique().to_list() == ["exact"]
        assert output["rank"].to_list() == [1] * 40
    monkeypatch.setattr(
        ltr,
        "feature_frame",
        lambda *args, **kwargs: pytest.fail("unbounded A feature cache called"),
    )
    assert a.score(split="dev", protocol="A", seeds=(1,), query_shard_size=17)
    assert runs.read_run("A", "dev", "L5-fused-lambdamart-s1").height == 80
    bad = retrieved.with_columns(pl.lit(0).cast(pl.Int32).alias("rank"))
    runs.write_run(bad, protocol="B", split="dev", system="B-hybrid-rrf")
    with pytest.raises(ValueError, match="rank"):
        a.score(split="dev", protocol="B", seeds=(1,))


def test_fused_command_exposes_bounded_prepare_train_and_score_without_importing_gpu():
    import argparse

    assert importlib.util.find_spec("esci_search.commands.fused_ltr") is not None, (
        "fused CLI missing"
    )
    command = importlib.import_module("esci_search.commands.fused_ltr")
    parser = argparse.ArgumentParser()
    command.register(parser.add_subparsers(required=True))
    args = parser.parse_args(["fused-ltr", "prepare", "--pool", "local-pool", "--max-minutes", "7"])
    assert args.max_minutes == 7 and args.memory_gib == 3
    assert parser.parse_args(["fused-ltr", "train", "--cache", "local-cache"]).seeds == (1, 2, 3)
