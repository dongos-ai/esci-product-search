"""Bounded legacy controls exactly reproduce the frozen feature/model interface."""

from __future__ import annotations

import importlib
import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, jobs, ltr, runs, text


def module():
    assert importlib.util.find_spec("esci_search.legacy_ltr_score") is not None, (
        "bounded legacy scorer missing"
    )
    return importlib.import_module("esci_search.legacy_ltr_score")


def test_legacy_scorer_contract_is_available():
    module()


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    a = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    pairs = pl.DataFrame(
        {
            "query_id": np.repeat(np.arange(40), 2),
            "product_id": ["red", "blue"] * 40,
            "query": ["red shirt"] * 80,
            "query_norm": ["red shirt"] * 80,
            "source": ["fixture"] * 80,
        }
    )
    config.prepared_dir().mkdir(parents=True)
    pairs.write_parquet(config.prepared_dir() / "us_test_candidates.parquet")
    products = pl.DataFrame(
        {
            "product_id": ["red", "blue"],
            "title": ["red shirt", "blue hat"],
            "brand": ["A", "B"],
            "color": ["red", "blue"],
            "bullets": ["", ""],
        }
    )
    text.products_clean_path().parent.mkdir(parents=True)
    products.write_parquet(text.products_clean_path())
    monkeypatch.setattr(text, "product_frame", lambda **kwargs: products)
    features = ltr.build_features(pairs, products)
    labels = pairs.select(ltr.KEYS).with_columns(pl.Series("esci_label", ["E", "I"] * 40))
    for with_negation in (True, False):
        for seed in (1, 2):
            model = ltr.fit_ranker(
                features, labels, seed=seed, iterations=5, with_negation=with_negation
            )
            model.save(ltr.model_path(seed=seed, with_negation=with_negation))
    monkeypatch.setattr(runs, "labels", lambda *args: pytest.fail("legacy scoring opened labels"))
    return a, pairs, features


@pytest.mark.parametrize("variant", ["lexical", "noneg"])
def test_shards_match_frozen_predictions_and_complete_coverage_without_labels(prepared, variant):
    a, pairs, features = prepared
    assert a.score(split="test", variant=variant, seeds=(1, 2), query_shard_size=17)
    for seed in (1, 2):
        model = ltr.load_model(ltr.model_path(seed=seed, with_negation=variant != "noneg"))
        expected = (
            pairs.select(ltr.KEYS)
            .with_columns(pl.Series("score", model.predict(features)))
            .sort(ltr.KEYS)
        )
        name = ltr.system_name(seed, with_negation=variant != "noneg")
        actual = runs.read_run("A", "test", name)
        assert actual.equals(expected)
        meta = json.loads(runs.run_path("A", "test", name).with_suffix(".json").read_text())
        assert meta["labels_read"] is False and meta["query_population"] == 40


def test_partial_resume_skips_completed_feature_shards_and_refuses_corruption(
    prepared, monkeypatch
):
    a, _pairs, _features = prepared
    original_budget = jobs.Budget
    original_features = ltr.build_features
    seen = []

    class StopAfterOne:
        def __init__(self, minutes):
            pass

        def expired(self):
            return bool(seen)

    def record(pairs, *args, **kwargs):
        seen.extend(pairs["query_id"].unique().to_list())
        return original_features(pairs, *args, **kwargs)

    monkeypatch.setattr(ltr, "build_features", record)
    monkeypatch.setattr(jobs, "Budget", StopAfterOne)
    assert not a.score(split="test", seeds=(1,), query_shard_size=7)
    assert not runs.run_path("A", "test", "L5-lambdamart-s1").exists()
    monkeypatch.setattr(jobs, "Budget", original_budget)
    assert a.score(split="test", seeds=(1,), query_shard_size=7)
    assert len(seen) == len(set(seen)) == 40
    shard = next((config.artifacts_dir() / "ltr" / "legacy-score").glob("*/s1-*.parquet"))
    shard.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        a.score(split="test", seeds=(1,), query_shard_size=7)


def test_legacy_cli_defaults_to_matched_test_controls():
    import argparse

    assert importlib.util.find_spec("esci_search.commands.legacy_ltr_score") is not None
    command = importlib.import_module("esci_search.commands.legacy_ltr_score")
    parser = argparse.ArgumentParser()
    command.register(parser.add_subparsers(required=True))
    args = parser.parse_args(["legacy-ltr-score"])
    assert args.split == "test" and args.seeds == (1, 2, 3) and args.memory_gib == 3


def test_cosine_control_uses_only_existing_registered_sources_and_matches_predict(prepared):
    a, pairs, _features = prepared
    cosines = {}
    for name, system in ltr.COSINE_SYSTEMS.items():
        source = pairs.select(ltr.KEYS).with_columns(pl.Series("score", [0.8, 0.2] * 40))
        runs.write_run(source, protocol="A", split="test", system=system)
        cosines[name] = source
    features = ltr.build_features(pairs, text.product_frame(), zero_shot_scores=cosines)
    labels = pairs.select(ltr.KEYS).with_columns(pl.Series("esci_label", ["E", "I"] * 40))
    model = ltr.fit_ranker(features, labels, seed=3, iterations=5)
    model.save(ltr.model_path(seed=3, include_cosines=True))
    assert a.score(split="test", variant="cosine", seeds=(3,), query_shard_size=17)
    expected = (
        pairs.select(ltr.KEYS)
        .with_columns(pl.Series("score", model.predict(features)))
        .sort(ltr.KEYS)
    )
    assert runs.read_run("A", "test", "L5-lambdamart-cosine-s3").equals(expected)
    runs.run_path("A", "test", next(iter(ltr.COSINE_SYSTEMS.values()))).unlink()
    with pytest.raises(ValueError, match="registered.*missing"):
        a.score(split="test", variant="cosine", seeds=(3,), query_shard_size=17)


def test_model_replacement_after_load_cannot_rebind_old_booster_to_new_hash(prepared, monkeypatch):
    a, _pairs, _features = prepared
    original = ltr.load_model
    changed = []

    def replace_after_load(path):
        model = original(path)
        if not changed:
            path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            metadata["model_sha256"] = ltr._sha(path)
            path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            changed.append(True)
        return model

    monkeypatch.setattr(ltr, "load_model", replace_after_load)
    with pytest.raises(ValueError, match="provenance|model"):
        a.score(split="test", seeds=(1,))
    assert changed
