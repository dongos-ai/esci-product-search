"""LTR contracts: feature isolation, corrected gains, real learning and persisted inference."""

from __future__ import annotations

import importlib

import numpy as np
import polars as pl
import pytest


def module():
    assert importlib.util.find_spec("esci_search.ltr") is not None, "LTR module is missing"
    return importlib.import_module("esci_search.ltr")


def fixture():
    pairs = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2],
            "product_id": ["a", "b", "b", "c"],
            "query": ["red mug without lid"] * 2 + ["blue 12 inch pan"] * 2,
            "source": ["negations"] * 4,
            "esci_label": ["I"] * 4,
        }
    )
    products = pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["red mug with lid", "red mug", "blue 12 inch pan"],
            "brand": ["Acme"] * 3,
            "color": ["red", "red", "blue"],
            "bullets": ["", "", ""],
            "description": ["", "", ""],
        }
    )
    return pairs, products


def test_features_ignore_labels_sampling_source_and_row_order():
    ltr = module()
    pairs, products = fixture()
    expected = ltr.build_features(pairs, products).sort("query_id", "product_id")
    changed = pairs.reverse().with_columns(
        pl.lit("other").alias("source"), pl.lit("E").alias("esci_label")
    )
    actual = ltr.build_features(changed, products.reverse()).sort("query_id", "product_id")
    assert expected.equals(actual)
    assert expected["neg_term_in_title"].to_list()[:2] == [1.0, 0.0]
    assert expected["attr_number_match"].to_list()[-1] == 1.0
    from esci_search.leakage import check_feature_columns

    check_feature_columns([c for c in expected.columns if c not in ("query_id", "product_id")])


def test_candidate_coverage_and_cosines_are_strict():
    ltr = module()
    pairs, products = fixture()
    with pytest.raises(ValueError, match="missing product"):
        ltr.build_features(pairs, products.filter(pl.col("product_id") != "a"))
    with pytest.raises(ValueError, match="duplicate"):
        ltr.build_features(pl.concat([pairs, pairs.head(1)]), products)
    cos = pairs.select("query_id", "product_id").with_columns(pl.lit(0.2).alias("score"))
    out = ltr.build_features(pairs, products, zero_shot_scores={"cos_bge_small": cos})
    assert out["cos_bge_small"].to_list() == [pytest.approx(0.2)] * 4
    with pytest.raises(ValueError, match="coverage"):
        ltr.build_features(pairs, products, zero_shot_scores={"cos_bge_small": cos.head(1)})
    with pytest.raises(ValueError, match="zero-shot"):
        ltr.build_features(pairs, products, zero_shot_scores={"xfit_teacher": cos})


def test_empty_features_keep_schema_and_oov_is_finite():
    ltr = module()
    pairs, products = fixture()
    empty = ltr.build_features(pairs.head(0), products)
    assert empty.height == 0
    assert empty.columns == ltr.build_features(pairs, products).columns
    out = ltr.build_features(pairs.with_columns(pl.lit("").alias("query")), products)
    assert np.isfinite(out.drop("query_id", "product_id").to_numpy()).all()
    assert out["match_coverage_title"].sum() == 0


def learning_fixture():
    qids = np.repeat(np.arange(30), 4)
    strength = np.tile([0.0, 1.0, 2.0, 3.0], 30)
    frame = pl.DataFrame(
        {
            "query_id": qids,
            "product_id": [f"p{i}" for i in range(120)],
            "match_overlap_title": strength,
            "neg_term_in_title": np.tile([1.0, 0.0, 0.0, 0.0], 30),
        }
    )
    labels = frame.select("query_id", "product_id").with_columns(
        pl.Series("esci_label", ["I", "C", "S", "E"] * 30)
    )
    return frame, labels


def test_ranker_uses_corrected_gains_and_learns_without_dev_labels(tmp_path):
    ltr = module()
    frame, labels = learning_fixture()
    model = ltr.fit_ranker(frame, labels, seed=1, iterations=25)
    assert list(model.booster.params["label_gain"]) == [0.0, 0.01, 0.1, 1.0]
    assert model.booster.params["lambdarank_truncation_level"] >= 50
    scores = model.predict(frame).reshape(30, 4)
    assert (scores[:, 3] > scores[:, 0]).all()
    with pytest.raises(ValueError, match="train"):
        ltr.fit_ranker(frame, labels, seed=1, split="dev")
    path = tmp_path / "ranker.txt"
    model.save(path)
    restored = ltr.load_model(path)
    np.testing.assert_array_equal(restored.predict(frame), model.predict(frame))
    assert restored.feature_names == model.feature_names
    with pytest.raises(ValueError, match="feature"):
        restored.predict(frame.drop("match_overlap_title"))


def test_no_negation_ablation_and_bad_training_labels():
    ltr = module()
    frame, labels = learning_fixture()
    model = ltr.fit_ranker(frame, labels, seed=2, iterations=2, with_negation=False)
    assert "neg_term_in_title" not in model.feature_names
    with pytest.raises(ValueError, match="coverage"):
        ltr.fit_ranker(frame, labels.head(2), seed=1)
    with pytest.raises(ValueError, match="label"):
        ltr.fit_ranker(frame, labels.with_columns(pl.lit("Q").alias("esci_label")), seed=1)
    with pytest.raises(ValueError, match="empty"):
        ltr.fit_ranker(frame.head(0), labels.head(0), seed=1)


def test_model_hash_detects_tampering(tmp_path):
    ltr = module()
    frame, labels = learning_fixture()
    path = tmp_path / "ranker.txt"
    ltr.fit_ranker(frame, labels, seed=1, iterations=2).save(path)
    path.write_text(path.read_text(encoding="utf-8") + "\n# altered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        ltr.load_model(path)


def test_features_do_not_depend_on_other_candidates_or_identifier_values():
    ltr = module()
    pairs, products = fixture()
    whole = ltr.build_features(pairs, products)
    subset = ltr.build_features(pairs.head(1), products)
    assert subset.equals(whole.head(1))
    renamed = {"a": "zz", "b": "aa", "c": "bb"}
    changed_pairs = pairs.with_columns(
        pl.col("query_id") + 100, pl.col("product_id").replace_strict(renamed)
    )
    changed_products = products.with_columns(pl.col("product_id").replace_strict(renamed))
    actual = ltr.build_features(changed_pairs, changed_products)
    assert actual.drop("query_id", "product_id").equals(whole.drop("query_id", "product_id"))


def test_in_sample_train_predictions_are_refused_before_any_data_access():
    ltr = module()
    with pytest.raises(ValueError, match="cross-fitting"):
        ltr.score(split="train")


def test_offline_training_orchestrator_reads_train_labels_only(monkeypatch, tmp_path):
    ltr = module()
    frame, labels = learning_fixture()
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "us_train_dev.parquet").write_bytes(b"synthetic source identity")
    monkeypatch.setattr(ltr.config, "prepared_dir", lambda: prepared)
    monkeypatch.setattr(ltr.config, "models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(
        ltr, "feature_frame", lambda split, **kwargs: frame if split == "train" else None
    )
    reads = []

    def read_labels(split):
        reads.append(split)
        assert split == "train", "dev/test labels reached fitting"
        return labels

    monkeypatch.setattr(ltr.runs, "labels", read_labels)
    result = ltr.train(seeds=(1,), iterations=2)
    assert reads == ["train"]
    assert result[0]["seed"] == 1
    assert ltr.load_model().metadata["training_split"] == "train"


def test_bounded_catalog_reranking_never_reads_unjudged_labels(monkeypatch, tmp_path):
    from esci_search.commands import ltr as command

    assert hasattr(command, "score_bounded"), "bounded B command is missing"
    ltr = module()
    pairs, products = fixture()
    monkeypatch.setattr(ltr.config, "models_dir", lambda: tmp_path / "models")
    monkeypatch.setattr(ltr.config, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(ltr.config, "artifacts_dir", lambda: tmp_path / "artifacts")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    monkeypatch.setattr(ltr.config, "prepared_dir", lambda: prepared)
    candidates = pairs.with_columns(
        pl.lit("dev").alias("role"), pl.col("query").alias("query_norm")
    )
    candidates.write_parquet(prepared / "us_train_dev.parquet")
    products_path = tmp_path / "products.parquet"
    products.write_parquet(products_path)
    monkeypatch.setattr(ltr.text, "products_clean_path", lambda: products_path)
    monkeypatch.setattr(ltr.text, "product_frame", lambda **kwargs: products)
    features = ltr.build_features(pairs, products)
    labels = pairs.select("query_id", "product_id", "esci_label")
    ltr.fit_ranker(features, labels, seed=1, iterations=2).save(ltr.model_path())
    pool = pairs.select("query_id", "product_id").with_columns(
        pl.Series("rank", [1, 2, 1, 2]), pl.lit(1.0).alias("score")
    )
    ltr.runs.write_run(pool, protocol="B", split="dev", system="B-input")

    def forbidden_labels(split):
        raise AssertionError("B reranking must never request labels")

    monkeypatch.setattr(ltr.runs, "labels", forbidden_labels)
    assert command.score_bounded(
        split="dev", seeds=(1,), input_system="B-input", input_k=2, output_k=1, max_minutes=1
    )
    actual = ltr.runs.read_run("B", "dev", "B-ltr-lexical-s1")
    assert actual.height == 2
    assert actual["rank"].to_list() == [1, 1]
    assert set(actual["query_id"].to_list()) == {1, 2}

    def no_recompute(**kwargs):
        raise AssertionError("completed query shards should resume without feature recomputation")

    monkeypatch.setattr(ltr.text, "product_frame", no_recompute)
    assert command.score_bounded(
        split="dev", seeds=(1,), input_system="B-input", input_k=2, output_k=1, max_minutes=1
    )
    shard = next((tmp_path / "artifacts" / "ltr" / "bounded").glob("*/000000.parquet"))
    shard.write_bytes(shard.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        command.score_bounded(
            split="dev", seeds=(1,), input_system="B-input", input_k=2, output_k=1, max_minutes=1
        )


def test_bounded_catalog_job_obeys_budget_and_rejects_bad_cutoffs():
    from esci_search.commands import ltr as command

    assert hasattr(command, "score_bounded"), "bounded B command is missing"
    assert command.score_bounded(input_system="unused", max_minutes=0) is False
    with pytest.raises(ValueError, match="cutoff"):
        command.score_bounded(input_system="unused", input_k=10, output_k=20)


def test_controlled_attributes_share_the_lexical_tokenizer_stems():
    ltr = module()
    pairs = pl.DataFrame(
        {
            "query_id": [1, 1],
            "product_id": ["match", "conflict"],
            "query": ["large orange mug 12 ounces"] * 2,
        }
    )
    products = pl.DataFrame(
        {
            "product_id": ["match", "conflict"],
            "title": ["large orange mug", "small blue mug"],
            "color": ["orange", "blue"],
        }
    )
    features = ltr.build_features(pairs, products)
    assert features["attr_color_match"].to_list() == [1.0, 0.0]
    assert features["attr_color_conflict"].to_list() == [0.0, 1.0]
    assert features["attr_size_match"].to_list() == [1.0, 0.0]
    assert features["attr_size_conflict"].to_list() == [0.0, 1.0]
    assert features["query_has_unit"].to_list() == [1.0, 1.0]
