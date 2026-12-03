"""Train-B subset coverage, source pairing and real tiny CPU LambdaMART."""

from __future__ import annotations

import importlib
import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, ltr, runs, student, text
from esci_search import retrieval_dense as dense


def module():
    assert importlib.util.find_spec("esci_search.train_b_ltr") is not None, "train-B LTR missing"
    return importlib.import_module("esci_search.train_b_ltr")


def norms(fold, count):
    found = []
    for i in range(10000):
        value = f"red shirt sample {i}"
        if runs.fold_of(value) == fold:
            found.append(value)
            if len(found) == count:
                return found
    raise AssertionError("fixture fold search failed")


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    q1, q0 = norms(1, 40), norms(0, 3)
    queries = {
        "train": [(i + 100, q) for i, q in enumerate(q1)] + [(i, q) for i, q in enumerate(q0)],
        "dev": [(1000 + i, f"red shirt dev {i}") for i in range(3)],
        "test": [(2000 + i, f"red shirt test {i}") for i in range(3)],
    }
    names = ["exact", "substitute", "complement", "human-i", "unknown"]
    products = pl.DataFrame(
        {
            "product_id": names,
            "title": ["red shirt", "red shirt similar", "shirt belt", "blue hat", "black pants"],
            "brand": [""] * 5,
            "color": ["red", "red", "red", "blue", "black"],
            "bullets": [""] * 5,
        }
    )
    text.products_clean_path().parent.mkdir(parents=True)
    products.write_parquet(text.products_clean_path())
    monkeypatch.setattr(text, "product_frame", lambda **kwargs: products)
    cluster_path = config.artifacts_dir() / "catalog/dup_clusters.parquet"
    cluster_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"product_id": ["exact"], "cluster_id": ["exact"], "cluster_size": [1]}
    ).write_parquet(cluster_path)
    rows = []
    for split in ("train", "dev", "test"):
        for qid, query in queries[split]:
            for pid, label in zip(names[:4], ("E", "S", "C", "I"), strict=True):
                rows.append(
                    {
                        "query_id": qid,
                        "product_id": pid,
                        "query": query,
                        "query_norm": query,
                        "source": "fixture",
                        "role": split,
                        "esci_label": label,
                    }
                )
    prepared = pl.DataFrame(rows)
    config.prepared_dir().mkdir(exist_ok=True)
    prepared.filter(pl.col("role") != "test").write_parquet(
        config.prepared_dir() / "us_train_dev.parquet"
    )
    prepared.filter(pl.col("role") == "test").drop("role", "esci_label").write_parquet(
        config.prepared_dir() / "us_test_candidates.parquet"
    )
    pairing = {
        "weights": [1.0, 0.5],
        "rrf_k": 60,
        "deduplicate": True,
        "ef_search": 750,
        "template": "tbc",
        "dense_index_id": "learned-index-fixture",
    }
    registration = {
        "training": {"train_fold": 0, "fold_salt": runs.FOLD_SALT},
        "downstream": {"ltr_train_fold": 1},
        "training_preparation": {
            "data_sources": {
                "train_dev_sha256": ltr._sha(config.prepared_dir() / "us_train_dev.parquet"),
                "catalog": {"catalog_sha256": ltr._sha(text.products_clean_path())},
                "clusters_sha256": ltr._sha(cluster_path),
            }
        },
    }
    registration["identity"] = dense._identity(registration)
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    (result_dir / "retriever_prospective_selection.json").write_text(
        json.dumps(registration), encoding="utf-8"
    )
    monkeypatch.setattr(config, "results_dir", lambda: result_dir)
    monkeypatch.setattr(module(), "PROSPECTIVE_ID", registration["identity"])
    fit = {
        "plan_identity": registration["identity"],
        "arm": "mined",
        "seed": 2,
        "training_fingerprint": "trained-fixture",
        "checkpoint_identity": "checkpoint-fixture",
        "training_directory": str(tmp_path / "encoder"),
        "dense_index_id": pairing["dense_index_id"],
        "dense_ef_search": 750,
        "calibration_sha256": "a" * 64,
    }
    systems = {}
    for split, scope in queries.items():
        records = []
        # Empty retrieval for one query: human judgments must still drive pool/A coverage.
        empty_qid = scope[-1][0] if split != "train" else 139
        for qid, _query in scope:
            if qid != empty_qid:
                records += [
                    {"query_id": qid, "product_id": pid, "rank": i, "score": 1 / i}
                    for i, pid in enumerate(names, 1)
                ]
        system = "B-trained-hybrid-fixture"
        run = pl.DataFrame(records)
        q = pl.DataFrame(scope, schema=["query_id", "query"], orient="row").sort("query_id")
        path = runs.write_run(
            run,
            protocol="B",
            split=split,
            system=system,
            meta={
                "config": {
                    "fit": fit,
                    "paired_dense_index_id": pairing["dense_index_id"],
                    "paired_fusion_params": pairing,
                    "lexical_template": "tbcb",
                    "clusters_sha256": ltr._sha(cluster_path),
                    "query_sha256": dense._identity(q.rows()),
                    "query_count": len(scope),
                    "queries_without_rows": 1,
                    "code_sha256": "b" * 64,
                }
            },
        )
        systems[split] = (system, path)
    return {
        "queries": queries,
        "products": products,
        "prepared": prepared,
        "pairing": pairing,
        "fit": fit,
        "systems": systems,
        "cluster_sha": ltr._sha(cluster_path),
        "tmp": tmp_path,
    }


def create_pool(campaign):
    m = module()
    path = m.prepare_pool(
        campaign["systems"]["train"][0], campaign["tmp"] / "pool", query_shard_size=7
    )
    assert path is not None
    return path


def test_pool_is_distinct_fold1_format_preserves_all_humans_and_empty_queries(campaign):
    m = module()
    path = create_pool(campaign)
    meta = m.validate_pool(path)
    frame = pl.concat(list(m.pool_blocks(path)))
    assert meta["format"] == "esci-train-b-ltr-pool-v1"
    assert meta["split"] == "train-B" and meta["contract"]["ranker_train_fold"] == 1
    assert meta["n_queries"] == 40 and meta["n_human"] == 160
    assert frame["query_id"].unique().sort().to_list() == list(range(100, 140))
    assert frame.filter(pl.col("query_id") == 139).height == 4
    assert frame.filter(pl.col("label_origin") == "assumed_irrelevant")[
        "label_weight"
    ].unique().to_list() == [np.float32(0.1)]
    assert meta["contract"]["paired_fusion_params"] == campaign["pairing"]
    assert meta["contract"]["paired_clusters_sha256"] == campaign["cluster_sha"]
    with pytest.raises(ValueError):
        student.load_pool(path)
    assert m.prepare_pool(campaign["systems"]["train"][0], path, query_shard_size=7) == path


@pytest.mark.parametrize("damage", ["grade", "missing-query", "fold0"])
def test_pool_rehashed_wrong_target_or_missing_human_is_refused(campaign, damage):
    m = module()
    path = create_pool(campaign)
    manifest = json.loads((path / "pool.json").read_bytes())
    shard = path / manifest["shards"][0]["file"]
    block = pl.read_parquet(shard)
    if damage == "grade":
        block = block.with_columns(
            pl.when(pl.col("label_origin") == "human")
            .then(0.0)
            .otherwise(pl.col("label_gain"))
            .cast(pl.Float32)
            .alias("label_gain")
        )
    elif damage == "missing-query":
        block = block.filter(pl.col("query_id") != block["query_id"][0])
    else:
        qid, query = campaign["queries"]["train"][-1]
        block = pl.concat(
            [
                block,
                block.head(1).with_columns(
                    pl.lit(qid).cast(pl.Int64).alias("query_id"),
                    pl.lit(query).alias("query"),
                    pl.lit(query).alias("query_norm"),
                ),
            ]
        ).sort(ltr.KEYS)
    block.write_parquet(shard)
    manifest["shards"][0]["sha256"] = ltr._sha(shard)
    manifest["shards"][0]["rows"] = block.height
    (path / "pool.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="human|target|exact|pool"):
        m.validate_pool(path)


def test_pool_refuses_wrong_split_pairing_and_changed_sources(campaign):
    m = module()
    with pytest.raises(ValueError, match="train|split"):
        m.prepare_pool(campaign["systems"]["dev"][1], campaign["tmp"] / "bad")
    path = create_pool(campaign)
    sidecar = campaign["systems"]["train"][1].with_suffix(".json")
    payload = json.loads(sidecar.read_bytes())
    payload["config"]["paired_fusion_params"]["ef_search"] = 1000
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="pair|source|fusion"):
        m.validate_pool(path)


def test_features_targets_are_exact_and_inference_metadata_invariant(campaign):
    m = module()
    pool = create_pool(campaign)
    cache = m.prepare_features(pool, shard_rows=23)
    manifest = json.loads((cache / "features.json").read_bytes())
    tables = pl.concat([pl.read_parquet(cache / s["file"]) for s in manifest["shards"]])
    truth = pl.concat(list(m.pool_blocks(pool)))
    assert tables.select(ltr.KEYS).equals(truth.select(ltr.KEYS))
    assert list(manifest["contract"]["feature_names"]) == list(ltr.FEATURE_NAMES)
    assert np.load(cache / "groups.npy").sum() == truth.height
    assert tables["label_index"].to_list() == m.training_targets(truth)["label_index"].to_list()
    changed = truth.with_columns(
        pl.lit("leak").alias("source"),
        pl.lit(999.0).alias("teacher_score"),
        pl.lit("I").alias("esci_label"),
        pl.lit(999).alias("rank"),
    )
    assert m.pair_features(truth, campaign["products"]).equals(
        m.pair_features(changed, campaign["products"])
    )
    remapped = changed.with_columns(
        (pl.col("query_id") + 10000).alias("query_id"),
        pl.concat_str(pl.lit("remap-"), pl.col("product_id")).alias("product_id"),
    )
    products = campaign["products"].with_columns(
        pl.concat_str(pl.lit("remap-"), pl.col("product_id")).alias("product_id")
    )
    assert (
        m.pair_features(truth, campaign["products"])
        .select(ltr.FEATURE_NAMES)
        .equals(m.pair_features(remapped, products).select(ltr.FEATURE_NAMES))
    )
    bad = cache / manifest["shards"][0]["file"]
    bad.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum|shard"):
        m.train(cache)


def test_three_real_fixed_fits_pairing_and_label_free_A_B_exports(campaign, monkeypatch):
    m = module()
    pool = create_pool(campaign)
    cache = m.prepare_features(pool, shard_rows=31)
    result = m.train(cache)
    assert [r["seed"] for r in result] == [1, 2, 3] and all(r["complete"] for r in result)
    directory = result[0]["path"].parent
    model = m.load_model(directory, seed=1)
    assert model.metadata["paired_dense_index_id"] == campaign["pairing"]["dense_index_id"]
    assert model.metadata["paired_fusion_params"] == campaign["pairing"]
    assert model.metadata["paired_clusters_sha256"] == campaign["cluster_sha"]
    assert model.metadata["iterations"] == 160 and model.metadata["truncation_level"] == 50
    assert model.metadata["training_fold"] == 1 and model.metadata["encoder_training_fold"] == 0
    monkeypatch.setattr(runs, "labels", lambda *a: pytest.fail("inference read labels"))
    for split in ("dev", "test"):
        assert m.score(directory, split=split, protocol="A", query_shard_size=1)
        assert m.score(
            directory,
            split=split,
            protocol="B",
            input_system=campaign["systems"][split][0],
            query_shard_size=1,
            output_k=2,
        )
        for seed in (1, 2, 3):
            a = runs.read_run(
                "A", split, m.system_name(model.metadata["pairing_identity"], seed, "A")
            )
            assert a.height == 12
            b = runs.read_run(
                "B", split, m.system_name(model.metadata["pairing_identity"], seed, "B")
            )
            assert b.height == 4 and b.group_by("query_id").len()["len"].max() == 2
    assert not (config.models_dir() / "L5-fused").exists()
    assert not runs.run_path("B", "dev", "B-fused-ltr-s1").exists()
    assert m.median_dev_seed({1: 0.7, 2: 0.8, 3: 0.6}) == 1
    assert m.median_dev_seed({1: 0.7, 2: 0.7, 3: 0.7}) == 1
    sidecar = campaign["systems"]["dev"][1].with_suffix(".json")
    payload = json.loads(sidecar.read_bytes())
    for target in (
        payload["config"],
        payload["config"]["fit"],
        payload["config"]["paired_fusion_params"],
    ):
        target["dense_index_id" if target is not payload["config"] else "paired_dense_index_id"] = (
            "other-index"
        )
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="pairing|index"):
        m.score(directory, protocol="B", input_system=campaign["systems"]["dev"][0])
    campaign["products"].with_columns(pl.lit("changed catalog").alias("title")).write_parquet(
        text.products_clean_path()
    )
    with pytest.raises(ValueError, match="catalog|source"):
        m.score(directory, protocol="A")
    alias = campaign["tmp"] / "seed-alias"
    alias.mkdir()
    source = m.model_path(directory, seed=2)
    target = m.model_path(alias, seed=1)
    target.write_bytes(source.read_bytes())
    target.with_suffix(".json").write_bytes(source.with_suffix(".json").read_bytes())
    with pytest.raises(ValueError, match="seed"):
        m.load_model(alias, seed=1)


def test_expired_prepare_creates_no_complete_pool_and_bad_seeds_refuse(campaign):
    m = module()
    out = campaign["tmp"] / "expired"
    assert m.prepare_pool(campaign["systems"]["train"][0], out, max_minutes=0) is None
    assert not (out / "pool.json").exists()
    with pytest.raises(ValueError, match="seed"):
        m.train(campaign["tmp"] / "absent", seeds=(4,))


def test_pool_shard_cannot_escape_its_artifact_root(campaign):
    m = module()
    pool = create_pool(campaign)
    path = pool / "pool.json"
    metadata = json.loads(path.read_bytes())
    first = metadata["shards"][0]
    foreign = pool.parent / "foreign.parquet"
    foreign.write_bytes((pool / first["file"]).read_bytes())
    first["file"] = "../foreign.parquet"
    first["sha256"] = ltr._sha(foreign)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="path|root|shard"):
        next(m.pool_blocks(pool))


def test_cli_discovery_has_all_four_actions(capsys):
    from esci_search import cli

    with pytest.raises(SystemExit) as stopped:
        cli.main(["train-b-ltr", "--help"])
    assert stopped.value.code == 0
    assert "pool,prepare,train,score" in capsys.readouterr().out


def test_inconsistent_normalization_cannot_move_encoder_queries_into_train_B(campaign):
    m = module()
    path = config.prepared_dir() / "us_train_dev.parquet"
    pl.read_parquet(path).with_columns(
        pl.when(pl.col("query_id") == 0)
        .then(pl.lit(campaign["queries"]["train"][0][1]))
        .otherwise(pl.col("query_norm"))
        .alias("query_norm")
    ).write_parquet(path)
    with pytest.raises(ValueError, match="normaliz|query"):
        m.prepare_pool(campaign["systems"]["train"][0], campaign["tmp"] / "bad-fold")


def test_ranker_dataset_must_match_encoder_registered_preparation(campaign):
    m = module()
    path = config.prepared_dir() / "us_train_dev.parquet"
    pl.read_parquet(path).with_columns(
        pl.when((pl.col("query_id") == 100) & (pl.col("product_id") == "exact"))
        .then(pl.lit("I"))
        .otherwise(pl.col("esci_label"))
        .alias("esci_label")
    ).write_parquet(path)
    with pytest.raises(ValueError, match="register|encoder|dataset|source"):
        m.prepare_pool(campaign["systems"]["train"][0], campaign["tmp"] / "changed-dataset")


@pytest.mark.parametrize("damage", ["groups", "targets"])
def test_complete_feature_cache_cannot_rehash_wrong_query_boundaries_or_targets(campaign, damage):
    m = module()
    pool = create_pool(campaign)
    cache = m.prepare_features(pool, shard_rows=23)
    path = cache / "features.json"
    metadata = json.loads(path.read_bytes())
    if damage == "groups":
        groups = np.load(cache / "groups.npy")
        groups[0] -= 1
        groups[1] += 1
        np.save(cache / "groups.npy", groups)
        metadata["groups_sha256"] = ltr._sha(cache / "groups.npy")
    else:
        first = metadata["shards"][0]
        shard = cache / first["file"]
        pl.read_parquet(shard).with_columns(
            pl.lit(0, dtype=pl.Int32).alias("label_index")
        ).write_parquet(shard)
        first["sha256"] = ltr._sha(shard)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="group|target|align|boundar"):
        m._features(cache)


def test_partial_feature_shards_resume_without_recomputing_verified_blocks(campaign, monkeypatch):
    m = module()
    pool = create_pool(campaign)
    original_budget, original_features = m.jobs.Budget, m.pair_features
    calls = []

    class Budget:
        def __init__(self, minutes):
            self.n = 0

        def expired(self):
            self.n += 1
            return self.n > 2

    def features(frame, products):
        calls.append(frame.select(ltr.KEYS).rows())
        return original_features(frame, products)

    monkeypatch.setattr(m.jobs, "Budget", Budget)
    monkeypatch.setattr(m, "pair_features", features)
    assert m.prepare_features(pool, shard_rows=19) is None
    assert len(calls) == 1
    monkeypatch.setattr(m.jobs, "Budget", original_budget)
    cache = m.prepare_features(pool, shard_rows=19)
    meta = json.loads((cache / "features.json").read_bytes())
    assert meta["complete"] and len(calls) == len(meta["shards"])
    assert len({tuple(keys) for keys in calls}) == len(calls)
