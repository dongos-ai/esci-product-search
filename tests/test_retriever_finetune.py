"""Training-A mining and batch safety must precede any retriever training."""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl
import pytest

from esci_search import runs


def test_retriever_cli_requires_explicit_arm_seed_and_preserves_budget(monkeypatch):
    from esci_search import retriever_finetune as module
    from esci_search.commands import retriever

    parser = argparse.ArgumentParser()
    retriever.register(parser.add_subparsers())
    calls = []
    monkeypatch.setattr(
        module,
        "train_one",
        lambda arm, seed, **kw: calls.append((arm, seed, kw)) or {"status": "partial"},
    )
    args = parser.parse_args(
        [
            "retriever",
            "train",
            "--arm",
            "mined",
            "--seed",
            "2",
            "--device",
            "cpu",
            "--max-minutes",
            "3",
        ]
    )
    assert args.func(args) == 0
    assert calls[0][0:2] == ("mined", 2)
    assert calls[0][2]["max_minutes"] == 3
    assert calls[0][2]["device"] == "cpu"


def training_query():
    return next(f"query {n}" for n in range(100) if runs.fold_of(f"query {n}") == 0)


def fixture():
    query = training_query()
    rows = [
        (1, query, query, pid, label, score, "train")
        for pid, label, score in [
            ("e", "E", 0.8),
            ("s", "S", 0.7),
            ("i", "I", 0.9),
            ("e-copy", "I", 0.6),
        ]
    ]
    labels = pl.DataFrame(
        rows,
        schema=[
            "query_id",
            "query",
            "query_norm",
            "product_id",
            "esci_label",
            "similarity",
            "role",
        ],
        orient="row",
    )
    ranking = pl.DataFrame(
        {
            "query_id": [1] * 7,
            "product_id": ["s", "s-copy", "too-close", "n", "rank100", "rank501", "e-copy"],
            "rank": [101, 102, 103, 104, 100, 501, 105],
            "similarity": [0.6, 0.5, 0.77, 0.7, 0.5, 0.5, 0.4],
        }
    )
    clusters = {"e": "ec", "e-copy": "ec", "s": "sc", "s-copy": "sc"}
    return labels, ranking, clusters


def test_arms_preserve_positives_and_filter_mined_negatives():
    from esci_search.retriever_finetune import make_examples

    labels, ranking, clusters = fixture()
    base = make_examples(labels, ranking, clusters, arm="in-batch")
    human = make_examples(labels, ranking, clusters, arm="labeled-i")
    mined = make_examples(labels, ranking, clusters, arm="mined")
    assert [r["positive_id"] for r in base] == ["e"]
    assert [r["positive_id"] for r in human] == ["e"]
    assert [r["positive_id"] for r in mined] == ["e"]
    assert base[0]["negative_ids"] == []
    assert human[0]["negative_ids"] == ["i"]
    assert mined[0]["negative_ids"] == ["i", "n"]
    assert mined[0]["negative_origins"] == ["human-I", "mined-unjudged; contrastive assumption"]
    assert len(mined[0]["negative_ids"]) <= 2


def test_mining_requires_train_a_and_signed_relative_margin():
    from esci_search.retriever_finetune import make_examples

    labels, ranking, clusters = fixture()
    with pytest.raises(ValueError, match="train"):
        make_examples(
            labels.with_columns(pl.lit("dev").alias("role")), ranking, clusters, arm="mined"
        )
    fold1 = next(f"other {n}" for n in range(100) if runs.fold_of(f"other {n}") == 1)
    assert (
        make_examples(
            labels.with_columns(pl.lit(fold1).alias("query_norm")), ranking, clusters, arm="mined"
        )
        == []
    )
    labels = labels.filter(pl.col("esci_label") == "E").with_columns(
        pl.lit(-0.5).alias("similarity")
    )
    ranking = pl.DataFrame(
        {
            "query_id": [1, 1],
            "product_id": ["near", "far"],
            "rank": [101, 102],
            "similarity": [-0.49, -0.53],
        }
    )
    result = make_examples(labels, ranking, clusters, arm="mined")
    assert result[0]["negative_ids"] == ["far"]


def test_mining_respects_known_substitutes_from_another_normalized_query_shard():
    from esci_search.retriever_finetune import make_examples

    labels, ranking, clusters = fixture()
    result = make_examples(
        labels, ranking, clusters, arm="mined", forbidden_by_query={training_query(): {"n"}}
    )
    assert result[0]["negative_ids"] == ["i"]
    assert "n" in result[0]["forbidden_clusters"]


def test_training_duplicate_components_include_actual_encoder_input_and_catalog_groups():
    from esci_search.retriever_finetune import make_examples, training_clusters

    catalog = pl.DataFrame(
        {
            "product_id": ["e", "i", "s", "s-copy", "c", "d"],
            "title": ["Becoming", "Becoming", "Book", "Book", "Different", "Text"],
            "brand": [""] * 6,
            "color": [""] * 6,
        }
    )
    clusters = training_clusters(catalog, {"c": "old", "d": "old"})
    assert clusters["e"] == clusters["i"]
    assert clusters["s"] == clusters["s-copy"]
    assert clusters["c"] == clusters["d"]
    labels, ranking, _ = fixture()
    result = make_examples(
        labels.filter(pl.col("product_id") != "e-copy"),
        ranking.filter(pl.col("product_id") != "e-copy"),
        clusters,
        arm="mined",
    )
    assert result[0]["negative_ids"] == ["n"]


def test_training_duplicate_components_use_actual_uncased_truncated_token_ids(tmp_path):
    from transformers import BertTokenizerFast

    from esci_search.retriever_finetune import training_clusters

    vocab = tmp_path / "vocab.txt"
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "apple",
        "red",
        "blue",
        "water",
        ".",
        ":",
    ]
    vocab.write_text("\n".join(words))
    tokenizer = BertTokenizerFast(vocab=str(vocab), do_lower_case=True)
    catalog = pl.DataFrame(
        {
            "product_id": ["e", "i", "long-a", "long-b"],
            "title": ["Apple", "apple", "apple " * 520 + "red", "apple " * 520 + "water"],
            "brand": [""] * 4,
            "color": [""] * 4,
        }
    )
    clusters = training_clusters(catalog, {}, tokenizer=tokenizer)
    assert clusters["e"] == clusters["i"]
    assert clusters["long-a"] == clusters["long-b"]


def test_safety_batches_never_cross_known_exact_substitute_or_duplicate_text():
    from esci_search.retriever_finetune import safety_batches

    rows = [
        {
            "query_norm": "q1",
            "text_keys": ["q1", "a"],
            "doc_clusters": {"a"},
            "forbidden_clusters": {"a", "b"},
        },
        {
            "query_norm": "q2",
            "text_keys": ["q2", "b"],
            "doc_clusters": {"b"},
            "forbidden_clusters": {"b"},
        },
        {
            "query_norm": "q3",
            "text_keys": ["q3", "c"],
            "doc_clusters": {"c"},
            "forbidden_clusters": {"c"},
        },
        {
            "query_norm": "q4",
            "text_keys": ["q4", "a"],
            "doc_clusters": {"d"},
            "forbidden_clusters": {"d"},
        },
    ]
    batches = list(safety_batches(rows, batch_size=4, seed=3))
    assert sorted(i for batch in batches for i in batch) == list(range(4))
    assert batches == list(safety_batches(rows, batch_size=4, seed=3))
    for batch in batches:
        for a in batch:
            for b in batch:
                if a == b:
                    continue
                assert not rows[a]["doc_clusters"] & rows[b]["forbidden_clusters"]
                assert not set(rows[a]["text_keys"]) & set(rows[b]["text_keys"])
    with pytest.raises(ValueError, match="batch"):
        list(safety_batches(rows, batch_size=0, seed=1))


def test_vector_store_reads_requested_rows_across_shards_without_index(tmp_path):
    from esci_search.retriever_finetune import CatalogVectors

    vectors = np.eye(4, 384, dtype=np.float32)
    for start in (0, 2):
        np.save(tmp_path / f"{start}.npy", vectors[start : start + 2])
    store = CatalogVectors(
        ["a", "b", "c", "d"],
        [{"file": "0.npy", "start": 0, "stop": 2}, {"file": "2.npy", "start": 2, "stop": 4}],
        tmp_path,
    )
    np.testing.assert_array_equal(store.take(["d", "a", "c"]), vectors[[3, 0, 2]])
    with pytest.raises(ValueError, match="unknown"):
        store.take(["missing"])


def test_preparation_is_bounded_resumable_and_freezes_each_arm(tmp_path):
    from esci_search.retriever_finetune import CatalogVectors, prepare_frames

    labels, ranking, clusters = fixture()
    second = next(f"second {n}" for n in range(100) if runs.fold_of(f"second {n}") == 0)
    labels = pl.concat(
        [
            labels,
            labels.with_columns(
                pl.lit(2, dtype=pl.Int64).alias("query_id"),
                pl.lit(second).alias("query"),
                pl.lit(second).alias("query_norm"),
            ),
        ]
    )
    ranking = pl.concat(
        [ranking, ranking.with_columns(pl.lit(2, dtype=pl.Int64).alias("query_id"))]
    )
    ids = sorted(set(labels["product_id"]) | set(ranking["product_id"]))
    vectors = np.zeros((len(ids), 384), dtype=np.float32)
    vectors[:, 0] = 0.8
    vectors[:, 1] = 0.6
    np.save(tmp_path / "vectors.npy", vectors)
    store = CatalogVectors(ids, [{"file": "vectors.npy", "start": 0, "stop": len(ids)}], tmp_path)
    catalog = pl.DataFrame(
        {
            "product_id": ids,
            "title": ["title " + p for p in ids],
            "brand": [""] * len(ids),
            "color": [""] * len(ids),
        }
    )

    class Encoder:
        calls = 0

        def encode(self, values, *, queries=False):
            assert queries
            self.calls += 1
            result = np.zeros((len(values), 384), dtype=np.float32)
            result[:, 0] = 1
            return result

    class OneBlock:
        calls = 0

        def expired(self):
            self.calls += 1
            return self.calls > 1

    encoder = Encoder()
    target = tmp_path / "prepared"
    partial = prepare_frames(
        target,
        labels,
        ranking,
        catalog,
        store,
        encoder,
        clusters,
        source={"fixture": 1},
        query_shard_size=1,
        budget=OneBlock(),
    )
    assert not partial["complete"] and encoder.calls == 1
    assert not (target / "manifest.json").exists()
    final = prepare_frames(
        target,
        labels,
        ranking,
        catalog,
        store,
        encoder,
        clusters,
        source={"fixture": 1},
        query_shard_size=1,
    )
    assert final["complete"] and encoder.calls == 2
    assert {v["n_examples"] for v in final["arms"].values()} == {2}
    for arm, metadata in final["arms"].items():
        frame = pl.read_parquet([target / p["file"] for p in metadata["shards"]])
        assert frame["query_id"].to_list() == [1, 2]
        assert frame["anchor"].str.starts_with("Represent this sentence").all()
        assert frame["positive"].str.contains("title e").all()
        assert frame["negative_ids"].list.len().max() <= 2
        if arm == "in-batch":
            assert frame["negative_ids"].list.len().sum() == 0
    with pytest.raises(ValueError, match="identity"):
        prepare_frames(
            target,
            labels,
            ranking,
            catalog,
            store,
            encoder,
            clusters,
            source={"fixture": 2},
            query_shard_size=1,
        )


def tiny_prepared(path, source_identity):
    from esci_search.retrieval_dense import QUERY_PREFIX, _identity, _sha

    path.mkdir()
    rows = [
        {
            "query_id": i,
            "positive_id": f"p{i}",
            "query_norm": f"q{i}",
            "anchor": QUERY_PREFIX + query,
            "positive": positive,
            "negative_docs": ["water bottle"],
            "doc_clusters": [f"p{i}", "n"],
            "forbidden_clusters": [f"p{i}"],
        }
        for i, query, positive in [
            (1, "apple red", "apple"),
            (2, "blue tea", "tea"),
            (3, "red tea", "red"),
        ]
    ]
    data = path / "tuples.parquet"
    pl.DataFrame(rows).write_parquet(data)
    contract = {
        "format": "esci-retriever-train-a-v1",
        "source": {"encoder_source_identity": source_identity},
        "fixture": True,
    }
    manifest = {
        "complete": True,
        "contract": contract,
        "identity": _identity(contract),
        "arms": {
            arm: {"n_examples": 3, "shards": [{"file": data.name, "sha256": _sha(data), "rows": 3}]}
            for arm in ("in-batch", "labeled-i", "mined")
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_actual_no_duplicates_sampler_is_query_safe_and_repeatable(tmp_path):
    from esci_search.retriever_finetune import training_datasets

    tiny_prepared(tmp_path / "pool", "fixture")
    datasets, sampler, _manifest = training_datasets(tmp_path / "pool", "labeled-i")
    dataset = next(iter(datasets.values()))
    assert dataset.column_names == ["anchor", "positive", "negative_docs"]
    batcher = sampler(dataset, batch_size=3, drop_last=False, seed=2)
    assert "NoDuplicates" in type(batcher).__name__
    first = list(batcher)
    assert sorted(i for b in first for i in b) == [0, 1, 2]
    assert all(len(b) == 1 for b in first)  # shared explicit negative cannot appear twice
    assert len(batcher) == len(first)
    assert first == list(batcher)
    path = tmp_path / "pool" / "tuples.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum"):
        training_datasets(tmp_path / "pool", "labeled-i")


def test_positive_batch_schedule_is_identical_across_negative_arms(tmp_path):
    from esci_search.retrieval_dense import _sha
    from esci_search.retriever_finetune import ARMS, training_datasets

    path = tmp_path / "pool"
    tiny_prepared(path, "fixture")
    manifest = json.loads((path / "manifest.json").read_text())
    base = pl.read_parquet(path / "tuples.parquet").with_columns(
        pl.lit([], dtype=pl.List(pl.String)).alias("negative_docs")
    )
    base.write_parquet(path / "no-negative.parquet")
    manifest["arms"]["in-batch"]["shards"] = [
        {"file": "no-negative.parquet", "sha256": _sha(path / "no-negative.parquet"), "rows": 3}
    ]
    (path / "manifest.json").write_text(json.dumps(manifest))
    schedules = []
    for arm in ARMS:
        datasets, sampler, _ = training_datasets(path, arm)
        dataset = next(iter(datasets.values()))
        schedules.append(list(sampler(dataset, batch_size=3, drop_last=False, seed=1)))
        assert (len(dataset[0]["negative_docs"]) == 0) == (arm == "in-batch")
    assert schedules[0] == schedules[1] == schedules[2]


@pytest.mark.parametrize("bf16", [False, True])
def test_cached_mnrl_backprop_supports_fewer_negative_documents_than_anchors(tmp_path, bf16):
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
    from test_dense_query import tiny_source

    model = SentenceTransformer(
        str(tiny_source(tmp_path / "source")), device="cpu", local_files_only=True
    )
    loss = CachedMultipleNegativesRankingLoss(model, mini_batch_size=1)
    features = [
        model.tokenize(values)
        for values in [["apple red", "blue tea"], ["apple", "tea"], ["water bottle"]]
    ]
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=bf16):
        value = loss(features, torch.empty(0))
        value.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.isfinite(value) and gradients
    assert all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum().item() for g in gradients) > 0


def test_tiny_cached_mnrl_cpu_profile_is_not_a_deployable_checkpoint(tmp_path):
    from test_dense_query import tiny_source

    from esci_search import dense_query
    from esci_search.retriever_finetune import train_one, trained_checkpoint

    source = tiny_source(tmp_path / "source")
    package = tmp_path / "local-query"
    metadata = dense_query.package_local_encoder(
        package, snapshot=source, model_id="synthetic", revision="fixture-v1"
    )
    tiny_prepared(tmp_path / "pool", metadata["source_identity"])
    result = train_one(
        "labeled-i",
        1,
        prepared_directory=tmp_path / "pool",
        output=tmp_path / "profile",
        encoder_package=package,
        device="cpu",
        batch_size=2,
        mini_batch_size=1,
        profile_steps=2,
        max_minutes=1,
    )
    assert result["status"] == "profile-complete"
    assert result["global_step"] == 2
    assert result["recipe"]["loss"] == "CachedMultipleNegativesRankingLoss"
    assert result["recipe"]["sampler"] == "NO_DUPLICATES + mutual known-E/S cluster exclusion"
    assert len(result["optimizer_step_seconds"]) == 2
    assert all(np.isfinite(result["optimizer_step_seconds"]))
    assert (tmp_path / "profile" / "model" / "model.safetensors").exists()
    with pytest.raises(ValueError, match="profile"):
        trained_checkpoint(tmp_path / "profile")


def test_training_failure_offloads_model_before_leaving_resource_guard(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
    from test_dense_query import tiny_source

    from esci_search import dense_query
    from esci_search import retriever_finetune as module

    package = tmp_path / "query"
    metadata = dense_query.package_local_encoder(
        package,
        snapshot=tiny_source(tmp_path / "source"),
        model_id="synthetic",
        revision="fixture-v1",
    )
    tiny_prepared(tmp_path / "pool", metadata["source_identity"])
    state = {"held": False, "failed": False, "offloaded_under_guard": False}

    @contextmanager
    def guard():
        state["held"] = True
        try:
            yield
        finally:
            state["held"] = False

    original_to = SentenceTransformer.to

    def tracked_to(model, *args, **kwargs):
        if state["failed"] and args and args[0] == "cpu":
            state["offloaded_under_guard"] = state["held"]
        return original_to(model, *args, **kwargs)

    def fail(*args, **kwargs):
        state["failed"] = True
        raise RuntimeError("synthetic loss failure")

    monkeypatch.setattr(module, "nullcontext", guard)
    monkeypatch.setattr(SentenceTransformer, "to", tracked_to)
    monkeypatch.setattr(CachedMultipleNegativesRankingLoss, "forward", fail)
    with pytest.raises(RuntimeError, match="synthetic loss failure"):
        module.train_one(
            "labeled-i",
            1,
            prepared_directory=tmp_path / "pool",
            output=tmp_path / "fit",
            encoder_package=package,
            device="cpu",
            batch_size=2,
            mini_batch_size=1,
        )
    assert state["offloaded_under_guard"] and not state["held"]
    assert json.loads((tmp_path / "fit" / "training.json").read_text())["global_step"] == 0


def test_budget_between_steps_resumes_exact_optimizer_rng_and_positive_cursor(
    tmp_path, monkeypatch
):
    from safetensors.torch import load_file
    from test_dense_query import tiny_source

    from esci_search import dense_query
    from esci_search import retriever_finetune as module

    package = tmp_path / "query"
    metadata = dense_query.package_local_encoder(
        package,
        snapshot=tiny_source(tmp_path / "source"),
        model_id="synthetic",
        revision="fixture-v1",
    )
    tiny_prepared(tmp_path / "pool", metadata["source_identity"])
    common = {
        "prepared_directory": tmp_path / "pool",
        "encoder_package": package,
        "device": "cpu",
        "batch_size": 2,
        "mini_batch_size": 1,
        "max_minutes": 1,
    }
    original = module.jobs.Budget

    class BetweenSteps:
        calls = 0

        def __init__(self, _):
            pass

        def expired(self):
            self.calls += 1
            return self.calls >= 4

    monkeypatch.setattr(module.jobs, "Budget", BetweenSteps)
    partial = module.train_one("labeled-i", 1, output=tmp_path / "resumed", **common)
    assert partial["status"] == "partial" and partial["global_step"] == 1
    assert partial["checkpoint"]["file"].endswith("0000001.pt")
    monkeypatch.setattr(module.jobs, "Budget", original)
    resumed = module.train_one("labeled-i", 1, output=tmp_path / "resumed", **common)
    full = module.train_one("labeled-i", 1, output=tmp_path / "full", **common)
    assert resumed["status"] == full["status"] == "complete"
    assert resumed["global_step"] == full["global_step"] == 3
    assert resumed["losses"] == full["losses"]
    left = load_file(tmp_path / "resumed" / "model" / "model.safetensors")
    right = load_file(tmp_path / "full" / "model" / "model.safetensors")
    for name in left:
        np.testing.assert_array_equal(left[name].numpy(), right[name].numpy())
    assert module.trained_checkpoint(tmp_path / "resumed")[1]["checkpoint_identity"]
    exported = module.export_encoder(tmp_path / "resumed")
    encoder = module.FinetunedBGEEncoder(exported["directory"], device="cpu", threads=2)
    assert encoder.encoder_contract == exported["encoder_contract"]
    assert encoder.encoder_contract["encoder_revision"] == resumed["checkpoint_identity"]
    assert "tokenizer.json" in encoder.encoder_contract["files"]
    assert "model.safetensors" in encoder.encoder_contract["files"]
    result = encoder.encode(["apple"], queries=True)
    assert result.shape == (1, 384)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-6)
    from esci_search import retrieval_dense as dense

    products = pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["apple", "tea", "water"],
            "brand": [""] * 3,
            "color": [""] * 3,
        }
    )
    index_path = tmp_path / "learned-index"
    assert dense.build_embeddings(
        directory=index_path,
        products=products,
        catalog_sha256="fixture-v1",
        encoder=encoder,
        expected_encoder=encoder.encoder_contract,
        batch_size=2,
        shard_size=2,
    )
    assert dense.build_index(
        index_path, threads=1, expected_encoder=encoder.encoder_contract, probe_queries=3
    )
    index = dense.DenseIndex.load(
        index_path, validate_catalog=False, expected_encoder=encoder.encoder_contract
    )
    assert len(index.search_text("apple", k=3, encoder=encoder)) == 3
    with pytest.raises(ValueError, match="encoder"):
        index.search_text("apple", k=3)
    source_record = index_path / "encoder-source.json"
    source_record.write_text(
        json.dumps(
            {
                "files_identity": encoder.source_identity,
                "encoder_contract": exported["encoder_contract"],
                "query_package_identity": exported["package_identity"],
                "query_package": exported["directory"],
            }
        )
    )
    monkeypatch.setattr(module, "trained_dense_directory", lambda _: index_path)
    assert module.index_trained(tmp_path / "resumed", offline_threads=1)
    assert json.loads(source_record.read_text())["index_id"] == index.meta["index_id"]
    # Even updating the recorded checksum cannot silently reuse a model fit to different tuples.
    changed = tmp_path / "pool" / "tuples.parquet"
    pl.read_parquet(changed).with_columns(
        pl.lit(["blue"], dtype=pl.List(pl.String)).alias("negative_docs")
    ).write_parquet(changed)
    manifest_path = tmp_path / "pool" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for arm in manifest["arms"].values():
        arm["shards"][0]["sha256"] = dense._sha(changed)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="identity"):
        module.train_one("labeled-i", 1, output=tmp_path / "full", **common)
