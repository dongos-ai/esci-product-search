"""Synthetic checks for the prospectively fixed learned-retriever evaluation path."""

from __future__ import annotations

import importlib
import importlib.util
import json
from copy import deepcopy

import numpy as np
import polars as pl
import pytest


def module():
    name = "esci_search.retriever_evaluation"
    assert importlib.util.find_spec(name) is not None, "learned evaluation module is missing"
    return importlib.import_module(name)


def entries():
    rows = []
    for arm, lower, upper in (
        ("in-batch", [1.0, 1.1, 1.2], 4.0),
        ("labeled-i", [1.3, 1.2, 1.4], 4.1),
        ("mined", [1.4, 1.3, 1.2], 4.2),
    ):
        for seed, value in enumerate(lower, 1):
            metric = {"dcg@10_lower": value, "dcg@10_upper": upper}
            rows.append({"arm": arm, "seed": seed, "plain": metric, "clustered": metric})
    return rows


def test_fixed_arm_rule_uses_three_seed_mean_then_upper_and_median_dev_seed():
    result = module().select_quality(entries(), plan_identity="registered")
    assert result["selected_arm"] == "mined"
    assert result["selected_seed"] == 2
    assert result["trial_count"] == 9
    assert len(result["entries"]) == 9
    assert result["plan_identity"] == "registered"
    assert "selection" in result["inference_scope"]


def test_primary_tie_tolerance_is_applied_before_secondary_upper_and_fixed_arm_order():
    data = entries()
    for row in data:
        row["clustered"] = {"dcg@10_lower": 1.0, "dcg@10_upper": 4.0}
    data[-1]["clustered"]["dcg@10_lower"] += 2e-12
    result = module().select_quality(data, plan_identity="registered")
    # The mined mean is less than1e-12 above the other means: upper and fixed order break it.
    assert result["selected_arm"] == "in-batch"
    assert result["selected_seed"] == 2
    data[-1]["clustered"]["dcg@10_lower"] += 2e-12
    assert module().select_quality(data, plan_identity="registered")["selected_arm"] == "mined"


@pytest.mark.parametrize("change", ["missing", "duplicate", "foreign-arm", "foreign-seed", "nan"])
def test_quality_selection_refuses_incomplete_foreign_or_nonfinite_matrix(change):
    data = deepcopy(entries())
    if change == "missing":
        data.pop()
    elif change == "duplicate":
        data[-1] = deepcopy(data[0])
    elif change == "foreign-arm":
        data[-1]["arm"] = "extra-grid-arm"
    elif change == "foreign-seed":
        data[-1]["seed"] = 4
    else:
        data[-1]["clustered"]["dcg@10_lower"] = float("nan")
    with pytest.raises(ValueError, match="nine|9|matrix|finite"):
        module().select_quality(data, plan_identity="registered")


def test_descriptive_negative_arm_evidence_uses_matching_seeds_and_two_sample_standard_errors():
    data = entries()
    for row in data:
        value = row["seed"] * 0.1 + (0.1 if row["arm"] == "labeled-i" else 0)
        row["plain"] = row["clustered"] = {"dcg@10_lower": value, "dcg@10_upper": 4 + value}
    result = module().select_quality(data, plan_identity="registered")
    effect = result["procedure_evidence"]["labeled-i minus in-batch"]["clustered"]["dcg@10_lower"]
    assert effect["values"] == pytest.approx({"1": 0.1, "2": 0.1, "3": 0.1})
    assert effect["sign_consistent"] and effect["positive_consistency"]
    assert not effect["negative_consistency"]
    assert effect["mean"] == pytest.approx(0.1)


def test_dev_report_uses_real_bounds_keeps_empty_queries_and_compares_both_credit_modes():
    run = pl.DataFrame(
        {
            "query_id": [1, 1, 1],
            "product_id": ["alias", "e", "unknown"],
            "score": [3.0, 2.0, 1.0],
            "rank": [1, 2, 3],
        }
    )
    qrels = pl.DataFrame(
        {"query_id": [1, 2], "product_id": ["e", "missing"], "esci_label": ["E", "E"]}
    )
    norms = pl.DataFrame({"query_id": [1, 2], "query_norm": ["apple", "empty query"]})
    clusters = {"e": "same", "alias": "same"}
    report = module().evaluate_dev_frames(
        run, qrels, norms, clusters=clusters, baselines={"bm25": run}, B=100
    )
    assert report["n_queries"] == 2
    assert report["plain"]["n_no_results"] == 1
    assert report["clustered"]["dcg@10_lower"] > report["plain"]["dcg@10_lower"]
    assert report["plain"]["dcg@10_upper"] > report["plain"]["dcg@10_lower"]
    for mode in ("plain", "clustered"):
        for endpoint in ("lower", "upper"):
            assert report["paired"]["bm25"][mode][f"dcg@10_{endpoint}"]["diff"] == 0


def test_dev_report_refuses_test_labels_before_evaluation():
    with pytest.raises(PermissionError, match="dev"):
        module().evaluate_dev_frames(None, None, None, split="test")


def test_namespaced_dense_writer_batches_actual_ann_queries_and_resumes_without_judgments(
    tmp_path, monkeypatch
):
    from esci_search import retrieval_dense as dense
    from esci_search import runs

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    index = dense.DenseIndex.from_vectors(["a", "b", "c"], np.eye(3, dtype=np.float32), threads=1)
    index.meta = {"index_id": "synthetic-graph"}
    queries = pl.DataFrame({"query_id": [1, 2, 3], "query": ["a", "", "b"]})

    class Encoder:
        source_identity = "synthetic-source"

        def encode(self, values, *, queries=False):
            assert queries
            return np.asarray(
                [[1, 0, 0] if value == "a" else [0, 1, 0] for value in values], np.float32
            )

    def refuse(*args, **kwargs):
        raise AssertionError("retrieval must not consult judgments")

    monkeypatch.setattr(runs, "labels", refuse)
    kwargs = {
        "index": index,
        "encoder": Encoder(),
        "queries": queries,
        "split": "dev",
        "system": "B-trained-dense-mined-s1",
        "directory": tmp_path / "retrieval",
        "context": {"plan_identity": "registered", "training_fingerprint": "trained"},
        "k": 2,
        "query_block": 2,
    }
    assert module().write_dense_run(**kwargs)
    run = runs.read_run("B", "dev", kwargs["system"])
    assert run.height == 4
    assert run.filter(pl.col("query_id") == 1).sort("rank")["product_id"][0] == "a"
    assert run.filter(pl.col("query_id") == 3).sort("rank")["product_id"][0] == "b"
    kwargs["encoder"].encode = refuse
    assert module().write_dense_run(**kwargs)
    with pytest.raises(ValueError, match="namespace"):
        module().write_dense_run(**{**kwargs, "system": "B-dense"})


def test_anonymized_plan_cannot_authorize_a_frozen_run():
    from esci_search import config
    from esci_search import retrieval_dense as dense

    path = config.REPO_ROOT / "results/retriever_prospective_selection.json"
    plan = dense._read(path)
    assert plan.pop("identity") == module().PROSPECTIVE_ID
    assert dense._identity(plan) == PUBLIC_PLAN_DIGEST
    with pytest.raises(ValueError, match="frozen prospective procedure identity changed"):
        module().load_prospective(path)


# Machine paths in the published copy changed its digest. Keep the historical identity
# in production and use a separate pin only inside the positive loader test below.
PUBLIC_PLAN_DIGEST = "bf5249c0c1a7a10d0fb2b2f2f89f7d5ae96bd58bba435b210a5c69f01e9783d8"


def test_prospective_loader_rejects_even_consistently_rehashed_procedure_changes(
    tmp_path, monkeypatch
):
    from esci_search import config
    from esci_search import retrieval_dense as dense

    plan = dense._read(config.REPO_ROOT / "results/retriever_prospective_selection.json")
    path = tmp_path / "fixture.json"
    plan["identity"] = PUBLIC_PLAN_DIGEST
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(module(), "PROSPECTIVE_ID", PUBLIC_PLAN_DIGEST)
    loaded = module().load_prospective(path)
    assert loaded["quality_fit_count"] == 9
    assert loaded["identity"] == module().PROSPECTIVE_ID
    loaded["training"]["learning_rate"] *= 2
    loaded["identity"] = dense._identity({k: v for k, v in loaded.items() if k != "identity"})
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(loaded))
    with pytest.raises(ValueError, match="prospective"):
        module().load_prospective(changed)


def calibration_plan():
    from esci_search import retrieval_dense as dense

    queries = pl.DataFrame({"query_id": [1, 3], "query": ["apple", "book"]})
    plan = {
        "ann": {
            "query_ids": [1, 3],
            "query_sha256": dense._identity(queries.rows()),
            "k": 500,
            "ef_values": [500, 750],
            "minimum_mean_recall": 0.95,
        }
    }
    return queries, plan


def test_calibration_queries_bind_ids_to_actual_text_digest():
    queries, plan = calibration_plan()
    bigger = pl.concat([queries, pl.DataFrame({"query_id": [2], "query": ["ignored"]})]).reverse()
    assert module().calibration_queries(bigger, plan).equals(queries)
    changed = bigger.with_columns(
        pl.when(pl.col("query_id") == 1)
        .then(pl.lit("different"))
        .otherwise(pl.col("query"))
        .alias("query")
    )
    with pytest.raises(ValueError, match="query|text"):
        module().calibration_queries(changed, plan)


@pytest.mark.parametrize(
    "change", ["all-fail", "wrong-selected", "wrong-graph", "wrong-query", "missing-ef", "nan"]
)
def test_calibration_readiness_never_accepts_failed_or_unregistered_probe(change):
    _, plan = calibration_plan()
    record = {
        "index_id": "graph",
        "query_sha256": plan["ann"]["query_sha256"],
        "queries": 2,
        "k": 500,
        "threads": 2,
        "recall_gate_passed": True,
        "target_recall": 0.95,
        "selected_ef_search": 750,
        "settings": [
            {"ef_search": 500, "recall_at_k": 0.94},
            {"ef_search": 750, "recall_at_k": 0.96},
        ],
    }
    assert module().check_calibration(record, "graph", plan) == 750
    if change == "all-fail":
        record["recall_gate_passed"] = False
        record["settings"][-1]["recall_at_k"] = 0.949
    elif change == "wrong-selected":
        record["selected_ef_search"] = 500
    elif change == "wrong-graph":
        record["index_id"] = "old-graph"
    elif change == "wrong-query":
        record["query_sha256"] = "different"
    elif change == "missing-ef":
        record["settings"].pop(0)
    else:
        record["settings"][-1]["recall_at_k"] = float("nan")
    with pytest.raises(ValueError, match="calibration|recall"):
        module().check_calibration(record, "graph", plan)


def test_frozen_fusion_writer_uses_catalog_aliases_and_preserves_empty_query_count(
    tmp_path, monkeypatch
):
    from esci_search import retrieval_dense as dense
    from esci_search import runs

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    lexical = dense._run_frame([(1, "alias", 3.0, 1), (1, "b", 2.0, 2)])
    semantic = dense._run_frame([(1, "e", 0.9, 1), (1, "b", 0.8, 2)])
    left = runs.write_run(lexical, protocol="B", split="dev", system="B-bm25")
    right = runs.write_run(semantic, protocol="B", split="dev", system="B-trained-dense-mined-s1")
    queries = pl.DataFrame({"query_id": [1, 2], "query": ["apple", ""]})
    config = {
        "weights": [1.0, 0.5],
        "rrf_k": 60,
        "k": 500,
        "deduplicate": True,
        "candidate_k": 500,
        "fuse_k": 200,
    }
    assert module().write_fused_run(
        split="dev",
        lexical_path=left,
        dense_path=right,
        system="B-trained-hybrid-mined-s1",
        queries=queries,
        directory=tmp_path / "fused",
        selected=config,
        clusters={"alias": "same", "e": "same"},
        context={"plan_identity": "registered"},
        query_block=1,
    )
    frame = runs.read_run("B", "dev", "B-trained-hybrid-mined-s1").sort("rank")
    assert frame["product_id"].to_list() == ["b", "alias"]
    metadata = json.loads(
        runs.run_path("B", "dev", "B-trained-hybrid-mined-s1").with_suffix(".json").read_text()
    )
    assert metadata["config"]["query_count"] == 2
    assert metadata["config"]["queries_without_rows"] == 1


def recipe_fixture():
    from esci_search import retrieval_dense as dense

    plan = {
        "identity": "registered",
        "training_algorithm_sha256": "algorithm",
        "training": {
            "epochs": 1,
            "batch_size": 64,
            "cached_mini_batch_size": 16,
            "learning_rate": 2e-5,
            "max_length": 512,
            "warmup_fraction": 0.1,
            "optimizer": "torch.optim.AdamW",
            "betas": [0.9, 0.999],
            "epsilon": 1e-8,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "fused_optimizer": True,
            "device": "cuda",
            "bf16_autocast": True,
            "float32_matmul_precision": "highest",
            "threads": 2,
            "loss": "CachedMultipleNegativesRankingLoss",
            "scale": 20.0,
        },
        "training_preparation": {
            "identity": "prepared",
            "positive_examples_per_arm": 128,
            "batch_schedules": [{"seed": 1, "batches": 2, "schedule_sha256": "schedule"}],
            "data_sources": {"query_package_identity": "package"},
        },
    }
    prepared = {"identity": "prepared", "arms": {"mined": {"shards": []}}}
    recipe = {
        **plan["training"],
        "format": "esci-retriever-training-v1",
        "arm": "mined",
        "seed": 1,
        "pool_identity": "prepared",
        "training_artifacts_identity": dense._identity(prepared["arms"]),
        "encoder_package_identity": "package",
        "sampler": "NO_DUPLICATES + mutual known-E/S cluster exclusion",
        "batch_schedule_sha256": "schedule",
        "full_positive_batches": 2,
        "matched_positive_examples": 128,
        "explicit_negative_batch": "flattened actual N; no fillers",
        "profile_steps": None,
        "code_sha256": "algorithm",
    }
    recipe["mini_batch_size"] = recipe.pop("cached_mini_batch_size")
    recipe["warmup_ratio"] = recipe.pop("warmup_fraction")
    recipe["bf16"] = recipe.pop("bf16_autocast")
    meta = {
        "status": "complete",
        "recipe": recipe,
        "fingerprint": dense._identity(recipe),
        "global_step": 2,
        "checkpoint_identity": "checkpoint",
    }
    return plan, prepared, meta


@pytest.mark.parametrize(
    "change",
    [
        None,
        "partial",
        "profile",
        "missing-step",
        "wrong-pool",
        "wrong-lr",
        "wrong-schedule",
        "foreign-source",
        "foreign-seed",
    ],
)
def test_fit_recipe_guard_requires_exact_complete_registered_cuda_recipe(change):
    from esci_search import retrieval_dense as dense

    plan, prepared, meta = recipe_fixture()
    if change == "partial":
        meta["status"] = "partial"
    elif change == "profile":
        meta["recipe"]["profile_steps"] = 10
    elif change == "missing-step":
        meta["global_step"] = 1
    elif change == "wrong-pool":
        meta["recipe"]["pool_identity"] = "other"
    elif change == "wrong-lr":
        meta["recipe"]["learning_rate"] = 3e-5
    elif change == "wrong-schedule":
        meta["recipe"]["batch_schedule_sha256"] = "other"
    elif change == "foreign-source":
        meta["recipe"]["code_sha256"] = "other"
    elif change == "foreign-seed":
        meta["recipe"]["seed"] = 4
    meta["fingerprint"] = dense._identity(meta["recipe"])
    if change is None:
        context = module().validate_fit_recipe(meta, plan, prepared)
        assert context["arm"] == "mined" and context["seed"] == 1
        assert context["checkpoint_identity"] == "checkpoint"
    else:
        with pytest.raises(ValueError, match="registered|complete|recipe"):
            module().validate_fit_recipe(meta, plan, prepared)


def test_learned_cpu_calibration_retrieve_fuse_report_roundtrip_binds_pairing(
    tmp_path, monkeypatch
):
    """Real local384d encoder, embeddings, HNSW, central runs and evaluator; no fit/CUDA."""
    from test_dense_query import tiny_source

    from esci_search import config, runs, text
    from esci_search import retrieval_dense as dense
    from esci_search import retriever_finetune as trained

    mod = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    config.results_dir().mkdir()
    training = tmp_path / "mined-s1"
    training.mkdir()
    model = tiny_source(training / "model")
    files = {
        str(path.relative_to(model)).replace("\\", "/"): dense._sha(path)
        for path in model.rglob("*")
        if path.is_file()
    }
    recipe = {"arm": "mined", "seed": 1}
    metadata = {
        "status": "complete",
        "recipe": recipe,
        "fingerprint": dense._identity(recipe),
        "model_files": files,
        "checkpoint_identity": dense._identity(files),
    }
    dense._json(training / "training.json", metadata)
    context = {
        "arm": "mined",
        "seed": 1,
        "training_directory": str(training.resolve()),
        "training_fingerprint": metadata["fingerprint"],
        "checkpoint_identity": metadata["checkpoint_identity"],
        "plan_identity": "synthetic-plan",
    }
    # The fixed-CUDA-recipe guard is separately exercised above. This fixture substitutes
    # that external readiness boundary so the rest can run on an actual tiny CPU model.
    monkeypatch.setattr(mod, "fit_context", lambda *args, **kwargs: context.copy())
    package = trained.export_encoder(training)
    encoder = trained.FinetunedBGEEncoder(package["directory"], device="cpu", threads=2)
    directory = trained.trained_dense_directory(training)
    products = pl.DataFrame(
        {
            "product_id": ["a", "b", "c"],
            "title": ["apple", "tea", "water"],
            "brand": [""] * 3,
            "color": [""] * 3,
        }
    )
    catalog_key = {"catalog_sha256": "synthetic", "cleaning_sha256": text.cleaning_fingerprint()}
    monkeypatch.setattr(dense, "_catalog_identity", lambda: catalog_key)
    assert dense.build_embeddings(
        directory=directory,
        products=products,
        catalog_sha256="synthetic",
        encoder=encoder,
        expected_encoder=package["encoder_contract"],
        batch_size=2,
        shard_size=2,
    )
    assert dense.build_index(directory, threads=2, expected_encoder=package["encoder_contract"])
    dense._json(
        directory / "encoder-source.json",
        {"index_id": dense._read(directory / "manifest.json")["index_id"]},
    )
    prepared = config.prepared_dir()
    prepared.mkdir(parents=True)
    candidates = pl.DataFrame(
        {
            "query_id": [1, 3],
            "query": ["apple", "tea"],
            "query_norm": ["apple", "tea"],
            "product_id": ["a", "b"],
            "source": ["synthetic"] * 2,
            "role": ["dev"] * 2,
            "esci_label": ["E"] * 2,
        }
    )
    candidates.write_parquet(prepared / "us_train_dev.parquet")
    groups = config.artifacts_dir() / "catalog/dup_clusters.parquet"
    groups.parent.mkdir(parents=True)
    pl.DataFrame(
        {"product_id": ["a", "c"], "cluster_id": ["same"] * 2, "cluster_size": [2] * 2}
    ).write_parquet(groups)
    base = dense._run_frame(
        [(1, "a", 2.0, 1), (1, "c", 1.0, 2), (3, "b", 2.0, 1), (3, "c", 1.0, 2)]
    )
    for system in ("B-bm25", "B-dense", "B-hybrid-rrf"):
        runs.write_run(
            base,
            protocol="B",
            split="dev",
            system=system,
            meta={"config": {"index_id": "lexical", "template": "tbcb"}},
        )
    selection = {
        "done": True,
        "selected": {
            "weights": [1.0, 0.5],
            "rrf_k": 60,
            "deduplicate": True,
            "candidate_k": 2,
            "fuse_k": 2,
            "k": 2,
        },
        "source": {"lexical_sha256": dense._sha(runs.run_path("B", "dev", "B-bm25"))},
    }
    selection_path = config.results_dir() / "hybrid_full_dev.json"
    dense._json(selection_path, selection)
    query_rows = candidates.select("query_id", "query").rows()
    plan = {
        "identity": "synthetic-plan",
        "ann": {
            "query_ids": [1, 3],
            "query_sha256": dense._identity(query_rows),
            "k": 2,
            "ef_values": [2, 3],
            "minimum_mean_recall": 0.95,
        },
        "fusion": {
            **selection["selected"],
            "v1_selection_sha256": dense._sha(selection_path),
            "clusters_sha256": dense._sha(groups),
        },
    }
    dense._json(config.results_dir() / "retriever_prospective_selection.json", plan)
    monkeypatch.setattr(mod, "load_prospective", lambda *args, **kwargs: deepcopy(plan))
    calibration = mod.calibrate_fit(training)
    assert calibration["recall_gate_passed"] and calibration["selected_ef_search"] == 2
    assert mod.retrieve_fit(training)
    assert mod.fuse_fit(training)
    fit = {
        **context,
        "dense_index_id": calibration["index_id"],
        "dense_ef_search": 2,
        "calibration_sha256": dense._sha(directory / "ann-calibration.json"),
    }
    system = mod.system_names(fit)["hybrid"]
    sidecar = dense._read(runs.run_path("B", "dev", system).with_suffix(".json"))
    assert sidecar["config"]["fit"] == fit
    assert sidecar["config"]["paired_dense_index_id"] == calibration["index_id"]
    assert sidecar["config"]["paired_fusion_params"] == {
        "weights": [1.0, 0.5],
        "rrf_k": 60,
        "deduplicate": True,
        "ef_search": 2,
        "template": "tbc",
        "dense_index_id": calibration["index_id"],
    }
    assert sidecar["config"]["lexical_template"] == "tbcb"
    report = mod.report_fit(training, B=100)
    assert report["dense"]["n_queries"] == report["hybrid"]["n_queries"] == 2
    assert report["dense"]["paired"]["BM25"]["plain"]["dcg@10_upper"]["n"] == 2
    assert (directory / "dev-report.json").exists()
    assert mod.report_fit(training, B=100, verify_existing=True) == report
    with pytest.raises(ValueError, match="bootstrap|10000"):
        mod.select_fits([training, *[tmp_path / f"unbuilt-{i}" for i in range(8)]])
    report["dense"]["clustered"]["dcg@10_lower"] += 1
    report["identity"] = dense._identity(
        {key: value for key, value in report.items() if key != "identity"}
    )
    dense._json(directory / "dev-report.json", report)
    with pytest.raises(ValueError, match="recomputed|report"):
        mod.report_fit(training, B=100, verify_existing=True)


def test_learned_evaluation_cli_has_separate_cpu_only_commands(capsys):
    from esci_search.cli import main

    with pytest.raises(SystemExit) as stop:
        main(["retriever-eval", "--help"])
    assert stop.value.code == 0
    help_text = capsys.readouterr().out
    for name in ("calibrate", "retrieve", "fuse", "report", "select"):
        assert name in help_text


@pytest.mark.parametrize("change", [None, "bytes", "escape"])
def test_fit_readiness_accepts_actual_nested_preparation_shard_layout(
    tmp_path, monkeypatch, change
):
    from esci_search import config
    from esci_search import retrieval_dense as dense
    from esci_search import retriever_finetune as trained

    mod = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    plan, prepared, metadata = recipe_fixture()
    training, preparation = tmp_path / "models/mined-s1", tmp_path / "preparation"
    training.mkdir(parents=True)
    shard = preparation / "mined/queries-000000.parquet"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"synthetic tuple bytes")
    prepared["complete"] = True
    prepared["arms"]["mined"]["shards"] = [
        {"file": "mined/queries-000000.parquet", "sha256": dense._sha(shard)}
    ]
    if change == "escape":
        outside = tmp_path / "outside"
        outside.write_bytes(shard.read_bytes())
        prepared["arms"]["mined"]["shards"][0]["file"] = "../outside"
    dense._json(preparation / "manifest.json", prepared)
    dense._json(preparation / "token-identity-probe.json", {"collisions": []})
    config.prepared_dir().mkdir()
    train_dev = config.prepared_dir() / "us_train_dev.parquet"
    train_dev.write_bytes(b"synthetic prepared inputs")
    plan["identity"] = mod.PROSPECTIVE_ID
    plan["planned_fits"] = [{"model_directory": str(training)}]
    plan["training_preparation"].update(
        {
            "directory": str(preparation),
            "manifest_sha256": dense._sha(preparation / "manifest.json"),
            "token_identity_probe_sha256": dense._sha(preparation / "token-identity-probe.json"),
        }
    )
    plan["training_preparation"]["data_sources"].update(
        {"catalog": {"catalog_sha256": "synthetic"}, "train_dev_sha256": dense._sha(train_dev)}
    )
    metadata["recipe"]["training_artifacts_identity"] = dense._identity(prepared["arms"])
    metadata["fingerprint"] = dense._identity(metadata["recipe"])
    monkeypatch.setattr(trained, "trained_checkpoint", lambda _: (training / "model", metadata))
    monkeypatch.setattr(dense, "_catalog_identity", lambda: {"catalog_sha256": "synthetic"})
    if change == "bytes":
        shard.write_bytes(b"changed tuple bytes")
    if change is None:
        assert mod.fit_context(training, plan=plan)["seed"] == 1
    else:
        with pytest.raises(ValueError, match="shard"):
            mod.fit_context(training, plan=plan)
