"""Bundle snapshot compatibility with real tiny BM25/FAISS assets. Agent-written (2026-10-30)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from esci_search import retrieval_dense as dense
from esci_search import retrieval_lexical as lexical
from esci_search import serving, text


class CatalogEncoder:
    def encode(self, values, *, queries=False):
        result = np.zeros((len(values), 384), dtype=np.float32)
        result[:, 0] = 1
        return result


def bundle_components(tmp_path, monkeypatch, *, source="fresh-source", cleaning=None):
    products = pl.DataFrame(
        {"product_id": ["a"], "title": ["apple"], "brand": [""], "color": [""], "bullets": [""]}
    )
    fingerprint = text.cleaning_fingerprint()
    directory = tmp_path / "lexical"
    directory.mkdir()
    postings = lexical.postings_from_tokens(["a"], [["appl"]])
    lexical.save_bm25s(directory, lexical.bm25_scores(postings, 0.9, 0.75), postings, 0.9, 0.75)
    (directory / "manifest.json").write_text(
        json.dumps({"catalog_source_sha256": "fresh-source", "cleaning_sha256": fingerprint}),
        encoding="utf-8",
    )
    ann = tmp_path / "dense"
    dense.build_embeddings(
        directory=ann, products=products, catalog_sha256="catalog-bytes", encoder=CatalogEncoder()
    )
    dense.build_index(ann, threads=1)
    path = ann / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["key"]["source_sha256"] = source
    manifest["key"]["cleaning_sha256"] = fingerprint if cleaning is None else cleaning
    manifest["recipe_id"] = dense._identity({"key": manifest["key"], "hnsw": manifest["hnsw"]})
    manifest["index_id"] = dense._index_identity(manifest["recipe_id"], manifest["index"]["sha256"])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(text, "product_frame", lambda **kwargs: products)
    monkeypatch.setattr(
        lexical,
        "_fresh_catalog",
        lambda: {"source_sha256": "fresh-source", "cleaning_sha256": fingerprint},
    )
    return directory, ann


@pytest.mark.parametrize("change", [{"source": "stale-source"}, {"cleaning": "stale-cleaner"}])
def test_bundle_publication_refuses_dense_snapshot_mismatch(tmp_path, monkeypatch, change):
    lexical_directory, ann = bundle_components(tmp_path, monkeypatch, **change)
    with pytest.raises(ValueError, match="dense.*snapshot"):
        serving.build_bundle(lexical=lexical_directory, dense=ann, output=tmp_path / "bundles")
    assert not any(
        p.is_dir() and not p.name.startswith(".") for p in (tmp_path / "bundles").iterdir()
    )


def test_bundle_with_matching_dense_snapshot_loads_real_components(tmp_path, monkeypatch):
    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    bundle = serving.build_bundle(lexical=lexical_directory, dense=ann, output=tmp_path / "bundles")
    engine = serving.load_engine(bundle)
    assert engine.dense.num_docs == 1
    assert engine.lexical.num_docs == 1
    assert engine.dense.meta["key"]["source_sha256"] == "fresh-source"


@pytest.mark.parametrize("mismatch", [None, "index", "fusion", "missing-fusion", "cluster-only"])
def test_real_ranker_requires_its_declared_index_and_fusion(tmp_path, monkeypatch, mismatch):
    from test_ltr import learning_fixture

    from esci_search import ltr

    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    index_id = json.loads((ann / "manifest.json").read_text())["index_id"]
    params = {
        "weights": [1.0, 0.5],
        "rrf_k": 60,
        "deduplicate": False,
        "ef_search": 750,
        "template": "tbc",
        "dense_index_id": index_id,
    }
    features, labels = learning_fixture()
    model = ltr.fit_ranker(features, labels, seed=1, iterations=3)
    model.metadata.update(paired_dense_index_id=index_id, paired_fusion_params=params.copy())
    if mismatch == "index":
        model.metadata["paired_dense_index_id"] = "0" * 64
    if mismatch == "fusion":
        model.metadata["paired_fusion_params"] = {**params, "weights": [1.0, 2.0]}
    if mismatch == "cluster-only":
        del model.metadata["paired_dense_index_id"], model.metadata["paired_fusion_params"]
        model.metadata["paired_clusters_sha256"] = "0" * 64
    path = tmp_path / "paired-ranker.txt"
    model.save(path)
    selection = {
        "done": True,
        "split": "dev",
        "gain_table": "linear_corrected",
        "selected": {
            **{k: v for k, v in params.items() if k != "dense_index_id"},
            "candidate_k": 100,
            "fuse_k": 50,
        },
        "source": {"dense_index_id": index_id},
    }
    fusion = tmp_path / "selection.json"
    fusion.write_text(json.dumps(selection))
    kwargs = {
        "lexical": lexical_directory,
        "dense": None if mismatch == "cluster-only" else ann,
        "ltr_model": path,
        "fusion": None if mismatch in {"missing-fusion", "cluster-only"} else fusion,
        "retrieve_k": 100,
        "fuse_k": 50,
        "rerank_k": 10,
        "output": tmp_path / "bundles",
    }
    if mismatch:
        with pytest.raises(ValueError, match="paired"):
            serving.build_bundle(**kwargs)
    else:
        engine = serving.load_engine(serving.build_bundle(**kwargs))
        assert engine.ltr_model.metadata["paired_dense_index_id"] == engine.dense.meta["index_id"]


@pytest.mark.parametrize("mapping_provenance", ["matching", "wrong", "missing"])
def test_paired_ranker_binds_the_duplicate_mapping(tmp_path, monkeypatch, mapping_provenance):
    from test_ltr import learning_fixture

    from esci_search import config, ltr

    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    index_id = json.loads((ann / "manifest.json").read_text())["index_id"]
    clusters = pl.DataFrame({"product_id": ["a"], "cluster_id": ["cluster-a"]})
    artifacts = tmp_path / "artifacts"
    cluster_path = artifacts / "catalog/dup_clusters.parquet"
    cluster_path.parent.mkdir(parents=True)
    clusters.write_parquet(cluster_path)
    cluster_sha = serving.sha256(cluster_path)
    monkeypatch.setattr(config, "artifacts_dir", lambda: artifacts)
    monkeypatch.setattr(lexical, "load_clusters", lambda: clusters)
    params = {
        "weights": [1.0, 0.5],
        "rrf_k": 60,
        "deduplicate": True,
        "ef_search": 750,
        "template": "tbc",
        "dense_index_id": index_id,
    }
    features, labels = learning_fixture()
    model = ltr.fit_ranker(features, labels, seed=1, iterations=3)
    model.metadata.update(paired_dense_index_id=index_id, paired_fusion_params=params)
    if mapping_provenance != "missing":
        model.metadata["paired_clusters_sha256"] = (
            cluster_sha if mapping_provenance == "matching" else "0" * 64
        )
    model_path = tmp_path / "ranker.txt"
    model.save(model_path)
    selection = {
        "done": True,
        "split": "dev",
        "gain_table": "linear_corrected",
        "selected": {
            **{k: v for k, v in params.items() if k != "dense_index_id"},
            "candidate_k": 100,
            "fuse_k": 50,
        },
        "source": {"dense_index_id": index_id, "clusters_sha256": cluster_sha},
    }
    fusion = tmp_path / "selection.json"
    fusion.write_text(json.dumps(selection), encoding="utf-8")
    options = {
        "lexical": lexical_directory,
        "dense": ann,
        "ltr_model": model_path,
        "fusion": fusion,
        "retrieve_k": 100,
        "fuse_k": 50,
        "rerank_k": 10,
        "output": tmp_path / "bundles",
    }
    if mapping_provenance == "matching":
        bundle = serving.build_bundle(**options)
        assert serving.load_engine(bundle).clusters == {"a": "cluster-a"}
        import shutil

        changed = tmp_path / "changed-bundle"
        shutil.copytree(bundle, changed)
        clusters.with_columns(pl.lit("a-different-mapping").alias("cluster_id")).write_parquet(
            changed / "clusters.parquet"
        )
        manifest_path = changed / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["assets"]["clusters.parquet"] = serving.sha256(changed / "clusters.parquet")
        manifest["bundle_id"] = serving.bundle_identity(manifest["assets"], manifest["settings"])
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="paired.*cluster"):
            serving.load_engine(changed)
    else:
        with pytest.raises(ValueError, match="paired.*cluster"):
            serving.build_bundle(**options)


def test_bundle_binds_learned_dense_index_to_actual_local_query_package(tmp_path, monkeypatch):
    from test_dense_query import tiny_source

    from esci_search import dense_query
    from esci_search import retrieval_dense as dense
    from esci_search.retriever_finetune import encoder_contract_from_package

    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    package = tmp_path / "query-package"
    metadata = dense_query.package_local_encoder(
        package,
        snapshot=tiny_source(tmp_path / "source"),
        model_id="esci/test-learned-query",
        revision="a" * 64,
    )
    contract = encoder_contract_from_package(package)
    path = ann / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["key"].update(
        encoder_contract=contract,
        encoder_id=contract["encoder_id"],
        encoder_revision=contract["encoder_revision"],
    )
    manifest["recipe_id"] = dense._identity({"key": manifest["key"], "hnsw": manifest["hnsw"]})
    manifest["index_id"] = dense._index_identity(manifest["recipe_id"], manifest["index"]["sha256"])
    path.write_text(json.dumps(manifest))
    (ann / "encoder-source.json").write_text(
        json.dumps(
            {
                "index_id": manifest["index_id"],
                "files_identity": metadata["source_identity"],
                "encoder_contract": contract,
            }
        )
    )
    bundle = serving.build_bundle(
        lexical=lexical_directory, dense=ann, query_encoder=package, output=tmp_path / "bundles"
    )
    engine = serving.load_engine(bundle)
    assert engine.search("apple")["results"][0]["product_id"] == "a"
    assert engine.dense.meta["key"]["encoder_contract"] == contract
    other = tmp_path / "wrong-query-package"
    dense_query.package_local_encoder(
        other,
        snapshot=tiny_source(tmp_path / "other-source"),
        model_id="esci/test-wrong-query",
        revision="b" * 64,
    )
    with pytest.raises(ValueError, match="encoder"):
        serving.build_bundle(
            lexical=lexical_directory,
            dense=ann,
            query_encoder=other,
            output=tmp_path / "wrong-bundles",
        )


def test_bundle_freezes_and_loads_selected_operating_point(tmp_path, monkeypatch):
    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    bundle = serving.build_bundle(
        lexical=lexical_directory,
        dense=ann,
        output=tmp_path / "bundles",
        retrieve_k=100,
        fuse_k=50,
        rerank_k=10,
    )
    engine = serving.load_engine(bundle)
    assert (engine.retrieve_k, engine.fuse_k, engine.rerank_k) == (100, 50, 10)


def test_bundle_loads_selected_fusion_and_calibrated_search_breadth(tmp_path, monkeypatch):
    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    selection = {
        "done": True,
        "split": "dev",
        "gain_table": "linear_corrected",
        "selected": {
            "weights": [1.0, 0.5],
            "rrf_k": 60,
            "ef_search": 750,
            "deduplicate": False,
            "candidate_k": 100,
            "fuse_k": 50,
            "template": "tbc",
        },
        "source": {"dense_index_id": json.loads((ann / "manifest.json").read_text())["index_id"]},
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection), encoding="utf-8")
    bundle = serving.build_bundle(
        lexical=lexical_directory,
        dense=ann,
        output=tmp_path / "bundles",
        retrieve_k=100,
        fuse_k=50,
        rerank_k=10,
        fusion=path,
    )
    engine = serving.load_engine(bundle)
    assert engine.fusion_weights == [1.0, 0.5]
    assert engine.dense.index.hnsw.efSearch == 750
    assert (bundle / "fusion-selection.json").is_file()


@pytest.mark.parametrize("quantized", [False, True])
def test_bundle_freezes_actual_onnx_precision(tmp_path, monkeypatch, quantized):
    from esci_search import student

    lexical_directory, _ = bundle_components(tmp_path, monkeypatch)
    export = tmp_path / "export"
    export.mkdir()
    (export / "asset").write_text("checked fixture")
    monkeypatch.setattr(student, "validate_export", lambda path: {"template": "tbc"})
    loaded = []

    class Fake:
        def __init__(self, path, *, threads, quantized):
            self.metadata = {"template": "tbc"}
            loaded.append(quantized)

    monkeypatch.setattr(student, "OnnxScorer", Fake)
    bundle = serving.build_bundle(
        lexical=lexical_directory, scorer=export, output=tmp_path / "bundles", quantized=quantized
    )
    serving.load_engine(bundle)
    assert loaded == [quantized, quantized]
    assert serving.verify_bundle(bundle)["settings"]["scorer_quantized"] is quantized


def test_dense_query_encoder_is_a_consumed_checked_bundle_asset(tmp_path, monkeypatch):
    from esci_search import dense_query

    lexical_directory, ann = bundle_components(tmp_path, monkeypatch)
    meta = json.loads((ann / "manifest.json").read_text())
    (ann / "encoder-source.json").write_text(
        json.dumps({"index_id": meta["index_id"], "files_identity": "fixture-encoder-source"}),
        encoding="utf-8",
    )
    package = tmp_path / "query-package"
    package.mkdir()
    (package / "manifest.json").write_text("{}")
    calls = []

    class Local:
        def __init__(self, path, *, threads, expected_source_identity):
            assert (
                path.name == "query_encoder"
                and expected_source_identity == "fixture-encoder-source"
            )
            self.source_identity = expected_source_identity
            calls.append(path)

        def encode(self, values, *, queries):
            assert queries
            array = np.zeros((len(values), 384), dtype=np.float32)
            array[:, 0] = 1
            return array

    monkeypatch.setattr(dense_query, "LocalBGEEncoder", Local)
    monkeypatch.setattr(
        dense_query,
        "validate_local_package",
        lambda *args, **kwargs: {"source_identity": "fixture-encoder-source"},
    )
    with pytest.raises(ValueError, match="query.encoder"):
        serving.build_bundle(
            lexical=lexical_directory, dense=ann, output=tmp_path / "missing-package"
        )
    bundle = serving.build_bundle(
        lexical=lexical_directory, dense=ann, query_encoder=package, output=tmp_path / "bundles"
    )
    engine = serving.load_engine(bundle)
    assert engine.search("apple")["results"][0]["product_id"] == "a"
    assert len(calls) == 2
    assert (bundle / "query_encoder" / "manifest.json").is_file()
