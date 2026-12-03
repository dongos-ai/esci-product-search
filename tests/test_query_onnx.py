"""Local ONNX query packages keep serving independent of training libraries."""

import hashlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TORCH_FREE = """
import sys, builtins, importlib.util
blocked={'torch','transformers','sentence_transformers','huggingface_hub'}
original_find=importlib.util.find_spec
def absent(name, package=None):
 return None if name.split('.')[0] in blocked else original_find(name,package)
importlib.util.find_spec=absent
original_import=builtins.__import__
def guard(name,*args,**kwargs):
 if name.split('.')[0] in blocked:
  raise AssertionError('training dependency imported: '+name)
 return original_import(name,*args,**kwargs)
builtins.__import__=guard
"""


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finish(directory, metadata):
    metadata["files"] = {p.name: _sha(p) for p in directory.iterdir() if p.name != "manifest.json"}
    metadata["identity"] = _digest(
        {k: v for k, v in metadata.items() if k not in ("identity", "created_utc")}
    )
    (directory / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    return metadata


@pytest.fixture
def query_package(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    from esci_search import dense_query, retrieval_dense

    directory = tmp_path / "query"
    directory.mkdir()
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "represent",
        "this",
        "sentence",
        "for",
        "searching",
        "relevant",
        "passages",
        ":",
        "red",
        "shoes",
        "blue",
        "without",
        "sugar",
    ]
    tokenizer = Tokenizer(models.WordPiece({v: i for i, v in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer.save(str(directory / "tokenizer.json"))
    # A real dynamic graph that depends on IDs, mask and type IDs. Its raw output is
    # normalized by the production runtime, independently of this fixture's arithmetic.
    w = np.linspace(-1, 1, 384, dtype=np.float32)[None, :]
    v = np.linspace(1, 2, 384, dtype=np.float32)[None, :]
    nodes = []
    for name in ("input_ids", "attention_mask", "token_type_ids"):
        nodes.extend(
            [
                helper.make_node("Cast", [name], [name + "_f"], to=TensorProto.FLOAT),
                helper.make_node("ReduceSum", [name + "_f", "axis"], [name + "_sum"], keepdims=1),
            ]
        )
    nodes.extend(
        [
            helper.make_node("Add", ["input_ids_sum", "token_type_ids_sum"], ["ids"]),
            helper.make_node("MatMul", ["ids", "w"], ["a"]),
            helper.make_node("MatMul", ["attention_mask_sum", "v"], ["b"]),
            helper.make_node("Add", ["a", "b"], ["cls_embeddings"]),
        ]
    )
    graph = helper.make_graph(
        nodes,
        "tiny-query",
        [
            helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", "sequence"])
            for n in ("input_ids", "attention_mask", "token_type_ids")
        ],
        [helper.make_tensor_value_info("cls_embeddings", TensorProto.FLOAT, ["batch", 384])],
        [
            numpy_helper.from_array(np.array([1], dtype=np.int64), "axis"),
            numpy_helper.from_array(w, "w"),
            numpy_helper.from_array(v, "v"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    onnx.save(model, str(directory / "query.onnx"))
    records = {
        name: {"sha256": hashlib.sha256(name.encode()).hexdigest(), "bytes": len(name)}
        for name in dense_query.REQUIRED
    }
    records["tokenizer.json"] = {
        "sha256": _sha(directory / "tokenizer.json"),
        "bytes": (directory / "tokenizer.json").stat().st_size,
    }
    source = {
        "format": dense_query.FORMAT,
        "model_id": retrieval_dense.ENCODER_ID,
        "revision": retrieval_dense.ENCODER_REVISION,
        "source_identity": _digest(records),
        "query_prefix": retrieval_dense.QUERY_PREFIX,
        "dimension": 384,
        "max_length": 512,
        "dtype": "float32",
        "pooling": "CLS then L2",
        "libraries": {
            k: "fixture" for k in ("sentence-transformers", "transformers", "torch", "numpy")
        },
        "files": {"model/" + n: r["sha256"] for n, r in records.items()},
    }
    source["identity"] = _digest(dense_query._contract(source))
    (directory / "source-manifest.json").write_text(json.dumps(source), encoding="utf-8")
    metadata = {
        "format": "esci-onnx-bge-query-v1",
        "model_id": source["model_id"],
        "revision": source["revision"],
        "source_identity": source["source_identity"],
        "source_package_identity": source["identity"],
        "source_file_sizes": {n: r["bytes"] for n, r in records.items()},
        "encoder_contract": None,
        "query_prefix": source["query_prefix"],
        "dimension": 384,
        "max_length": 512,
        "dtype": "float32",
        "pooling": "CLS then L2",
        "input_names": ["input_ids", "attention_mask", "token_type_ids"],
        "output_name": "cls_embeddings",
        "tokenizer": {
            "pad_id": 0,
            "pad_token": "[PAD]",
            "padding_side": "right",
            "truncation_side": "right",
        },
        "runtime": {
            n: importlib.metadata.version(n) for n in ("onnxruntime", "tokenizers", "numpy")
        },
        "exporter": {"source_sha256": "a" * 64, "opset": 17, "precision": "fp32"},
        "parity": {
            "passed": True,
            "atol": 1e-5,
            "rtol": 1e-5,
            "vectors": 7,
            "dimension": 384,
            "max_absolute_error": 0.0,
            "minimum_cosine": 1.0,
        },
    }
    return directory, _finish(directory, metadata), w, v


def test_query_runtime_has_a_separate_torch_free_entrypoint():
    assert importlib.util.find_spec("esci_search.query_onnx") is not None


def test_real_dynamic_onnx_runtime_prefix_cleaning_padding_norm_and_empty(
    query_package, monkeypatch
):
    from tokenizers import Tokenizer

    from esci_search import query_onnx

    directory, metadata, w, v = query_package
    assert hasattr(query_onnx, "OnnxQueryEncoder"), "Missing torch-free query runtime"
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setenv("RAYON_NUM_THREADS", "99")
    encoder = query_onnx.OnnxQueryEncoder(directory, threads=1, batch_size=2)
    import os

    assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
    assert os.environ["RAYON_NUM_THREADS"] == "1"
    values = [" <b>Red</b> shoes ", "blue", "red " * 600]
    actual = encoder.encode(values, queries=True)
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    tokenizer.enable_truncation(max_length=512)
    encodings = tokenizer.encode_batch(
        [metadata["query_prefix"] + s for s in ("Red shoes", "blue", "red " * 600)]
    )
    ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
    lengths = np.asarray([sum(e.attention_mask) for e in encodings], dtype=np.float32)
    expected = ids.sum(axis=1)[:, None] * w + lengths[:, None] * v
    expected = expected / np.linalg.norm(expected, axis=1)[:, None]
    assert actual.shape == (3, 384) and actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert encoder.encode([], queries=True).shape == (0, 384)
    assert encoder.source_identity == metadata["source_identity"]
    assert encoder.cache_identity["backend"] == "local-onnx-fp32"
    assert not np.array_equal(
        encoder.encode(["red"], queries=False), encoder.encode(["red"], queries=True)
    )
    with pytest.raises(TypeError):
        encoder.encode("red", queries=True)


@pytest.mark.parametrize(
    "mutation",
    [
        "extra",
        "missing",
        "unsafe",
        "source",
        "runtime",
        "external",
        "parity_missing",
        "parity_failed",
        "tokenizer_changed",
    ],
)
def test_package_validation_refuses_wrong_closure_source_runtime_and_external_graph(
    query_package, mutation
):
    from esci_search import query_onnx

    directory, metadata, _, _ = query_package
    assert hasattr(query_onnx, "validate_package"), "Missing immutable ONNX package validation"
    if mutation == "extra":
        (directory / "unlisted.py").write_text("raise RuntimeError()", encoding="utf-8")
    elif mutation == "missing":
        (directory / "tokenizer.json").unlink()
    elif mutation == "unsafe":
        metadata["files"]["../outside"] = "b" * 64
        metadata["identity"] = _digest(
            {k: v for k, v in metadata.items() if k not in ("identity", "created_utc")}
        )
        (directory / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    elif mutation == "source":
        metadata["source_identity"] = "b" * 64
        _finish(directory, metadata)
    elif mutation == "runtime":
        metadata["runtime"]["numpy"] = "wrong"
        _finish(directory, metadata)
    elif mutation == "external":
        import onnx

        graph = onnx.load(str(directory / "query.onnx"))
        tensor = graph.graph.initializer[1]
        tensor.ClearField("raw_data")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="../escape.bin")
        (directory / "query.onnx").write_bytes(graph.SerializeToString())
        _finish(directory, metadata)
    elif mutation == "parity_missing":
        metadata.pop("parity")
        _finish(directory, metadata)
    elif mutation == "parity_failed":
        metadata["parity"]["passed"] = False
        _finish(directory, metadata)
    else:
        path = directory / "tokenizer.json"
        tokenizer = json.loads(path.read_bytes())
        tokenizer["normalizer"]["lowercase"] = False
        path.write_text(json.dumps(tokenizer), encoding="utf-8")
        _finish(directory, metadata)
    with pytest.raises(ValueError):
        query_onnx.validate_package(directory)


def test_checked_runtime_runs_with_training_imports_blocked(query_package):
    directory, _, _, _ = query_package
    code = (
        TORCH_FREE
        + """
from esci_search.query_onnx import OnnxQueryEncoder
result=OnnxQueryEncoder(sys.argv[1],threads=1).encode(['red shoes'],queries=True)
assert result.shape==(1,384)
assert not any(n in sys.modules for n in ('torch','transformers','sentence_transformers','huggingface_hub'))
"""
    )
    process = subprocess.run(
        [sys.executable, "-c", code, str(directory)], check=False, capture_output=True, text=True
    )
    assert process.returncode == 0, process.stderr


def test_tiny_actual_local_bert_export_preserves_vectors_and_is_immutable(tmp_path, monkeypatch):
    from esci_search import query_onnx

    assert callable(getattr(query_onnx, "export_package", None)), "Missing local ONNX export"
    from test_dense_query import tiny_source

    from esci_search import dense_query, retrieval_dense

    source = tiny_source(tmp_path / "source")
    parent = tmp_path / "parent"
    dense_query.package_local_encoder(
        parent,
        snapshot=source,
        model_id=retrieval_dense.ENCODER_ID,
        revision=retrieval_dense.ENCODER_REVISION,
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    target = tmp_path / "export"
    metadata = query_onnx.export_package(parent, target, threads=2)
    assert metadata["parity"]["passed"]
    assert query_onnx.export_package(parent, target, threads=2) == metadata
    values = ["red shoes", "water bottle", "tea " * 530, ""]
    expected = dense_query.LocalBGEEncoder(parent, threads=2).encode(values, queries=True)
    actual = query_onnx.OnnxQueryEncoder(target, threads=2).encode(values, queries=True)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    out = tmp_path / "parity.json"
    report = query_onnx.parity_report(parent, target, values, out, threads=2)
    assert report["passed"] and report["queries"] == len(values)
    assert query_onnx.parity_report(parent, target, values, out, threads=2) == report
    edited = json.loads(out.read_bytes())
    edited["max_absolute_error"] = 1.0
    out.write_text(json.dumps(edited), encoding="utf-8")
    with pytest.raises(ValueError, match="proof"):
        query_onnx.parity_report(parent, target, values, out, threads=2)
    import torch

    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(ValueError, match="autocast"):
            query_onnx.export_package(parent, tmp_path / "bf16", threads=2)
        with pytest.raises(ValueError, match="autocast"):
            query_onnx.parity_report(
                parent, target, values, tmp_path / "bf16-parity.json", threads=2
            )
    with pytest.raises(ValueError, match="input"):
        query_onnx.parity_report(parent, target, values, target / "overwrite.json", threads=2)


def test_actual_tiny_hybrid_bundle_loads_onnx_query_without_training_imports(
    tmp_path, monkeypatch, query_package
):
    from test_bundle_dense import bundle_components

    from esci_search import serving

    package, metadata, _, _ = query_package
    lexical, ann = bundle_components(tmp_path, monkeypatch)
    manifest = json.loads((ann / "manifest.json").read_bytes())
    (ann / "encoder-source.json").write_text(
        json.dumps(
            {
                "index_id": manifest["index_id"],
                "files_identity": metadata["source_identity"],
                "query_package_identity": metadata["source_package_identity"],
            }
        ),
        encoding="utf-8",
    )
    bundle = serving.build_bundle(
        lexical=lexical, dense=ann, query_encoder=package, output=tmp_path / "bundles"
    )
    engine = serving.load_engine(bundle)
    assert engine.dense._text_encoder.cache_identity["backend"] == "local-onnx-fp32"
    assert engine.search("red shoes")["results"][0]["product_id"] == "a"
    code = (
        TORCH_FREE
        + """
from esci_search.serving import load_engine
engine=load_engine(sys.argv[1])
assert engine.search('red shoes')['results'][0]['product_id']=='a'
assert not blocked.intersection(sys.modules)
"""
    )
    child = subprocess.run(
        [sys.executable, "-c", code, str(bundle)], capture_output=True, text=True, check=False
    )
    assert child.returncode == 0, child.stderr
    from esci_search import query_onnx, serving_runs

    settings = serving.verify_bundle(bundle)["settings"]
    assert settings.get("query_encoder_runtime_sha256") == _sha(query_onnx.__file__)
    assert "query_onnx.py" in serving_runs.runtime_identity()["sources_sha256"]
    original_sha = serving.sha256
    with monkeypatch.context() as context:
        context.setattr(
            serving,
            "sha256",
            lambda path: (
                "b" * 64
                if Path(path).resolve() == Path(query_onnx.__file__).resolve()
                else original_sha(path)
            ),
        )
        with pytest.raises(ValueError, match="runtime"):
            serving.load_engine(bundle)


@pytest.mark.parametrize("change", [None, "files", "model", "revision", "missing"])
def test_base_onnx_bundle_accepts_checked_historical_snapshot_without_package_id(
    tmp_path, monkeypatch, query_package, change
):
    from test_bundle_dense import bundle_components

    from esci_search import serving

    package, metadata, _, _ = query_package
    lexical, ann = bundle_components(tmp_path, monkeypatch)
    manifest = json.loads((ann / "manifest.json").read_bytes())
    source = json.loads((package / "source-manifest.json").read_bytes())
    record = {
        "index_id": manifest["index_id"],
        "files_identity": metadata["source_identity"],
        "encoder_id": metadata["model_id"],
        "revision": metadata["revision"],
        "files": {
            name: {
                "sha256": source["files"]["model/" + name],
                "bytes": size,
            }
            for name, size in metadata["source_file_sizes"].items()
        },
    }
    if change == "files":
        record["files"]["config.json"]["sha256"] = "b" * 64
    elif change == "model":
        record["encoder_id"] = "another/model"
    elif change == "revision":
        record["revision"] = "b" * 40
    elif change == "missing":
        record.pop("files")
    (ann / "encoder-source.json").write_text(json.dumps(record), encoding="utf-8")
    options = {
        "lexical": lexical,
        "dense": ann,
        "query_encoder": package,
        "output": tmp_path / "bundles",
    }
    if change:
        with pytest.raises(ValueError, match="source|snapshot|parent"):
            serving.build_bundle(**options)
    else:
        bundle = serving.build_bundle(**options)
        assert serving.load_engine(bundle).search("red shoes")["results"][0]["product_id"] == "a"


def _learned_onnx_components(tmp_path, monkeypatch, query_package):
    from test_bundle_dense import bundle_components

    from esci_search import dense_query, retrieval_dense

    package, metadata, _, _ = query_package
    source_path = package / "source-manifest.json"
    source = json.loads(source_path.read_bytes())
    source.update(model_id="esci/test-learned-query", revision="a" * 64)
    source["identity"] = _digest(dense_query._contract(source))
    source_path.write_text(json.dumps(source), encoding="utf-8")
    records = {
        n: {"sha256": source["files"]["model/" + n], "bytes": size}
        for n, size in metadata["source_file_sizes"].items()
    }
    contract = {
        "format": "esci-trained-bge-v1",
        "encoder_id": source["model_id"],
        "encoder_revision": source["revision"],
        "source_identity": source["source_identity"],
        "files": records,
    }
    metadata.update(
        model_id=source["model_id"],
        revision=source["revision"],
        source_package_identity=source["identity"],
        encoder_contract=contract,
    )
    _finish(package, metadata)
    lexical, ann = bundle_components(tmp_path, monkeypatch)
    path = ann / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["key"].update(
        encoder_contract=contract,
        encoder_id=contract["encoder_id"],
        encoder_revision=contract["encoder_revision"],
        encoder_backend="esci_search.retriever_finetune.FinetunedBGEEncoder",
    )
    manifest["recipe_id"] = retrieval_dense._identity(
        {"key": manifest["key"], "hnsw": manifest["hnsw"]}
    )
    manifest["index_id"] = retrieval_dense._index_identity(
        manifest["recipe_id"], manifest["index"]["sha256"]
    )
    path.write_text(json.dumps(manifest), encoding="utf-8")
    record = {
        "index_id": manifest["index_id"],
        "files_identity": metadata["source_identity"],
        "query_package_identity": metadata["source_package_identity"],
        "encoder_contract": contract,
    }
    (ann / "encoder-source.json").write_text(json.dumps(record), encoding="utf-8")
    return package, metadata, lexical, ann, manifest, record


@pytest.mark.parametrize("change", [None, "parent", "no-parent", "contract", "missing"])
def test_learned_onnx_bundle_requires_exact_source_pair(
    tmp_path, monkeypatch, query_package, change
):
    from esci_search import serving

    package, _, lexical, ann, manifest, record = _learned_onnx_components(
        tmp_path, monkeypatch, query_package
    )
    if change == "parent":
        record["query_package_identity"] = "b" * 64
        (ann / "encoder-source.json").write_text(json.dumps(record), encoding="utf-8")
    elif change == "no-parent":
        record.pop("query_package_identity")
        (ann / "encoder-source.json").write_text(json.dumps(record), encoding="utf-8")
    elif change == "contract":
        manifest["key"]["encoder_contract"]["encoder_id"] = "esci/wrong"
        (ann / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    elif change == "missing":
        (ann / "encoder-source.json").unlink()
    options = {
        "lexical": lexical,
        "dense": ann,
        "query_encoder": package,
        "output": tmp_path / "bundles",
    }
    if change:
        with pytest.raises(ValueError):
            serving.build_bundle(**options)
    else:
        bundle = serving.build_bundle(**options)
        assert serving.load_engine(bundle).search("red shoes")["results"][0]["product_id"] == "a"


def test_learned_loader_refuses_missing_source_even_after_bundle_rehash(
    tmp_path, monkeypatch, query_package
):
    import shutil

    from esci_search import serving

    package, _, lexical, ann, _, _ = _learned_onnx_components(tmp_path, monkeypatch, query_package)
    bundle = serving.build_bundle(
        lexical=lexical, dense=ann, query_encoder=package, output=tmp_path / "bundles"
    )
    changed = tmp_path / "changed"
    shutil.copytree(bundle, changed)
    (changed / "dense/encoder-source.json").unlink()
    manifest = json.loads((changed / "manifest.json").read_bytes())
    manifest["assets"].pop("dense/encoder-source.json")
    manifest["bundle_id"] = serving.bundle_identity(manifest["assets"], manifest["settings"])
    (changed / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="query.encoder"):
        serving.load_engine(changed)


def test_query_onnx_cli_is_discovered():
    from esci_search import cli

    with pytest.raises(SystemExit) as result:
        cli.main(["query-onnx", "export", "--help"])
    assert result.value.code == 0


def test_parity_cli_uses_captured_dev_query_projection(tmp_path, monkeypatch):
    import polars as pl

    from esci_search import config, query_onnx
    from esci_search.commands import query_onnx as command

    prepared = tmp_path / "prepared"
    prepared.mkdir()
    path = prepared / "us_train_dev.parquet"
    pl.DataFrame(
        {
            "query_id": list(range(100, 164)) + [1],
            "query": [f"item-{i}" for i in range(64)] + ["TRAIN"],
            "role": ["dev"] * 64 + ["train"],
            "esci_label": ["INVALID_UNUSED_LABEL"] * 65,
        }
    ).write_parquet(path)
    monkeypatch.setattr(config, "prepared_dir", lambda: prepared)
    captured = {}

    def fake(source, package, values, output, **kwargs):
        captured.update(values=values, **kwargs)
        return {"passed": True, "queries": len(values)}

    monkeypatch.setattr(query_onnx, "parity_report", fake)
    from argparse import Namespace

    assert (
        command._parity(
            Namespace(
                source=tmp_path / "source",
                package=tmp_path / "package",
                out=tmp_path / "parity.json",
                threads=2,
                queries=64,
            )
        )
        == 0
    )
    assert captured["values"] == [f"item-{i}" for i in np.random.default_rng(0).permutation(64)]
    assert captured["query_provenance"]["sha256"] == _sha(path)
    assert set(captured["query_provenance"]["query_ids"]) == set(range(100, 164))
