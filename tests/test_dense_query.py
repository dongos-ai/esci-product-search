"""Local encoder artifacts must work without a Hugging Face cache or network."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from esci_search import dense_query


def tiny_source(path):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast

    torch.set_num_threads(2)
    torch.manual_seed(0)
    path.mkdir()
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "represent",
        "this",
        "sentence",
        "for",
        "searching",
        "relevant",
        "passages",
        ":",
        "apple",
        "red",
        "blue",
        "water",
        "bottle",
        "tea",
    ]
    (path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab=str(path / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(path)
    model = BertModel(
        BertConfig(
            vocab_size=len(words),
            hidden_size=384,
            num_hidden_layers=1,
            num_attention_heads=6,
            intermediate_size=512,
            max_position_embeddings=512,
            hidden_dropout_prob=0,
            attention_probs_dropout_prob=0,
        )
    )
    model.save_pretrained(path)
    modules = [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
        {
            "idx": 2,
            "name": "2",
            "path": "2_Normalize",
            "type": "sentence_transformers.models.Normalize",
        },
    ]
    (path / "modules.json").write_text(json.dumps(modules))
    (path / "1_Pooling").mkdir()
    (path / "1_Pooling" / "config.json").write_text(
        json.dumps(
            {
                "word_embedding_dimension": 384,
                "pooling_mode_cls_token": True,
                "pooling_mode_mean_tokens": False,
                "pooling_mode_max_tokens": False,
                "pooling_mode_mean_sqrt_len_tokens": False,
            }
        )
    )
    (path / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": 512}))
    (path / "config_sentence_transformers.json").write_text("{}")
    return path


def test_local_package_matches_source_and_needs_no_external_cache(tmp_path, monkeypatch):
    package = dense_query.package_local_encoder
    source = tiny_source(tmp_path / "source")
    target = tmp_path / "query"
    manifest = package(target, snapshot=source, model_id="synthetic-query", revision="fixture-v1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "missing-cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    encoder = dense_query.LocalBGEEncoder(
        target, threads=2, expected_source_identity=manifest["source_identity"]
    )
    result = encoder.encode(["apple &amp; red", "water bottle"], queries=True)
    from sentence_transformers import SentenceTransformer

    from esci_search import retrieval_dense as dense
    from esci_search import text

    reference = SentenceTransformer(
        str(source), device="cpu", local_files_only=True, trust_remote_code=False
    )
    reference.max_seq_length = 512
    expected = dense._normalized(
        reference.encode(
            [dense.QUERY_PREFIX + text.clean_field(v) for v in ["apple &amp; red", "water bottle"]],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )
    np.testing.assert_allclose(result, expected, atol=1e-7, rtol=1e-6)
    assert result.shape == (2, 384)
    assert encoder.source_identity == manifest["source_identity"]


def test_local_package_rejects_wrong_source_and_tampered_tokenizer(tmp_path):
    package = dense_query.package_local_encoder
    source = tiny_source(tmp_path / "source")
    target = tmp_path / "query"
    package(target, snapshot=source, model_id="synthetic-query", revision="fixture-v1")
    with pytest.raises(ValueError, match="identity"):
        dense_query.LocalBGEEncoder(target, expected_source_identity="another-encoder")
    path = target / "model" / "tokenizer.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        dense_query.LocalBGEEncoder(target)


def test_package_refuses_custom_module_code_before_publication(tmp_path):
    package = dense_query.package_local_encoder
    source = tiny_source(tmp_path / "source")
    modules = json.loads((source / "modules.json").read_text())
    modules[0]["type"] = "untrusted.CustomTransformer"
    (source / "modules.json").write_text(json.dumps(modules))
    with pytest.raises(ValueError, match="module"):
        package(
            tmp_path / "query", snapshot=source, model_id="synthetic-query", revision="fixture-v1"
        )
    assert not (tmp_path / "query").exists()


def test_package_accepts_current_library_saved_registered_modules(tmp_path):
    from sentence_transformers import SentenceTransformer

    source = tiny_source(tmp_path / "source")
    saved = tmp_path / "saved"
    model = SentenceTransformer(str(source), device="cpu", local_files_only=True)
    model.save(str(saved), safe_serialization=True, create_model_card=False)
    if not (saved / "vocab.txt").exists():
        shutil.copy2(source / "vocab.txt", saved / "vocab.txt")
    metadata = dense_query.package_local_encoder(
        tmp_path / "query", snapshot=saved, model_id="esci/train-a-test", revision="fixture-v1"
    )
    assert metadata["model_id"] == "esci/train-a-test"
