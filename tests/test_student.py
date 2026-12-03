"""Student loss, cross-fit provenance, resumable caches and real CPU ONNX checks.

Agent-written (2026-10-28). No downloaded data, GPU or sealed labels are needed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from esci_search import runs, student, teacher


def test_kd_is_temperature_kl_per_query_plus_fractional_label_loss():
    import torch
    import torch.nn.functional as F

    scores = torch.tensor([1.0, -1.0, 0.4, 0.8], requires_grad=True)
    targets = torch.tensor([0.9, 0.1, 0.2, 0.8], requires_grad=True)
    gains = torch.tensor([1.0, 0.0, 0.01, 0.1])
    groups = [0, 0, 1, 1]
    result = student.distillation_loss(scores, gains, groups, targets, temperature=2, alpha=0.7)
    kd = (
        sum(
            F.kl_div(
                F.log_softmax(scores[s : s + 2] / 2, dim=0),
                F.softmax(targets[s : s + 2].detach() / 2, dim=0),
                reduction="sum",
            )
            * 4
            for s in (0, 2)
        )
        / 2
    )
    expected = 0.7 * kd + 0.3 * F.binary_cross_entropy_with_logits(scores, gains)
    torch.testing.assert_close(result, expected)
    result.backward()
    assert scores.grad.abs().sum().item() > 0
    assert targets.grad is None  # a frozen teacher never receives gradients


def test_kd_group_offsets_do_not_mix_queries_and_label_fallback_is_explicit():
    import torch
    import torch.nn.functional as F

    s = torch.tensor([1.0, -1.0, 0.5, 0.0])
    t = torch.tensor([0.9, 0.1, 0.8, 0.2])
    y = torch.tensor([1.0, 0.0, 0.1, 0.01])
    baseline = student.distillation_loss(s, y, [0, 0, 1, 1], t, alpha=1)
    shifted = student.distillation_loss(
        s + torch.tensor([30.0, 30.0, -8.0, -8.0]), y, [0, 0, 1, 1], t, alpha=1
    )
    torch.testing.assert_close(baseline, shifted, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="teacher"):
        student.distillation_loss(s, y, [0, 0, 1, 1], None, alpha=0.5)
    torch.testing.assert_close(
        student.distillation_loss(s, y, [0, 0, 1, 1], None, alpha=0),
        F.binary_cross_entropy_with_logits(s, y),
    )
    for kw in ({"temperature": 0}, {"alpha": 2}):
        with pytest.raises(ValueError):
            student.distillation_loss(s, y, [0, 0, 1, 1], t, **kw)


def test_batches_keep_whole_normalized_query_groups_and_seed_reproducibility():
    queries = ["same", "other", "same", "third", "fourth", "other", "fifth"]
    batches = student.query_batches(queries, batch_size=3, seed=1, epochs=2)
    assert len(batches) >= 4
    for epoch in (0, 1):
        epoch_batches = batches[epoch * (len(batches) // 2) : (epoch + 1) * (len(batches) // 2)]
        assert sorted(np.concatenate(epoch_batches).tolist()) == list(range(len(queries)))
        for q in set(queries):
            assert sum(any(queries[i] == q for i in b) for b in epoch_batches) == 1
    assert [b.tolist() for b in batches] == [
        b.tolist() for b in student.query_batches(queries, batch_size=3, seed=1, epochs=2)
    ]


def _fold_fixture():
    cands = pl.DataFrame(
        {
            "query_id": list(range(20)),
            "product_id": [f"p{i}" for i in range(20)],
            "query_norm": [f"query {i}" for i in range(20)],
        }
    )
    cands = cands.with_columns(pl.Series("fold", [runs.fold_of(q) for q in cands["query_norm"]]))
    held = cands.filter(pl.col("fold") == 1)
    logits = held.select("query_id", "product_id").with_columns(
        *[pl.lit(float(i)).alias(f"logit_{c.lower()}") for i, c in enumerate(teacher.CLASSES)]
    )
    summary = {
        "data": {
            "train_queries_sha256": teacher.queries_sha256(
                cands.filter(pl.col("fold") == 0)["query_norm"]
            )
        }
    }
    meta = {"variant": "f0", "split": "train", "checkpoint_sha256": "abc", "n_rows": logits.height}
    return cands, logits, summary, meta


def test_teacher_half_proves_disjoint_fold_and_exact_candidate_coverage():
    cands, logits, summary, meta = _fold_fixture()
    proof = student.validate_teacher_half(
        cands, logits, meta, summary, trained_fold=0, checkpoint_sha256="abc"
    )
    assert proof["shared"] == 0
    bad = cands.filter(pl.col("fold") == 0).head(1).select("query_id", "product_id")
    for col in logits.columns[2:]:
        bad = bad.with_columns(pl.lit(0.0).alias(col))
    with pytest.raises(ValueError, match="fold|cross-fit"):
        student.validate_teacher_half(
            cands, pl.concat([logits, bad]), meta, summary, trained_fold=0, checkpoint_sha256="abc"
        )
    with pytest.raises(ValueError, match="coverage"):
        student.validate_teacher_half(
            cands,
            logits.head(logits.height - 1),
            meta,
            summary,
            trained_fold=0,
            checkpoint_sha256="abc",
        )
    with pytest.raises(ValueError, match="checkpoint"):
        student.validate_teacher_half(
            cands, logits, meta, summary, trained_fold=0, checkpoint_sha256="changed"
        )
    summary["data"]["train_queries_sha256"] = "wrong"
    with pytest.raises(ValueError, match="training query"):
        student.validate_teacher_half(
            cands, logits, meta, summary, trained_fold=0, checkpoint_sha256="abc"
        )


def test_score_cache_rejects_identity_change_and_corruption(tmp_path):
    calls = []

    def compute(rows):
        calls.append(rows.tolist())
        return np.asarray(rows, dtype=float) + 0.25

    assert student.cached_scores(tmp_path, "identity-a", 5, compute, shard_size=2)[0]
    done, values = student.cached_scores(tmp_path, "identity-a", 5, compute, shard_size=2)
    assert done and len(calls) == 3
    np.testing.assert_array_equal(values, np.arange(5) + 0.25)
    with pytest.raises(student.MismatchError, match="identity"):
        student.cached_scores(tmp_path, "identity-b", 5, compute, shard_size=2)
    (tmp_path / "00000000.npy").write_bytes(b"corrupt")
    with pytest.raises(student.MismatchError, match="corrupt|checksum"):
        student.cached_scores(tmp_path, "identity-a", 5, compute, shard_size=2)


def test_expired_score_budget_never_claims_complete(tmp_path):
    from esci_search.jobs import Budget

    done, values = student.cached_scores(tmp_path, "a", 3, lambda rows: rows, budget=Budget(0))
    assert not done and values is None


@pytest.mark.parametrize(
    "error", [float("nan"), float("inf"), -0.1, "0.0", None, True, False, [], {}]
)
def test_export_validation_rejects_invalid_parity_evidence(tmp_path, error):
    names = ["model.fp32.onnx", "model.int8.onnx", "tokenizer.json", "tokenizer_config.json"]
    for name in names:
        (tmp_path / name).write_bytes(b"asset")
    manifest = {
        "format": "esci-student-onnx-v1",
        "max_length": 64,
        "files": {name: hashlib.sha256(b"asset").hexdigest() for name in names},
        "quantization": {"method": "dynamic", "weight_type": "QInt8", "per_channel": True},
        "parity": {"max_abs_error": error},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(student.MismatchError, match="parity"):
        student.validate_export(tmp_path)


def test_quantization_validation_requires_real_per_channel_int8_graph(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    fp = tmp_path / "float.onnx"
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "fp",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
    )
    onnx.save(helper.make_model(graph), fp)
    with pytest.raises(ValueError, match="int8|quant"):
        student.quantization_info(fp)
    graph = helper.make_graph(
        [helper.make_node("MatMulInteger", ["x", "w"], ["y"])],
        "int8",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [1, 2])],
        [
            numpy_helper.from_array(np.ones((2, 2), np.int8), "w"),
            numpy_helper.from_array(np.ones(2, np.float32), "w_scale"),
        ],
    )
    quant = tmp_path / "int8.onnx"
    onnx.save(helper.make_model(graph), quant)
    assert student.quantization_info(quant)["per_channel_scales"] == 1
    graph.initializer.pop()
    graph.initializer.append(numpy_helper.from_array(np.ones(3, np.float32), "w_scale"))
    onnx.save(helper.make_model(graph), quant)
    with pytest.raises(ValueError, match="channel|scale"):
        student.quantization_info(quant)


def _tiny_model(path: Path, layers=1, dropout=0, num_labels=1):
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    path.mkdir()
    (path / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nshoe\nblue\n", encoding="utf-8"
    )
    tok = BertTokenizerFast(vocab=str(path / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(path)
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=8,
            hidden_size=12,
            intermediate_size=16,
            num_hidden_layers=layers,
            num_attention_heads=3,
            num_labels=num_labels,
            id2label=dict(enumerate(teacher.CLASSES)) if num_labels == 4 else {0: "score"},
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )
    )
    model.save_pretrained(path)
    return model, tok


@pytest.mark.parametrize("max_length,num_labels", [(32, 1), (64, 1), (128, 1), (64, 4)])
def test_actual_tiny_export_parity_manifest_tampering_and_torch_free_runtime(
    tmp_path, max_length, num_labels
):
    import torch

    torch.set_num_threads(2)
    source = tmp_path / "source"
    model, tok = _tiny_model(source, num_labels=num_labels)
    dest = tmp_path / "export"
    manifest = student.export_model(source, dest, threads=2, max_length=max_length)
    assert manifest["max_length"] == max_length
    assert manifest["provenance"]["kind"] == "pretrained_baseline"
    assert manifest["parity"]["max_abs_error"] < 1e-5
    assert manifest["quantization"]["per_channel"] is True
    scorer = student.OnnxScorer(dest, threads=2)
    got = scorer.score_pairs(["red", "red"], ["shoe", "blue"], batch_size=2)
    assert got.shape == (2,) and np.isfinite(got).all()
    fp32 = student.OnnxScorer(dest, quantized=False, threads=2)
    assert fp32.score_pairs([], []).size == 0
    with torch.inference_mode():
        reference = model.eval()(
            **tok(["red", "red"], ["shoe", "blue"], padding=True, return_tensors="pt")
        ).logits.numpy()
    if num_labels == 4:
        p = np.exp(reference.astype(float) - reference.max(axis=1, keepdims=True))
        reference = (p / p.sum(axis=1, keepdims=True)) @ [1.0, 0.1, 0.01, 0.0]
    else:
        reference = reference.reshape(-1)
    np.testing.assert_allclose(
        fp32.score_pairs(["red", "red"], ["shoe", "blue"]), reference, atol=1e-5, rtol=0
    )
    (dest / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(student.MismatchError, match="checksum"):
        student.validate_export(dest)


def test_cli_exposes_student_training_scoring_export():
    import argparse

    from esci_search.commands.student import register

    p = argparse.ArgumentParser()
    register(p.add_subparsers(dest="command", required=True))
    args = p.parse_args(
        ["student", "train", "--variant", "label", "--seed", "3", "--device", "cpu"]
    )
    assert args.seed == 3 and args.variant == "label"
    with pytest.raises(SystemExit):
        p.parse_args(["student", "train", "--variant", "label", "--seed", "8"])


def test_exported_precision_length_and_batch_runs_never_overwrite_canonical_hf64():
    legacy = student.system_name("distilled", 1, experiment="original-aug")
    assert student.score_system_name("distilled", 1, experiment="original-aug") == legacy
    names = {legacy}
    for length in (32, 64, 128):
        for batch in (10, 20, 50):
            for quantized in (False, True):
                name = student.score_system_name(
                    "distilled",
                    1,
                    experiment="original-aug",
                    export_metadata={"max_length": length},
                    batch_size=batch,
                    quantized=quantized,
                )
                assert name not in names
                names.add(name)
    assert len(names) == 19
    a = student.score_system_name(
        "distilled", 1, export_metadata={"max_length": 32}, score_tag="selected"
    )
    b = student.score_system_name(
        "distilled", 1, export_metadata={"max_length": 32}, score_tag="selected", quantized=True
    )
    assert a != b and "selected" in a and "selected" in b
    with pytest.raises(ValueError):
        student.score_system_name("distilled", 1, score_tag="../outside")


def test_cuda_reservation_refusal_is_reported_without_waiting_or_fallback(capsys):
    from esci_search.commands.student import _run

    def refused():
        raise RuntimeError("GPU held by another session: synthetic reservation")

    assert _run(refused, "synthetic") == 3
    assert "GPU UNAVAILABLE" in capsys.readouterr().out


@pytest.mark.parametrize(
    "objective", ["kl-bce", "margin-mse", "gain-mse", "binary-bce", "class-ce"]
)
def test_resumed_cpu_training_restores_optimizer_rng_and_data_position(
    tmp_path, monkeypatch, objective
):
    import torch
    from safetensors.torch import load_file

    from esci_search import config, jobs

    source = tmp_path / "source"
    _tiny_model(source, layers=6, dropout=0.15)
    frame = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2, 3, 3],
            "product_id": ["a", "b", "c", "d", "e", "f"],
            "query": ["red", "red", "blue", "blue", "shoe", "shoe"],
            "query_norm": ["red", "red", "blue", "blue", "shoe", "shoe"],
            "doc": ["red shoe", "blue", "blue shoe", "red", "shoe", "blue"],
            "label_gain": [1.0, 0.0, 1.0, 0.1, 1.0, 0.0],
        }
    )
    monkeypatch.setattr(student, "split_pairs", lambda split: frame)
    root = [tmp_path / "serial"]
    monkeypatch.setattr(config, "models_dir", lambda: root[0])
    experiment = "" if objective == "kl-bce" else objective
    kwargs = {
        "source": source,
        "batch_size": 2,
        "epochs": 2,
        "save_every": 1,
        "threads": 2,
        "objective": objective,
        "experiment": experiment,
    }
    assert student.train("label", 1, **kwargs)
    serial = load_file(
        str(student.model_dir("label", 1, experiment=experiment) / "final" / "model.safetensors")
    )
    root[0] = tmp_path / "resumed"
    real_budget = jobs.Budget

    class StopAfterCheckpoint:
        def __init__(self, max_minutes):
            pass

        def expired(self):
            return (student.model_dir("label", 1, experiment=experiment) / "checkpoint.pt").exists()

    monkeypatch.setattr(jobs, "Budget", StopAfterCheckpoint)
    assert not student.train("label", 1, **kwargs)
    directory = student.model_dir("label", 1, experiment=experiment)
    assert not (directory / "train_summary.json").exists()
    assert (directory / "checkpoint.pt").exists()
    monkeypatch.setattr(jobs, "Budget", real_budget)
    assert student.train("label", 1, **kwargs)
    resumed = load_file(str(directory / "final" / "model.safetensors"))
    for name in serial:
        torch.testing.assert_close(serial[name], resumed[name], atol=0, rtol=0)
    summary = json.loads((directory / "train_summary.json").read_text(encoding="utf-8"))
    sessions = summary["execution_sessions"]
    assert [(s["started_step"], s["ended_step"]) for s in sessions] == [(0, 1), (1, 6)]
    assert sum(s["n_pairs"] for s in sessions) == frame.height * 2
    for session in sessions:
        assert session["device"] == "cpu" and session["threads"] == 2
        assert session["loop_wall_seconds"] > 0 and session["setup_wall_seconds"] > 0
        assert session["gpu_peak_allocated_bytes"] is None
    with pytest.raises(student.MismatchError, match="config|identity"):
        student.train("label", 1, **{**kwargs, "lr": 1e-5})


def test_smoke_fit_cannot_be_scored_as_a_completed_student(tmp_path, monkeypatch):
    from esci_search import config

    monkeypatch.setattr(config, "models_dir", lambda: tmp_path)
    directory = student.model_dir("label", 1)
    directory.mkdir(parents=True)
    (directory / "train_summary.json").write_text(
        '{"status":"complete","smoke":true}', encoding="utf-8"
    )
    with pytest.raises(student.MismatchError, match="smoke|completed"):
        student.trained("label", 1)


def test_original_margin_mse_matches_query_pair_differences_and_downweights_assumed_labels():
    import torch

    scores = torch.tensor([0.5, -0.5, 0.4, 0.3], requires_grad=True)
    targets = torch.tensor([1.0, 0.1, 0.8, 0.2], requires_grad=True)
    # Two independent pairs: residual margins .1 and -.5, squared errors .01 and .25.
    got = student.margin_mse_loss(scores, targets, [0, 0, 1, 1], weights=[1.0, 1.0, 0.1, 0.1])
    assert got.item() == pytest.approx((0.01 + 0.1 * 0.25) / 1.1)
    got.backward()
    assert scores.grad.abs().sum() > 0 and targets.grad is None
    # A query-level score shift cannot change its pairwise margins.
    shifted = student.margin_mse_loss(
        scores.detach() + torch.tensor([8.0, 8.0, -4.0, -4.0]),
        targets,
        [0, 0, 1, 1],
        weights=[1.0, 1.0, 0.1, 0.1],
    )
    assert shifted.item() == pytest.approx(got.item(), abs=1e-6)


def test_target_ablations_use_correct_gains_binary_labels_and_esci_class_order():
    import torch
    import torch.nn.functional as F

    gains = torch.tensor([1.0, 0.1, 0.01, 0.0])
    scalar = torch.tensor([0.2, -0.3, 0.4, -0.1], requires_grad=True)
    weights = torch.tensor([1.0, 1.0, 1.0, 0.1])
    for objective, expected in (
        ("gain-mse", ((scalar - gains).square() * weights).sum() / weights.sum()),
        (
            "binary-bce",
            (
                F.binary_cross_entropy_with_logits(
                    scalar, torch.tensor([1.0, 0.0, 0.0, 0.0]), reduction="none"
                )
                * weights
            ).sum()
            / weights.sum(),
        ),
    ):
        torch.testing.assert_close(
            student.label_objective_loss(scalar, gains, objective, weights=weights), expected
        )
    logits = torch.eye(4) * 2
    expected = (
        F.cross_entropy(logits, torch.arange(4), reduction="none") * weights
    ).sum() / weights.sum()
    torch.testing.assert_close(
        student.label_objective_loss(logits, gains, "class-ce", weights=weights), expected
    )


def test_augmented_pool_keeps_human_labels_and_marks_assumed_unjudged_negatives():
    judged = pl.DataFrame(
        {
            "query_id": [1, 1, 2],
            "product_id": ["a", "b", "a"],
            "query": ["red", "red", "blue"],
            "query_norm": ["red", "red", "blue"],
            "label_gain": [1.0, 0.1, 0.01],
            "doc": ["old", "old", "old"],
        }
    )
    retrieved = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2],
            "product_id": ["a", "c", "d", "a"],
            "rank": [1, 2, 1, 2],
            "score": [4.0, 3.0, 2.0, 1.0],
        }
    )
    products = pl.DataFrame(
        {
            "product_id": ["a", "b", "c", "d"],
            "doc": ["red shoe", "shoe", "cable", "blue shoe"],
            "teacher_doc": [
                "red shoe bullets",
                "shoe bullets",
                "cable bullets",
                "blue shoe bullets",
            ],
        }
    )
    pool = student.assemble_augmented_pool(
        judged, retrieved, products, top_k=2, unjudged_weight=0.1
    )
    assert pool.height == 5
    assumed = pool.filter(pl.col("label_origin") == "assumed_irrelevant")
    assert set(assumed["product_id"]) == {"c", "d"}
    assert assumed["label_gain"].to_list() == [0.0, 0.0]
    assert assumed["label_weight"].to_list() == [0.1, 0.1]
    assert pool.filter(pl.col("product_id") == "b")["label_gain"].item() == 0.1
    # OOV retrieval queries still retain their full judged candidate list in the union.
    no_blue = student.assemble_augmented_pool(
        judged, retrieved.filter(pl.col("query_id") == 1), products
    )
    assert no_blue.filter(pl.col("query_id") == 2).height == 1
    bad = retrieved.with_columns(pl.lit(99).alias("query_id"))
    with pytest.raises(ValueError, match="train|query"):
        student.assemble_augmented_pool(judged, bad, products)
    with pytest.raises(ValueError, match="rank"):
        student.assemble_augmented_pool(
            judged, retrieved.with_columns(pl.lit(0).alias("rank")), products
        )


def test_query_sharded_pool_matches_original_contract_and_resumes_without_eager_read(
    tmp_path, monkeypatch
):
    from esci_search import jobs, text

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    odd = 'a,\n"ü'
    cands = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 1, 2, 3],
            "product_id": [odd, "b", "c", "d", "p", "z"],
            "query": ['red, "shoe"\nü'] * 4 + ["blue", "OOV empty"],
            "query_norm": ["red ü"] * 4 + ["blue", "oov empty"],
        }
    )
    labels = cands.select("query_id", "product_id").with_columns(
        pl.Series("esci_label", ["E", "S", "C", "I", "E", "I"])
    )
    judged = (
        cands.join(labels, on=["query_id", "product_id"])
        .with_columns(
            pl.col("esci_label")
            .replace_strict(student.GAINS, return_dtype=pl.Float32)
            .alias("label_gain")
        )
        .drop("esci_label")
    )
    retrieved = pl.DataFrame(
        {"query_id": [1, 1, 2, 2], "product_id": [odd, "u", "u", "p"], "rank": [1, 2, 1, 2]}
    )
    catalog = pl.DataFrame(
        {
            "product_id": [odd, "b", "c", "d", "p", "z", "u"],
            "title": ['red, "shoe"\nü', "b", "c", "d", "p", "z", "unjudged"],
            "brand": ["brand"] * 7,
            "color": ["blue"] * 7,
            "bullets": ["one\ntwo"] * 7,
        }
    )
    source = tmp_path / "run.parquet"
    retrieved.write_parquet(source)
    source.with_suffix(".json").write_text(
        json.dumps({"sha256": student._sha256(source)}), encoding="utf-8"
    )
    catalog_path = tmp_path / "catalog.parquet"
    catalog.write_parquet(catalog_path)
    monkeypatch.setattr(runs, "run_path", lambda *args: source)
    monkeypatch.setattr(
        runs,
        "candidates",
        lambda split: cands if split == "train" else pytest.fail("non-train read"),
    )
    monkeypatch.setattr(
        runs,
        "labels",
        lambda split: labels if split == "train" else pytest.fail("non-train labels"),
    )
    monkeypatch.setattr(
        text, "catalog_cache_status", lambda: {"fresh": True, "key": {"source": "fixed"}}
    )
    monkeypatch.setattr(text, "products_clean_path", lambda: catalog_path)
    products = catalog.select(
        "product_id",
        text.doc_text_expr("tbc").alias("doc"),
        text.doc_text_expr("tbcb").alias("teacher_doc"),
    )
    expected = student.assemble_augmented_pool(judged, retrieved, products, top_k=2)
    output = tmp_path / "pool"
    real_budget = jobs.Budget

    class StopAfterShard:
        def __init__(self, minutes):
            pass

        def expired(self):
            return (tmp_path / "pool.building" / "shards" / "000000.parquet").exists()

    monkeypatch.setattr(jobs, "Budget", StopAfterShard)
    partial = student.prepare_pool("fused", output, top_k=2, query_shard_size=1)
    assert partial["status"] == "partial" and not output.exists()
    monkeypatch.setattr(jobs, "Budget", real_budget)
    part = tmp_path / "pool.building" / "shards" / "000000.parquet"
    intact = part.read_bytes()
    part.write_bytes(b"corrupt")
    with pytest.raises(student.MismatchError, match="shard checksum"):
        student.prepare_pool("fused", output, top_k=2, query_shard_size=1)
    part.write_bytes(intact)
    catalog_bytes = catalog_path.read_bytes()
    catalog_path.write_bytes(catalog_bytes + b"changed")
    with pytest.raises(student.MismatchError, match="source|recipe|identity"):
        student.prepare_pool("fused", output, top_k=2, query_shard_size=1)
    catalog_path.write_bytes(catalog_bytes)
    progress_path = tmp_path / "pool.building" / "progress.json"
    clean_progress = progress_path.read_text(encoding="utf-8")
    changed_progress = json.loads(clean_progress)
    changed_progress["shards"]["999999.parquet"] = {"sha256": "extra", "n_pairs": 1}
    progress_path.write_text(json.dumps(changed_progress), encoding="utf-8")
    with pytest.raises(student.MismatchError, match="unexpected.*shard"):
        student.prepare_pool("fused", output, top_k=2, query_shard_size=1)
    progress_path.write_text(clean_progress, encoding="utf-8")
    assembled = []
    original_assemble = student.assemble_augmented_pool

    def watched(j, r, p, **kwargs):
        assembled.extend(j["query_id"].unique().to_list())
        if 2 in j["query_id"]:
            catalog_path.write_bytes(catalog_bytes + b"changed-during-build")
        return original_assemble(j, r, p, **kwargs)

    monkeypatch.setattr(student, "assemble_augmented_pool", watched)
    with pytest.raises(student.MismatchError, match="catalog changed during"):
        student.prepare_pool("fused", output, top_k=2, query_shard_size=1)
    assert not output.exists()
    catalog_path.write_bytes(catalog_bytes)
    metadata = student.prepare_pool("fused", output, top_k=2, query_shard_size=1)
    assert assembled == [2, 3]  # completed first query was not hydrated again
    actual = pl.read_parquet(output / "pairs.parquet")
    assert actual.equals(expected) and actual.schema == expected.schema
    projected, projected_meta = student.load_pool(output, columns=["query_id", "label_gain"])
    assert (
        projected.equals(expected.select("query_id", "label_gain")) and projected_meta == metadata
    )
    assert actual["label_gain"].dtype == pl.Float32
    assert (
        metadata["n_pairs"] == expected.height
        and metadata["n_queries_without_retrieved_candidates"] == 1
    )
    assert metadata["contract"]["texts_sha256"] == teacher.texts_sha256(
        expected["query"], expected["teacher_doc"]
    )
    assert (
        metadata["contract"]["rows_sha256"]
        == hashlib.sha256(
            expected.select("query_id", "product_id", "label_gain", "label_weight")
            .write_csv()
            .encode()
        ).hexdigest()
    )
    assert metadata["identity"] == student._digest(metadata["contract"])
    expected_contract = {
        "system": "fused",
        "source_sha256": student._sha256(source),
        "top_k": 2,
        "definition": "all judged train pairs UNION frozen retrieved top-K per train query",
        "unjudged_label_assumption": {
            "gain": 0.0,
            "weight": 0.1,
            "origin": "assumed_irrelevant; not a human judgment",
        },
        "query_sha256": teacher.queries_sha256(expected["query_norm"]),
        "texts_sha256": teacher.texts_sha256(expected["query"], expected["teacher_doc"]),
        "rows_sha256": hashlib.sha256(
            expected.select("query_id", "product_id", "label_gain", "label_weight")
            .write_csv()
            .encode()
        ).hexdigest(),
    }
    assert metadata["contract"] == expected_contract
    assert metadata["identity"] == student._digest(expected_contract)
    monkeypatch.setattr(student, "load_pool", lambda path: pytest.fail("eager completed-pool read"))
    assert student.prepare_pool("fused", output, top_k=2, query_shard_size=1) == metadata
    with pytest.raises(student.MismatchError, match="identity|recipe|source"):
        student.prepare_pool("fused", output, top_k=1, query_shard_size=1)


@pytest.mark.parametrize("arrow_batch_size", [1, 3, 5, 99])
def test_pool_teacher_blocks_preserve_exact_half_order_and_score_shards(tmp_path, arrow_batch_size):
    frame, _, _, _ = _fold_fixture()
    frame = frame.with_columns(
        pl.col("query_norm").alias("query"), pl.col("product_id").alias("teacher_doc")
    )
    path = tmp_path / "pool.parquet"
    frame.write_parquet(path, row_group_size=3)
    for fold in (0, 1):
        norms = frame.filter(pl.col("fold") != fold)["query_norm"].unique().to_list()
        blocks = list(
            student._pool_teacher_blocks(path, fold, 4, norms, arrow_batch_size=arrow_batch_size)
        )
        expected = frame.filter(pl.col("fold") != fold).select(
            "query_id", "product_id", "query", "query_norm", "teacher_doc"
        )
        assert pl.concat(blocks).equals(expected)
        assert all(b.height == 4 for b in blocks[:-1]) and 1 <= blocks[-1].height <= 4


def test_augmented_teacher_provenance_checks_every_unjudged_query_fold():
    cands, _, summaries0, _ = _fold_fixture()
    frame = cands.with_columns(pl.lit("assumed_irrelevant").alias("label_origin"))
    targets = frame.select("query_id", "product_id").with_columns(
        pl.Series("trained_fold", [1 - runs.fold_of(q) for q in frame["query_norm"]]),
        pl.lit(0.5).alias("teacher_score"),
    )
    summaries = {
        "f0": summaries0,
        "f1": {
            "data": {
                "train_queries_sha256": teacher.queries_sha256(
                    cands.filter(pl.col("fold") == 1)["query_norm"]
                )
            }
        },
    }
    assert student.validate_augmented_teacher(frame, targets, summaries)["shared"] == 0
    bad = targets.with_columns(
        pl.Series("trained_fold", [runs.fold_of(q) for q in frame["query_norm"]])
    )
    with pytest.raises(ValueError, match="fold|cross-fit"):
        student.validate_augmented_teacher(frame, bad, summaries)


def test_serving_quantization_gate_uses_both_unknown_relevance_bounds():
    rows, labels = [], []
    for query in range(24):
        for rank, (pid, label) in enumerate([("e", "E"), ("i", "I"), ("unknown", None)], 1):
            rows.append(
                {
                    "query_id": query,
                    "product_id": pid,
                    "query_norm": f"q{query}",
                    "rank": rank,
                    "score_fp32": float(4 - rank),
                    "score_int8": float(4 - rank),
                }
            )
            if label:
                labels.append({"query_id": query, "product_id": pid, "esci_label": label})
    frame, qrels = pl.DataFrame(rows), pl.DataFrame(labels)
    report = student.quantization_metrics(frame, qrels, margin=0.001, B=999)
    assert report["proxy_endpoints_equivalent"] is True
    assert set(report["gates"]) == {"ndcg@10_lower", "ndcg@10_upper"}
    changed = frame.with_columns(
        pl.when(pl.col("product_id") == "e")
        .then(-5.0)
        .otherwise(pl.col("score_int8"))
        .alias("score_int8")
    )
    report = student.quantization_metrics(changed, qrels, margin=0.001, B=999)
    assert report["proxy_endpoints_equivalent"] is False
    assert report["split"] == "dev" and report["gain_table"] == "linear_corrected"
    queries = pl.DataFrame(
        {"query_id": list(range(25)), "query_norm": [f"q{i}" for i in range(25)]}
    )
    all_labels = pl.concat(
        [qrels, pl.DataFrame({"query_id": [24], "product_id": ["none"], "esci_label": ["E"]})]
    )
    empty_retained = student.quantization_metrics(
        frame, all_labels, margin=0.001, B=999, queries=queries
    )
    assert empty_retained["n_queries"] == 25
    assert empty_retained["proxy_endpoints_equivalent"] is True


def test_shared_unknown_delta_bounds_couple_same_product_grades_across_precisions():
    rows, labels = [], []
    for qid in range(24):
        for pid, a, b in (("u", 3.0, 2.0), ("v", 2.0, 3.0), ("known-e", 1.0, 1.0)):
            rows.append(
                {
                    "query_id": qid,
                    "product_id": pid,
                    "query_norm": f"q{qid}",
                    "rank": len(rows) % 3 + 1,
                    "score_fp32": a,
                    "score_int8": b,
                }
            )
        labels.append({"query_id": qid, "product_id": "known-e", "esci_label": "E"})
    frame, qrels = pl.DataFrame(rows), pl.DataFrame(labels)
    bounds = student.shared_unknown_dcg_bounds(frame, qrels, k=1)
    assert bounds["delta_lower"].to_list() == [-1.0] * 24
    assert bounds["delta_upper"].to_list() == [1.0] * 24
    report = student.quantization_metrics(frame, qrels, margin=0.001, raw_dcg_margin=0.001, B=999)
    assert report["proxy_endpoints_equivalent"] is True  # this alone would be misleading
    assert report["robust_catalog_gate"]["passed"] is False
    assert report["robust_catalog_gate"]["margin_units"] == "raw DCG@10"
    tied = frame.filter(pl.col("query_id") == 0).with_columns(
        pl.when(pl.col("product_id") != "known-e").then(2.0).otherwise(1.0).alias("score_fp32"),
        pl.when(pl.col("product_id") == "u")
        .then(3.0)
        .when(pl.col("product_id") == "v")
        .then(2.0)
        .otherwise(1.0)
        .alias("score_int8"),
    )
    tie_bounds = student.shared_unknown_dcg_bounds(tied, qrels, k=1)
    assert tie_bounds["delta_lower"].item() == -0.5 and tie_bounds["delta_upper"].item() == 0.5
    fully_judged = pl.DataFrame(
        {"query_id": [0, 0, 0], "product_id": ["u", "v", "known-e"], "esci_label": ["E", "I", "S"]}
    )
    exact = student.shared_unknown_dcg_bounds(tied, fully_judged, k=1)
    assert exact["delta_lower"].item() == exact["delta_upper"].item() == 0.5


def test_actual_fold_checkpoint_to_augmented_teacher_targets_cpu(tmp_path, monkeypatch):
    import torch

    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    original_load = student.load_pool

    def require_projection(path, *, columns=None):
        assert columns is not None, "pseudo-label scoring must not hydrate the full text pool"
        return original_load(path, columns=columns)

    monkeypatch.setattr(student, "load_pool", require_projection)
    frame, _, _, _ = _fold_fixture()
    frame = frame.with_columns(
        pl.col("query_norm").alias("query"),
        pl.lit("red shoe").alias("doc"),
        pl.lit("red shoe blue " * 30).alias("teacher_doc"),
        pl.lit(0.0).alias("label_gain"),
        pl.lit(0.1).alias("label_weight"),
        pl.lit("assumed_irrelevant").alias("label_origin"),
    )
    monkeypatch.setattr(runs, "candidates", lambda split: frame)
    directory = tmp_path / "pool"
    directory.mkdir()
    frame.write_parquet(directory / "pairs.parquet")
    contract = {"query_sha256": teacher.queries_sha256(frame["query_norm"])}
    manifest = {
        "format": "esci-student-pool-v1",
        "split": "train",
        "contract": contract,
        "identity": student._digest(contract),
        "n_pairs": frame.height,
        "pairs_sha256": hashlib.sha256((directory / "pairs.parquet").read_bytes()).hexdigest(),
    }
    (directory / "pool.json").write_text(json.dumps(manifest), encoding="utf-8")
    for fold in (0, 1):
        model_dir = teacher.model_dir(f"f{fold}")
        model_dir.mkdir(parents=True)
        torch.manual_seed(fold + 1)
        _tiny_model(model_dir / "final", num_labels=4)
        weights_sha = hashlib.sha256(
            (model_dir / "final" / "model.safetensors").read_bytes()
        ).hexdigest()
        summary = {
            "final_weights_sha256": weights_sha,
            "recipe": {"max_length": 64},
            "fingerprint": f"fold-{fold}",
            "data": {
                "train_queries_sha256": teacher.queries_sha256(
                    frame.filter(pl.col("fold") == fold)["query_norm"]
                )
            },
        }
        (model_dir / "train_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    from esci_search import jobs

    real_budget = jobs.Budget
    original_score = teacher.score_pairs
    calls = []

    def watched_score(model, tokenizer, queries, docs):
        assert torch.get_float32_matmul_precision() == "highest", (
            "FP32 targets must reject inherited TF32 policy"
        )
        calls.append(list(queries))
        return original_score(model, tokenizer, queries, docs)

    monkeypatch.setattr(teacher, "score_pairs", watched_score)

    class StopAfterScoreShard:
        def __init__(self, minutes):
            pass

        def expired(self):
            return (directory / "teacher-e1" / "f0" / "progress.json").exists()

    monkeypatch.setattr(jobs, "Budget", StopAfterScoreShard)
    torch.set_float32_matmul_precision("high")
    assert not student.score_pool(directory, device="cpu", threads=2, shard_size=4)
    assert not (directory / "teacher-e1" / "targets.json").exists()
    first_progress = json.loads(
        (directory / "teacher-e1" / "f0" / "progress.json").read_text(encoding="utf-8")
    )
    monkeypatch.setattr(jobs, "Budget", real_budget)
    assert student.score_pool(directory, device="cpu", threads=2, shard_size=4)
    resumed_progress = json.loads(
        (directory / "teacher-e1" / "f0" / "progress.json").read_text(encoding="utf-8")
    )
    assert (
        resumed_progress["measurements"]["00000000.parquet"]
        == first_progress["measurements"]["00000000.parquet"]
    )
    assert sorted(q for call in calls for q in call) == sorted(frame["query"].to_list())
    call_count = len(calls)
    assert student.score_pool(directory, device="cpu", threads=2, shard_size=4)  # checked reuse
    assert len(calls) == call_count
    shuffled = frame.reverse()
    values, metadata = student.augmented_targets(directory, shuffled)
    targets = pl.read_parquet(directory / "teacher-e1" / "targets.parquet")
    aligned = shuffled.select("query_id", "product_id").join(
        targets, on=["query_id", "product_id"], how="left", maintain_order="left"
    )
    raw = aligned.select("logit_e", "logit_s", "logit_c", "logit_i").to_numpy().astype(float)
    p = np.exp(raw - raw.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(values, p @ [1.0, 0.1, 0.01, 0.0], atol=1e-15)
    assert metadata["proof"]["shared"] == 0
    for fold, profile in metadata["execution_profiles"].items():
        progress = json.loads(
            (directory / "teacher-e1" / fold / "progress.json").read_text(encoding="utf-8")
        )
        records = progress["measurements"]
        assert set(records) == set(progress["shards"])
        assert profile["n_pairs"] == sum(r["n_pairs"] for r in records.values())
        assert profile["n_distinct_inputs"] == sum(r["n_distinct_inputs"] for r in records.values())
        assert profile["n_distinct_inputs"] <= profile["n_pairs"]
        assert profile["truncation_fraction"] == 1.0
        assert profile["wall_seconds"] > 0 and profile["distinct_inputs_per_second"] > 0
        assert (
            profile["scope"]
            == "teacher.score_pairs warm call including encoding, deduplication, collation, transfers and forward; excludes model load and shard serialization"
        )
    assert targets["trained_fold"].to_list() == [
        1 - runs.fold_of(q) for q in frame.sort("query_id", "product_id")["query_norm"]
    ]
    with monkeypatch.context() as scoped:
        scoped.setattr(teacher, "code_sha256", lambda: {"teacher.py": "changed"})
        with pytest.raises(student.MismatchError, match="recipe|code|provenance"):
            student.augmented_targets(directory, frame)
    old_sha = student._sha256
    with monkeypatch.context() as scoped:
        scoped.setattr(
            student,
            "_sha256",
            lambda path: (
                "changed-student-code" if Path(path).name == "student.py" else old_sha(path)
            ),
        )
        with pytest.raises(student.MismatchError, match="recipe|code|provenance"):
            student.augmented_targets(directory, frame)
    summary_path = teacher.model_dir("f0") / "train_summary.json"
    original_summary = summary_path.read_text(encoding="utf-8")
    for changed in ("max_length", "fingerprint"):
        summary = json.loads(original_summary)
        if changed == "max_length":
            summary["recipe"]["max_length"] = 32
        else:
            summary["fingerprint"] = "another-training-run"
        summary_path.write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(student.MismatchError, match="recipe|code|provenance"):
            student.augmented_targets(directory, frame)
        summary_path.write_text(original_summary, encoding="utf-8")


def test_serving_trace_cache_refuses_changed_upstream_code_or_runtime(tmp_path, monkeypatch):
    from esci_search import serving

    frame = pl.DataFrame({"query_id": [1], "query": ["red"], "query_norm": ["red"]})
    monkeypatch.setattr(runs, "candidates", lambda split: frame)

    class Engine:
        bundle_id = "synthetic-bundle"

        def rerank_candidates(self, query, k=None):
            return [{"query": query, "product_id": "a", "doc": "red shoe", "score": 1.0}]

    monkeypatch.setattr(serving, "load_engine", lambda bundle: Engine())
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "trace"
    assert student.freeze_serving_trace(bundle, out)
    _, metadata = student.load_serving_trace(out)
    assert "runtime_identity" in metadata["contract"]
    monkeypatch.setattr(
        student, "trace_runtime_identity", lambda: {"changed": "serving/text/dependency"}
    )
    with pytest.raises(student.MismatchError, match="runtime|upstream|identity"):
        student.freeze_serving_trace(bundle, out)
    with pytest.raises(student.MismatchError, match="runtime|upstream|identity"):
        student.load_serving_trace(out)


def test_actual_synthetic_fit_export_protocol_a_quantization_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    source = tmp_path / "source"
    _tiny_model(source, layers=6)
    frame = pl.DataFrame(
        {
            "query_id": [1, 1, 2, 2, 3, 3],
            "product_id": ["a", "b", "c", "d", "e", "f"],
            "query": ["red", "red", "blue", "blue", "shoe", "shoe"],
            "query_norm": ["red", "red", "blue", "blue", "shoe", "shoe"],
            "doc": ["red shoe", "blue", "blue shoe", "red", "shoe", "blue"],
            "label_gain": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        }
    )
    labels = frame.select("query_id", "product_id").with_columns(
        pl.Series("esci_label", ["E", "I"] * 3)
    )
    monkeypatch.setattr(student, "split_pairs", lambda split: frame)
    monkeypatch.setattr(runs, "candidates", lambda split: frame)
    monkeypatch.setattr(runs, "labels", lambda split: labels)
    assert student.train(
        "label", 1, source=source, objective="gain-mse", experiment="synthetic-e2e", batch_size=2
    )
    _, final = student.trained("label", 1, experiment="synthetic-e2e")
    from transformers import AutoTokenizer

    assert AutoTokenizer.from_pretrained(final, local_files_only=True).model_max_length == 64
    exported = tmp_path / "export"
    student.export_model(final, exported, trained_student=True)
    output = tmp_path / "gate.json"
    assert student.protocol_a_quantization_gate(
        "label",
        1,
        exported,
        output,
        experiment="synthetic-e2e",
        margin=0.5,
        B=199,
        batch_size=10,
        score_tag="selected",
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["n_queries"] == 3 and report["gain_table"] == "linear_corrected"
    assert report["model_provenance"]["kind"] == "trained_label_twin"
    assert report["gate"]["test"] == "equivalence"
    assert report["batch_size"] == 10 and report["max_length"] == 64
    for precision in ("fp32", "int8"):
        assert runs.run_path(
            "A", "dev", f"L7-label-twin-s1-synthetic-e2e-onnx-l64-b10-{precision}-selected"
        ).is_file()
    assert not runs.run_path("A", "dev", "L7-label-twin-s1-synthetic-e2e").exists()
