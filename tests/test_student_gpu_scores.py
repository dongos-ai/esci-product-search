"""CPU-only tests for distinct, resumable CUDA-FP32 score artifacts. No GPU is used."""

from __future__ import annotations

import importlib
import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from esci_search import config, gpu, runs, student, text


def module():
    assert importlib.util.find_spec("esci_search.student_gpu_scores") is not None, (
        "the isolated CUDA score producer is not implemented"
    )
    return importlib.import_module("esci_search.student_gpu_scores")


def test_query_cache_keeps_exact_order_and_refuses_cpu_backend_or_rehashed_wrong_keys(tmp_path):
    m = module()
    group = pl.DataFrame(
        {"query_id": [7, 7], "product_id": ["a", "b"], "query": ["red"] * 2, "doc": ["A", "B"]}
    )
    contract = {"backend": "torch-cuda-fp32", "identity": "parent-contract"}
    path = tmp_path / "q000000"
    got = m.cached_query(path, contract, group, lambda: np.array([2.0, 1.0]))
    assert got.tolist() == [2.0, 1.0]
    np.testing.assert_array_equal(
        m.cached_query(path, contract, group, lambda: pytest.fail("valid cache recomputed")),
        [2.0, 1.0],
    )
    with pytest.raises(ValueError, match="identity|contract|backend"):
        m.cached_query(path, {**contract, "backend": "torch-cpu-fp32"}, group, lambda: [0, 0])
    parquet = path.with_suffix(".parquet")
    meta = path.with_suffix(".json")
    saved = pl.read_parquet(parquet).reverse()
    saved.write_parquet(parquet)
    proof = json.loads(meta.read_text())
    proof["sha256"] = m.sha256(parquet)
    meta.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="order|keys|rows"):
        m.cached_query(path, contract, group, lambda: [0, 0])


def test_parity_records_every_rank_tie_and_top1_change_without_relaxing_numeric_gate():
    m = module()
    records = [
        {
            "query_id": 7,
            "product_ids": ["a", "b", "c"],
            "cpu_scores": [1, 1, 0],
            "cuda_scores": [1.000001, 1, 0],
        },
        {"query_id": 8, "product_ids": ["x", "y"], "cpu_scores": [0, 1], "cuda_scores": [1, 0]},
    ]
    report = m.parity_summary(records)
    assert report["pass"] is False
    assert report["n_pairs"] == 5 and report["max_abs_error"] == 1
    assert report["changed_queries"][0]["query_id"] == 7
    assert report["changed_queries"][0]["top1_cpu"] == ["a", "b"]
    assert report["changed_queries"][0]["top1_cuda"] == ["a"]
    assert report["changed_queries"][0]["tie_changes"] == [
        {"a": "a", "b": "b", "cpu_relation": 0, "cuda_relation": 1}
    ]
    assert report["changed_queries"][1]["order_flips"] == [
        {"a": "x", "b": "y", "cpu_relation": -1, "cuda_relation": 1}
    ]
    assert m.parity_summary(records[:1])["pass"] is True


@pytest.mark.parametrize("values", ([np.nan, 1], [1], [[1], [2]]))
def test_query_cache_never_commits_nonfinite_or_wrong_length_output(tmp_path, values):
    m = module()
    group = pl.DataFrame(
        {"query_id": [1, 1], "product_id": ["a", "b"], "query": ["q"] * 2, "doc": ["d"] * 2}
    )
    with pytest.raises(ValueError, match="finite|scalar|shape"):
        m.cached_query(tmp_path / "q", {"identity": "x"}, group, lambda: values)
    assert not (tmp_path / "q.json").exists()


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    config.prepared_dir().mkdir(parents=True)
    products = pl.DataFrame(
        {
            "product_id": ["a", "b"],
            "title": ["red shoe", "blue shoe"],
            "brand": ["Brand", ""],
            "color": ["red", "blue"],
            "bullets": ["waterproof", "mesh"],
            "description": ["long red", "long blue"],
        }
    )
    products.write_parquet(config.prepared_dir() / "us_products.parquet")
    clean = text.products_clean_path()
    clean.parent.mkdir(parents=True)
    products.write_parquet(clean)
    clean.with_suffix(".json").write_text(
        json.dumps(
            {
                "source_sha256": student._sha256(config.prepared_dir() / "us_products.parquet"),
                "cleaning_sha256": text.cleaning_fingerprint(),
            }
        )
    )
    pairs = pl.DataFrame(
        {
            "query_id": [i for i in range(64) for _ in range(2)],
            "product_id": ["b", "a"] * 64,
            "query": [f"query {i}" for i in range(64) for _ in range(2)],
            "query_norm": [f"query {i}" for i in range(64) for _ in range(2)],
            "source": ["behavioral"] * 128,
        }
    )
    pairs.with_columns(pl.lit("dev").alias("role"), pl.lit("E").alias("esci_label")).write_parquet(
        config.prepared_dir() / "us_train_dev.parquet"
    )
    pairs.with_columns(pl.col("query_id") + 1000).write_parquet(
        config.prepared_dir() / "us_test_candidates.parquet"
    )
    return pairs


def test_projected_inputs_match_frozen_templates_order_without_decoding_labels(
    prepared, monkeypatch
):
    m = module()
    expected = student.split_pairs("dev", template="tbcd").drop("label_gain")
    monkeypatch.setattr(runs, "labels", lambda *_: pytest.fail("labels read by inference"))
    monkeypatch.setattr(runs, "candidates", lambda *_: pytest.fail("eager candidate reader used"))
    actual, hashes = m.load_inputs("dev", "tbcd")
    assert actual.equals(expected)
    assert set(hashes) == {"prepared_sha256", "catalog_sha256", "catalog_meta_sha256"}
    assert actual["product_id"].head(2).to_list() == ["a", "b"]
    assert "esci_label" not in actual.columns and "label_gain" not in actual.columns
    with pytest.raises(ValueError, match="dev|test"):
        m.load_inputs("train", "tbc")


def test_foreign_gpu_refuses_before_cuda_model_or_runtime_probe(tmp_path, monkeypatch):
    m = module()
    ledger = tmp_path / "GPU.md"
    ledger.write_text("## Held by\n\nforeign project\n\n## History\n")
    monkeypatch.setenv("GPU_LEDGER", str(ledger))
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(gpu, "memory_used_mib", lambda: pytest.fail("foreign GPU probed"))
    monkeypatch.setattr(m, "cuda_info", lambda: pytest.fail("CUDA runtime initialized"))
    with pytest.raises(RuntimeError, match="held by another"), m.gpu_session(8):
        pytest.fail("entered foreign GPU session")


@pytest.fixture
def scoring(prepared, tmp_path, monkeypatch):
    m = module()
    final = student.model_dir("label", 1, experiment="original-hybrid-aug") / "final"
    final.mkdir(parents=True)
    (final / "config.json").write_text(json.dumps({"num_labels": 1, "id2label": {"0": "score"}}))
    (final / "model.safetensors").write_bytes(b"immutable synthetic weights")
    recipe = {
        "variant": "label",
        "seed": 1,
        "experiment": "original-hybrid-aug",
        "teacher": None,
        "template": "tbc",
        "max_length": 64,
        "loss": "margin-mse",
        "smoke": False,
        "stop_at": 2,
        "code_sha256": student._sha256(Path(student.__file__)),
    }
    summary = {
        "status": "complete",
        "smoke": False,
        "variant": "label",
        "seed": 1,
        "experiment": "original-hybrid-aug",
        "recipe": recipe,
        "steps": 2,
        "fingerprint": student._digest(recipe),
        "source_final": student._source_identity(final),
    }
    (final.parent / "train_summary.json").write_text(json.dumps(summary))
    policy = tmp_path / "scoring-policy.json"
    value = json.loads(
        (Path(config.REPO_ROOT) / "results/student_scoring_prospective_policy.json").read_bytes()
    )
    value["original_policies"] = {
        str(Path(config.REPO_ROOT) / name): m.sha256(Path(config.REPO_ROOT) / name)
        for name in value["original_policies"]
    }
    policy.write_text(json.dumps(value))
    state = {
        "calls": [],
        "expired": False,
        "stop_after": None,
        "during_load": None,
        "cuda_offset": 0,
    }

    @contextmanager
    def fake_session(minutes):
        yield {"device": "cuda:0", "name": "synthetic-no-CUDA", "capability": [0, 0]}

    class FakeScorer:
        def __init__(self, path, *, device, threads=2, max_length=64):
            self.device = device
            self.score_kind = "raw_scalar"
            if state["during_load"]:
                state["during_load"]()

        def score_pairs(self, queries, docs):
            assert len(set(queries)) == 1 and len(queries) <= 20
            assert all("Color:" in d for d in docs)
            if self.device == "cuda":
                state["calls"].append(queries[0])
                if state["stop_after"] == len(state["calls"]):
                    state["expired"] = True
            return np.array([len(d) / 100 for d in docs]) + (
                state["cuda_offset"] if self.device == "cuda" else 0
            )

        def close(self):
            pass

    class Budget:
        def __init__(self, minutes):
            pass

        def expired(self):
            return state["expired"]

    monkeypatch.setattr(m, "gpu_session", fake_session)
    monkeypatch.setattr(m, "TorchScorer", FakeScorer, raising=False)
    monkeypatch.setattr(m.jobs, "Budget", Budget)
    return m, state, final, policy


def test_complete_query_parity_gate_resumes_gpu_scoring_and_publishes_distinct_matched_runs(
    scoring, tmp_path, monkeypatch
):
    m, state, final, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    proof = json.loads(gate.read_text())
    assert proof["status"] == "complete" and proof["comparison"]["pass"]
    assert proof["comparison"]["n_queries"] == 64
    state["calls"].clear()
    state["stop_after"] = 1
    monkeypatch.setattr(runs, "labels", lambda *_: pytest.fail("labels read by inference"))
    monkeypatch.setattr(runs, "candidates", lambda *_: pytest.fail("eager candidate reader used"))
    kwargs = {"experiment": "original-hybrid-aug", "parity_path": gate, "policy_path": policy}
    assert not m.score("label", 1, **kwargs)
    assert state["calls"] == ["query 0"]
    system = "L7-label-twin-s1-original-hybrid-aug-cuda-fp32"
    assert not runs.run_path("A", "dev", system).exists()
    state["expired"], state["stop_after"] = False, None
    assert m.score("label", 1, **kwargs)
    assert state["calls"].count("query 0") == 2  # one dev cache + one independent test query
    assert len(state["calls"]) == 128
    metadata = []
    for split in ("dev", "test"):
        path = runs.run_path("A", split, system)
        frame = pl.read_parquet(path)
        assert frame.height == 128 and frame["query_id"].n_unique() == 64
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["sha256"] == m.sha256(path)
        assert (
            meta["config"]["training"]
            == json.loads((final.parent / "train_summary.json").read_text())["recipe"]
        )
        assert meta["config"]["backend"] == "torch-cuda-fp32"
        metadata.append(meta)
    assert metadata[0]["config"]["runtime_identity"] == metadata[1]["config"]["runtime_identity"]
    assert metadata[0]["model_ids"] == metadata[1]["model_ids"]
    assert not runs.run_path("A", "dev", "L7-label-twin-s1-original-hybrid-aug").exists()
    old = runs.run_path("A", "dev", system).with_suffix(".json").read_bytes()
    assert m.score("label", 1, **kwargs)
    assert runs.run_path("A", "dev", system).with_suffix(".json").read_bytes() == old


def test_gpu_score_refuses_failed_parity_and_different_existing_run(scoring, tmp_path):
    m, _state, _, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    original = gate.read_bytes()
    proof = json.loads(original)
    proof["records"][0]["cuda_scores"][0] += 1
    gate.write_text(json.dumps(proof))
    kwargs = {"experiment": "original-hybrid-aug", "parity_path": gate, "policy_path": policy}
    with pytest.raises(ValueError, match="parity|numeric"):
        m.score("label", 1, **kwargs)
    gate.write_bytes(original)
    p = runs.run_path("A", "dev", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32")
    p.parent.mkdir(parents=True)
    p.write_bytes(b"unrelated immutable artifact")
    with pytest.raises(ValueError, match="existing|publish|sidecar"):
        m.score("label", 1, **kwargs)
    assert p.read_bytes() == b"unrelated immutable artifact"


def test_model_changed_while_loading_never_commits_query_scores(scoring, tmp_path):
    m, state, final, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    state["during_load"] = lambda: (final / "model.safetensors").write_bytes(b"changed weights")
    state["calls"].clear()
    with pytest.raises(ValueError, match="changed|checksum"):
        m.score("label", 1, experiment="original-hybrid-aug", parity_path=gate, policy_path=policy)
    assert not state["calls"]
    assert not runs.run_path("A", "dev", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32").exists()


@pytest.mark.parametrize(
    "action,outcome",
    [(a, b) for a in ("score", "parity") for b in ("complete", "partial", "error")],
)
def test_cuda_scorers_are_closed_before_gpu_guard_releases_on_every_exit(
    scoring, tmp_path, monkeypatch, action, outcome
):
    m, state, _, policy = scoring
    gate = tmp_path / "parity.json"
    if action == "score":
        assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    original_scorer = m.TorchScorer
    alive, events = set(), []

    class TrackedScorer(original_scorer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.device == "cuda":
                alive.add(id(self))

        def score_pairs(self, queries, docs):
            if outcome == "error":
                raise RuntimeError("injected forward error")
            return super().score_pairs(queries, docs)

        def close(self):
            alive.discard(id(self))
            events.append(f"close-{self.device}")

    @contextmanager
    def guard(_minutes):
        try:
            yield {"device": "cuda:0", "name": "synthetic-no-CUDA", "capability": [0, 0]}
        finally:
            assert not alive, "GPU guard released while a CUDA scorer remained resident"
            events.append("guard-exit")

    monkeypatch.setattr(m, "TorchScorer", TrackedScorer)
    monkeypatch.setattr(m, "gpu_session", guard)
    state["calls"].clear()
    state["stop_after"] = 1 if outcome == "partial" else None
    kwargs = {"experiment": "original-hybrid-aug", "policy_path": policy}
    invoke = (
        (lambda: m.score("label", 1, parity_path=gate, **kwargs))
        if action == "score"
        else (lambda: m.parity("label", 1, out=gate, **kwargs))
    )
    if outcome == "error":
        with pytest.raises(RuntimeError, match="injected forward"):
            invoke()
    else:
        assert invoke() is (outcome == "complete")
    assert events[-1] == "guard-exit"
    if outcome != "error" or action == "score":
        assert "close-cuda" in events


def test_constructor_failure_offloads_allocated_model_and_clears_cuda_cache(tmp_path, monkeypatch):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    m = module()
    events = []

    class Model:
        def to(self, device):
            events.append(f"to-{device}")
            return self

        def cpu(self):
            return self.to("cpu")

        def eval(self):
            return self

    monkeypatch.setattr(
        AutoModelForSequenceClassification, "from_pretrained", lambda *a, **kw: Model()
    )
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad tokenizer")),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty-cache"))
    with pytest.raises(ValueError, match="bad tokenizer"):
        m.TorchScorer(tmp_path, device="cuda")
    assert events.index("to-cuda") < events.index("to-cpu")
    assert "empty-cache" in events


@pytest.mark.parametrize("kwargs", ({"max_minutes": 9}, {"max_minutes": 0}, {"splits": ["train"]}))
def test_invalid_budget_or_train_scoring_refuses_without_cuda(scoring, kwargs):
    m, _, _, policy = scoring
    with pytest.raises(ValueError):
        m.score("label", 1, parity_path=Path("unused"), policy_path=policy, **kwargs)


def test_mixed_query_forward_groups_are_rejected_and_chunks_keep_twenty_pair_bound():
    m = module()
    group = pl.DataFrame(
        {
            "query_id": [4] * 45,
            "product_id": [str(i) for i in range(45)],
            "query": ["red"] * 45,
            "doc": [str(i) for i in range(45)],
        }
    )
    batches = []

    class Scorer:
        def score_pairs(self, queries, docs):
            batches.append(len(queries))
            return np.asarray(docs, dtype=float)

    assert m._score_group(Scorer(), group).tolist() == list(range(45))
    assert batches == [20, 20, 5]
    bad = group.with_columns(pl.Series("query_id", [4] * 44 + [5]))
    with pytest.raises(ValueError, match="one query"):
        m._score_group(Scorer(), bad)


@pytest.mark.parametrize("num_labels", (1, 4))
def test_actual_tiny_cpu_forward_keeps_fp32_cap_and_expected_gain(tmp_path, num_labels):
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    m = module()
    torch.set_num_threads(2)
    source = tmp_path / "tiny"
    source.mkdir()
    (source / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nred\nshoe\nblue\n")
    tokenizer = BertTokenizerFast(vocab=str(source / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(source)
    model = BertForSequenceClassification(
        BertConfig(
            vocab_size=8,
            hidden_size=12,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=3,
            num_labels=num_labels,
            hidden_dropout_prob=0,
            attention_probs_dropout_prob=0,
            id2label=dict(enumerate(["E", "S", "C", "I"])) if num_labels == 4 else {0: "score"},
        )
    )
    model.save_pretrained(source)
    scorer = m.TorchScorer(source, device="cpu")
    queries = ["red " * 80, "red " * 80]
    docs = ["shoe " * 80, "blue"]
    tokens = tokenizer(
        queries, docs, max_length=64, truncation="longest_first", padding=True, return_tensors="pt"
    )
    assert tokens["input_ids"].shape == (2, 64)
    with m.numerical_mode(), torch.inference_mode():
        raw = model.eval()(**tokens).logits.numpy()
    if num_labels == 4:
        p = np.exp(raw.astype(float) - raw.max(axis=1, keepdims=True))
        expected = (p / p.sum(axis=1, keepdims=True)) @ [1, 0.1, 0.01, 0]
    else:
        expected = raw[:, 0]
    np.testing.assert_allclose(scorer.score_pairs(queries, docs), expected, rtol=0, atol=1e-10)
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast"):
        scorer.score_pairs(queries, docs)


def test_parity_missing_query_wrong_order_and_four_class_bulk_are_refused(scoring, tmp_path):
    m, _, final, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    original = gate.read_bytes()
    proof = json.loads(original)
    proof["records"][0]["product_ids"].reverse()
    proof["comparison"] = m.parity_summary(proof["records"])
    gate.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="order|queries"):
        m.score("label", 1, experiment="original-hybrid-aug", parity_path=gate, policy_path=policy)
    proof = json.loads(original)
    proof["records"].pop()
    proof["comparison"] = m.parity_summary(proof["records"])
    gate.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="parity|complete"):
        m.score("label", 1, experiment="original-hybrid-aug", parity_path=gate, policy_path=policy)
    gate.write_bytes(original)
    target = student.model_dir("label", 1, experiment="original-hybrid-class-ce") / "final"
    target.mkdir(parents=True)
    (target / "model.safetensors").write_bytes(b"four-class immutable synthetic weights")
    (target / "config.json").write_text(
        json.dumps({"num_labels": 4, "id2label": dict(enumerate(["E", "S", "C", "I"]))})
    )
    summary = json.loads((final.parent / "train_summary.json").read_text())
    summary["experiment"] = summary["recipe"]["experiment"] = "original-hybrid-class-ce"
    summary["recipe"]["loss"] = "class-ce"
    summary["fingerprint"] = student._digest(summary["recipe"])
    summary["source_final"] = student._source_identity(target)
    (target.parent / "train_summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="score-kind|parity"):
        m.score(
            "label", 1, experiment="original-hybrid-class-ce", parity_path=gate, policy_path=policy
        )


def test_hidden_query_cache_record_refuses_resume(scoring, tmp_path):
    m, state, _, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    state["calls"].clear()
    state["expired"], state["stop_after"] = False, 1
    kwargs = {"experiment": "original-hybrid-aug", "parity_path": gate, "policy_path": policy}
    assert not m.score("label", 1, **kwargs)
    cache = next(
        (config.artifacts_dir() / "student/cuda_scores").glob("*/dev-*/manifest.json")
    ).parent
    (cache / "q999999.json").write_text("{}")
    state["expired"], state["stop_after"] = False, None
    with pytest.raises(ValueError, match="unexpected|hidden"):
        m.score("label", 1, **kwargs)


def test_budget_expiry_inside_large_query_never_commits_a_partial_query(tmp_path):
    m = module()
    group = pl.DataFrame(
        {
            "query_id": [1] * 45,
            "product_id": [str(i) for i in range(45)],
            "query": ["red"] * 45,
            "doc": ["shoe"] * 45,
        }
    )
    calls = []

    class Budget:
        def expired(self):
            return bool(calls)

    class Scorer:
        def score_pairs(self, queries, docs):
            calls.append(len(queries))
            return np.ones(len(queries))

    with pytest.raises(m.IncompleteQuery):
        m.cached_query(
            tmp_path / "q",
            {"identity": "whole-query"},
            group,
            lambda: m._score_group(Scorer(), group, budget=Budget()),
        )
    assert calls == [20]
    assert not (tmp_path / "q.json").exists()


def test_interrupted_run_publication_recovers_only_matching_pending_proof(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    pairs = pl.DataFrame({"query_id": [1, 1], "product_id": ["a", "b"]})
    frame = pairs.with_columns(pl.Series("score", [2.0, 1.0]))
    meta = {
        "system": "synthetic-cuda",
        "protocol": "A",
        "split": "test",
        "config": {"backend": m.BACKEND},
    }
    path = runs.run_path("A", "test", "synthetic-cuda")
    original = m._write

    def interrupt(path, value):
        if Path(path).suffix == ".json":
            raise OSError("simulated process loss before sidecar commit")
        original(path, value)

    monkeypatch.setattr(m, "_write", interrupt)
    with pytest.raises(OSError, match="simulated"):
        m._publish(frame, pairs, "test", "synthetic-cuda", meta, m.Snapshot())
    assert path.is_file() and not path.with_suffix(".json").exists()
    monkeypatch.setattr(m, "_write", original)
    m._publish(frame, pairs, "test", "synthetic-cuda", meta, m.Snapshot())
    assert json.loads(path.with_suffix(".json").read_text())["sha256"] == m.sha256(path)
    with pytest.raises(ValueError, match="existing|provenance"):
        m._publish(frame, pairs, "test", "synthetic-cuda", {**meta, "config": {}}, m.Snapshot())


def test_cli_sets_worker_threadpools_before_numerical_import_and_refuses_oversized_budget(
    tmp_path, monkeypatch, capsys
):
    from esci_search.cli import main

    m = module()
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    for key in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(key, "12")
    monkeypatch.setattr(m, "gpu_session", lambda *_: pytest.fail("invalid budget touched CUDA"))
    result = main(
        [
            "student-gpu-scores",
            "score",
            "--variant",
            "label",
            "--seed",
            "1",
            "--experiment",
            "original-hybrid-aug",
            "--parity",
            "unused.json",
            "--max-minutes",
            "9",
        ]
    )
    assert result == 2 and "refused" in capsys.readouterr().out
    import os

    assert all(
        os.environ[k] == "2"
        for k in (
            "POLARS_MAX_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    )


def test_scoring_policy_pins_original_selection_snapshots_and_rejects_drift(tmp_path):
    m = module()
    selection = tmp_path / "selection.json"
    selection.write_text('{"selection":"prospective"}')
    value = json.loads(
        (Path(config.REPO_ROOT) / "results/student_scoring_prospective_policy.json").read_bytes()
    )
    value["original_policies"] = {str(selection): m.sha256(selection)}
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(value))
    snapshot = m.Snapshot()
    m._policy(policy, snapshot)
    selection.write_text('{"selection":"changed"}')
    with pytest.raises(ValueError, match="changed|checksum|policy"):
        snapshot.check()
    with pytest.raises(ValueError, match="changed|checksum|policy"):
        m._policy(policy, m.Snapshot())


def test_consistently_edited_failed_parity_report_cannot_bypass_real_device_caches(
    scoring, tmp_path
):
    m, state, _, policy = scoring
    state["cuda_offset"] = 1
    gate = tmp_path / "failed-parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    proof = json.loads(gate.read_bytes())
    assert proof["comparison"]["pass"] is False
    for row in proof["records"]:
        row["cuda_scores"] = row["cpu_scores"]
    proof["comparison"] = m.parity_summary(proof["records"])
    assert proof["comparison"]["pass"] is True
    gate.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="parity|cache|proof"):
        m.score("label", 1, experiment="original-hybrid-aug", parity_path=gate, policy_path=policy)
    assert not runs.run_path("A", "dev", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32").exists()


def test_separate_split_invocations_refuse_mismatched_published_provenance(scoring, tmp_path):
    m, _, _, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    kwargs = {"experiment": "original-hybrid-aug", "parity_path": gate, "policy_path": policy}
    assert m.score("label", 1, splits=("dev",), **kwargs)
    system = "L7-label-twin-s1-original-hybrid-aug-cuda-fp32"
    sidecar = runs.run_path("A", "dev", system).with_suffix(".json")
    proof = json.loads(sidecar.read_bytes())
    proof["config"]["parity_sha256"] = "different-evidence"
    sidecar.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="matching|provenance|counterpart"):
        m.score("label", 1, splits=("test",), **kwargs)
    assert not runs.run_path("A", "test", system).exists()


def test_default_split_resume_recovers_counterpart_pending_proof_without_losing_snapshot(
    scoring, tmp_path
):
    m, _, _, policy = scoring
    gate = tmp_path / "parity.json"
    assert m.parity("label", 1, experiment="original-hybrid-aug", out=gate, policy_path=policy)
    kwargs = {"experiment": "original-hybrid-aug", "parity_path": gate, "policy_path": policy}
    assert m.score("label", 1, **kwargs)
    path = runs.run_path("A", "test", "L7-label-twin-s1-original-hybrid-aug-cuda-fp32")
    assert path.resolve().is_relative_to(tmp_path.resolve())
    path.with_suffix(".json").rename(path.with_suffix(".json.pending"))
    assert m.score("label", 1, **kwargs)
    assert path.with_suffix(".json").exists()
