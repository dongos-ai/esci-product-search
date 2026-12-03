"""Label-free runs from the exact per-query serving path, including head-cutoff ties."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from esci_search import config, jobs, runs, serving
from esci_search import serving_runs as writer


def fixture(tmp_path, monkeypatch, n=3):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    prepared = config.prepared_dir()
    prepared.mkdir(parents=True)
    candidates = pl.DataFrame(
        {
            "query_id": list(range(n)),
            "product_id": [f"p{i}" for i in range(n)],
            "query": [f"query {i}" for i in range(n)],
            "query_norm": [f"query {i}" for i in range(n)],
            "source": ["small"] * n,
        }
    )
    candidates.with_columns(
        pl.lit("dev").alias("role"), pl.lit("E").alias("esci_label")
    ).write_parquet(prepared / "us_train_dev.parquet")
    candidates.write_parquet(prepared / "us_test_candidates.parquet")
    monkeypatch.setattr(runs, "labels", lambda *args: pytest.fail("writer opened labels"))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "model.bin").write_bytes(b"checked model fixture")
    assets = {"model.bin": runs._sha256(bundle / "model.bin")}
    settings = {"scorer": "model.bin", "rerank_k": 20, "fuse_k": 200}
    bundle_id = serving.bundle_identity(assets, settings)
    (bundle / "manifest.json").write_text(
        json.dumps(
            {"schema_version": 1, "assets": assets, "settings": settings, "bundle_id": bundle_id}
        ),
        encoding="utf-8",
    )
    calls = []

    class Engine:
        def rank_for_evaluation(self, query):
            calls.append(query)
            qid = int(query.split()[-1])
            count = 0 if qid == 1 else 20 if qid == 0 else 3
            return {
                "bundle_id": bundle_id,
                "ranked": [
                    {"product_id": f"served-{i}", "score": float(20 - i) if i < 9 else 1.0}
                    for i in range(count)
                ],
                "timing_ms": {"lexical": 1.0, "cross_encoder": 2.0, "total": 3.5},
                "fallbacks": [] if qid != 2 else ["fixture fallback"],
                "candidates": 0 if not count else count,
            }

    engine = Engine()
    monkeypatch.setattr(serving, "load_engine", lambda path: engine)
    return bundle, calls


def test_complete_test_run_preserves_full_head_ties_empty_population_and_no_labels(
    tmp_path, monkeypatch
):
    bundle, calls = fixture(tmp_path, monkeypatch)
    assert writer.write_serving_run(bundle=bundle, split="test", system="B-serving")
    path = runs.run_path("B", "test", "B-serving")
    frame = pl.read_parquet(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    assert frame.height == 23 and frame.filter(pl.col("query_id") == 0).height == 20
    assert frame.filter((pl.col("query_id") == 0) & (pl.col("score") == 1.0)).height == 11
    assert calls == ["query 0", "query 1", "query 2"]
    assert meta["query_population"] == 3 and meta["empty_query_ids"] == [1]
    assert meta["query_ids"] == [0, 1, 2] and meta["complete"] is True
    assert meta["timing"]["cpu_affinity_enforced"] is False
    assert "HTTP" in meta["timing"]["scope"] and meta["fallback_queries"] == 1
    assert meta["sha256"] == runs._sha256(path)
    assert meta["config"]["bundle_id"] == serving.verify_bundle(bundle)["bundle_id"]


def test_budget_resume_checked_replay_and_incomplete_output_refusal(tmp_path, monkeypatch):
    bundle, calls = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    real_budget = jobs.Budget

    class StopAfterFirst:
        def __init__(self, minutes):
            pass

        def expired(self):
            return (cache / "queries" / "0.json").exists()

    monkeypatch.setattr(jobs, "Budget", StopAfterFirst)
    assert not writer.write_serving_run(
        bundle=bundle, split="dev", system="B-serving", cache_dir=cache
    )
    assert not runs.run_path("B", "dev", "B-serving").exists()
    monkeypatch.setattr(jobs, "Budget", real_budget)
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    assert calls == ["query 0", "query 1", "query 2"]
    monkeypatch.setattr(
        serving, "load_engine", lambda path: pytest.fail("completed replay loaded engine")
    )
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    runs.run_path("B", "dev", "B-serving").unlink()
    with pytest.raises(ValueError, match="published|output|complete"):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)


@pytest.mark.parametrize("change", ["runtime", "candidate", "bundle"])
def test_cache_refuses_current_source_runtime_input_or_bundle_drift(tmp_path, monkeypatch, change):
    bundle, calls = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    if change == "runtime":
        original = writer.runtime_identity
        monkeypatch.setattr(writer, "runtime_identity", lambda: {**original(), "changed": True})
    elif change == "candidate":
        p = config.prepared_dir() / "us_train_dev.parquet"
        pl.read_parquet(p).with_columns(pl.lit("different").alias("query")).write_parquet(p)
    else:
        (bundle / "model.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity|contract|checksum|input"):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "change", ["checksum", "unknown_qid", "rank", "record", "incomplete_coverage"]
)
def test_cached_query_integrity_and_complete_coverage_are_validated(tmp_path, monkeypatch, change):
    bundle, _ = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    state_path = cache / "progress.json"
    state = json.loads(state_path.read_text())
    frame_path = cache / "queries" / "0.parquet"
    if change == "checksum":
        frame_path.write_bytes(b"corrupt")
    elif change in ("unknown_qid", "rank"):
        f = pl.read_parquet(frame_path)
        f = (
            f.with_columns(pl.lit(99).cast(pl.Int64).alias("query_id"))
            if change == "unknown_qid"
            else f.with_columns(pl.lit(1).cast(pl.Int32).alias("rank"))
        )
        f.write_parquet(frame_path)
        state["queries"]["0"]["parquet_sha256"] = runs._sha256(frame_path)
    elif change == "record":
        (cache / "queries" / "0.json").write_text("{}")
    else:
        del state["queries"]["1"]
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="checksum|query|rank|coverage|record"):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)


def test_uniform_seed_zero_pilot_never_publishes_canonical_run(tmp_path, monkeypatch):
    bundle, calls = fixture(tmp_path, monkeypatch, n=12)
    cache = tmp_path / "pilot"
    assert writer.write_serving_run(
        bundle=bundle, split="dev", system="B-serving-pilot", max_queries=4, cache_dir=cache
    )
    selected = sorted(np.random.default_rng(0).choice(12, 4, replace=False).tolist())
    assert calls == [f"query {i}" for i in selected]
    assert not runs.run_path("B", "dev", "B-serving-pilot").exists()
    meta = json.loads((cache / "pilot-run.json").read_text())
    assert meta["query_ids"] == selected and meta["scope"] == "pilot-only"
    with pytest.raises(ValueError, match="pilot"):
        writer.write_serving_run(
            bundle=bundle, split="test", system="B-serving-pilot", max_queries=4
        )


def test_cli_exposes_exact_serving_run_without_label_or_batch_flags():
    from esci_search.cli import main

    with pytest.raises(SystemExit) as exit_code:
        main(["serving-run", "--help"])
    assert exit_code.value.code == 0


@pytest.mark.parametrize(
    "change", ["nan", "boolean", "duplicate", "bundle", "short_head", "order", "timing"]
)
def test_invalid_serving_response_never_creates_a_completed_run(tmp_path, monkeypatch, change):
    bundle, _ = fixture(tmp_path, monkeypatch)
    engine = serving.load_engine(bundle)
    original = engine.rank_for_evaluation

    def invalid(query):
        response = original(query)
        if change == "nan":
            response["ranked"][0]["score"] = float("nan")
        elif change == "boolean":
            response["ranked"][0]["score"] = True
        elif change == "duplicate":
            response["ranked"][1]["product_id"] = response["ranked"][0]["product_id"]
        elif change == "bundle":
            response["bundle_id"] = "unknown"
        elif change == "short_head":
            response["ranked"].pop()
        elif change == "order":
            response["ranked"][0]["score"] = -1.0
        else:
            response["timing_ms"]["total"] = -1.0
        return response

    engine.rank_for_evaluation = invalid
    with pytest.raises(ValueError):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    assert not runs.run_path("B", "dev", "B-serving").exists()


def test_atomic_publication_interruption_resumes_from_checked_query_records(tmp_path, monkeypatch):
    bundle, calls = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    output = runs.run_path("B", "dev", "B-serving")
    original_write = writer._write

    def stop_sidecar(path, data):
        if path == output.with_suffix(".json"):
            raise OSError("simulated interruption after parquet publication")
        return original_write(path, data)

    monkeypatch.setattr(writer, "_write", stop_sidecar)
    with pytest.raises(OSError, match="interruption"):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    assert output.is_file() and not output.with_suffix(".json").exists()
    monkeypatch.setattr(writer, "_write", original_write)
    monkeypatch.setattr(serving, "load_engine", lambda path: pytest.fail("resume loaded engine"))
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    assert len(calls) == 3 and output.with_suffix(".json").is_file()


def test_source_change_during_actual_scoring_refuses_publication(tmp_path, monkeypatch):
    bundle, _ = fixture(tmp_path, monkeypatch)
    original_identity = writer.runtime_identity
    engine = serving.load_engine(bundle)
    original_call = engine.rank_for_evaluation

    def changed(query):
        response = original_call(query)
        monkeypatch.setattr(
            writer, "runtime_identity", lambda: {**original_identity(), "changed": True}
        )
        return response

    engine.rank_for_evaluation = changed
    with pytest.raises(ValueError, match="changed during"):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    assert not runs.run_path("B", "dev", "B-serving").exists()


def test_existing_unowned_output_refuses_before_loading_or_scoring(tmp_path, monkeypatch):
    bundle, calls = fixture(tmp_path, monkeypatch)
    output = runs.run_path("B", "dev", "B-serving")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"unowned existing artifact")
    with pytest.raises(ValueError, match="existing.*output"):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    assert calls == []


def test_writer_composes_real_search_engine_without_changing_ce_query_docs_or_batch(
    tmp_path, monkeypatch
):
    bundle, _ = fixture(tmp_path, monkeypatch)
    captured = []
    pids = [f"c{i:02d}" for i in range(21)]

    class Lexical:
        product_ids = pl.Series("product_id", pids)

        def token_ids(self, tokens):
            return [] if "1" in tokens else [1]

        def search_ids(self, tokens, k):
            size = 21 if tokens else 0
            return np.arange(size), np.arange(size, 0, -1, dtype=float), 0

    class Scorer:
        def __init__(self):
            self.metadata = {"template": "tbc"}

        def score_pairs(self, queries, docs, batch_size):
            captured.append((list(queries), list(docs), batch_size))
            return np.array([float(20 - i) if i < 9 else 1.0 for i in range(len(docs))])

    products = pl.DataFrame(
        {"product_id": pids, "title": pids, "brand": ["brand"] * 21, "color": ["blue"] * 21}
    )
    engine = serving.SearchEngine(
        Lexical(), products, scorer=Scorer(), bundle_id=serving.verify_bundle(bundle)["bundle_id"]
    )
    ordinary = engine.search("query 0")
    normal_batch = captured[-1]
    monkeypatch.setattr(serving, "load_engine", lambda path: engine)
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    assert captured[1] == normal_batch and captured[1][2] == 20
    frame = (
        pl.read_parquet(runs.run_path("B", "dev", "B-serving"))
        .filter(pl.col("query_id") == 0)
        .sort("rank")
    )
    assert frame.height == 20 and "c20" not in frame["product_id"]
    assert frame["product_id"].head(10).to_list() == [r["product_id"] for r in ordinary["results"]]


def test_query_parquet_hash_and_parse_are_bound_to_identical_bytes(tmp_path, monkeypatch):
    bundle, _ = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    state = json.loads((cache / "progress.json").read_text())
    path = cache / "queries" / "0.parquet"
    original_hash = runs._sha256

    def changed_after_hash(target):
        digest = original_hash(target)
        if Path(target) == path:
            f = pl.read_parquet(path).with_columns(
                pl.when(pl.col("rank") == 1).then(40.0).otherwise(pl.col("score")).alias("score")
            )
            f.write_parquet(path)
        return digest

    monkeypatch.setattr(runs, "_sha256", changed_after_hash)
    f, _ = writer._read_query(
        cache,
        state["queries"]["0"],
        0,
        "query 0",
        "query 0",
        state["identity"],
        serving.verify_bundle(bundle),
    )
    assert f.sort("rank")["score"][0] == 20.0


def test_query_record_parsing_uses_captured_bytes_when_file_is_replaced(tmp_path, monkeypatch):
    bundle, _ = fixture(tmp_path, monkeypatch)
    cache = tmp_path / "cache"
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving", cache_dir=cache)
    state = json.loads((cache / "progress.json").read_text())
    path = cache / "queries" / "0.json"
    original_read = Path.read_bytes

    def replaced(target):
        data = original_read(target)
        if target == path:
            altered = json.loads(data)
            altered["timing_ms"]["total"] = 99.0
            target.write_text(json.dumps(altered))
        return data

    monkeypatch.setattr(Path, "read_bytes", replaced)
    _, record = writer._read_query(
        cache,
        state["queries"]["0"],
        0,
        "query 0",
        "query 0",
        state["identity"],
        serving.verify_bundle(bundle),
    )
    assert record["timing_ms"]["total"] == 3.5


def test_one_writer_per_system_lock_prevents_concurrent_publication(tmp_path, monkeypatch):
    bundle, calls = fixture(tmp_path, monkeypatch)
    with (
        writer._writer_lock(writer._lock_path("dev", "B-serving")),
        pytest.raises(RuntimeError, match="already running"),
    ):
        writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    assert calls == []
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")


def test_all_empty_queries_are_still_a_complete_checked_population(tmp_path, monkeypatch):
    bundle, _ = fixture(tmp_path, monkeypatch)
    engine = serving.load_engine(bundle)
    original = engine.rank_for_evaluation

    def empty(query):
        response = original(query)
        response["ranked"], response["candidates"] = [], 0
        return response

    engine.rank_for_evaluation = empty
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    output = runs.run_path("B", "dev", "B-serving")
    assert pl.read_parquet(output).height == 0
    meta = json.loads(output.with_suffix(".json").read_text())
    assert meta["query_population"] == 3 and meta["empty_query_ids"] == [0, 1, 2]
    assert meta["n_queries"] == 0 and meta["complete"]


def test_no_ce_retains_entire_fused_pool_even_beyond_rerank_k(tmp_path, monkeypatch):
    bundle, _ = fixture(tmp_path, monkeypatch)
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["settings"]["scorer"] = None
    manifest["settings"]["rerank_k"] = 10
    manifest["bundle_id"] = serving.bundle_identity(manifest["assets"], manifest["settings"])
    path.write_text(json.dumps(manifest))
    engine = serving.load_engine(bundle)
    original = engine.rank_for_evaluation

    def no_ce(query):
        response = original(query)
        response["bundle_id"] = manifest["bundle_id"]
        return response

    engine.rank_for_evaluation = no_ce
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
    assert (
        pl.read_parquet(runs.run_path("B", "dev", "B-serving"))
        .filter(pl.col("query_id") == 0)
        .height
        == 20
    )


def test_cli_reports_refused_cache_without_claiming_done(monkeypatch, capsys):
    from types import SimpleNamespace

    from esci_search.commands.serving_runs import _run

    def refused(**kwargs):
        raise ValueError("cache contract changed")

    monkeypatch.setattr(writer, "write_serving_run", refused)
    args = SimpleNamespace(
        bundle=Path("unused"), split="dev", system="B-serving", max_minutes=8, max_queries=None
    )
    assert _run(args) == 2
    output = capsys.readouterr()
    assert "refused" in output.err and "DONE" not in output.out


def test_dev_query_loading_projects_columns_before_materializing_rows(tmp_path, monkeypatch):
    bundle, _ = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(
        runs,
        "candidates",
        lambda *args: pytest.fail("eager dev helper loads label columns before selecting"),
    )
    assert writer.write_serving_run(bundle=bundle, split="dev", system="B-serving")
