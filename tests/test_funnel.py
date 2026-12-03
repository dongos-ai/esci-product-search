import numpy as np
import polars as pl
import pytest

from esci_search.funnel import expected_top_membership, survival_frames


def test_top_membership_handles_boundary_ties_and_missing_exact():
    teacher = pl.DataFrame(
        {
            "query_id": [1, 1, 1, 2],
            "product_id": ["a", "b", "c", "d"],
            "score": [2.0, 1.0, 1.0, 0.0],
        }
    )
    weights = expected_top_membership(teacher, k=2)
    assert weights["teacher_top_weight"].to_list() == [1.0, 0.5, 0.5, 1.0]
    labels = teacher.select("query_id", "product_id").with_columns(
        pl.Series("esci_label", ["E", "S", "I", "I"])
    )
    population = pl.DataFrame({"query_id": [1, 2], "query_norm": ["one", "two"]})
    stages = {
        "retrieval": teacher.select("query_id", "product_id"),
        "cut": teacher.filter(pl.col("product_id") == "b").select("query_id", "product_id"),
    }
    result = survival_frames(stages, labels, teacher, population)
    cut = result.filter(pl.col("stage") == "cut").sort("query_id")
    assert cut["n_candidates"].to_list() == [1, 0]
    assert cut["exact_survival"][0] == 0 and np.isnan(cut["exact_survival"][1])
    assert cut["teacher_top_survival"].to_list() == [1 / 3, 0.0]


def test_survival_rejects_unknown_queries_duplicate_pairs_and_incomplete_teacher():
    teacher = pl.DataFrame({"query_id": [1], "product_id": ["a"], "score": [1.0]})
    labels = teacher.select("query_id", "product_id").with_columns(pl.lit("E").alias("esci_label"))
    population = pl.DataFrame({"query_id": [1], "query_norm": ["one"]})
    unknown = pl.DataFrame({"query_id": [2], "product_id": ["a"]})
    with pytest.raises(ValueError, match="unknown"):
        survival_frames({"bad": unknown}, labels, teacher, population)
    with pytest.raises(ValueError, match="duplicate"):
        expected_top_membership(pl.concat([teacher, teacher]))
    with pytest.raises(ValueError, match="complete judged"):
        survival_frames(
            {"ok": teacher},
            labels,
            teacher.with_columns(pl.lit("b").alias("product_id")),
            population,
        )


def test_report_runs_with_real_files_and_retains_empty_retrieval(tmp_path, monkeypatch):
    import json

    from esci_search import config, runs
    from esci_search.funnel import report_stages

    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    population = pl.DataFrame(
        {"query_id": [1, 2], "query_norm": ["one", "two"], "query": ["one", "two"]}
    )
    pairs = pl.DataFrame({"query_id": [1, 1, 2], "product_id": ["a", "b", "c"]})
    labels = pairs.with_columns(pl.Series("esci_label", ["E", "I", "E"]))
    monkeypatch.setattr(runs, "candidates", lambda split: pairs.join(population, on="query_id"))
    monkeypatch.setattr(runs, "labels", lambda split: labels)
    runs.write_run(
        pairs.with_columns(pl.Series("score", [1.0, 0.0, 1.0])),
        protocol="A",
        split="dev",
        system="L6-teacher",
    )
    runs.write_run(
        pl.DataFrame({"query_id": [1], "product_id": ["a"], "score": [1.0], "rank": [1]}),
        protocol="B",
        split="dev",
        system="B-demo",
    )
    result = json.loads(report_stages(["retrieval=B-demo:500"], B=1000).read_text())
    row = result["stages"]["retrieval"]
    assert row["n_queries"] == 2 and row["n_empty"] == 1
    assert row["exact_survival"]["mean"] == 0.5
    assert row["teacher_top10_survival"]["mean"] == 0.25
    path = runs.run_path("B", "dev", "B-demo")
    pl.read_parquet(path).with_columns(pl.lit(0).cast(pl.Int32).alias("rank")).write_parquet(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    meta["sha256"] = runs._sha256(path)
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="stage ranks"):
        report_stages(["retrieval=B-demo:500"], B=1000)
