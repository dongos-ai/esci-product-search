"""Synthetic prospective-family freeze and one-read contract. Agent-written 2026-10-30."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, confirmatory, runs, sealing


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "access.jsonl"))
    monkeypatch.setattr(config, "prereg_path", lambda: tmp_path / "prereg.yaml")
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    monkeypatch.setattr(sealing, "_check_family_read_allowed", lambda purpose: None)
    monkeypatch.setattr(sealing, "_git", lambda *args: "synthetic-commit")
    queries = pl.DataFrame(
        {
            "query_id": list(range(30)),
            "query_norm": [f"query {i}" for i in range(30)],
            "query": [f"query {i}" for i in range(30)],
        }
    )
    pairs = pl.DataFrame(
        {"query_id": np.repeat(np.arange(30), 2), "product_id": [f"p{i}" for i in range(60)]}
    )
    labels = pairs.with_columns(pl.Series("esci_label", ["E", "I"] * 30))
    monkeypatch.setattr(runs, "candidates", lambda split: pairs.join(queries, on="query_id"))
    monkeypatch.setattr(confirmatory, "query_population", lambda: queries)
    config.sealed_dir().mkdir(parents=True)
    labels.write_parquet(config.sealed_dir() / "us_test_qrels.parquet")
    hashes = {}
    for name, score in (("L1-base", [1.0, 0.0] * 30), ("L7-new", [1.0, 0.0] * 30)):
        frame = pairs.with_columns(pl.Series("score", score))
        path = runs.write_run(frame, protocol="A", split="test", system=name)
        hashes[f"A/{name}"] = runs._sha256(path)
    spec = {
        "schema_version": 1,
        "phase": "frozen",
        "gain_table": "linear_corrected",
        "bootstrap_replicates": 1000,
        "seed": 0,
        "primary_query_ids": list(range(30)),
        "query_population_sha256": confirmatory.population_fingerprint(queries),
        "analysis_code_hashes": confirmatory.analysis_identity(),
        "families": {
            "family1": {
                "alpha": 0.05,
                "run_hashes": hashes,
                "comparisons": [
                    {
                        "id": "F1.1",
                        "a": "A/L7-new",
                        "b": "A/L1-base",
                        "metric": "ndcg",
                        "test": "tost",
                        "margin": 0.05,
                        "higher_is_better": True,
                    }
                ],
            }
        },
    }
    config.prereg_path().write_text(json.dumps(spec), encoding="utf-8")
    return spec


def test_family_opens_once_and_resumes_only_from_checked_quarantine(frozen):
    first = confirmatory.evaluate_family("family1")
    assert first["comparisons"][0]["reject_holm"]
    assert first["n_primary_queries"] == 30
    assert len(sealing.ledger_entries()) == 1
    second = confirmatory.evaluate_family("family1")
    assert second["comparisons"] == first["comparisons"]
    assert len(sealing.ledger_entries()) == 1


def test_modified_run_and_unfrozen_registration_refused_before_read(frozen):
    path = runs.run_path("A", "test", "L7-new")
    pl.read_parquet(path).with_columns(score=pl.lit(99.0)).write_parquet(path)
    with pytest.raises(ValueError, match="hash"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []
    frozen["phase"] = "draft"
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen"):
        confirmatory.load_registration()


def test_comparison_direction_and_holm_are_predeclared():
    from esci_search import stats

    qids = np.arange(50)
    frames = {
        "A/a": pl.DataFrame({"query_id": qids, "ndcg": np.linspace(0.6, 0.9, 50)}),
        "A/b": pl.DataFrame({"query_id": qids, "ndcg": np.linspace(0.5, 0.8, 50)}),
    }
    comp = [
        {
            "id": "one",
            "a": "A/a",
            "b": "A/b",
            "metric": "ndcg",
            "test": "superiority",
            "margin": 0.0,
            "higher_is_better": True,
        },
        {
            "id": "two",
            "a": "A/a",
            "b": "A/b",
            "metric": "ndcg",
            "test": "superiority",
            "margin": 0.0,
            "higher_is_better": False,
        },
    ]
    rows = confirmatory.compare_frames(frames, comp, qids.astype(str), B=1000, alpha=0.05)
    assert rows[0]["reject_holm"] and not rows[1]["reject_holm"]
    assert np.allclose([r["p_holm"] for r in rows], stats.holm([r["p_value"] for r in rows]))


def test_unknown_metric_is_refused_before_any_test_access(frozen):
    frozen["families"]["family1"]["comparisons"][0]["metric"] = "undefined"
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="metric"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_quarantine_tampering_is_refused_without_rereading_labels(frozen):
    confirmatory.evaluate_family("family1")
    cache = config.sealed_dir() / "family_metrics" / "family1"
    path = next(cache.glob("*.parquet"))
    pl.read_parquet(path).with_columns(ndcg=pl.lit(0.123)).write_parquet(path)
    with pytest.raises(ValueError, match="hash"):
        confirmatory.evaluate_family("family1")
    assert len(sealing.ledger_entries()) == 1


def test_unresolvable_simultaneous_ci_refused_before_read(frozen):
    first = frozen["families"]["family1"]["comparisons"][0]
    frozen["families"]["family1"]["comparisons"] = [{**first, "id": f"F{i}"} for i in range(30)]
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="replicates"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_quarantine_registration_identity_must_match_actual_ledger(frozen):
    confirmatory.evaluate_family("family1")
    path = config.sealed_dir() / "family_metrics" / "family1" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["registration_sha256"] = "wrong-provenance"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        confirmatory.evaluate_family("family1")
    assert len(sealing.ledger_entries()) == 1


def test_unknown_catalog_query_ids_refused_before_read(frozen):
    frame = pl.DataFrame({"query_id": [999999], "product_id": ["x"], "score": [1.0], "rank": [1]})
    path = runs.write_run(frame, protocol="B", split="test", system="B-unknown")
    frozen["families"]["family1"] = {
        "alpha": 0.05,
        "run_hashes": {"B/B-unknown": runs._sha256(path)},
        "comparisons": [
            {
                "id": "B1",
                "a": "B/B-unknown",
                "b": "B/B-unknown",
                "metric": "dcg@10_lower",
                "test": "two_sided",
                "margin": 0.0,
                "higher_is_better": True,
            }
        ],
    }
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="query"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_population_drift_and_single_cluster_refused_before_read(frozen, monkeypatch):
    population = confirmatory.query_population().with_columns(
        pl.lit("one cluster").alias("query_norm")
    )
    monkeypatch.setattr(confirmatory, "query_population", lambda: population)
    with pytest.raises(ValueError, match="fingerprint"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []
    frozen["query_population_sha256"] = confirmatory.population_fingerprint(population)
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="clusters"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_family_lock_prevents_concurrent_label_reads(frozen, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entered, release = Event(), Event()
    original = sealing.open_test_qrels

    def slow_read(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(sealing, "open_test_qrels", slow_read)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(confirmatory.evaluate_family, "family1")
        assert entered.wait(10)
        try:
            with pytest.raises(RuntimeError, match="already running"):
                confirmatory.evaluate_family("family1")
        finally:
            release.set()
        future.result(timeout=10)
    assert len(sealing.ledger_entries()) == 1


def test_registration_replaced_after_parse_does_not_consume_read(frozen, monkeypatch):
    original = confirmatory._sources

    def replace_after_parse(*args, **kwargs):
        frames = original(*args, **kwargs)
        changed = {**frozen, "replacement_note": "new bytes after original parse"}
        config.prereg_path().write_text(json.dumps(changed), encoding="utf-8")
        return frames

    monkeypatch.setattr(confirmatory, "_sources", replace_after_parse)
    with pytest.raises(ValueError, match="registration changed"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_run_replaced_after_byte_parse_does_not_consume_read(frozen, monkeypatch):
    original = confirmatory._sources

    def replace_after_parse(*args, **kwargs):
        frames = original(*args, **kwargs)
        path = runs.run_path("A", "test", "L7-new")
        pl.read_parquet(path).with_columns(score=pl.lit(3.0)).write_parquet(path)
        return frames

    monkeypatch.setattr(confirmatory, "_sources", replace_after_parse)
    with pytest.raises(ValueError, match="run files changed"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_frozen_secondary_queries_use_separate_holm_family(frozen):
    family = frozen["families"]["family1"]
    family["secondary_slices"] = {
        "alpha": 0.05,
        "comparisons": [
            {
                "id": f"S{i}",
                "a": "A/L7-new",
                "b": "A/L1-base",
                "metric": "ndcg",
                "test": "noninferiority",
                "margin": 0.05,
                "higher_is_better": True,
                "query_ids": list(range(5 * i, 5 * i + 10)),
            }
            for i in range(4)
        ],
    }
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    report = confirmatory.evaluate_family("family1")
    assert len(report["secondary_slice_comparisons"]) == 4
    assert all(
        row["n"] == 10 and row["reject_holm"] for row in report["secondary_slice_comparisons"]
    )
    assert len(sealing.ledger_entries()) == 1
    assert len(report["comparisons"]) == 1


def test_unknown_secondary_query_refused_before_test_read(frozen):
    frozen["families"]["family1"]["secondary_slices"] = {
        "alpha": 0.05,
        "comparisons": [
            {
                "id": "S1",
                "a": "A/L7-new",
                "b": "A/L1-base",
                "metric": "ndcg",
                "test": "two_sided",
                "margin": 0.0,
                "higher_is_better": True,
                "query_ids": [1, 99999],
            }
        ],
    }
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="secondary.*quer"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_other_joint_family_is_preflighted_before_first_read(frozen):
    import copy

    second = copy.deepcopy(frozen["families"]["family1"])
    second["comparisons"][0]["id"] = "F2.1"
    second["run_hashes"]["A/L7-new"] = "wrong-hash"
    frozen["families"]["family2"] = second
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_primary_comparison_cannot_narrow_population_after_freeze(frozen):
    frozen["families"]["family1"]["comparisons"][0]["query_ids"] = [1, 999999]
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="primary.*population"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_auxiliary_mutation_after_preflight_refused_before_read(frozen, tmp_path, monkeypatch):
    from esci_search import text

    path = tmp_path / "catalog.parquet"
    path.write_bytes(b"original")
    monkeypatch.setattr(text, "products_clean_path", lambda: path)
    frozen["auxiliary_input_hashes"] = {"catalog_clean": runs._sha256(path)}
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    original = confirmatory._sources

    def mutate(*args, **kwargs):
        checked = original(*args, **kwargs)
        path.write_bytes(b"changed")
        return checked

    monkeypatch.setattr(confirmatory, "_sources", mutate)
    with pytest.raises(ValueError, match="auxiliary inputs changed"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_gain_sensitivity_is_computed_inside_first_read_and_cached(frozen):
    frozen["descriptive_gain_tables"] = list(confirmatory.reporting.TABLES)
    path = config.sealed_dir() / "us_test_qrels.parquet"
    labels = pl.read_parquet(path).with_columns(pl.Series("esci_label", ["E", "S"] * 30))
    labels.write_parquet(path)
    run_path = runs.run_path("A", "test", "L7-new")
    updated = pl.read_parquet(run_path).with_columns(pl.Series("score", [0.0, 1.0] * 30))
    runs.write_run(updated, protocol="A", split="test", system="L7-new")
    frozen["families"]["family1"]["run_hashes"]["A/L7-new"] = runs._sha256(run_path)
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    report = confirmatory.evaluate_family("family1")
    values = report["gain_sensitivity_primary"]["A/L7-new"]
    assert set(values) == set(confirmatory.reporting.TABLES)
    assert values["linear_corrected"]["ndcg"] != values["linear_swapped"]["ndcg"]
    assert (
        confirmatory.evaluate_family("family1")["gain_sensitivity_primary"]
        == report["gain_sensitivity_primary"]
    )
    assert len(sealing.ledger_entries()) == 1


def test_unknown_gain_table_refused_before_any_read(frozen):
    frozen["descriptive_gain_tables"] = ["made_up"]
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="gain table"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_retained_gain_handles_unidentified_and_deterministic_denominators(frozen):
    frozen["families"]["family1"]["retained_gain"] = {
        "student": "A/L7-new",
        "teacher": "A/L1-base",
        "baseline": "A/L1-base",
        "metric": "ndcg",
    }
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    report = confirmatory.evaluate_family("family1")
    assert report["retained_gain"]["ratio"] is None
    assert "teacher" in report["retained_gain"]["reason"]
    ids = list(range(30))
    base = np.full(30, 0.5)
    frames = {
        name: pl.DataFrame({"query_id": ids, "ndcg": base + delta})
        for name, delta in (("base", 0.0), ("teacher", 0.125), ("student", 0.1))
    }
    result = confirmatory.retained_gain_summary(
        frames,
        {"student": "student", "teacher": "teacher", "baseline": "base", "metric": "ndcg"},
        np.arange(30),
        B=1000,
    )
    assert result["ratio"] == pytest.approx(0.8)
    assert result["den_z"] is None
    json.dumps(result, allow_nan=False)


def test_invalid_retained_gain_source_refused_before_read(frozen):
    frozen["families"]["family1"]["retained_gain"] = {
        "student": "A/L7-new",
        "teacher": "A/missing",
        "baseline": "A/L1-base",
        "metric": "ndcg",
    }
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="retained.gain"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []


def test_catalog_primary_cluster_credit_and_plain_sensitivity_share_one_read(frozen):
    qrels_path = config.sealed_dir() / "us_test_qrels.parquet"
    qrels = pl.read_parquet(qrels_path).with_columns(pl.Series("esci_label", ["E", "S"] * 30))
    qrels.write_parquet(qrels_path)
    mapping = pl.DataFrame(
        {
            "product_id": qrels["product_id"],
            "cluster_id": [f"g{i // 2}" for i in range(60)],
            "cluster_size": [2] * 60,
        }
    )
    cluster_path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    cluster_path.parent.mkdir(parents=True)
    mapping.write_parquet(cluster_path)
    hashes = {}
    for name, scores, ranks in (
        ("B-base", [2.0, 1.0] * 30, [1, 2] * 30),
        ("B-new", [1.0, 2.0] * 30, [2, 1] * 30),
    ):
        path = runs.write_run(
            qrels.select("query_id", "product_id").with_columns(
                pl.Series("score", scores), pl.Series("rank", ranks)
            ),
            protocol="B",
            split="test",
            system=name,
        )
        hashes["B/" + name] = runs._sha256(path)
    frozen["families"]["family1"] = {
        "alpha": 0.05,
        "run_hashes": hashes,
        "comparisons": [
            {
                "id": "B1",
                "a": "B/B-new",
                "b": "B/B-base",
                "metric": "dcg@10_lower",
                "test": "two_sided",
                "higher_is_better": True,
                "margin": 0.0,
            }
        ],
    }
    frozen.update(
        catalog_cluster_credit=True,
        descriptive_plain_protocol_b=True,
        auxiliary_input_hashes={"catalog_clusters": runs._sha256(cluster_path)},
    )
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    report = confirmatory.evaluate_family("family1")
    assert report["aggregates_primary"]["B/B-new"]["dcg@10_lower"] == pytest.approx(1.0)
    assert report["catalog_plain_sensitivity_primary"]["B/B-new"]["dcg@10_lower"] < 1
    assert report["catalog_cluster_label_conflicts"]["n_conflicting_query_clusters"] == 30
    assert (
        confirmatory.evaluate_family("family1")["catalog_plain_sensitivity_primary"]
        == report["catalog_plain_sensitivity_primary"]
    )
    assert len(sealing.ledger_entries()) == 1


def test_negation_outcome_is_computed_inside_one_read_and_quarantined(
    frozen, tmp_path, monkeypatch
):
    from esci_search import text

    catalog = tmp_path / "catalog.parquet"
    catalog.write_bytes(b"catalog-snapshot")
    candidates = config.prepared_dir() / "us_test_candidates.parquet"
    candidates.parent.mkdir(parents=True)
    candidates.write_bytes(b"candidate-snapshot")
    monkeypatch.setattr(text, "products_clean_path", lambda: catalog)
    frozen["auxiliary_input_hashes"] = {
        "catalog_clean": runs._sha256(catalog),
        "test_candidates": runs._sha256(candidates),
    }
    frozen["families"]["family1"]["secondary_slices"] = {
        "alpha": 0.05,
        "comparisons": [
            {
                "id": "S4",
                "a": "A/L7-new",
                "b": "A/L1-base",
                "metric": "violation@1",
                "test": "two_sided",
                "margin": 0.0,
                "higher_is_better": False,
                "query_ids": list(range(10)),
            }
        ],
    }
    calls = []

    def flags(frame, split, template, k):
        assert len(sealing.ledger_entries()) == 1
        assert (split, template, k) == ("test", "tbc", 1)
        calls.append(True)
        return pl.DataFrame({"query_id": list(range(10)), "flagged@1": [0.0] * 10})

    monkeypatch.setattr(text, "_violation_flags", flags)
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    first = confirmatory.evaluate_family("family1")
    assert first["secondary_slice_comparisons"][0]["n"] == 10 and len(calls) == 2
    second = confirmatory.evaluate_family("family1")
    assert first["secondary_slice_comparisons"] == second["secondary_slice_comparisons"]
    assert len(calls) == 2 and len(sealing.ledger_entries()) == 1


def test_catalog_corroborating_bound_cannot_hide_opposite_ordering():
    frames = {
        "B/new": pl.DataFrame(
            {"query_id": list(range(30)), "dcg@10_lower": [1.0] * 30, "dcg@10_upper": [2.0] * 30}
        ),
        "B/base": pl.DataFrame(
            {"query_id": list(range(30)), "dcg@10_lower": [0.5] * 30, "dcg@10_upper": [3.0] * 30}
        ),
    }
    request = {
        "id": "B1",
        "a": "B/new",
        "b": "B/base",
        "metric": "dcg@10_lower",
        "test": "two_sided",
        "higher_is_better": True,
        "margin": 0.0,
        "corroborating_metrics": ["dcg@10_upper"],
    }
    row = confirmatory.compare_frames(frames, [request], np.arange(30), B=1000, alpha=0.05)[0]
    assert row["reject_holm"]
    upper = row["corroborating_results"]["dcg@10_upper"]
    assert upper["diff"] == -1.0
    assert not upper["direction_agrees_with_primary"]
    assert upper["scope"].startswith("descriptive")


def test_invalid_corroborating_metric_refused_before_read(frozen):
    frozen["families"]["family1"]["comparisons"][0]["corroborating_metrics"] = ["not-a-metric"]
    config.prereg_path().write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(ValueError, match="corroborating"):
        confirmatory.evaluate_family("family1")
    assert sealing.ledger_entries() == []
