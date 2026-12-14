"""Tests for the reporting layer and its three commands. Agent-written (2026-10-28).

- Naming and seeds: the system-name grammar, seed groups, the median-dev seed rule, references,
  dev-configuration counts and the mixed-recipe check.
- Ladder math on synthetic runs: every number equals the evaluator's mean or a direct difference,
  Exact-P@4 exclusions are counted, the gain-table gap is corrected minus swapped, slices are the
  masks' sizes, and a run stopped by the time budget resumes from the cache to the same numbers.
- Power formulas: current Holm multipliers (2.80 / 3.08 / 3.58), historical explicit m=3,
  the MDD and margin formulas, the
  proxy-pair fallbacks, the comparison rows and the generated prereg block.
- Anchor read: the real sealing path on a fake sealed table and a fake ledger. It refuses
  purposes that are not run-file anchors and systems an anchor does not cover (no ledger line),
  logs exactly one ledger line per read, refuses a silent re-read, and writes only aggregates.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl
import pytest

from esci_search import config, stats
from esci_search import evaluator as ev
from esci_search import reporting as rp
from esci_search.commands import anchor_read, ladder, power

LIST_20 = ["E"] * 9 + ["S"] * 7 + ["C"] + ["I"] * 3
QREL_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "esci_label": pl.String}
GAIN = ev.GAINS["linear_corrected"]


# ------------------------------------------------------------------------------------- helpers


def make_qrels(n_queries: int = 60, seed: int = 0, start: int = 1000, no_exact: int = 3):
    """Random judged lists; the first `no_exact` queries have no judged Exact."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_queries):
        qid = start + i
        n = int(rng.integers(6, 14))
        probs = [0.0, 0.6, 0.1, 0.3] if i < no_exact else [0.45, 0.33, 0.05, 0.17]
        labels = rng.choice(["E", "S", "C", "I"], size=n, p=probs)
        if i >= no_exact and "E" not in labels:
            labels[0] = "E"
        rows += [(qid, f"p{qid}_{j}", str(lab)) for j, lab in enumerate(labels)]
    return pl.DataFrame(rows, schema=QREL_SCHEMA, orient="row")


def make_run(qrels, quality: float, seed: int):
    rng = np.random.default_rng(seed)
    g = qrels["esci_label"].replace_strict(GAIN, return_dtype=pl.Float64).to_numpy()
    return qrels.select("query_id", "product_id").with_columns(
        score=pl.Series(quality * g + rng.normal(0.0, 1.0, size=g.size))
    )


def make_ctx(qrels):
    qids = np.sort(qrels["query_id"].unique().to_numpy())
    n = qids.size
    sources = np.array(["other", "negations", "parse_pattern", "behavioral"])[np.arange(n) % 4]
    negation = sources == "negations"
    number_unit = np.arange(n) % 5 == 0
    long = np.arange(n) % 7 == 0
    slices = pl.DataFrame(
        {
            "query_id": qids,
            "source": sources,
            "negation": negation,
            "number_unit": number_unit,
            "long": long,
            "hard": negation | number_unit | long,
            "negation_checkable": negation,
            "checkable_terms": [["nuts"] if x else [] for x in negation],
        }
    )
    return rp.SplitContext(
        split="dev",
        qrels=qrels,
        query_ids=qids,
        clusters=np.array([f"c{q // 2}" for q in qids]),  # pairs of queries share a cluster
        slices=slices,
        labels_sha="a" * 64,
        slices_sha="b" * 64,
        n_judgments=qrels.height,
    )


def record(name, rung, run, qrels, sidecar=None, synthetic=False):
    return rp.SystemRecord(
        name=name,
        rung=rung,
        sha256=f"sha-{name}",
        sidecar=sidecar or {"description": f"synthetic {rung}"},
        run=run,
        frames=rp.evaluate_tables(run, qrels),
        synthetic=synthetic,
    )


def synthetic_systems(qrels):
    tied = qrels.select("query_id", "product_id", pl.lit(0.0).alias("score"))
    systems = {rp.L0_SYSTEM: record(rp.L0_SYSTEM, "L0", tied, qrels, synthetic=True)}
    specs = [
        ("L1-bm25-tuned", "L1", 1.0, 11, {"n_dev_configs": 48}),
        ("L2-minilm-l12-zs", "L2", 1.5, 12, {"description": "Zero-shot bi-encoder"}),
        ("L3-msmarco-minilm-l6", "L3", 2.0, 13, {"description": "zero-shot cross-encoder"}),
        ("L3-msmarco-minilm-l12", "L3", 2.5, 14, {"description": "zero-shot cross-encoder"}),
    ]
    for name, rung, quality, seed, sidecar in specs:
        systems[name] = record(name, rung, make_run(qrels, quality, seed), qrels, sidecar)
    recipe = {"description": "README recipe, no holdout", "config": {"recipe": {"lr": 7e-6}}}
    for s, quality in ((1, 3.0), (2, 3.2), (3, 2.9)):
        name = f"L4-readme-s{s}"
        systems[name] = record(name, "L4", make_run(qrels, quality, 20 + s), qrels, recipe)
    return systems


class Budget:
    """A time budget that expires after `calls` checks (None: never)."""

    def __init__(self, calls=None):
        self.calls = calls

    def expired(self) -> bool:
        if self.calls is None:
            return False
        self.calls -= 1
        return self.calls < 0


def numbers(obj):
    """Every number in a nested structure, in order, for exact equality checks."""
    if isinstance(obj, dict):
        return [x for k in sorted(obj) for x in numbers(obj[k])]
    if isinstance(obj, list):
        return [x for v in obj for x in numbers(v)]
    return [obj] if isinstance(obj, (int, float)) and not isinstance(obj, bool) else []


# ------------------------------------------------------------------------------ naming, seeds


def test_parse_system_follows_the_naming_grammar():
    p = rp.parse_system("L4-readme-h400-s2")
    assert (p.rung, p.base, p.seed, p.variant, p.group) == (
        "L4", "L4-readme-h400", 2, "", "L4-readme-h400-s*"
    )
    q = rp.parse_system("L7-distilled-s1-int8")
    assert (q.base, q.seed, q.variant, q.group) == ("L7-distilled", 1, "-int8", "L7-distilled-s*-int8")
    for name in ("L2-bge-small-zs", "L1-bm25-tuned", "L3-msmarco-minilm-l6", "L6-teacher"):
        assert rp.parse_system(name).seed is None
    assert rp.parse_system("L4-readme-full-s3", rung="L4-anchor").rung == "L4-anchor"


def test_seed_groups_need_two_seeds_and_keep_variants_apart():
    names = ["L4-readme-s1", "L4-readme-s2", "L4-readme-s3", "L7-distilled-s1",
             "L7-distilled-s1-int8", "L7-distilled-s2-int8", "L2-bge-small-zs"]
    groups = rp.seed_groups(names)
    assert groups == {
        "L4-readme-s*": {1: "L4-readme-s1", 2: "L4-readme-s2", 3: "L4-readme-s3"},
        "L7-distilled-s*-int8": {1: "L7-distilled-s1-int8", 2: "L7-distilled-s2-int8"},
    }


def test_median_seed_rule():
    assert rp.median_seed({1: 0.851410, 2: 0.851594, 3: 0.851404}) == 1  # lab-l4 numbers
    assert rp.median_seed({1: 0.3, 2: 0.1, 3: 0.2}) == 3
    assert rp.median_seed({1: 0.5, 2: 0.5, 3: 0.5}) == 2  # exact ties: ordered by seed
    assert rp.median_seed({1: 0.2, 2: 0.1}) == 2  # even: the lower middle value
    assert rp.median_seed({4: 0.4, 1: 0.1, 3: 0.3, 2: 0.2}) == 2
    with pytest.raises(ValueError):
        rp.median_seed({1: float("nan"), 2: 0.1, 3: 0.2})


def test_references_and_representatives():
    values = {"L0-random": 0.74, "L1-bm25-tuned": 0.79, "L3-a": 0.84, "L3-b": 0.83,
              "L4-readme-s1": 0.851, "L4-readme-s2": 0.853, "L4-readme-s3": 0.850,
              "L4-readme-h400-s1": 0.860, "L4-readme-h400-s2": 0.861}
    rungs = {n: rp.parse_system(n).rung for n in values}
    refs = rp.references(values, rungs)
    assert refs == {"L0": "L0-random", "L1": "L1-bm25-tuned", "best_L3": "L3-a",
                    "L4": "L4-readme-s1"}
    reps = rp.representatives(values, rungs)
    assert reps["L4"] == "L4-readme-s1"  # the comparator, though h400 scores higher
    assert reps["L3"] == "L3-a"
    del values["L1-bm25-tuned"], values["L3-a"], values["L3-b"]
    refs = rp.references(values, {n: rungs[n] for n in values})
    assert refs["L1"] is None and refs["best_L3"] is None


def test_dev_configs_reads_the_sidecar_or_the_protocol():
    assert rp.dev_configs("L1-bm25-tuned", "L1", {"n_dev_configs": 48}) == {
        "n": 48, "source": "sidecar n_dev_configs"}
    grid = {"config": {"grid": {"k1": [0.9, 1.2, 1.5], "b": [0.5, 0.75], "w": [1, 2]}}}
    assert rp.dev_configs("L1-bm25-tuned", "L1", grid)["n"] == 12
    assert rp.dev_configs("L2-bge-small-zs", "L2", {})["n"] == 1
    assert rp.dev_configs("L4-readme-s1", "L4", {"config": {"recipe": {}}})["n"] == 1
    assert rp.dev_configs("L6-teacher", "L6", {})["n"] is None


def test_recipe_issues_flags_mixed_seed_groups():
    same = {s: {"description": f"README recipe, seed {s}", "config": {"data": {"q": 16820}}}
            for s in (1, 2, 3)}
    assert rp.recipe_issues(same) == []
    mixed = {**same, 3: {"description": "README recipe minus the 400-query holdout",
                         "config": {"data": {"q": 16484}}}}
    issues = rp.recipe_issues(mixed)
    assert len(issues) == 2 and "descriptions differ" in issues[0]


# --------------------------------------------------------------------------------- ladder math


def test_summarize_and_paired_match_direct_computation():
    rng = np.random.default_rng(3)
    a, b = rng.random(200), rng.random(200)
    a[:5] = np.nan
    cl = np.array([f"c{i // 2}" for i in range(200)])
    s = rp.summarize(a, cl, B=999)
    assert s["n"] == 195 and s["n_excluded"] == 5
    assert s["mean"] == pytest.approx(np.nanmean(a), abs=1e-15)
    assert s["ci_low"] < s["mean"] < s["ci_high"]
    p = rp.paired(a, b, cl, B=999)
    keep = ~np.isnan(a)
    assert p["diff"] == pytest.approx(a[keep].mean() - b[keep].mean(), abs=1e-15)
    assert p["n"] == 195 and p["n_clusters"] == 98  # rows 0-4 drop clusters c0 and c1 whole
    assert p["sd_d"] == pytest.approx(stats.effective_sd(a[keep] - b[keep], cl[keep]), rel=1e-12)
    one = rp.summarize(np.ones(4), np.array(["c"] * 4))  # one cluster: mean, no CI
    assert one["mean"] == 1.0 and one["ci_low"] is None


def test_aggregate_tables_reproduces_the_pinned_closed_form():
    # An all-tied run of the 9E/7S/1C/3I list is closed-form random (test_evaluator_spec.py).
    rows = [(q, f"p{j}", lab) for q in (1, 2) for j, lab in enumerate(LIST_20)]
    qrels = pl.DataFrame(rows, schema=QREL_SCHEMA, orient="row")
    tied = qrels.select("query_id", "product_id", pl.lit(0.0).alias("score"))
    agg = rp.aggregate_tables(rp.evaluate_tables(tied, qrels))
    pinned = {"linear_corrected": (0.769477, 0.514988), "linear_swapped": (0.750441, 0.486348),
              "exp_corrected": (0.762676, 0.505309), "exp_swapped": (0.748762, 0.484643)}
    for table, (full, at_10) in pinned.items():
        assert agg["ndcg"][table] == pytest.approx(full, abs=1e-6)
        assert agg["ndcg@10"][table] == pytest.approx(at_10, abs=1e-6)
    assert agg["gap_linear"] == pytest.approx(0.769477 - 0.750441, abs=2e-6)
    assert agg["n_queries"] == 2


def test_ladder_numbers_equal_the_evaluator_and_direct_differences(tmp_path):
    qrels = make_qrels()
    ctx = make_ctx(qrels)
    systems = synthetic_systems(qrels)
    cache = rp.ResultCache(tmp_path / "cache.json")
    report = ladder.build_report(ctx, systems, [], cache, Budget(), B=199, negation=False)

    l4 = {s: ev.aggregate(systems[f"L4-readme-s{s}"].frames["linear_corrected"])["ndcg"]
          for s in (1, 2, 3)}
    median = f"L4-readme-s{rp.median_seed(l4)}"
    assert report["references"] == {"L0": "L0-random", "L1": "L1-bm25-tuned",
                                    "best_L3": "L3-msmarco-minilm-l12", "L4": median}
    for name, rec in systems.items():
        agg = ev.aggregate(rec.frames["linear_corrected"])
        got = report["systems"][name]["metrics"]
        for metric in rp.HEADLINE:
            assert got[metric]["mean"] == pytest.approx(agg[metric], abs=1e-12)
        assert got["exact_p@4"]["n_excluded"] == 3 == agg["excluded"]["exact_p@4"]
        tables = report["systems"][name]["gain_tables"]
        lc, ls = (ev.aggregate(rec.frames[t])["ndcg"] for t in ("linear_corrected", "linear_swapped"))
        assert tables["gap_linear"]["diff"] == pytest.approx(lc - ls, abs=1e-12)
    # Paired differences are system minus reference, on the same queries.
    for label, ref in report["references"].items():
        for name, by_metric in report["paired"][label].items():
            for metric in rp.HEADLINE:
                want = report["systems"][name]["metrics"][metric]["mean"] - (
                    report["systems"][ref]["metrics"][metric]["mean"])
                assert by_metric[metric]["diff"] == pytest.approx(want, abs=1e-12)
    group = report["seed_groups"]["L4-readme-s*"]
    values = {int(k): v for k, v in group["metrics"]["ndcg"]["values"].items()}
    assert group["median_dev_seed"]["seed"] == rp.median_seed(values)
    assert group["recipe_consistent"] is True
    s = stats.seed_summary(list(values.values()))
    assert group["metrics"]["ndcg"]["sd"] == pytest.approx(s.sd, abs=1e-15)
    sizes = report["slices"]["sizes"]
    assert sizes["negation"] == int(ctx.slices["negation"].sum())
    assert sizes["source:negations"] == sizes["negation"]
    assert sizes["hard"] + sizes["not_hard"] == ctx.query_ids.size
    key = report["key_systems"]
    assert {"L0-random", "L1-bm25-tuned", "L3-msmarco-minilm-l12", median} <= set(key)
    assert set(report["slices"]["paired_vs_L1"]) == set(key) - {"L1-bm25-tuned"}
    assert report["systems"]["L1-bm25-tuned"]["dev_configs"]["n"] == 48
    json.dumps(rp.jsonable(report), allow_nan=False)  # strict JSON
    md = ladder.render_markdown(rp.jsonable(report))
    assert "## Ablation 10" in md and median in md


def test_ladder_stops_on_budget_and_resumes_to_the_same_numbers(tmp_path):
    qrels = make_qrels(n_queries=40, seed=5)
    ctx = make_ctx(qrels)
    systems = synthetic_systems(qrels)
    whole = ladder.build_report(ctx, systems, [], rp.ResultCache(tmp_path / "a.json"), Budget(),
                                B=199, negation=False)
    path = tmp_path / "b.json"
    cache = rp.ResultCache(path)
    with pytest.raises(ladder._Stop):
        ladder.build_report(ctx, systems, [], cache, Budget(calls=7), B=199, negation=False)
    cache.flush()
    assert 0 < len(json.loads(path.read_text(encoding="utf-8"))) < 100
    rounds = 0
    while True:  # each call adds at most a few results, as a --max-minutes loop would
        rounds += 1
        cache = rp.ResultCache(path)
        try:
            resumed = ladder.build_report(ctx, systems, [], cache, Budget(calls=25), B=199,
                                          negation=False)
            cache.flush()  # as _ladder does after a complete build
            break
        except ladder._Stop:
            cache.flush()
    assert rounds > 1
    strip = lambda r: {k: v for k, v in r.items() if k not in ("generated_utc", "cache")}
    assert numbers(strip(rp.jsonable(resumed))) == numbers(strip(rp.jsonable(whole)))
    # Everything cached: an already-expired budget still completes.
    again = ladder.build_report(ctx, systems, [], rp.ResultCache(path), Budget(calls=0), B=199,
                                negation=False)
    assert again["cache"]["new_results"] == 0


def test_ladder_flags_a_seed_group_that_mixes_recipes(tmp_path):
    qrels = make_qrels(n_queries=30, seed=9)
    systems = synthetic_systems(qrels)
    systems["L4-readme-s3"].sidecar = {"description": "README recipe minus the 400-query holdout"}
    warnings: list[str] = []
    report = ladder.build_report(make_ctx(qrels), systems, warnings,
                                 rp.ResultCache(tmp_path / "c.json"), Budget(), B=199,
                                 negation=False)
    assert report["seed_groups"]["L4-readme-s*"]["recipe_consistent"] is False
    assert any("may mix recipes" in w for w in report["warnings"])


def test_ladder_refuses_test_and_train(capsys):
    for split in ("test", "train"):
        args = argparse.Namespace(split=split, systems=None, B=199, max_minutes=None,
                                  no_negation=True)
        assert ladder._ladder(args) == 2
        assert "refused" in capsys.readouterr().out


def test_load_context_refuses_test():
    with pytest.raises(PermissionError):
        rp.load_context("test")


# ------------------------------------------------------------------------------------- power


def test_holm_multipliers_and_mdd_formulas():
    m = rp.multipliers((1, 2, 3, 8))
    assert m["m1"] == pytest.approx(2.8016, abs=1e-4)
    assert m["m2"] == pytest.approx(3.0830, abs=1e-4)
    assert m["m3"] == pytest.approx(3.2356, abs=1e-4)
    assert m["m8"] == pytest.approx(3.5760, abs=1e-4)
    rng = np.random.default_rng(1)
    d = rng.normal(0.01, 0.05, size=2000)
    cl = np.arange(2000)
    row = rp.power_row(d, cl, 8956, ms=(1, 3, 8))
    sd = d.std(ddof=1)
    assert row["sd_d"] == pytest.approx(sd, rel=1e-12)  # singleton clusters: the plain SD
    se = sd / math.sqrt(8956)
    z = stats._z
    assert row["mdd"]["m8"] == pytest.approx((z(1 - 0.05 / 16) + z(0.8)) * se, rel=1e-12)
    assert row["mdd"]["m1"] == pytest.approx(m["m1"] * se, rel=1e-12)
    assert row["ni_margin_min"]["m8"] == pytest.approx((z(1 - 0.05 / 8) + z(0.8)) * se, rel=1e-12)
    assert row["tost_margin_min"]["m8"] == pytest.approx((z(1 - 0.05 / 8) + z(0.9)) * se,
                                                         rel=1e-12)
    # Plan 2.5: the smallest resolvable NI margin is about 0.0013 at SD_d = 0.05, n = 8,956, m = 1.
    assert stats.smallest_ni_margin(0.05, 8956) == pytest.approx(0.0013, abs=5e-5)
    # Clustered differences inflate SD_d above the plain SD.
    shared = np.repeat(rng.normal(0, 0.05, size=500), 4) + rng.normal(0, 0.01, size=2000)
    clustered = rp.power_row(shared, np.repeat(np.arange(500), 4), 8956)
    assert clustered["sd_d"] > 1.5 * clustered["sd_plain"]


def test_max_sd_for_margin_inverts_the_margin_formulas():
    for kind, fn in (("ni", stats.smallest_ni_margin), ("tost", stats.smallest_tost_margin)):
        sd = rp.max_sd_for_margin(0.006, 8956, 8, kind)
        assert fn(sd, 8956, m=8) == pytest.approx(0.006, rel=1e-12)


def test_choose_pairs_prefers_the_plan_pairs_and_marks_fallbacks():
    vals = {"L0-random": 0.74, "L2-minilm-l12-zs": 0.824, "L2-bge-small-zs": 0.836,
            "L4-readme-s1": 0.852, "L4-readme-s2": 0.853, "L4-readme-s3": 0.851}
    rungs = {n: rp.parse_system(n).rung for n in vals}
    side = {n: {"description": "same recipe"} for n in vals}
    groups = rp.seed_groups(vals)
    pairs = power.choose_pairs(vals, rungs, rp.references(vals, rungs), groups, side)
    assert pairs["close"]["provisional"] and pairs["close"]["b"] == "L2-minilm-l12-zs"
    assert pairs["far"] == {**pairs["far"], "a": "L4-readme-s1", "b": "L2-minilm-l12-zs",
                            "provisional": True}
    assert pairs["far_upper"]["b"] == "L0-random"
    assert pairs["seed"]["a"] == "L4-readme-s1"
    assert sorted(pairs["seed"]["b"]) == ["L4-readme-s2", "L4-readme-s3"]
    vals.update({"L1-bm25-tuned": 0.79, "L3-msmarco-minilm-l6": 0.84,
                 "L3-msmarco-minilm-l12": 0.845})
    rungs = {n: rp.parse_system(n).rung for n in vals}
    side = {n: {"description": "same recipe"} for n in vals}
    pairs = power.choose_pairs(vals, rungs, rp.references(vals, rungs), groups, side)
    assert pairs["close"] == {**pairs["close"], "a": "L3-msmarco-minilm-l12",
                              "b": "L3-msmarco-minilm-l6", "provisional": False}
    assert pairs["far"] == {**pairs["far"], "a": "L4-readme-s1", "b": "L1-bm25-tuned",
                            "provisional": False}
    assert "far_upper" not in pairs
    side["L4-readme-s3"] = {"description": "another recipe"}  # mixed group: no seed pair
    pairs = power.choose_pairs(vals, rungs, rp.references(vals, rungs), groups, side)
    assert "seed" not in pairs


def test_power_rows_map_each_comparison_to_its_proxy(tmp_path, monkeypatch, capsys):
    from esci_search import text

    qrels = make_qrels(n_queries=80, seed=2)
    ctx = make_ctx(qrels)
    systems = synthetic_systems(qrels)
    counts = {"queries": 8956, "negation": 633, "number_unit": 771, "long": 1240, "hard": 2076,
              "negation_checkable": 617, "source:negations": 689, "source:parse_pattern": 781,
              "source:behavioral": 223}
    monkeypatch.setattr(power, "test_counts", lambda n: counts)
    monkeypatch.setattr(text, "catalog_cache_status", lambda: {"fresh": False, "reason": "test"})
    report = power.build_power(ctx, systems, [], rp.ResultCache(tmp_path / "p.json"), Budget(),
                               n_test=8956)
    rows = {r["id"]: r for r in report["comparisons"]}
    far = report["pairs"]["far"]["metrics"]
    assert report["pairs"]["far"]["b"] == "L1-bm25-tuned" and not report["pairs"]["far"]["provisional"]
    assert rows["F1.1"]["sd_d"] == far["irrelevant@4"]["sd_d"]
    assert rows["F1.1"]["mdd_holm"] == pytest.approx(far["irrelevant@4"]["mdd"]["m8"])
    assert rows["F1.1"]["mdd_holm"] / rows["F1.1"]["mdd_unadjusted"] == pytest.approx(
        3.5760 / 2.8016, abs=1e-4)
    assert rows["F1.5"]["smallest_margin_holm"] == report["pairs"]["close"]["metrics"]["ndcg"][
        "ni_margin_min"]["m8"]
    assert rows["F1.7"]["smallest_margin_holm"] == report["pairs"]["seed"]["metrics"]["ndcg"][
        "tost_margin_min"]["m8"]
    assert rows["F1.8"]["status"].startswith("TBD") and "sd_d" not in rows["F1.8"]
    family2 = [r for r in report["comparisons"] if r["family"] == "family2"]
    assert [r["id"] for r in family2] == ["F2.1", "F2.2"]
    assert all(r["m"] == 2 and r["status"].startswith("TBD") for r in family2)
    assert report["families"]["family2"]["m"] == 2
    assert "m2" in report["multipliers"] and "m3" not in report["multipliers"]
    assert rows["S1"]["n"] == 633 and rows["S1"]["m"] == 4
    assert rows["S1"]["mdd_holm"] == pytest.approx(
        report["slices"]["negation"]["pairs"]["far"]["ndcg"]["mdd"]["m4"])
    assert rows["S4"]["status"].startswith("TBD")  # violation@1 skipped: catalog cache stale
    assert report["violation@1"]["n_test"] == 617
    json.dumps(rp.jsonable(report), allow_nan=False)
    md = power.render_markdown(rp.jsonable(report))
    assert "MDD m=8" in md and "F1.7" in md and "MDD m=2" in md
    assert "F2.3" not in md and "m <= 3" not in md
    power.print_summary(report)
    summary = capsys.readouterr().out
    assert "m2 " in summary and "m3 " not in summary
    prereg = "\n".join(power.prereg_block(report))
    assert '"id": "F2.1"' in prereg and '"m": 2' in prereg and "F2.3" not in prereg


def test_current_power_defaults_use_fixed_two_comparison_family():
    assert set(rp.multipliers()) == {"m1", "m2", "m4", "m8"}
    row = rp.power_row([0.1, -0.1, 0.2], [1, 2, 3], 8956)
    assert set(row["mdd"]) == {"m1", "m2", "m8"}
    # Explicit historical m=3 remains a supported mathematical argument.
    assert rp.multipliers((3,))["m3"] == pytest.approx(3.2356, abs=1e-4)


def test_current_power_family_matches_actual_joint_builder():
    from test_prepare_preregistration import builder

    roles = {key: key for key in (
        "served", "bm25_A", "teacher", "best_l3", "readme", "distilled", "label_twin",
        "int8_student", "fp32_student", "fused", "bm25_B", "finetuned_dense", "base_dense",
        "final_pipeline", "fix", "no_fix",
    )}
    families = builder.__wrapped__()._families(
        roles, {"total": 0.01, "int8": 0.0025},
        {key: [] for key in ("negation", "parse_pattern", "behavioral", "checkable_negation")},
    )
    assert [r["id"] for r in families["family2"]["comparisons"]] == ["F2.1", "F2.2"]
    assert [r[0] for r in power.FAMILY2] == ["F2.1", "F2.2"]


def test_historical_power_snapshot_retains_its_recorded_family_size(tmp_path, monkeypatch, capsys):
    from esci_search import text

    ctx = make_ctx(make_qrels(n_queries=30, seed=2))
    counts = {"queries": 8956, "negation": 633, "negation_checkable": 617}
    monkeypatch.setattr(power, "test_counts", lambda n: counts)
    monkeypatch.setattr(text, "catalog_cache_status", lambda: {"fresh": False, "reason": "test"})
    report = power.build_power(ctx, synthetic_systems(ctx.qrels), [],
                               rp.ResultCache(tmp_path / "p.json"), Budget(), n_test=8956)
    # Preserve an earlier schema's exact m3 numbers, without treating it as the current plan.
    report["families"]["family2"]["m"] = 3
    report["multipliers"] = rp.multipliers((1, 3, 4, 8))
    report["generated_utc"] = "2026-10-28T00:00:00Z"
    for pair in report["pairs"].values():
        for metric in pair["metrics"].values():
            metric["mdd"]["m3"] = 0.1234
            metric["mdd"].pop("m2", None)
    for row in report["comparisons"]:
        if row["family"] == "family2":
            row["m"] = 3
    before = json.dumps(report, sort_keys=True)
    markdown = power.render_markdown(report)
    power.print_summary(report)
    assert "Historical planning snapshot" in markdown
    assert "MDD m=3" in markdown and "0.1234" in markdown
    assert "m3 0.1234" in capsys.readouterr().out
    assert json.dumps(report, sort_keys=True) == before


def test_prereg_block_replaces_only_its_own_lines(tmp_path):
    yaml = pytest.importorskip("yaml")
    report = {
        "generated_utc": "2026-10-28T00:00:00Z", "n_test": 8956, "alpha": 0.05, "power": 0.8,
        "multipliers": {"m1": 2.8015852, "m8": 3.5759900}, "test_counts": {"negation": 633},
        "pairs": {"close": {"a": "x", "b": "y", "provisional": True,
                            "metrics": {"ndcg": {"sd_d": 0.1234567}}}},
        "comparisons": [
            {"id": "F1.1", "metric": "irrelevant@4", "test": "superiority (two-sided)",
             "proxy": "far", "m": 8, "n": 8956, "margin": "0", "proxy_pair": "a vs b",
             "provisional": True, "sd_d": 0.2, "mdd_holm": 0.0075, "mdd_unadjusted": 0.0059},
            {"id": "F1.8", "metric": "dcg@10_lower", "test": "difference", "proxy": None,
             "m": 8, "n": 8956, "margin": "0", "status": "TBD: Protocol B"},
        ],
        "margins": {"delta_total_resolvable": {"needs_L6_minus_L1_dev_at_least": 0.03}},
    }
    path = tmp_path / "prereg.yaml"
    path.write_text(
        "version: 1\npower_table:\n  " + power.BLOCK_BEGIN + "\n  old: 1\n  " + power.BLOCK_END
        + "\nafter: kept\n",
        encoding="utf-8",
    )
    assert power.update_prereg(path, power.prereg_block(report))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["after"] == "kept" and data["version"] == 1
    table = data["power_table"]
    assert "old" not in table and table["n_test"] == 8956
    assert table["proxies"]["close"]["sd_d"]["ndcg"] == 0.123457
    assert table["rows"][0]["id"] == "F1.1" and table["rows"][1]["status"].startswith("TBD")
    assert not power.update_prereg(tmp_path / "missing.yaml", [])


def test_committed_joint_registration_lists_fixed_families():
    path = config.prereg_path()
    if not path.exists():
        pytest.skip("prereg/prereg.yaml not written yet")
    data = json.loads(path.read_bytes())
    fam1 = data["families"]["family1"]
    fam2 = data["families"]["family2"]
    assert [row["id"] for row in fam1["comparisons"]] == [f"F1.{i}" for i in range(1, 9)]
    assert [row["id"] for row in fam2["comparisons"]] == ["F2.1", "F2.2"]
    assert fam1["alpha"] == fam2["alpha"] == 0.05
    assert fam1["alpha"] + fam2["alpha"] <= 0.10
    for c in fam1["comparisons"] + fam2["comparisons"]:
        assert {"id", "a", "b", "metric", "higher_is_better", "test", "margin"} <= set(c)
    assert data["omitted"]["trec"] == "original optional cut; not part of either fixed family"
    primary = data["primary_query_ids"]
    assert len(primary) == 8956
    for block, m in ((fam1, 8), (fam2, 2), (fam1["secondary_slices"], 4)):
        for row in block["comparisons"]:
            power = row["development_power"]
            assert power["n_test"] == len(row.get("query_ids", primary))
            assert set(power["mdd"]) == {f"m{m}"}
            assert math.isfinite(power["mdd"][f"m{m}"]) and power["mdd"][f"m{m}"] >= 0


# ------------------------------------------------------------------------------- anchor read

QID0 = 987_650_001  # distinctive ids, so a leaked per-query number would be findable


@pytest.fixture
def sealed_world(tmp_path, monkeypatch):
    """A fake ESCI_DATA with test candidates, a sealed qrels table and three anchor run files,
    a fake ledger and a temporary results directory."""
    from esci_search import runs

    data = tmp_path / "esci-data"
    monkeypatch.setenv("ESCI_DATA", str(data))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger" / "access_ledger.jsonl"))
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "locks" / ".gpu.lock"))
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    rng = np.random.default_rng(4)
    rows = []
    for i in range(6):
        labels = rng.choice(["E", "S", "C", "I"], size=8, p=[0.4, 0.3, 0.1, 0.2])
        labels[0] = "E"
        rows += [(QID0 + i, f"B0{i}{j:02d}", str(lab)) for j, lab in enumerate(labels)]
    qrels = pl.DataFrame(rows, schema=QREL_SCHEMA, orient="row")
    (data / "prepared").mkdir(parents=True)
    (data / "sealed").mkdir()
    qrels.select(
        "query_id",
        pl.format("query {}", pl.col("query_id")).alias("query"),
        pl.format("query {}", pl.col("query_id")).alias("query_norm"),
        "product_id",
        pl.lit("other").alias("source"),
    ).write_parquet(data / "prepared" / "us_test_candidates.parquet")
    qrels.write_parquet(data / "sealed" / "us_test_qrels.parquet")
    gains = qrels["esci_label"].replace_strict(GAIN, return_dtype=pl.Float64)
    scores = {1: gains, 2: gains + pl.Series(rng.normal(0, 1e-3, qrels.height)), 3: -gains}
    for seed, score in scores.items():
        runs.write_run(
            qrels.select("query_id", "product_id").with_columns(score=score),
            protocol="A", split="test", system=f"L4-readme-full-s{seed}",
            meta={"rung": "L4-anchor", "seed": seed, "declared_exception": "anchor:readme-recipe-L4"},
        )
    calls = []
    from esci_search import sealing

    original = sealing.open_test_qrels  # the real sealing path, counted

    def counting(purpose, **kw):
        calls.append(purpose)
        return original(purpose, **kw)

    monkeypatch.setattr(sealing, "open_test_qrels", counting)
    return {"root": tmp_path, "qrels": qrels, "calls": calls,
            "ledger": tmp_path / "ledger" / "access_ledger.jsonl"}


def read_args(**kw):
    base = {"purpose": "anchor:readme-recipe-L4", "systems": ["L4-readme-full-s1"], "expect": None,
                "tol": None, "gate_table": "linear_corrected", "reread": False, "note": ""}
    return argparse.Namespace(**{**base, **kw})


def all_files(root):
    return {p for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    ("purpose", "systems"),
    [
        ("family1", ["L4-readme-full-s1"]),
        ("tuning-peek", ["L4-readme-full-s1"]),
        ("anchor:closed-form-random", ["L4-readme-full-s1"]),
        ("stats:test-label-mix", ["L4-readme-full-s1"]),
        ("anchor:readme-recipe-L4", ["L4-readme-s1"]),  # the comparator is not the anchor
        ("anchor:all-MiniLM-L12-v2-zero-shot", ["L4-readme-full-s1"]),
        ("anchor:readme-recipe-L4", ["L4-readme-full-s9"]),  # no such run file
    ],
)
def test_anchor_read_refuses_before_any_ledger_line(sealed_world, capsys, purpose, systems):
    assert anchor_read._anchor_read(read_args(purpose=purpose, systems=systems)) == 2
    assert "refused, nothing read" in capsys.readouterr().out
    assert not sealed_world["ledger"].exists()
    assert sealed_world["calls"] == []
    assert not (sealed_world["root"] / "results").exists()


def test_anchor_read_refuses_a_file_changed_after_its_sidecar(sealed_world):
    from esci_search import runs

    path = runs.run_path("A", "test", "L4-readme-full-s1")
    frame = pl.read_parquet(path).with_columns(pl.col("score") + 1.0)
    frame.write_parquet(path)
    assert anchor_read._anchor_read(read_args()) == 2
    assert not sealed_world["ledger"].exists()


def test_anchor_read_logs_one_line_and_writes_only_aggregates(sealed_world, capsys):
    from esci_search import runs

    names = ["L4-readme-full-s1", "L4-readme-full-s2", "L4-readme-full-s3"]
    before = all_files(sealed_world["root"])
    assert anchor_read._anchor_read(read_args(systems=names, expect=1.0, tol=1e-9)) == 0
    out = capsys.readouterr().out
    assert sealed_world["calls"] == ["anchor:readme-recipe-L4"]

    lines = sealed_world["ledger"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["purpose"] == "anchor:readme-recipe-L4" and entry["kind"] == "declared_exception"
    want = {rp.file_sha256(runs.run_path("A", "test", n)) for n in names}
    assert set(entry["run_files"].values()) == want
    assert "aggregates only" in entry["note"]

    results = sealed_world["root"] / "results"
    new = all_files(sealed_world["root"]) - before
    allowed = {sealed_world["ledger"], results / "anchors.json"}
    # POSIX retains the empty coordination file after releasing the ledger lock.
    ledger_lock = sealed_world["ledger"].with_suffix(".jsonl.lock")
    if ledger_lock in new:
        assert ledger_lock.read_bytes() == b""
        allowed.add(ledger_lock)
    assert {p for p in new if p.name != ".anchors.lock"} == allowed

    saved = json.loads((results / "anchors.json").read_text(encoding="utf-8"))
    got = saved["readme_recipe_l4"]["test"]
    qrels = sealed_world["qrels"]
    for name in names:
        run = runs.read_run("A", "test", name)
        for table in rp.TABLES:
            agg = ev.aggregate(ev.evaluate_frame(run, qrels, gains=ev.GAINS[table]))
            assert got["systems"][name]["ndcg"][table] == pytest.approx(agg["ndcg"], abs=1e-12)
            assert got["systems"][name]["ndcg@10"][table] == pytest.approx(agg["ndcg@10"],
                                                                         abs=1e-12)
    assert got["systems"]["L4-readme-full-s1"]["ndcg"]["linear_corrected"] == pytest.approx(1.0)
    gap = got["summary"]["gap_linear"]
    assert gap["per_system"]["L4-readme-full-s3"] == pytest.approx(
        got["systems"]["L4-readme-full-s3"]["ndcg"]["linear_corrected"]
        - got["systems"]["L4-readme-full-s3"]["ndcg"]["linear_swapped"], abs=1e-12)
    assert got["gate"]["verdict"] == "FAIL"  # s3 ranks worst first: outside 1.0 +- 1e-9
    assert got["gate"]["within"] == {names[0]: True, names[1]: True, names[2]: False}
    assert "swapped_note" in got["summary"]
    # No per-query number anywhere: no query id, and no list as long as the query count.
    text_out = (results / "anchors.json").read_text(encoding="utf-8") + out
    assert not any(str(QID0 + i) in text_out for i in range(6))

    def longest_list(obj):
        if isinstance(obj, dict):
            return max([longest_list(v) for v in obj.values()] + [0])
        if isinstance(obj, list):
            return max([len(obj)] + [longest_list(v) for v in obj])
        return 0

    assert longest_list(got) < 6

    # A second read of the same files is refused without --reread, and logs nothing.
    assert anchor_read._anchor_read(read_args(systems=names)) == 2
    assert len(sealed_world["ledger"].read_text(encoding="utf-8").splitlines()) == 1
    assert anchor_read._anchor_read(read_args(systems=names[:2], reread=True,
                                              expect=1.0, tol=1e-9)) == 0
    assert len(sealed_world["ledger"].read_text(encoding="utf-8").splitlines()) == 2
    saved = json.loads((results / "anchors.json").read_text(encoding="utf-8"))
    assert saved["readme_recipe_l4"]["test"]["gate"]["verdict"] == "PASS"
    assert "re-read" in saved["readme_recipe_l4"]["test"]["ledger_note"]


def test_anchor_gate_compares_unrounded_values():
    near = {"s1": 0.8562 + 0.0099999, "s2": 0.8562 - 0.0099999}
    assert rp.anchor_gate(near, 0.8562, 0.01)["verdict"] == "PASS"
    miss = {**near, "s3": 0.8562 + 0.0100001}  # never round a near-miss into a pass
    gate = rp.anchor_gate(miss, 0.8562, 0.01)
    assert gate["verdict"] == "FAIL" and gate["within"]["s3"] is False
    assert gate["range"] == [near["s2"], miss["s3"]]


# ------------------------------------------------------------------------------- real dev data

DEV = config.prepared_dir() / "us_train_dev.parquet"


@pytest.mark.data
@pytest.mark.skipif(not DEV.exists(), reason="prepared data missing (uv run esci data prepare)")
def test_dev_l0_row_equals_the_closed_form_anchor():
    anchors = json.loads((config.results_dir() / "anchors.json").read_text(encoding="utf-8"))
    want = anchors["closed_form_random"]["dev"]
    ctx = rp.load_context("dev", with_slices=False)
    systems, _ = rp.load_systems(ctx, names=[rp.L0_SYSTEM])
    agg = rp.aggregate_tables(systems[rp.L0_SYSTEM].frames)
    for table in rp.TABLES:
        assert agg["ndcg"][table] == pytest.approx(want["ndcg"][table], abs=1e-12)
        assert agg["ndcg@10"][table] == pytest.approx(want["ndcg@10"][table], abs=1e-12)
    assert np.unique(ctx.clusters).size == ctx.query_ids.size == 4068
