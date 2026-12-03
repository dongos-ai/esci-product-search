"""Checks on evaluator.py beyond the spec. Agent-written (2026-10-28).

- Ties: the tie-aware scalar metrics equal the mean over every ordering consistent with the
  scores, found by enumerating all n! permutations (independent of the grouping code).
- Bulk vs scalar: evaluate_frame and evaluate_retrieval agree with the scalar functions to 1e-12
  on random runs with heavy ties, unjudged rows and missing rows, under every gain table.
- Random: Monte Carlo through the bulk path matches the closed forms; an all-tied run equals them.
- trec_eval: on strictly ranked runs, nDCG matches pytrec_eval with integer grades E=100, S=10,
  C=1, I=0. nDCG is scale-invariant, and trec_eval's ndcg uses gain = grade with IDCG over all
  judged documents, so this is the corrected linear table.
- Protocol B: lower <= upper, equal when the top 10 is fully judged, and cluster crediting. Ties
  (runs of consecutive equal scores) equal the mean over every order they allow, each order
  scored by a plain rank walk, with and without clusters.
- Clusters in Protocol A: the cluster-once numbers equal the mean over every tie order of a
  rank walk that credits each cluster once.
- evaluate_flags, edge cases, input validation, aggregate() and the anchor gate.
"""

from __future__ import annotations

import itertools
import math
import random
import time
from collections import Counter

import numpy as np
import polars as pl
import pytest

from esci_search import config
from esci_search import evaluator as ev

LIN = ev.GAINS["linear_corrected"]
TOL = 1e-12
LIST_20 = ["E"] * 9 + ["S"] * 7 + ["C"] + ["I"] * 3
GRADES = {"E": 100, "S": 10, "C": 1, "I": 0}
RUN_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
QREL_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "esci_label": pl.String}
RANK_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64, "rank": pl.Int32}


# ------------------------------------------------------------------------------------- helpers


def as_frames(queries):
    """queries: {qid: [(product_id, score or None, label or None)]}.

    score None = judged but missing from the run; label None = scored but unjudged.
    """
    run = [(q, p, s) for q, items in queries.items() for p, s, _ in items if s is not None]
    qrels = [(q, p, lab) for q, items in queries.items() for p, _, lab in items if lab is not None]
    return (
        pl.DataFrame(run, schema=RUN_SCHEMA, orient="row"),
        pl.DataFrame(qrels, schema=QREL_SCHEMA, orient="row"),
    )


def scalar_row(items, table, cutoffs):
    """The scalar functions' answer for one query, keyed like evaluate_frame's columns."""
    scored = [(s, lab) for _, s, lab in items if s is not None]
    scores = [s for s, _ in scored]
    labels = [lab for _, lab in scored]
    run_gains = [0.0 if lab is None else table[lab] for lab in labels]
    judged = [lab for _, _, lab in items if lab is not None]
    judged_gains = [table[lab] for lab in judged]
    row = {
        "n_judged": len(judged),
        "n_exact": judged.count("E"),
        "idcg": ev.ideal_dcg(judged_gains),
        "ndcg": ev.ndcg(scores, run_gains, judged_gains=judged_gains),
    }
    for k in cutoffs:
        row[f"ndcg@{k}"] = ev.ndcg(scores, run_gains, k, judged_gains=judged_gains)
        row[f"dcg@{k}"] = ev.expected_dcg(scores, run_gains, k)
        row[f"exact_p@{k}"] = ev.exact_precision_at_k(scores, labels, k) if "E" in judged else None
        row[f"irrelevant@{k}"] = ev.irrelevant_at_k(scores, labels, k)
    return row


def assert_rows_match(frame, expected_by_query, tol=TOL):
    assert frame["query_id"].to_list() == sorted(expected_by_query)
    for row in frame.iter_rows(named=True):
        expected = expected_by_query[row["query_id"]]
        for key, value in expected.items():
            if value is None:
                assert row[key] is None, (row["query_id"], key)
            else:
                assert row[key] == pytest.approx(value, abs=tol), (row["query_id"], key)


def random_queries(rng, n_queries, regime, unjudged=0.0, missing=0.0, max_n=30):
    """Random judged lists. regime sets the score distribution, and so how many ties there are."""
    queries = {}
    for q in range(n_queries):
        n = rng.randint(1, max_n)
        mix = rng.choice(["uniform", "uniform", "no_exact", "all_irrelevant", "mostly_exact"])
        pool = {
            "uniform": "ESCI",
            "no_exact": "SCI",
            "all_irrelevant": "I",
            "mostly_exact": "EEEEI",
        }[mix]
        mode = rng.choice(["heavy", "light", "distinct", "tied"]) if regime == "mixed" else regime
        items = []
        for j in range(n):
            score = {
                "heavy": lambda: float(rng.randint(0, 2)),
                "light": lambda: float(rng.randint(0, 9)),
                "distinct": lambda: rng.uniform(-5.0, 5.0),
                "tied": lambda: 0.0,
            }[mode]()
            label = rng.choice(pool)
            if rng.random() < unjudged:
                label = None
            elif rng.random() < missing:
                score = None
            items.append((f"p{q}-{j}", score, label))
        if all(lab is None for _, _, lab in items):  # every query in qrels judges something
            items[0] = (items[0][0], items[0][1], "S")
        queries[q] = items
    return queries


def brute_force(scores, labels, table, k):
    """Mean of each metric over every permutation whose scores never increase (all n! checked)."""
    n = len(scores)
    totals = {"dcg": 0.0, "exact": 0.0, "irrelevant": 0.0}
    count = 0
    for perm in itertools.permutations(range(n)):
        if any(scores[perm[i]] < scores[perm[i + 1]] for i in range(n - 1)):
            continue
        count += 1
        depth = n if k is None else k
        totals["dcg"] += sum(
            table[labels[i]] / math.log2(r + 2) for r, i in enumerate(perm[:depth])
        )
        if k is not None:
            top = [labels[i] for i in perm[:k]]
            totals["exact"] += top.count("E") / k
            totals["irrelevant"] += 1.0 if "I" in top else 0.0
    return {key: value / count for key, value in totals.items()}


# -------------------------------------------------------------------------------- tie handling


@pytest.mark.parametrize("seed", range(60))
def test_tie_aware_metrics_equal_the_brute_force_mean(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 6)
    scores = [float(rng.choice([0, 1, 2] if seed % 3 else [0, 0, 1])) for _ in range(n)]
    labels = [rng.choice(ev.LABELS) for _ in range(n)]
    table = ev.GAINS[list(ev.GAINS)[seed % 4]]
    gains = [table[label] for label in labels]
    for k in (None, 1, 2, 3, 4, n, n + 2):
        expected = brute_force(scores, labels, table, k)
        assert ev.expected_dcg(scores, gains, k) == pytest.approx(expected["dcg"], abs=TOL)
        ideal = ev.ideal_dcg(gains, k)
        want = expected["dcg"] / ideal if ideal > 0 else 0.0
        assert ev.ndcg(scores, gains, k) == pytest.approx(want, abs=TOL)
        if k is not None:
            assert ev.exact_precision_at_k(scores, labels, k) == pytest.approx(
                expected["exact"], abs=TOL
            )
            assert ev.irrelevant_at_k(scores, labels, k) == pytest.approx(
                expected["irrelevant"], abs=TOL
            )


def test_seven_way_tie_enumerates_all_5040_orderings():
    labels = ["E", "I", "S", "I", "C", "E", "S"]
    for k in (None, 1, 3, 4, 6, 7):
        expected = brute_force([1.0] * 7, labels, LIN, k)
        gains = [LIN[label] for label in labels]
        assert ev.expected_dcg([1.0] * 7, gains, k) == pytest.approx(expected["dcg"], abs=TOL)
        if k is not None:
            assert ev.irrelevant_at_k([1.0] * 7, labels, k) == pytest.approx(
                expected["irrelevant"], abs=TOL
            )
            assert ev.exact_precision_at_k([1.0] * 7, labels, k) == pytest.approx(
                expected["exact"], abs=TOL
            )


def test_straddling_group_counts_subsets():
    # Rank 1 is an E; positions 2..6 hold a 5-way tie with 2 I's; k = 3 leaves 2 open slots.
    # P(no I in the slots) = C(3, 2) / C(5, 2) = 3 / 10.
    scores = [9.0, 5.0, 5.0, 5.0, 5.0, 5.0]
    labels = ["E", "I", "I", "S", "E", "C"]
    assert ev.irrelevant_at_k(scores, labels, 3) == pytest.approx(0.7)
    # Expected E in the top 3: the rank-1 E, plus the tied E with probability 2/5.
    assert ev.exact_precision_at_k(scores, labels, 3) == pytest.approx((1 + 2 / 5) / 3)
    # Too many I's for the open slots to dodge them: C(1, 2) = 0.
    assert ev.irrelevant_at_k([5.0, 5.0, 5.0], ["I", "I", "E"], 2) == 1.0


def test_negative_zero_ties_with_zero():
    gains = [1.0, 0.0]
    assert ev.ndcg([0.0, -0.0], gains) == pytest.approx(ev.ndcg([0.0, 0.0], gains), abs=TOL)
    run, qrels = as_frames({1: [("a", 0.0, "E"), ("b", -0.0, "I")]})
    assert ev.evaluate_frame(run, qrels)["ndcg"][0] == pytest.approx(
        ev.ndcg([0.0, 0.0], gains), abs=TOL
    )


# ----------------------------------------------------------------------- bulk path vs scalar


@pytest.mark.parametrize("regime", ["heavy", "light", "distinct", "tied", "mixed"])
@pytest.mark.parametrize("table_name", list(ev.GAINS))
def test_evaluate_frame_matches_scalar(regime, table_name):
    rng = random.Random(f"{regime}/{table_name}")  # str seeds are deterministic across processes
    queries = random_queries(rng, 150, regime)
    run, qrels = as_frames(queries)
    cutoffs = (1, 3, 4, 10, 50)
    table = ev.GAINS[table_name]
    out = ev.evaluate_frame(run, qrels, gains=table, cutoffs=cutoffs)
    assert_rows_match(out, {q: scalar_row(items, table, cutoffs) for q, items in queries.items()})


def test_evaluate_frame_with_unjudged_and_missing_rows_matches_scalar():
    rng = random.Random(7)
    queries = random_queries(rng, 300, "mixed", unjudged=0.15, missing=0.15)
    run, qrels = as_frames(queries)
    with pytest.raises(ValueError, match="missing"):
        ev.evaluate_frame(run, qrels)
    with pytest.raises(ValueError, match="does not judge"):  # no more rows than judged, either
        ev.evaluate_frame(run, qrels, allow_missing=True)
    out = ev.evaluate_frame(run, qrels, cutoffs=(2, 4, 10), allow_missing=True, allow_unjudged=True)
    assert_rows_match(out, {q: scalar_row(items, LIN, (2, 4, 10)) for q, items in queries.items()})


def test_unjudged_rows_are_refused_unless_allowed():
    # architecture.md: a Protocol A run has exactly one row per judged candidate. An unjudged
    # row would take a position at gain 0 and quietly lower the score (0.631 -> 0.5 here).
    run, qrels = as_frames({1: [("b", 3.0, "I"), ("zzz", 2.0, None), ("a", 1.0, "E")]})
    with pytest.raises(ValueError, match="1 rows over 1 queries that qrels does not judge"):
        ev.evaluate_frame(run, qrels)
    assert ev.evaluate_frame(run, qrels, allow_unjudged=True)["ndcg"][0] == pytest.approx(0.5)
    judged_only = run.filter(pl.col("product_id") != "zzz")
    assert ev.evaluate_frame(judged_only, qrels)["ndcg"][0] == pytest.approx(1 / math.log2(3))


def test_evaluate_frame_matches_evaluate_dicts():
    rng = random.Random(11)
    queries = random_queries(rng, 200, "mixed", unjudged=0.1, missing=0.1)
    run, qrels = as_frames(queries)
    frame = ev.evaluate_frame(run, qrels, cutoffs=(4,), allow_missing=True, allow_unjudged=True)
    run_dict = {
        str(q): {p: s for p, s, _ in items if s is not None} for q, items in queries.items()
    }
    qrel_dict = {
        str(q): {p: lab for p, _, lab in items if lab is not None} for q, items in queries.items()
    }
    dicts = ev.evaluate(run_dict, qrel_dict, cutoff=4)
    for row in frame.iter_rows(named=True):
        d = dicts[str(row["query_id"])]
        assert d["ndcg"] == pytest.approx(row["ndcg"], abs=TOL)
        assert d["irrelevant@4"] == pytest.approx(row["irrelevant@4"], abs=TOL)
        assert d.get("exact_p@4") == (
            None if row["exact_p@4"] is None else pytest.approx(row["exact_p@4"], abs=TOL)
        )
    by_frame, by_dict = ev.aggregate(frame), ev.aggregate(dicts)
    for key in ("ndcg", "exact_p@4", "irrelevant@4"):
        assert by_dict[key] == pytest.approx(by_frame[key], abs=TOL)
    assert by_dict["excluded"] == {"exact_p@4": by_frame["excluded"]["exact_p@4"]}
    assert by_dict["n_zero_idcg"] == by_frame["n_zero_idcg"] > 0


def test_aggregate_of_evaluate_counts_zero_idcg_and_keeps_metrics_no_query_has():
    # No query has a judged E, so no row carries exact_p@4; it is still reported, all excluded.
    qrels = {"q1": {"x": "S", "y": "I"}, "q2": {"z": "I"}}
    run = {"q1": {"x": 1.0, "y": 0.0}, "q2": {"z": 1.0}}
    summary = ev.aggregate(ev.evaluate(run, qrels))
    assert summary["n"] == 2 and summary["n_zero_idcg"] == 1  # q2 is all Irrelevant
    assert summary["excluded"] == {"exact_p@4": 2} and summary["exact_p@4"] is None
    assert summary["ndcg"] == pytest.approx(0.5) and summary["irrelevant@4"] == pytest.approx(1.0)
    # A hand-built dict carries no IDCG, so the count is absent rather than wrong.
    assert "n_zero_idcg" not in ev.aggregate({"q": {"ndcg": 1.0}})


def test_shuffling_rows_leaves_every_number_bit_identical():
    rng = random.Random(3)
    run, qrels = as_frames(random_queries(rng, 200, "heavy"))
    first = ev.evaluate_frame(run, qrels)
    again = ev.evaluate_frame(
        run.sample(fraction=1.0, shuffle=True, seed=1),
        qrels.sample(fraction=1.0, shuffle=True, seed=2),
    )
    assert first.equals(again)


def test_run_queries_outside_qrels_are_ignored():
    run, qrels = as_frames({1: [("a", 2.0, "E"), ("b", 1.0, "I")], 2: [("c", 1.0, "S")]})
    out = ev.evaluate_frame(run, qrels.filter(pl.col("query_id") == 1))
    assert out["query_id"].to_list() == [1]


# --------------------------------------------------------------- Protocol A, clusters once


def score_orders(scored):
    """Every order consistent with the scores: equal scores tie wherever they sit (Protocol A)."""
    levels = sorted({s for _, s in scored}, reverse=True)
    groups = [[p for p, s in scored if s == level] for level in levels]
    for parts in itertools.product(*(itertools.permutations(g) for g in groups)):
        yield [p for part in parts for p in part]


def cluster_once_reference(order, judged, table, cutoffs, cluster_of):
    """Protocol A metrics of one strict order, with each content cluster credited once.

    A cluster's gain is its best judged gain and only its first-ranked member earns it; it is
    Exact if any member is, all-Irrelevant if every judged member is; IDCG has one gain per
    judged cluster. Written as a walk down the order, sharing nothing with the bulk path.
    """
    gain, exact, all_i = {}, set(), {}
    for product, label in judged.items():
        c = cluster_of(product)
        gain[c] = max(gain.get(c, 0.0), table[label])
        if label == "E":
            exact.add(c)
        all_i[c] = all_i.get(c, True) and label == "I"
    seen, earned, exact_ranks, irrelevant_ranks = set(), [], [], []
    for r, product in enumerate(order, start=1):
        c = cluster_of(product)
        if all_i.get(c, False):
            irrelevant_ranks.append(r)
        if c in seen:
            earned.append(0.0)
            continue
        seen.add(c)
        earned.append(gain.get(c, 0.0))
        if c in exact:
            exact_ranks.append(r)
    ideal = sorted(gain.values(), reverse=True)
    row = {"idcg": ev.ideal_dcg(ideal), "dcg": ev.dcg(earned)}
    for k in cutoffs:
        row[f"dcg@{k}"] = ev.dcg(earned, k)
        row[f"idcg@{k}"] = ev.ideal_dcg(ideal, k)
        row[f"exact@{k}"] = sum(r <= k for r in exact_ranks)
        row[f"irrelevant@{k}"] = float(any(r <= k for r in irrelevant_ranks))
    return row


@pytest.mark.parametrize("table_name", ["linear_corrected", "exp_swapped"])
def test_protocol_a_cluster_once_equals_the_mean_over_tie_orders(table_name):
    rng = random.Random(f"a-clusters/{table_name}")
    table = ev.GAINS[table_name]
    products = [f"p{i:02d}" for i in range(20)]
    mapping = {p: f"K{rng.randint(0, 6)}" for p in products if rng.random() < 0.85}
    cluster_of = lambda p: ("c", mapping[p]) if p in mapping else ("p", p)
    cutoffs = (1, 2, 4, 7)
    queries = {}
    while len(queries) < 150:
        items = rng.sample(products, rng.randint(1, 8))
        levels = rng.choice([[0.0], [0.0, 1.0], [-0.0, 0.0, 2.0], [5.0, 4.0, 3.0, 2.0]])
        scored = [(p, rng.choice(levels)) for p in items]
        if math.prod(math.factorial(n) for n in Counter(s for _, s in scored).values()) > 720:
            continue
        judged = {p: rng.choice("ESCII") for p in items if rng.random() < 0.85}  # some unjudged
        missed = [p for p in rng.sample(products, 2) if p not in items]  # judged, never scored
        judged.update({p: rng.choice("ESCI") for p in missed})
        if judged:
            queries[len(queries)] = (scored, judged)
    run = pl.DataFrame(
        [(q, p, s) for q, (scored, _) in queries.items() for p, s in scored],
        schema=RUN_SCHEMA,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, p, x) for q, (_, judged) in queries.items() for p, x in judged.items()],
        schema=QREL_SCHEMA,
        orient="row",
    )
    out = ev.evaluate_frame(
        run,
        qrels,
        gains=table,
        cutoffs=cutoffs,
        allow_missing=True,
        allow_unjudged=True,
        clusters=mapping,
    )
    expected = {}
    for q, (scored, judged) in queries.items():
        rows = [
            cluster_once_reference(o, judged, table, cutoffs, cluster_of)
            for o in score_orders(scored)
        ]
        mean = {key: math.fsum(r[key] for r in rows) / len(rows) for key in rows[0]}
        labels = list(judged.values())
        want = {
            "n_judged": len(labels),
            "n_exact": labels.count("E"),
            "n_irrelevant": labels.count("I"),
            "idcg": mean["idcg"],
            "ndcg": mean["dcg"] / mean["idcg"] if mean["idcg"] > 0 else 0.0,
        }
        for k in cutoffs:
            idcg_k = mean[f"idcg@{k}"]
            want[f"dcg@{k}"] = mean[f"dcg@{k}"]
            want[f"ndcg@{k}"] = mean[f"dcg@{k}"] / idcg_k if idcg_k > 0 else 0.0
            want[f"exact_p@{k}"] = mean[f"exact@{k}"] / k if "E" in labels else None
            want[f"irrelevant@{k}"] = mean[f"irrelevant@{k}"]
        expected[q] = want
    assert_rows_match(out, expected)


def test_protocol_a_cluster_once_by_hand():
    d2, d3 = 1 / math.log2(3), 0.5
    run, qrels = as_frames(
        {1: [("a", 4.0, "E"), ("b", 3.0, "E"), ("c", 2.0, "S"), ("d", 1.0, "I")]}
    )
    clusters = {"a": "K", "b": "K"}  # a and b are content-identical
    per_product = ev.evaluate_frame(run, qrels, cutoffs=(2,)).row(0, named=True)
    assert per_product["ndcg"] == pytest.approx(1.0, abs=TOL) and per_product["exact_p@2"] == 1.0
    # b repeats a: it fills rank 2 and earns nothing. IDCG holds one E and one S.
    once = ev.evaluate_frame(run, qrels, cutoffs=(2,), clusters=clusters).row(0, named=True)
    assert once["ndcg"] == pytest.approx((1 + 0.1 * d3) / (1 + 0.1 * d2), abs=TOL)  # 0.987684
    assert once["exact_p@2"] == pytest.approx(0.5, abs=TOL) and once["irrelevant@2"] == 0.0
    assert once["n_judged"] == 4 and once["n_exact"] == 2  # counts stay per judged product
    # Text-only scorers tie duplicates exactly: a, b and c share the top score. K's first member
    # is at rank 1 with probability C(2,1)/C(3,2) = 2/3, else at rank 2.
    tied = run.with_columns(pl.Series("score", [1.0, 1.0, 1.0, 0.0]))
    row = ev.evaluate_frame(tied, qrels, cutoffs=(1,), clusters=clusters).row(0, named=True)
    dcg = (2 / 3 + d2 / 3) + 0.1 * (1 + d2 + d3) / 3
    assert row["ndcg"] == pytest.approx(dcg / (1 + 0.1 * d2), abs=TOL)
    assert row["exact_p@1"] == pytest.approx(2 / 3, abs=TOL)


def test_protocol_a_without_shared_clusters_is_the_per_product_metric():
    rng = random.Random(21)
    run, qrels = as_frames(random_queries(rng, 300, "mixed", unjudged=0.1, missing=0.1))
    kwargs = {"cutoffs": (1, 4, 10), "allow_missing": True, "allow_unjudged": True}
    plain = ev.evaluate_frame(run, qrels, **kwargs)
    products = set(run["product_id"].to_list()) | set(qrels["product_id"].to_list())
    for clusters in ({}, {p: f"own-{p}" for p in products}):
        other = ev.evaluate_frame(run, qrels, clusters=clusters, **kwargs)
        assert other.columns == plain.columns
        for column in plain.columns:
            gap = (plain[column].cast(pl.Float64) - other[column].cast(pl.Float64)).abs().max()
            assert gap is None or gap <= TOL, column


@pytest.mark.parametrize(
    "mapping",
    [
        {"a": None, "b": None},
        {"a": float("nan"), "b": float("nan")},
        {"a": np.float32("nan"), "b": "x"},
    ],
    ids=["none", "nan", "numpy-nan"],
)
def test_null_cluster_ids_are_refused(mapping):
    # str() would turn every one of them into the same real cluster name ("c:None", "c:nan").
    run, qrels = as_frames({1: [("a", 2.0, "E"), ("b", 1.0, "E")]})
    ranked = run.with_columns(pl.Series("rank", [1, 2], dtype=pl.Int32))
    with pytest.raises(ValueError, match="null"):
        ev.evaluate_retrieval(ranked, qrels, clusters=mapping)
    with pytest.raises(ValueError, match="null"):
        ev.evaluate_frame(run, qrels, clusters=mapping)


def test_cluster_ids_that_print_alike_are_refused_and_equal_ones_merge():
    run, qrels = as_frames({1: [("a", 2.0, "E"), ("b", 1.0, "E")]})
    with pytest.raises(ValueError, match="print alike"):
        ev.evaluate_frame(run, qrels, clusters={"a": 7, "b": "7"})
    frame_nan = pl.DataFrame({"product_id": ["a", "b"], "cluster_id": [float("nan")] * 2})
    with pytest.raises(ValueError, match="null"):
        ev.evaluate_frame(run, qrels, clusters=frame_nan)
    # 7 and numpy's 7 are one id: a and b merge, so only one Exact cluster sits in the top 2.
    same = ev.evaluate_frame(run, qrels, cutoffs=(2,), clusters={"a": 7, "b": np.int64(7)})
    assert same["exact_p@2"][0] == pytest.approx(0.5, abs=TOL)
    assert ev.evaluate_frame(run, qrels, cutoffs=(2,))["exact_p@2"][0] == 1.0


# ------------------------------------------------------------------------------ evaluate_flags


def test_flags_equal_the_mean_over_tie_orders():
    rng = random.Random("flags")
    rows, expected = [], {}
    for q in range(250):
        levels = rng.choice([[0.0], [0.0, 1.0], [2.0, 1.0, 0.0], [math.inf, -0.0, 0.0]])
        scored = [
            (f"q{q}p{j}", rng.choice(levels), rng.random() < 0.3) for j in range(rng.randint(1, 6))
        ]
        rows.extend((q, p, s, f) for p, s, f in scored)
        flags = {p: f for p, _, f in scored}
        orders = list(score_orders([(p, s) for p, s, _ in scored]))
        expected[q] = {"n_ranked": len(scored), "n_flagged": sum(flags.values())}
        for k in (1, 2, 4):
            hits = sum(any(flags[p] for p in order[:k]) for order in orders)
            expected[q][f"flagged@{k}"] = hits / len(orders)
            scores = [s for _, s, _ in scored]
            assert ev.flagged_at_k(scores, [f for *_, f in scored], k) == pytest.approx(
                hits / len(orders), abs=TOL
            )
    schema = {**RUN_SCHEMA, "flag": pl.Boolean}
    run = pl.DataFrame(rows, schema=schema, orient="row")
    assert_rows_match(ev.evaluate_flags(run, cutoffs=(1, 2, 4)), expected)
    with pytest.raises(ValueError, match="Boolean"):
        ev.evaluate_flags(run.with_columns(pl.col("flag").cast(pl.Int64)))
    with pytest.raises(ValueError, match="columns"):
        ev.evaluate_flags(run.drop("flag"))


def test_irrelevant_at_k_is_flagged_at_k_with_the_i_label():
    rng = random.Random(23)
    queries = random_queries(rng, 300, "mixed")
    run, qrels = as_frames(queries)
    frame = ev.evaluate_frame(run, qrels, cutoffs=(1, 4, 10))
    flagged = run.join(qrels, on=["query_id", "product_id"]).with_columns(
        (pl.col("esci_label") == "I").alias("is_irrelevant")
    )
    flags = ev.evaluate_flags(flagged, cutoffs=(1, 4, 10), flag="is_irrelevant")
    assert flags["query_id"].to_list() == frame["query_id"].to_list()
    assert flags["n_flagged"].to_list() == frame["n_irrelevant"].to_list()
    for k in (1, 4, 10):
        assert (flags[f"flagged@{k}"] - frame[f"irrelevant@{k}"]).abs().max() <= TOL


def test_bulk_path_is_fast_on_a_full_size_run():
    # A test-sized Protocol A run (~180k rows). Measured ~0.1 s on DONG; the bound only
    # catches an accidental per-query Python loop.
    rng = random.Random(0)
    run, qrels = as_frames(random_queries(rng, 9000, "light", max_n=39))
    assert run.height > 170_000
    start = time.perf_counter()
    ev.evaluate_frame(run, qrels)
    assert time.perf_counter() - start < 5.0


# ------------------------------------------------------------------------------- random anchor


def test_monte_carlo_random_through_the_bulk_path():
    rng = random.Random(0)
    n_queries = 4000
    queries = {}
    for q in range(n_queries):
        scores = list(range(len(LIST_20)))
        rng.shuffle(scores)
        queries[q] = [
            (f"p{j}", float(s), label) for j, (s, label) in enumerate(zip(scores, LIST_20))
        ]
    run, qrels = as_frames(queries)
    out = ev.evaluate_frame(run, qrels, cutoffs=(4, 10))
    gains = [LIN[label] for label in LIST_20]
    closed = {
        "ndcg": ev.expected_random_ndcg(gains),
        "ndcg@10": ev.expected_random_ndcg(gains, k=10),
        "exact_p@4": 9 / 20,
        "irrelevant@4": 1 - math.comb(17, 4) / math.comb(20, 4),
    }
    for column, expected in closed.items():
        standard_error = out[column].std() / math.sqrt(n_queries)
        assert abs(out[column].mean() - expected) < 4 * standard_error, column
    # An all-tied run is the same expectation, exactly.
    tied = ev.evaluate_frame(run.with_columns(pl.lit(0.0).alias("score")), qrels, cutoffs=(4, 10))
    for column, expected in closed.items():
        assert tied[column].min() == pytest.approx(expected, abs=TOL)
        assert tied[column].max() == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("table_name", list(ev.GAINS))
def test_all_tied_bulk_equals_closed_form(table_name):
    rng = random.Random(5)
    queries = random_queries(rng, 200, "tied", max_n=40)
    run, qrels = as_frames(queries)
    table = ev.GAINS[table_name]
    out = ev.evaluate_frame(run, qrels, gains=table, cutoffs=(10,))
    for row in out.iter_rows(named=True):
        gains = [table[lab] for _, _, lab in queries[row["query_id"]]]
        assert row["ndcg"] == pytest.approx(ev.expected_random_ndcg(gains), abs=TOL)
        assert row["ndcg@10"] == pytest.approx(ev.expected_random_ndcg(gains, k=10), abs=TOL)


# ------------------------------------------------------------------------------------ trec_eval


def test_matches_trec_eval_on_strict_rankings():
    pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = random.Random(42)
    queries = {}
    for q in range(400):
        n = rng.randint(1, 40)
        scores = rng.sample(range(10_000), n)  # distinct: trec_eval breaks ties by docno
        queries[q] = [
            (f"p{q}-{j}", float(s) / 7.0, rng.choice(ev.LABELS)) for j, s in enumerate(scores)
        ]
    run, qrels = as_frames(queries)
    trec_qrels = {str(q): {p: GRADES[lab] for p, _, lab in items} for q, items in queries.items()}
    trec_run = {str(q): {p: s for p, s, _ in items} for q, items in queries.items()}
    measures = pytrec_eval.RelevanceEvaluator(trec_qrels, {"ndcg", "ndcg_cut.4,10"}).evaluate(
        trec_run
    )
    out = ev.evaluate_frame(run, qrels, cutoffs=(4, 10))
    assert len(measures) == out.height
    for row in out.iter_rows(named=True):
        trec = measures[str(row["query_id"])]
        assert row["ndcg"] == pytest.approx(trec["ndcg"], abs=TOL)
        assert row["ndcg@4"] == pytest.approx(trec["ndcg_cut_4"], abs=TOL)
        assert row["ndcg@10"] == pytest.approx(trec["ndcg_cut_10"], abs=TOL)


def test_trec_eval_breaks_ties_by_docno_and_the_tie_aware_metric_does_not():
    # Why every metric here is tie-aware: on a constant-score run trec_eval's nDCG depends on
    # the product id strings (ties go to the larger docno first), not on the system.
    pytrec_eval = pytest.importorskip("pytrec_eval")
    run = {"q": {"a": 1.0, "b": 1.0}}
    favoured = pytrec_eval.RelevanceEvaluator({"q": {"b": 1, "a": 0}}, {"ndcg"}).evaluate(run)["q"][
        "ndcg"
    ]
    unlucky = pytrec_eval.RelevanceEvaluator({"q": {"a": 1, "b": 0}}, {"ndcg"}).evaluate(run)["q"][
        "ndcg"
    ]
    assert favoured == pytest.approx(1.0) and unlucky == pytest.approx(1 / math.log2(3))
    assert ev.ndcg([1.0, 1.0], [1.0, 0.0]) == pytest.approx(ev.ndcg([1.0, 1.0], [0.0, 1.0]))


# ---------------------------------------------------------------------------------- Protocol B


def retrieval_reference(ranked, judged, table, k_list, dcg_k, cluster_of):
    """One query's Protocol B metrics from the scalar functions plus explicit cluster crediting."""
    gain_of, exact, exact_or_sub = {}, set(), set()
    for product, label in judged.items():
        key = cluster_of(product)
        gain_of[key] = max(gain_of.get(key, 0.0), table[label])
        if label == "E":
            exact.add(key)
        if label in ("E", "S"):
            exact_or_sub.add(key)
    seen, lower, upper, flags = set(), [], [], []
    for product in ranked:
        key = cluster_of(product)
        flags.append(key in gain_of)
        if key in seen:
            lower.append(0.0)
            upper.append(0.0)
            continue
        seen.add(key)
        lower.append(gain_of.get(key, 0.0))
        upper.append(gain_of.get(key, table["E"]))
    ideal = ev.ideal_dcg(list(gain_of.values()), dcg_k)
    row = {
        "n_ret": len(ranked),
        "n_rel_e": len(exact),
        "n_rel_es": len(exact_or_sub),
        f"idcg@{dcg_k}": ideal,
        f"dcg@{dcg_k}_lower": ev.dcg(lower, dcg_k),
        f"dcg@{dcg_k}_upper": ev.dcg(upper, dcg_k),
        f"ndcg@{dcg_k}_lower": ev.dcg(lower, dcg_k) / ideal if ideal > 0 else 0.0,
        f"ndcg@{dcg_k}_upper": ev.dcg(upper, dcg_k) / ideal if ideal > 0 else 0.0,
        f"judged@{dcg_k}": sum(flags[:dcg_k]) / dcg_k,
    }
    keys = [cluster_of(p) for p in ranked]
    for k in k_list:
        row[f"pool_recall_e@{k}"] = ev.pool_recall_at_k(keys, exact, k) if exact else None
        row[f"pool_recall_es@{k}"] = (
            ev.pool_recall_at_k(keys, exact_or_sub, k) if exact_or_sub else None
        )
    return row


def random_retrieval(rng, n_queries=150, catalog=400):
    products = [f"P{i:04d}" for i in range(catalog)]
    judged, ranked = {}, {}
    for q in range(n_queries):
        pool = rng.sample(products, rng.randint(1, 20))
        judged[q] = {p: rng.choice("ESCI" if q % 5 else "SCI") for p in pool}
        if q % 17 == 0:
            ranked[q] = []  # the retriever returned nothing
            continue
        returned = rng.sample(products, rng.randint(1, 60))
        hits = rng.sample(pool, rng.randint(0, len(pool)))  # judged items the retriever found
        ranked[q] = list(dict.fromkeys(hits + returned))
        rng.shuffle(ranked[q])
    run = pl.DataFrame(
        [(q, p, float(-r), r) for q, items in ranked.items() for r, p in enumerate(items, start=1)],
        schema=RANK_SCHEMA,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, p, lab) for q, items in judged.items() for p, lab in items.items()],
        schema=QREL_SCHEMA,
        orient="row",
    )
    return run, qrels, ranked, judged, products


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_evaluate_retrieval_matches_scalar(seed, clustered):
    rng = random.Random(seed)
    run, qrels, ranked, judged, products = random_retrieval(rng)
    k_list = (1, 5, 10, 25)
    clusters = None
    cluster_of = lambda p: p
    if clustered:
        clusters = {p: f"K{rng.randint(0, 120)}" for p in rng.sample(products, 300)}
        cluster_of = lambda p: ("c", clusters[p]) if p in clusters else ("p", p)
    table = ev.GAINS[list(ev.GAINS)[seed]]
    out = ev.evaluate_retrieval(run, qrels, gains=table, k_list=k_list, clusters=clusters)
    expected = {
        q: retrieval_reference(ranked[q], judged[q], table, k_list, 10, cluster_of) for q in judged
    }
    assert_rows_match(out, expected)
    # Unjudged slots can only raise the upper bound.
    assert (out["dcg@10_lower"] <= out["dcg@10_upper"] + TOL).all()
    assert (out["ndcg@10_lower"] <= out["ndcg@10_upper"] + TOL).all()


@pytest.mark.parametrize("clustered", [False, True])
def test_retrieval_bounds_meet_when_the_top_10_is_judged(clustered):
    rng = random.Random(9)
    _, qrels, _, judged, products = random_retrieval(rng)
    # Rank only judged products, so no slot in the top 10 is unknown.
    run = pl.DataFrame(
        [
            (q, p, float(-r), r)
            for q, items in judged.items()
            for r, p in enumerate(rng.sample(sorted(items), len(items)), start=1)
        ],
        schema=RANK_SCHEMA,
        orient="row",
    )
    clusters = {p: rng.randint(0, 150) for p in products} if clustered else None
    out = ev.evaluate_retrieval(run, qrels, k_list=(10,), clusters=clusters)
    assert (out["dcg@10_lower"] - out["dcg@10_upper"]).abs().max() <= TOL
    full = out.filter(pl.col("n_ret") >= 10)
    assert full.height > 0 and (full["judged@10"] == 1.0).all()


def test_cluster_crediting_by_hand():
    d2, d3, d4 = 1 / math.log2(3), 0.5, 1 / math.log2(5)
    qrels = pl.DataFrame(
        [(1, "a", "E"), (1, "b", "E"), (1, "c", "S"), (1, "x", "I")],
        schema=QREL_SCHEMA,
        orient="row",
    )
    # d is unjudged; with clusters it is a copy of the judged-E pair {a, b}.
    run = pl.DataFrame(
        [(1, "d", 4.0, 1), (1, "a", 3.0, 2), (1, "b", 2.0, 3), (1, "c", 1.0, 4)],
        schema=RANK_SCHEMA,
        orient="row",
    )
    plain = ev.evaluate_retrieval(run, qrels, k_list=(1, 2, 10)).row(0, named=True)
    assert plain["dcg@10_lower"] == pytest.approx(d2 + d3 + 0.1 * d4)
    assert plain["dcg@10_upper"] == pytest.approx(1.0 + d2 + d3 + 0.1 * d4)
    assert plain["idcg@10"] == pytest.approx(1.0 + d2 + 0.1 * d3)
    assert plain["pool_recall_e@2"] == pytest.approx(0.5)
    assert plain["judged@10"] == pytest.approx(0.3)

    clustered = ev.evaluate_retrieval(
        run, qrels, k_list=(1, 2, 10), clusters={"a": 7, "b": 7, "d": 7}
    ).row(0, named=True)
    # The cluster earns E once, at d's rank 1; a and b are repeats and earn nothing.
    assert clustered["dcg@10_lower"] == pytest.approx(1.0 + 0.1 * d4)
    assert clustered["dcg@10_upper"] == clustered["dcg@10_lower"]
    # One gain per judged cluster in the ideal: {a, b, d} = E, c = S, x = I.
    assert clustered["idcg@10"] == pytest.approx(1.0 + 0.1 * d2)
    assert clustered["n_rel_e"] == 1 and clustered["n_rel_es"] == 2
    assert clustered["pool_recall_e@1"] == pytest.approx(1.0)
    assert clustered["pool_recall_es@1"] == pytest.approx(0.5)
    assert clustered["judged@10"] == pytest.approx(0.4)  # d is judged through its cluster


def test_conflicting_cluster_labels_take_the_best_judged_label():
    qrels = pl.DataFrame([(1, "a", "I"), (1, "b", "E")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame([(1, "a", 1.0, 1)], schema=RANK_SCHEMA, orient="row")
    row = ev.evaluate_retrieval(run, qrels, k_list=(1,), clusters={"a": "k", "b": "k"}).row(
        0, named=True
    )
    assert row["dcg@10_lower"] == pytest.approx(1.0) and row["pool_recall_e@1"] == pytest.approx(
        1.0
    )


def test_a_query_with_no_results_scores_zero():
    qrels = pl.DataFrame([(1, "a", "E"), (2, "b", "E")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame([(1, "a", 1.0, 1)], schema=RANK_SCHEMA, orient="row")
    out = ev.evaluate_retrieval(run, qrels, k_list=(10,))
    empty = out.filter(pl.col("query_id") == 2).row(0, named=True)
    assert empty["n_ret"] == 0 and empty["pool_recall_e@10"] == 0.0
    assert empty["dcg@10_upper"] == 0.0 and empty["judged@10"] == 0.0


@pytest.mark.parametrize(
    "ranks",
    [[1, 3], [0, 1], [1, 1], [2, 3], [1, 1, 3]],
    ids=["gap", "zero", "duplicate", "not-from-1", "duplicate-with-max-n"],
)
def test_bad_ranks_are_refused(ranks):
    qrels = pl.DataFrame([(1, "a", "E")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame(
        [(1, f"p{i}", float(-r), r) for i, r in enumerate(ranks)], schema=RANK_SCHEMA, orient="row"
    )
    with pytest.raises(ValueError, match="1..n"):
        ev.evaluate_retrieval(run, qrels)


def test_unjudged_retrieval_aggregate_excludes_queries_without_relevant_items():
    qrels = pl.DataFrame([(1, "a", "E"), (2, "b", "I")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame([(1, "a", 1.0, 1), (2, "b", 1.0, 1)], schema=RANK_SCHEMA, orient="row")
    summary = ev.aggregate(ev.evaluate_retrieval(run, qrels, k_list=(10,)))
    assert summary["n"] == 2 and summary["n_zero_idcg"] == 1 and summary["n_no_results"] == 0
    assert summary["excluded"] == {"pool_recall_e@10": 1, "pool_recall_es@10": 1}
    assert summary["pool_recall_e@10"] == pytest.approx(1.0)


def test_protocol_c_matches_trec_eval_at_the_track_settings():
    # Protocol C (TREC 2023 Product Search): NIST grades 0-3, trec_eval's default gain = grade,
    # and grades 3 and 2 relevant for binary metrics (relevance_level=2). Through TREC_LABELS and
    # TREC_GAINS, ndcg@10_lower is ndcg_cut_10 and pool_recall_es@k is recall_k, on strict runs
    # capped at depth 100 that miss judged products and return unjudged ones.
    pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = random.Random("protocol-c")
    grades, served = {}, {}
    for q in range(200):
        pool = [f"q{q}d{j}" for j in range(rng.randint(5, 60))]
        grades[q] = {d: rng.choice((0, 0, 1, 2, 3)) for d in pool}
        grades[q][pool[0]] = rng.choice((2, 3))  # the track judged queries with a relevant item
        returned = rng.sample(pool, rng.randint(0, len(pool)))
        returned += [f"q{q}u{j}" for j in range(rng.randint(1, 80))]
        rng.shuffle(returned)
        served[q] = returned[:100]
    scores = {
        q: {d: float(len(items) - r) for r, d in enumerate(items)} for q, items in served.items()
    }
    run = pl.DataFrame(
        [(q, d, scores[q][d], r) for q, items in served.items() for r, d in enumerate(items, 1)],
        schema=RANK_SCHEMA,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, d, ev.TREC_LABELS[g]) for q, items in grades.items() for d, g in items.items()],
        schema=QREL_SCHEMA,
        orient="row",
    )
    out = ev.evaluate_retrieval(run, qrels, gains=ev.TREC_GAINS, k_list=(10, 100), dcg_k=10)
    trec_qrels = {str(q): items for q, items in grades.items()}
    trec_run = {str(q): items for q, items in scores.items()}
    measures = {"ndcg_cut.10", "recall.10,100"}
    trec = pytrec_eval.RelevanceEvaluator(trec_qrels, measures, relevance_level=2).evaluate(
        trec_run
    )
    level_1 = pytrec_eval.RelevanceEvaluator(trec_qrels, measures).evaluate(trec_run)
    assert out.height == len(trec) == 200
    for row in out.iter_rows(named=True):
        theirs = trec[str(row["query_id"])]
        assert row["ndcg@10_lower"] == pytest.approx(theirs["ndcg_cut_10"], abs=TOL)
        assert row["pool_recall_es@10"] == pytest.approx(theirs["recall_10"], abs=TOL)
        assert row["pool_recall_es@100"] == pytest.approx(theirs["recall_100"], abs=TOL)
    # The relevance level matters: at trec_eval's default (grade >= 1) recall differs.
    assert any(
        abs(row["pool_recall_es@100"] - level_1[str(row["query_id"])]["recall_100"]) > 1e-6
        for row in out.iter_rows(named=True)
    )


# ---------------------------------------------------------------------------- Protocol B ties


def served_orders(served):
    """Every order the scores allow for a served list [(product, score)].

    A tie group is a run of consecutive equal scores: it keeps its place in the served order and
    its members permute freely. Equal scores that are not neighbours do not tie.
    """
    groups = []
    for product, score in served:
        if groups and groups[-1][0] == score:
            groups[-1][1].append(product)
        else:
            groups.append((score, [product]))
    for parts in itertools.product(*(itertools.permutations(members) for _, members in groups)):
        yield [p for part in parts for p in part]


def tied_share(served, k):
    """Share of the top k slots that sit in a run of 2+ consecutive equal scores."""
    scores = [s for _, s in served]
    tied = [
        (i > 0 and scores[i] == scores[i - 1])
        or (i + 1 < len(scores) and scores[i] == scores[i + 1])
        for i in range(len(scores))
    ]
    return sum(tied[:k]) / k


def mean_rows(rows):
    """Mean of each key over per-order reference rows; None stays None (undefined recall)."""
    out = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        out[key] = None if values[0] is None else math.fsum(values) / len(values)
    return out


def n_orders(served):
    """How many orders the ties of a served list allow: the product of its runs' factorials."""
    runs = [len(list(group)) for _, group in itertools.groupby(s for _, s in served)]
    return math.prod(math.factorial(n) for n in runs)


def random_tied_retrieval(rng, n_queries, products, max_orders=720):
    """{q: served [(product, score)]} with heavy ties, and {q: {product: label}}.

    Half the lists have scores sorted best first; the other half are in arbitrary order, like a
    pipeline whose score column mixes stages, so equal scores can sit apart.
    """
    served, judged = {}, {}
    while len(served) < n_queries:
        q = len(served)
        items = rng.sample(products, rng.randint(1, 8))
        levels = rng.choice([[0.0], [0.0, 1.0], [-0.0, 0.0, 2.0], [math.inf, 1.0], [3.0, 2.0, 1.0]])
        scores = [rng.choice(levels) for _ in items]
        if q % 2 == 0:
            scores.sort(reverse=True)
        candidate = list(zip(items, scores))
        if n_orders(candidate) > max_orders:
            continue
        pool = rng.sample(products, rng.randint(1, 8))
        judged[q] = {p: rng.choice("ESCII") for p in pool}
        served[q] = candidate
    return served, judged


def frames_from_served(served, judged):
    run = pl.DataFrame(
        [(q, p, s, r) for q, items in served.items() for r, (p, s) in enumerate(items, start=1)],
        schema=RANK_SCHEMA,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, p, lab) for q, items in judged.items() for p, lab in items.items()],
        schema=QREL_SCHEMA,
        orient="row",
    )
    return run, qrels


@pytest.mark.parametrize(
    ("k_list", "dcg_k"), [((1, 2, 3, 5, 8), 4), ((1, 3), 2)], ids=["deep", "shallow"]
)
@pytest.mark.parametrize("cluster_mode", ["none", "dict", "frame"])
def test_protocol_b_ties_equal_the_mean_over_every_order_the_scores_allow(
    cluster_mode, k_list, dcg_k
):
    # Every metric is the mean over the orders the ties allow, each order scored by a plain rank
    # walk. With clusters, several members of one cluster often share a tie group, which
    # exercises the first-member order statistic C(g-j-1, m-1) / C(g, m). The shallow cutoffs
    # make tie groups straddle the deepest cutoff, which must keep them whole.
    rng = random.Random(f"b-ties/{cluster_mode}")
    products = [f"P{i:02d}" for i in range(24)]
    served, judged = random_tied_retrieval(rng, 160, products)
    run, qrels = frames_from_served(served, judged)
    clusters, cluster_of = None, (lambda p: p)
    if cluster_mode != "none":
        mapping = {p: f"K{rng.randint(0, 7)}" for p in products if rng.random() < 0.8}
        cluster_of = lambda p: ("c", mapping[p]) if p in mapping else ("p", p)
        clusters = mapping
        if cluster_mode == "frame":
            clusters = pl.DataFrame(
                {"product_id": list(mapping), "cluster_id": list(mapping.values())}
            )
    out = ev.evaluate_retrieval(run, qrels, k_list=k_list, clusters=clusters, dcg_k=dcg_k)
    expected = {}
    for q, items in served.items():
        rows = [
            retrieval_reference(order, judged[q], LIN, k_list, dcg_k, cluster_of)
            for order in served_orders(items)
        ]
        expected[q] = {**mean_rows(rows), f"tied@{dcg_k}": tied_share(items, dcg_k)}
    assert_rows_match(out, expected)
    assert out[f"tied@{dcg_k}"].max() > 0  # ties really reached the top dcg_k


def test_protocol_b_ties_rank_scores_the_served_order_as_given():
    rng = random.Random("b-ties/rank")
    products = [f"P{i:02d}" for i in range(24)]
    served, judged = random_tied_retrieval(rng, 80, products)
    run, qrels = frames_from_served(served, judged)
    out = ev.evaluate_retrieval(run, qrels, k_list=(1, 3), dcg_k=4, ties="rank")
    expected = {
        q: {
            **retrieval_reference([p for p, _ in items], judged[q], LIN, (1, 3), 4, lambda p: p),
            "tied@4": 0.0,
        }
        for q, items in served.items()
    }
    assert_rows_match(out, expected)
    # Without ties to resolve, the score column is not needed at all.
    assert out.equals(
        ev.evaluate_retrieval(run.drop("score"), qrels, k_list=(1, 3), dcg_k=4, ties="rank")
    )
    with pytest.raises(ValueError, match="ties='rank'"):
        ev.evaluate_retrieval(run.drop("score"), qrels)
    with pytest.raises(ValueError, match="ties must be"):
        ev.evaluate_retrieval(run, qrels, ties="product_id")


def test_protocol_b_tie_rule_by_hand():
    d = [1 / math.log2(r + 1) for r in range(1, 13)]
    qrels = pl.DataFrame(
        [(1, "a", "E"), (1, "b", "I"), (1, "e", "E"), (1, "f", "S")],
        schema=QREL_SCHEMA,
        orient="row",
    )
    # a and b tie at ranks 1-2; c (unjudged) is alone at 3; d (unjudged) and e tie at 4-5; ranks
    # 6-8 are strictly scored filler. Scores 5.0 reappear at rank 6 without tying ranks 1-2,
    # because only neighbours tie.
    run = pl.DataFrame(
        [
            (1, "a", 5.0, 1),
            (1, "b", 5.0, 2),
            (1, "c", 4.0, 3),
            (1, "d", 3.0, 4),
            (1, "e", 3.0, 5),
            (1, "f", 5.0, 6),
            (1, "g", 1.0, 7),
            (1, "h", 0.5, 8),
        ],
        schema=RANK_SCHEMA,
        orient="row",
    )
    row = ev.evaluate_retrieval(run, qrels, k_list=(1, 4, 5), dcg_k=4).row(0, named=True)
    # a is at rank 1 or 2; e is at rank 4 or 5, and only rank 4 counts at k = 4.
    assert row["dcg@4_lower"] == pytest.approx((d[0] + d[1]) / 2 + d[3] / 2, abs=TOL)
    # Upper bound: c earns the E gain at rank 3; d earns it at rank 4 or 5.
    upper = (d[0] + d[1]) / 2 + d[2] + d[3] / 2 + d[3] / 2
    assert row["dcg@4_upper"] == pytest.approx(upper, abs=TOL)
    assert row["pool_recall_e@1"] == pytest.approx(0.25, abs=TOL)  # half of a, of 2 E's
    assert row["pool_recall_e@4"] == pytest.approx(0.75, abs=TOL)
    assert row["pool_recall_e@5"] == pytest.approx(1.0, abs=TOL)
    assert row["pool_recall_es@5"] == pytest.approx(2 / 3, abs=TOL)  # f (S) sits at rank 6
    assert row["judged@4"] == pytest.approx((2 + 0.5) / 4, abs=TOL)
    assert row["tied@4"] == pytest.approx(3 / 4, abs=TOL)  # ranks 1, 2 and 4


def test_protocol_b_duplicate_members_tied_with_each_other():
    # a and b are one content cluster (judged E), tied with c (unjudged) at ranks 1-3. The
    # cluster's first member is at rank 1 with P = 2/3 (C(2,1)/C(3,2)) and rank 2 with P = 1/3.
    qrels = pl.DataFrame([(1, "a", "E"), (1, "b", "E")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame(
        [(1, "a", 2.0, 1), (1, "b", 2.0, 2), (1, "c", 2.0, 3)], schema=RANK_SCHEMA, orient="row"
    )
    clustered = ev.evaluate_retrieval(run, qrels, k_list=(1, 2), clusters={"a": "K", "b": "K"})
    row = clustered.row(0, named=True)
    first = 2 / 3 + (1 / 3) / math.log2(3)
    assert row["dcg@10_lower"] == pytest.approx(first, abs=TOL)
    # c is unjudged: under the upper bound it earns E at the mean discount of the group.
    mean3 = (1 + 1 / math.log2(3) + 0.5) / 3
    assert row["dcg@10_upper"] == pytest.approx(first + mean3, abs=TOL)
    assert row["pool_recall_e@1"] == pytest.approx(2 / 3, abs=TOL)
    assert row["pool_recall_e@2"] == pytest.approx(1.0, abs=TOL)  # 1 - C(1,2)/C(3,2)
    assert row["idcg@10"] == pytest.approx(1.0, abs=TOL) and row["n_rel_e"] == 1
    assert row["judged@10"] == pytest.approx(0.2, abs=TOL) and row["tied@10"] == 0.3


def test_protocol_b_keeps_a_tie_group_whole_across_the_deepest_cutoff():
    # Ranks 2-5 tie; k = 3 is the deepest cutoff, so the group straddles it: 2 of its 4
    # positions are inside. Dropping ranks past the cutoff before grouping would shrink the
    # group to 2 and give the E at rank 2-5 a recall of 1 instead of 1/2.
    qrels = pl.DataFrame([(1, "e", "E")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame(
        [(1, "x", 9.0, 1), (1, "e", 1.0, 2), (1, "y", 1.0, 3), (1, "z", 1.0, 4), (1, "w", 1.0, 5)],
        schema=RANK_SCHEMA,
        orient="row",
    )
    row = ev.evaluate_retrieval(run, qrels, k_list=(3,), dcg_k=2).row(0, named=True)
    assert row["pool_recall_e@3"] == pytest.approx(0.5, abs=TOL)
    assert row["dcg@2_lower"] == pytest.approx(0.25 / math.log2(3), abs=TOL)


def test_protocol_b_shuffles_and_cluster_renames_change_no_bit():
    rng = random.Random("b-ties/invariance")
    products = [f"P{i:02d}" for i in range(24)]
    served, judged = random_tied_retrieval(rng, 200, products, max_orders=10**9)
    run, qrels = frames_from_served(served, judged)
    mapping = {p: f"K{rng.randint(0, 7)}" for p in products}
    base = ev.evaluate_retrieval(run, qrels, k_list=(1, 3, 8), clusters=mapping)
    shuffled = ev.evaluate_retrieval(
        run.sample(fraction=1.0, shuffle=True, seed=3),
        qrels.sample(fraction=1.0, shuffle=True, seed=4),
        k_list=(1, 3, 8),
        clusters={p: f"other-{c}" for p, c in mapping.items()},
    )
    assert base.equals(shuffled)
    plain = ev.evaluate_retrieval(run, qrels, k_list=(1, 3, 8))
    assert plain.equals(ev.evaluate_retrieval(run, qrels, k_list=(1, 3, 8), clusters={}))


def test_a_run_that_covers_no_judged_query_is_refused():
    # A wrong split or a query_id format mismatch used to score 0 everywhere, silently.
    qrels = pl.DataFrame([(1, "a", "E"), (2, "b", "S")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame([(7, "a", 1.0, 1)], schema=RANK_SCHEMA, orient="row")
    with pytest.raises(ValueError, match="returned nothing for any of the 2 judged queries"):
        ev.evaluate_retrieval(run, qrels)
    out = ev.evaluate_retrieval(run, qrels, k_list=(10,), allow_empty=True)
    assert out["n_ret"].to_list() == [0, 0]
    for column in ("dcg@10_lower", "dcg@10_upper", "judged@10", "tied@10"):
        assert out[column].dtype == pl.Float64 and out[column].to_list() == [0.0, 0.0]
    summary = ev.aggregate(out)
    assert summary["n_no_results"] == 2 and summary["dcg@10_lower"] == 0.0


# ---------------------------------------------------------------------------------- edge cases


def test_one_candidate():
    run, qrels = as_frames({1: [("a", 0.3, "E")], 2: [("b", 0.3, "I")]})
    out = {row["query_id"]: row for row in ev.evaluate_frame(run, qrels).iter_rows(named=True)}
    assert out[1]["ndcg"] == 1.0 and out[1]["irrelevant@4"] == 0.0 and out[1]["exact_p@4"] == 0.25
    assert out[2]["ndcg"] == 0.0 and out[2]["irrelevant@4"] == 1.0 and out[2]["exact_p@4"] is None


def test_all_irrelevant_query_scores_zero_and_is_reported():
    run, qrels = as_frames({1: [("a", 2.0, "I"), ("b", 1.0, "I")], 2: [("c", 1.0, "E")]})
    out = ev.evaluate_frame(run, qrels)
    assert out["ndcg"].to_list() == [0.0, 1.0]
    summary = ev.aggregate(out)
    assert summary["n"] == 2 and summary["n_zero_idcg"] == 1
    assert summary["ndcg"] == pytest.approx(0.5)  # kept in the mean, as trec_eval does
    assert summary["excluded"] == {"exact_p@4": 1, "exact_p@10": 1}
    assert summary["exact_p@4"] == pytest.approx(0.25)


def test_cutoff_beyond_the_list():
    scores, labels = [3.0, 2.0, 2.0], ["E", "I", "S"]
    gains = [LIN[label] for label in labels]
    assert ev.ndcg(scores, gains, k=50) == pytest.approx(ev.ndcg(scores, gains), abs=TOL)
    assert ev.exact_precision_at_k(scores, labels, 50) == pytest.approx(1 / 50)
    assert ev.irrelevant_at_k(scores, labels, 50) == 1.0
    assert ev.expected_random_ndcg(gains, k=50) == pytest.approx(
        ev.expected_random_ndcg(gains), abs=TOL
    )
    run, qrels = as_frames({1: [("a", 3.0, "E"), ("b", 2.0, "I"), ("c", 2.0, "S")]})
    row = ev.evaluate_frame(run, qrels, cutoffs=(50,)).row(0, named=True)
    assert row["ndcg@50"] == pytest.approx(row["ndcg"], abs=TOL) and row[
        "exact_p@50"
    ] == pytest.approx(1 / 50)


def test_empty_and_degenerate_scalar_inputs():
    assert ev.expected_random_ndcg([]) == 0.0
    assert ev.ndcg([], [], judged_gains=[1.0]) == 0.0
    assert ev.exact_precision_at_k([], [], 4) == 0.0
    assert ev.irrelevant_at_k([], [], 4) == 0.0
    assert ev.dcg([1.0, 1.0], k=1) == 1.0
    with pytest.raises(ValueError):
        ev.pool_recall_at_k(["a"], set(), 1)
    with pytest.raises(ValueError):
        ev.discount(0)
    with pytest.raises(ValueError):
        ev.dcg([1.0], k=0)
    with pytest.raises(ValueError):
        ev.ndcg([float("nan"), 1.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        ev.expected_dcg([1.0], [1.0, 0.0])


def test_pool_recall_counts_a_repeated_id_once():
    assert ev.pool_recall_at_k(["a", "a", "b"], {"a", "c"}, k=2) == pytest.approx(0.5)


def test_bad_frames_are_refused():
    run, qrels = as_frames({1: [("a", 1.0, "E"), ("b", 0.5, "S")]})
    with pytest.raises(ValueError, match="labels"):
        ev.evaluate_frame(run, qrels.with_columns(pl.lit("X").alias("esci_label")))
    with pytest.raises(ValueError, match="NaN"):
        ev.evaluate_frame(run.with_columns(pl.lit(float("nan")).alias("score")), qrels)
    with pytest.raises(ValueError, match="duplicate"):
        ev.evaluate_frame(pl.concat([run, run]), qrels)
    with pytest.raises(ValueError, match="duplicate"):
        ev.evaluate_frame(run, pl.concat([qrels, qrels]))
    with pytest.raises(ValueError, match="columns"):
        ev.evaluate_frame(run.drop("score"), qrels)
    with pytest.raises(ValueError, match="cutoffs"):
        ev.evaluate_frame(run, qrels, cutoffs=(4, 4))
    with pytest.raises(ValueError, match="gain"):
        ev.evaluate_frame(run, qrels, gains={"E": 1.0, "S": 0.1})
    with pytest.raises(ValueError, match="non-negative"):
        ev.evaluate_frame(run, qrels, gains={"E": 1.0, "S": -0.1, "C": 0.0, "I": 0.0})


# ------------------------------------------------------------------------ anchor command (L0)


def test_week_one_gate_needs_tolerance_and_closest():
    from esci_search.commands import anchor

    near = {
        "linear_corrected": 0.7490,
        "linear_swapped": 0.7150,
        "exp_corrected": 0.7380,
        "exp_swapped": 0.7120,
    }
    verdict = anchor.gate(near)
    assert verdict["pass"] is True and verdict["verdict"] == "PASS"
    assert verdict["n_within_tolerance"] == 1
    miss = anchor.gate({**near, "linear_corrected": 0.7483 + 0.0030001})  # never round a pass
    assert miss["pass"] is False and miss["verdict"] == "FAIL"
    # Plan 2.8: two tables inside the tolerance leave the call to the week-3 L4 diagnostic,
    # whichever of them is closer.
    for rival in (0.7484, 0.7510):
        two = anchor.gate({**near, "exp_corrected": rival})
        assert two["n_within_tolerance"] == 2
        assert two["pass"] is None and two["verdict"] == "DEFERRED" and "week-3 L4" in two["reason"]
    assert not anchor.gate({**near, "exp_corrected": 0.7484})["linear_corrected_is_closest"]
    # Two rivals inside the tolerance cannot rescue a linear_corrected outside it.
    far = {**near, "linear_corrected": 0.7600, "exp_corrected": 0.7484, "exp_swapped": 0.7490}
    assert anchor.gate(far)["verdict"] == "FAIL"


def test_anchor_test_path_uses_the_declared_exception_and_merges(tmp_path, monkeypatch, capsys):
    # The sealed read is replaced by a synthetic frame: this checks the code path without
    # touching sealed/ or the ledger.
    import argparse
    import json

    from esci_search import sealing
    from esci_search.commands import anchor

    calls = []
    _, fake = as_frames(
        {q: [(f"p{j}", 0.0, lab) for j, lab in enumerate(LIST_20)] for q in range(3)}
    )
    notes = []
    monkeypatch.setattr(
        sealing,
        "open_test_qrels",
        lambda purpose, **kw: calls.append(purpose) or notes.append(kw.get("note", "")) or fake,
    )
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path)
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "locks" / ".gpu.lock"))
    (tmp_path / "anchors.json").write_text(
        json.dumps({"zero_shot": {"test": 0.8292}, "closed_form_random": {"dev": {"kept": True}}}),
        encoding="utf-8",
    )

    assert anchor._random(argparse.Namespace(split="test")) == 0
    assert calls == ["anchor:closed-form-random"]
    # The ledger note names every number the read produces, label-only baselines included.
    assert "Irrelevant@4" in notes[0] and "Exact-precision@4" in notes[0]
    saved = json.loads((tmp_path / "anchors.json").read_text(encoding="utf-8"))
    assert saved["zero_shot"] == {"test": 0.8292} and saved["closed_form_random"]["dev"] == {
        "kept": True
    }
    entry = saved["closed_form_random"]["test"]
    gains = [LIN[label] for label in LIST_20]
    assert entry["ndcg"]["linear_corrected"] == pytest.approx(
        ev.expected_random_ndcg(gains), abs=TOL
    )
    # LIST_20's 0.7695 is 0.021 from 0.7483. Two other tables land inside the tolerance (the
    # swapped ones), but a linear_corrected outside it fails regardless.
    assert entry["gate"]["pass"] is False and entry["gate"]["verdict"] == "FAIL"
    assert "-> FAIL" in capsys.readouterr().out


# ------------------------------------------------------------------------------ real dev data

DEV = config.prepared_dir() / "us_train_dev.parquet"
needs_dev = pytest.mark.skipif(
    not DEV.exists(), reason="prepared data missing (uv run esci data prepare)"
)


@pytest.mark.data
@needs_dev
def test_dev_closed_form_random_equals_all_tied_bulk_run():
    from esci_search import runs

    qrels = runs.labels("dev")
    tied = qrels.select("query_id", "product_id", pl.lit(0.0).alias("score"))
    out = ev.evaluate_frame(tied, qrels, cutoffs=(10,))
    labels = (
        qrels.group_by("query_id")
        .agg(pl.col("esci_label"))
        .sort("query_id")["esci_label"]
        .to_list()
    )
    closed = [ev.expected_random_ndcg([LIN[x] for x in lab]) for lab in labels]
    closed_10 = [ev.expected_random_ndcg([LIN[x] for x in lab], k=10) for lab in labels]
    assert max(abs(a - b) for a, b in zip(out["ndcg"].to_list(), closed)) <= TOL
    assert max(abs(a - b) for a, b in zip(out["ndcg@10"].to_list(), closed_10)) <= TOL


@pytest.mark.data
@needs_dev
def test_dev_random_strict_run_matches_trec_eval():
    pytrec_eval = pytest.importorskip("pytrec_eval")
    from esci_search import runs

    qrels = runs.labels("dev")
    run = qrels.select("query_id", "product_id").with_columns(
        pl.Series(
            "score",
            random.Random(0).sample(range(10 * qrels.height), qrels.height),
            dtype=pl.Float64,
        )
    )
    out = ev.evaluate_frame(run, qrels, cutoffs=(10,))
    trec_qrels, trec_run = {}, {}
    for q, p, label in qrels.iter_rows():
        trec_qrels.setdefault(str(q), {})[p] = GRADES[label]
    for q, p, s in run.iter_rows():
        trec_run.setdefault(str(q), {})[p] = s
    trec = pytrec_eval.RelevanceEvaluator(trec_qrels, {"ndcg", "ndcg_cut.10"}).evaluate(trec_run)
    worst = max(
        max(
            abs(row["ndcg"] - trec[str(row["query_id"])]["ndcg"]),
            abs(row["ndcg@10"] - trec[str(row["query_id"])]["ndcg_cut_10"]),
        )
        for row in out.iter_rows(named=True)
    )
    assert worst <= TOL


@pytest.mark.data
@needs_dev
def test_dev_cluster_once_moves_only_queries_that_hold_a_duplicate_pair():
    # The sensitivity row on real data: with the audit's content clusters, only the 84 dev
    # queries that hold two judged products of one cluster can change, and per-product numbers
    # are untouched by the option's existence.
    from esci_search import runs

    path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    if not path.exists() or not runs.run_exists("A", "dev", "L4-readme-s1"):
        pytest.skip("needs the audit's dup_clusters.parquet and the L4-readme-s1 dev run")
    clusters = pl.read_parquet(path, columns=["product_id", "cluster_id"])
    qrels = runs.labels("dev")
    run = runs.read_run("A", "dev", "L4-readme-s1")
    plain = ev.evaluate_frame(run, qrels)
    once = ev.evaluate_frame(run, qrels, clusters=clusters)
    held = set(
        qrels.join(clusters, on="product_id", how="left")
        .group_by("query_id", "cluster_id")
        .len()
        .filter(pl.col("len") > 1)["query_id"]
        .to_list()
    )
    assert len(held) == 84
    metrics = [c for c in plain.columns if c != "query_id" and not c.startswith("n_")]
    moved = set()
    for column in metrics:
        a, b = plain[column].fill_null(-1.0), once[column].fill_null(-1.0)
        moved |= set(plain.filter((a - b).abs() > 1e-12)["query_id"].to_list())
    assert moved and moved <= held, sorted(moved - held)[:5]
    assert once["n_judged"].equals(plain["n_judged"])
