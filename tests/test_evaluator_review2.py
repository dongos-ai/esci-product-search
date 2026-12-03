"""Adversarial review of evaluator.py's bulk path, Protocol B, aggregate() and the anchor command.

Agent-written (2026-10-28). A second reviewer's tests, written from the plan (sections 2.2, 2.5,
2.6) and docs/architecture.md rather than from the module's own scalar functions:

- Protocol A: evaluate_frame against an independent reference (order statistics per score value,
  exact fractions, no row sort), against brute force over every tie-consistent ordering, and
  under the invariances the plan's perturbation test relies on. Inputs include +-inf, -0.0,
  subnormals, adjacent floats, k from 1 to 1,000, missing judged rows and unjudged rows.
- Protocol B: evaluate_retrieval against an independent rank walk with cluster crediting, the
  bound and recall properties, and agreement with Protocol A on fully judged strict rankings.
- aggregate(): means and exclusion counts against math.fsum.
- Speed at test size, and the anchor command's split discipline.

Two tests pin requirements the first version missed (both fixed 2026-10-28):
- test_protocol_b_metrics_are_tie_aware: architecture.md says every metric is tie-aware, but
  evaluate_retrieval read only the rank column, so two runs with identical scores but different
  tie-breaks got different numbers.
- test_protocol_a_can_credit_each_cluster_once: plan 2.2 says to credit each content cluster once
  in evaluation (results/audit.md tells readers it does), but evaluate_frame had no such option.
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import json
import math
import random
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from esci_search import config
from esci_search import evaluator as ev

TOL = 1e-12
RUN = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
QRELS = {"query_id": pl.Int64, "product_id": pl.String, "esci_label": pl.String}
RANKED = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64, "rank": pl.Int32}
# The four project tables plus one where I earns gain, so all-I queries have IDCG > 0.
TABLES = {**ev.GAINS, "custom_i_positive": {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.5}}
SPECIAL = [0.0, -0.0, 1.0, math.nextafter(1.0, 2.0), math.inf, -math.inf, 5e-324, -5e-324, 1e308]
CUTOFFS = (1, 2, 3, 4, 5, 9, 10, 11, 16, 20, 95, 187, 188, 189, 1000)


def disc(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def close(got, want, tol=TOL) -> bool:
    return got is not None and abs(got - want) <= tol * max(1.0, abs(want))


def assert_rows(frame: pl.DataFrame, expected: dict, tol=TOL) -> None:
    assert frame["query_id"].to_list() == sorted(expected)
    for row in frame.iter_rows(named=True):
        for key, want in expected[row["query_id"]].items():
            got = row[key]
            if want is None:
                assert got is None, (row["query_id"], key, got)
            else:
                assert close(got, want, tol), (row["query_id"], key, got, want)


# ------------------------------------------------------------------- Protocol A reference


def reference_a(scored, judged, table, cutoffs):
    """One query's Protocol A metrics from order statistics, with no row sort and no tie groups.

    scored: [(product_id, score)]; judged: {product_id: label}. An item whose score is beaten by
    `above` items and shared by `count` items sits uniformly at positions above+1 .. above+count.
    Exact-precision and Irrelevant are exact fractions; P(no I in the top k) is a product over
    every score value of the hypergeometric chance that its top-k slots hold none of its I's.
    """
    count = Counter(s for _, s in scored)
    above = {v: sum(c for w, c in count.items() if w > v) for v in count}
    gains = defaultdict(list)
    n_e, n_i = Counter(), Counter()
    for p, s in scored:
        label = judged.get(p)
        gains[s].append(table[label] if label is not None else 0.0)
        n_e[s] += label == "E"
        n_i[s] += label == "I"

    def slots(v, k):  # how many of value v's positions lie within the top k
        return count[v] if k is None else max(0, min(count[v], k - above[v]))

    def expected_dcg(k):
        return math.fsum(
            math.fsum(gains[v])
            * math.fsum(disc(above[v] + j) for j in range(1, slots(v, k) + 1))
            / count[v]
            for v in count
        )

    ideal = sorted((table[x] for x in judged.values()), reverse=True)

    def ideal_dcg(k):
        return math.fsum(g * disc(r) for r, g in enumerate(ideal if k is None else ideal[:k], 1))

    row = {"n_judged": len(judged), "n_exact": sum(x == "E" for x in judged.values())}
    row["idcg"] = ideal_dcg(None)
    row["ndcg"] = expected_dcg(None) / row["idcg"] if row["idcg"] > 0 else 0.0
    for k in cutoffs:
        dcg_k, idcg_k = expected_dcg(k), ideal_dcg(k)
        row[f"dcg@{k}"] = dcg_k
        row[f"ndcg@{k}"] = dcg_k / idcg_k if idcg_k > 0 else 0.0
        exact = sum(Fraction(n_e[v] * slots(v, k), count[v]) for v in count)
        row[f"exact_p@{k}"] = float(exact / k) if row["n_exact"] else None
        clean = Fraction(1)
        for v in count:
            m = slots(v, k)
            clean *= Fraction(math.comb(count[v] - n_i[v], m), math.comb(count[v], m))
        row[f"irrelevant@{k}"] = float(1 - clean)
    return row


def random_protocol_a(rng, n_queries, missing=0.1, unjudged=0.25):
    """{q: (scored, judged)}: adversarial score patterns, unscored judged rows, unjudged rows."""
    queries = {}
    for q in range(n_queries):
        if rng.random() < 0.3:
            n = rng.choice([1, 2, 3, 4, 5, 8, 9, 10, 11, 16, 20, 40, 95, 188])
        else:
            n = rng.randint(1, 30)
        alphabet = rng.choice(["ESCI", "ESCI", "SCI", "I", "E", "EI", "SI"])
        mode = rng.choice(["one", "two", "three", "special", "distinct", "blocks"])
        width = rng.randint(1, 6)
        draw = {
            "one": lambda j: 0.0,
            "two": lambda j: float(rng.randint(0, 1)),
            "three": lambda j: float(rng.randint(0, 2)),
            "special": lambda j: rng.choice(SPECIAL),
            "distinct": lambda j: rng.uniform(-3.0, 3.0),
            "blocks": lambda j, width=width: float(j // width),
        }[mode]
        scored, judged = [], {}
        for j in range(n):
            product = f"q{q}p{j}"
            judged[product] = rng.choice(alphabet)
            score = draw(j)
            if rng.random() >= missing:
                scored.append((product, score))
        if rng.random() < unjudged:
            for j in range(rng.choice([1, 2, 5])):
                scored.append((f"q{q}u{j}", rng.choice([0.0, 1.0, 2.0, math.inf, -math.inf])))
        queries[q] = (scored, judged)
    return queries


def frames_a(queries):
    run = pl.DataFrame(
        [(q, p, s) for q, (scored, _) in queries.items() for p, s in scored],
        schema=RUN,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, p, x) for q, (_, judged) in queries.items() for p, x in judged.items()],
        schema=QRELS,
        orient="row",
    )
    return run, qrels


def tie_orderings(scored):
    """Every ordering consistent with the scores: values best first, members permuted within."""
    values = sorted({s for _, s in scored}, reverse=True)
    groups = [[p for p, s in scored if s == v] for v in values]
    for parts in itertools.product(*(itertools.permutations(g) for g in groups)):
        yield [p for part in parts for p in part]


# ----------------------------------------------------------------- Protocol A: correctness


@pytest.mark.parametrize("table_name", list(TABLES))
def test_evaluate_frame_matches_an_independent_reference(table_name):
    rng = random.Random(f"review2/{table_name}")
    queries = random_protocol_a(rng, 300)
    run, qrels = frames_a(queries)
    table = TABLES[table_name]
    out = ev.evaluate_frame(
        run, qrels, gains=table, cutoffs=CUTOFFS, allow_missing=True, allow_unjudged=True
    )
    expected = {q: reference_a(s, j, table, CUTOFFS) for q, (s, j) in queries.items()}
    assert_rows(out, expected)


def test_bulk_path_equals_brute_force_over_tie_consistent_orderings():
    # The builder checked brute force against the scalar functions only; this goes straight
    # through evaluate_frame, so a bulk-only grouping bug cannot hide behind the scalar path.
    rng = random.Random(77)
    queries = {}
    for q in range(250):
        n = rng.randint(1, 6)
        judged = {f"q{q}p{j}": rng.choice("ESCI") for j in range(n)}
        values = rng.choice([[0.0], [0.0, 1.0], [0.0, 1.0, 2.0], [-0.0, 0.0, 1.0], [math.inf, 1.0]])
        scored = [(p, rng.choice(values)) for p in judged if rng.random() > 0.1]
        if rng.random() < 0.3:
            scored.append((f"q{q}u", rng.choice(values)))
        queries[q] = (scored, judged)
    run, qrels = frames_a(queries)
    ks = (1, 2, 3, 4, 6, 7, 10)
    table = ev.GAINS["linear_corrected"]
    out = ev.evaluate_frame(run, qrels, cutoffs=ks, allow_missing=True, allow_unjudged=True)
    for row in out.iter_rows(named=True):
        scored, judged = queries[row["query_id"]]
        orderings = list(tie_orderings(scored))
        ideal = sorted((table[x] for x in judged.values()), reverse=True)
        for k in ks:
            dcg = exact = bad = 0.0
            for order in orderings:
                top = order[:k]
                dcg += sum(table.get(judged.get(p), 0.0) * disc(r) for r, p in enumerate(top, 1))
                exact += sum(judged.get(p) == "E" for p in top) / k
                bad += any(judged.get(p) == "I" for p in top)
            n = len(orderings)
            idcg = sum(g * disc(r) for r, g in enumerate(ideal[:k], 1))
            assert close(row[f"dcg@{k}"], dcg / n), (row["query_id"], k)
            assert close(row[f"ndcg@{k}"], dcg / n / idcg if idcg > 0 else 0.0), (
                row["query_id"],
                k,
            )
            assert close(row[f"irrelevant@{k}"], bad / n), (row["query_id"], k)
            if "E" in judged.values():
                assert close(row[f"exact_p@{k}"], exact / n), (row["query_id"], k)
            else:
                assert row[f"exact_p@{k}"] is None


@pytest.mark.parametrize("table_name", list(TABLES))
def test_all_tied_runs_equal_independent_random_closed_forms(table_name):
    # Random ordering of n items: E[#E in top k] = n_E * min(k, n) / n, and P(no I in top k) is
    # hypergeometric, C(n - n_I, m) / C(n, m) with m = min(k, n). Neither uses the module.
    rng = random.Random(f"tied/{table_name}")
    table = TABLES[table_name]
    lists = [
        [rng.choice("ESCI") for _ in range(rng.choice([1, 3, 8, 20, 60, 188]))] for _ in range(120)
    ]
    run = pl.DataFrame(
        [(q, f"p{j}", 0.0) for q, labels in enumerate(lists) for j in range(len(labels))],
        schema=RUN,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, f"p{j}", x) for q, labels in enumerate(lists) for j, x in enumerate(labels)],
        schema=QRELS,
        orient="row",
    )
    ks = (1, 4, 10, 30, 200)
    out = ev.evaluate_frame(run, qrels, gains=table, cutoffs=ks)
    for row, labels in zip(out.iter_rows(named=True), lists):
        n, n_e, n_i = len(labels), labels.count("E"), labels.count("I")
        gains = sorted((table[x] for x in labels), reverse=True)
        mean = math.fsum(gains) / n
        for k in ks:
            m = min(k, n)
            idcg = math.fsum(g * disc(r) for r, g in enumerate(gains[:k], 1))
            want = mean * math.fsum(disc(r) for r in range(1, m + 1)) / idcg if idcg > 0 else 0.0
            assert close(row[f"ndcg@{k}"], want)
            assert close(row[f"irrelevant@{k}"], 1 - math.comb(n - n_i, m) / math.comb(n, m))
            if n_e:
                assert close(row[f"exact_p@{k}"], n_e * m / n / k)


def test_protocol_a_bounds_and_monotonicity():
    rng = random.Random(5)
    run, qrels = frames_a(random_protocol_a(rng, 600))
    ks = (1, 2, 3, 4, 5, 8, 10, 20, 50, 200)
    out = ev.evaluate_frame(run, qrels, cutoffs=ks, allow_missing=True, allow_unjudged=True)
    eps = 1e-12
    for row in out.iter_rows(named=True):
        assert -eps <= row["ndcg"] <= 1 + eps
        previous = {"dcg": -1.0, "irrelevant": -1.0, "exact_count": -1.0}
        for k in ks:
            assert -eps <= row[f"ndcg@{k}"] <= 1 + eps, (row["query_id"], k)
            assert 0.0 <= row[f"irrelevant@{k}"] <= 1.0
            assert row[f"dcg@{k}"] >= previous["dcg"] - eps
            assert row[f"irrelevant@{k}"] >= previous["irrelevant"] - eps
            previous["dcg"], previous["irrelevant"] = row[f"dcg@{k}"], row[f"irrelevant@{k}"]
            if row[f"exact_p@{k}"] is not None:
                assert 0.0 <= row[f"exact_p@{k}"] <= 1.0
                assert k * row[f"exact_p@{k}"] >= previous["exact_count"] - eps
                previous["exact_count"] = k * row[f"exact_p@{k}"]


def test_increasing_score_maps_and_product_renames_change_nothing():
    # The plan's perturbation test: per-query metrics identical to 1e-9 under order-preserving
    # changes. Integer scores keep the ties exact through any strictly increasing map.
    rng = random.Random(9)
    queries = {}
    for q in range(400):
        n = rng.randint(1, 40)
        queries[q] = [(f"q{q}p{j}", rng.randint(0, 6), rng.choice("ESCI")) for j in range(n)]
    steps = np.cumsum(np.random.default_rng(9).uniform(0.001, 10.0, size=7)) - 50.0
    products = [p for items in queries.values() for p, _, _ in items]
    rename = {p: f"z{rng.getrandbits(40):x}-{i}" for i, p in enumerate(products)}

    def evaluate(score_of, name_of):
        run = pl.DataFrame(
            [(q, name_of(p), score_of(s)) for q, items in queries.items() for p, s, _ in items],
            schema=RUN,
            orient="row",
        )
        qrels = pl.DataFrame(
            [(q, name_of(p), x) for q, items in queries.items() for p, _, x in items],
            schema=QRELS,
            orient="row",
        )
        return ev.evaluate_frame(run, qrels, cutoffs=(1, 4, 10))

    base = evaluate(float, lambda p: p)
    for other in (
        evaluate(lambda s: float(steps[s]), lambda p: p),
        evaluate(lambda s: -1.0 / (s + 1.0), lambda p: p),
        evaluate(float, rename.__getitem__),
    ):
        for column in base.columns:
            gap = (base[column].cast(pl.Float64) - other[column].cast(pl.Float64)).abs().max()
            assert gap is None or gap <= 1e-12, column


def test_input_dtypes_do_not_change_the_numbers():
    rng = random.Random(10)
    rows = [
        (q, f"q{q}p{j}", rng.randint(-8, 8) / 4.0, rng.choice("ESCI"))
        for q in range(300)
        for j in range(rng.randint(1, 25))
    ]
    run = pl.DataFrame([r[:3] for r in rows], schema=RUN, orient="row")
    qrels = pl.DataFrame([(q, p, x) for q, p, _, x in rows], schema=QRELS, orient="row")
    base = ev.evaluate_frame(run, qrels)
    variants = [
        (run.with_columns(pl.col("query_id").cast(pl.Int32)), qrels),
        (run.with_columns(pl.col("score").cast(pl.Float32)), qrels),
        (run.with_columns(pl.col("product_id").cast(pl.Categorical)), qrels),
        (
            run.with_columns(pl.col("query_id").cast(pl.String)),
            qrels.with_columns(pl.col("query_id").cast(pl.String)),
        ),
    ]
    for variant_run, variant_qrels in variants:
        out = ev.evaluate_frame(variant_run, variant_qrels)
        out = out.with_columns(pl.col("query_id").cast(pl.Int64)).sort("query_id")
        for column in base.columns:
            gap = (base[column].cast(pl.Float64) - out[column].cast(pl.Float64)).abs().max()
            assert gap is None or gap <= 1e-12, column


# -------------------------------------------------------------------- Protocol B reference


def reference_b(ranked, judged, table, k_list, dcg_k, cluster_of):
    """One query's Protocol B metrics from one walk down the ranking; each cluster credited once."""
    gain, exact, exact_or_sub = {}, set(), set()
    for p, x in judged.items():
        c = cluster_of(p)
        gain[c] = max(gain[c], table[x]) if c in gain else table[x]
        if x == "E":
            exact.add(c)
        if x in ("E", "S"):
            exact_or_sub.add(c)
    first_rank, lower, upper, judged_slots = {}, [], [], 0
    for r, p in enumerate(ranked, start=1):
        c = cluster_of(p)
        first_rank.setdefault(c, r)
        if r <= dcg_k:
            judged_slots += c in gain
            if first_rank[c] == r:
                lower.append(gain.get(c, 0.0) * disc(r))
                upper.append(gain.get(c, table["E"]) * disc(r))
    ideal = sorted(gain.values(), reverse=True)[:dcg_k]
    idcg = math.fsum(g * disc(r) for r, g in enumerate(ideal, start=1))
    low, up = math.fsum(lower), math.fsum(upper)
    row = {
        "n_judged": len(judged),
        "n_exact": sum(x == "E" for x in judged.values()),
        "n_ret": len(ranked),
        "n_rel_e": len(exact),
        "n_rel_es": len(exact_or_sub),
        f"idcg@{dcg_k}": idcg,
        f"dcg@{dcg_k}_lower": low,
        f"dcg@{dcg_k}_upper": up,
        f"ndcg@{dcg_k}_lower": low / idcg if idcg > 0 else 0.0,
        f"ndcg@{dcg_k}_upper": up / idcg if idcg > 0 else 0.0,
        f"judged@{dcg_k}": judged_slots / dcg_k,
    }
    for k in k_list:
        found = {c for c, r in first_rank.items() if r <= k}
        row[f"pool_recall_e@{k}"] = len(found & exact) / len(exact) if exact else None
        row[f"pool_recall_es@{k}"] = (
            len(found & exact_or_sub) / len(exact_or_sub) if exact_or_sub else None
        )
    return row


def random_protocol_b(rng, n_queries=150):
    catalog = [f"P{i:05d}" for i in range(rng.choice([80, 400, 4000]))]
    judged, ranked = {}, {}
    for q in range(n_queries):
        pool = rng.sample(catalog, rng.randint(1, min(40, len(catalog))))
        alphabet = rng.choice(["ESCI", "ESCI", "I", "SC", "E", "CI"])
        judged[q] = {p: rng.choice(alphabet) for p in pool}
        if rng.random() < 0.06:
            ranked[q] = []
            continue
        found = rng.sample(pool, rng.randint(0, len(pool)))
        other = rng.sample(catalog, rng.randint(0, min(len(catalog), 700)))
        ranked[q] = list(dict.fromkeys(found + other))
        rng.shuffle(ranked[q])
    return catalog, judged, ranked


def frames_b(judged, ranked):
    run = pl.DataFrame(
        [(q, p, -float(r), r) for q, items in ranked.items() for r, p in enumerate(items, 1)],
        schema=RANKED,
        orient="row",
    )
    qrels = pl.DataFrame(
        [(q, p, x) for q, items in judged.items() for p, x in items.items()],
        schema=QRELS,
        orient="row",
    )
    return run, qrels


def random_clusters(rng, catalog):
    """About 70% of the catalog in clusters of ~3 products; the rest stay singletons."""
    return {p: f"K{rng.randint(0, len(catalog) // 3)}" for p in catalog if rng.random() < 0.7}


B_SETTINGS = [
    ((1, 5, 10), 10, "linear_corrected"),
    ((10, 100, 500), 1, "linear_swapped"),
    ((2, 9, 11, 37), 5, "exp_corrected"),
    ((1, 600), 20, "custom_i_positive"),
]


# ------------------------------------------------------------------ Protocol B: correctness


@pytest.mark.parametrize("cluster_mode", ["none", "dict", "frame"])
@pytest.mark.parametrize("setting", range(len(B_SETTINGS)))
def test_evaluate_retrieval_matches_an_independent_rank_walk(setting, cluster_mode):
    k_list, dcg_k, table_name = B_SETTINGS[setting]
    rng = random.Random(f"b/{setting}/{cluster_mode}")
    catalog, judged, ranked = random_protocol_b(rng)
    run, qrels = frames_b(judged, ranked)
    # Run queries that qrels does not judge are ignored.
    run = pl.concat([run, pl.DataFrame([(99_999, "P00000", 1.0, 1)], schema=RANKED, orient="row")])
    clusters, cluster_of = None, (lambda p: p)
    if cluster_mode != "none":
        mapping = random_clusters(rng, catalog)
        cluster_of = lambda p: ("c", mapping[p]) if p in mapping else ("p", p)
        clusters = mapping
        if cluster_mode == "frame":
            clusters = pl.DataFrame(
                {"product_id": list(mapping), "cluster_id": list(mapping.values())}
            )
    table = TABLES[table_name]
    out = ev.evaluate_retrieval(
        run, qrels, gains=table, k_list=k_list, clusters=clusters, dcg_k=dcg_k
    )
    expected = {
        q: reference_b(ranked[q], judged[q], table, k_list, dcg_k, cluster_of) for q in judged
    }
    assert_rows(out, expected)


@pytest.mark.parametrize("clustered", [False, True])
def test_protocol_b_bounds_recall_and_judged_properties(clustered):
    rng = random.Random(f"props/{clustered}")
    catalog, judged, ranked = random_protocol_b(rng, n_queries=300)
    run, qrels = frames_b(judged, ranked)
    clusters = random_clusters(rng, catalog) if clustered else None
    k_list = (1, 5, 10, 50, 100, 500)
    out = ev.evaluate_retrieval(run, qrels, k_list=k_list, clusters=clusters)
    eps = 1e-12
    for row in out.iter_rows(named=True):
        assert row["dcg@10_lower"] <= row["dcg@10_upper"] + eps
        # The lower bound credits distinct judged clusters only, so it can never beat the ideal.
        assert row["ndcg@10_lower"] <= 1 + eps
        assert 0.0 <= row["judged@10"] <= 1.0
        assert row["n_rel_e"] <= row["n_rel_es"]
        for name in ("e", "es"):
            values = [row[f"pool_recall_{name}@{k}"] for k in k_list]
            if values[0] is None:
                assert all(v is None for v in values)
                continue
            assert all(0.0 <= v <= 1.0 for v in values)
            assert all(a <= b + eps for a, b in itertools.pairwise(values))
        returned = min(row["n_ret"], 10)
        if round(row["judged@10"] * 10) == returned:  # every returned top-10 slot is judged
            assert abs(row["dcg@10_lower"] - row["dcg@10_upper"]) <= eps


def test_protocol_b_invariances():
    rng = random.Random(31)
    catalog, judged, ranked = random_protocol_b(rng)
    run, qrels = frames_b(judged, ranked)
    mapping = random_clusters(rng, catalog)
    base = ev.evaluate_retrieval(run, qrels, clusters=mapping)
    # Row order of either input is irrelevant (bit-identical).
    shuffled = ev.evaluate_retrieval(
        run.sample(fraction=1.0, shuffle=True, seed=1),
        qrels.sample(fraction=1.0, shuffle=True, seed=2),
        clusters=mapping,
    )
    assert base.equals(shuffled)
    # Cluster ids are names only.
    renamed = {p: f"other-{c[::-1]}" for p, c in mapping.items()}
    assert base.equals(ev.evaluate_retrieval(run, qrels, clusters=renamed))
    # No clusters, an empty mapping and all-singleton clusters are the same thing.
    plain = ev.evaluate_retrieval(run, qrels)
    assert plain.equals(ev.evaluate_retrieval(run, qrels, clusters={}))
    assert plain.equals(ev.evaluate_retrieval(run, qrels, clusters={p: p for p in catalog}))
    # Judged rows ranked below the deepest cutoff (25) change n_ret and nothing else.
    long_lists = [q for q in ranked if len(ranked[q]) >= 25]
    tail = [
        (q, p, -1e9 - j, len(ranked[q]) + j + 1)
        for q in long_lists
        for j, p in enumerate(sorted(set(judged[q]) - set(ranked[q])))
    ]
    assert len(long_lists) > 50 and tail
    deeper = pl.concat([run, pl.DataFrame(tail, schema=RANKED, orient="row")])
    shallow = ev.evaluate_retrieval(run, qrels, k_list=(10, 25), clusters=mapping)
    deep = ev.evaluate_retrieval(deeper, qrels, k_list=(10, 25), clusters=mapping)
    keep = pl.col("query_id").is_in(long_lists)
    assert shallow.filter(keep).drop("n_ret").equals(deep.filter(keep).drop("n_ret"))
    assert (deep.filter(keep)["n_ret"] >= shallow.filter(keep)["n_ret"]).all()


def test_protocol_b_on_a_fully_judged_strict_ranking_equals_protocol_a():
    # With no unjudged slot and no ties, both bounds must equal Protocol A's DCG@k, and the
    # judged-only IDCG makes nDCG@k_lower Protocol A's nDCG@k.
    rng = random.Random(41)
    judged, ranked, scores = {}, {}, {}
    for q in range(300):
        n = rng.randint(1, 60)
        judged[q] = {f"q{q}p{j}": rng.choice("ESCI") for j in range(n)}
        values = rng.sample(range(10_000), n)
        scores[q] = dict(zip(judged[q], values))
        kept = [p for p in judged[q] if rng.random() > 0.2]  # the retriever missed some
        ranked[q] = sorted(kept, key=lambda p: -scores[q][p])
    run_b, qrels = frames_b(judged, ranked)
    run_a = pl.DataFrame(
        [(q, p, float(scores[q][p])) for q, items in ranked.items() for p in items],
        schema=RUN,
        orient="row",
    )
    for k in (1, 4, 10, 25):
        a = ev.evaluate_frame(run_a, qrels, cutoffs=(k,), allow_missing=True)
        b = ev.evaluate_retrieval(run_b, qrels, k_list=(k,), dcg_k=k)
        for row_a, row_b in zip(a.iter_rows(named=True), b.iter_rows(named=True)):
            assert close(row_b[f"dcg@{k}_lower"], row_a[f"dcg@{k}"])
            assert close(row_b[f"dcg@{k}_upper"], row_a[f"dcg@{k}"])
            assert close(row_b[f"ndcg@{k}_lower"], row_a[f"ndcg@{k}"])
            assert row_b[f"judged@{k}"] == min(row_b["n_ret"], k) / k


# ------------------------------------------- requirements the first version missed (fixed)


def test_protocol_b_metrics_are_tie_aware():
    """docs/architecture.md: "Every metric is tie-aware". Plan 2.6: tie-aware nDCG for every system.

    evaluate_retrieval reads only the rank column, so the order in which a retriever broke an
    exact score tie decides DCG@10 and recall. The study guide tells retrievers to break ties by
    product_id, which is the ASIN-dependence it criticizes in trec_eval. BM25 over 1.2M products
    and a title-only bi-encoder both produce exact ties (identical text scores identically), and
    family-1 test 8 and both family-2 Protocol B tests are on the DCG@10 lower bound.
    """
    judged = {1: {"a": "E", "b": "S", "c": "I", "d": "E"}}
    scored = [("a", 5.0), ("u", 5.0), ("b", 5.0), ("c", 2.0), ("v", 1.0), ("d", 1.0)]
    k_list = (1, 2, 5)
    table = ev.GAINS["linear_corrected"]

    def run_for(order):
        rank = {p: r for r, p in enumerate(order, 1)}
        return pl.DataFrame([(1, p, s, rank[p]) for p, s in scored], schema=RANKED, orient="row")

    orderings = list(tie_orderings(scored))  # 3! * 2! = 12 rank assignments the scores allow
    rows = [reference_b(o, judged[1], table, k_list, 10, lambda p: p) for o in orderings]
    keys = ["dcg@10_lower", "dcg@10_upper", "pool_recall_e@1", "pool_recall_e@2"]
    expected = {key: math.fsum(r[key] for r in rows) / len(rows) for key in keys}
    qrels = pl.DataFrame([(1, p, x) for p, x in judged[1].items()], schema=QRELS, orient="row")
    by_id = ev.evaluate_retrieval(run_for(orderings[0]), qrels, k_list=k_list).row(0, named=True)
    by_id_desc = ev.evaluate_retrieval(run_for(orderings[-1]), qrels, k_list=k_list).row(
        0, named=True
    )
    observed = {key: (by_id[key], by_id_desc[key]) for key in keys}
    assert all(
        close(a, expected[key]) and close(b, expected[key]) for key, (a, b) in observed.items()
    ), f"same scores, different tie-breaks: {observed}; tie-aware expectation: {expected}"


def test_protocol_a_can_credit_each_cluster_once():
    """Plan 2.2: "map products to content-identical clusters and credit each cluster once in
    evaluation". results/audit.md says "Evaluation credits each cluster once", and 190 test
    queries (2.12%) hold one cluster twice in their judged list. evaluate_retrieval can do it;
    evaluate_frame, which produces every headline number, cannot.
    """
    qrels = pl.DataFrame(
        [(1, "a", "E"), (1, "b", "E"), (1, "c", "S"), (1, "d", "I")], schema=QRELS, orient="row"
    )
    run = pl.DataFrame(
        [(1, "a", 4.0), (1, "b", 3.0), (1, "c", 2.0), (1, "d", 1.0)], schema=RUN, orient="row"
    )
    clusters = {"a": "K", "b": "K"}  # a and b are content-identical
    ranked = run.with_columns(pl.Series("rank", [1, 2, 3, 4], dtype=pl.Int32))
    once = ev.evaluate_retrieval(ranked, qrels, k_list=(4,), clusters=clusters, dcg_k=4)
    want = once["ndcg@4_lower"][0]
    assert want == pytest.approx((1 + 0.1 / 2) / (1 + 0.1 / math.log2(3)), abs=TOL)
    assert "clusters" in inspect.signature(ev.evaluate_frame).parameters, (
        "evaluate_frame has no way to credit each content cluster once (plan 2.2); per product "
        f"this run scores {ev.evaluate_frame(run, qrels)['ndcg'][0]:.6f}, once per cluster "
        f"{want:.6f}"
    )
    out = ev.evaluate_frame(run, qrels, clusters=clusters)
    assert out["ndcg"][0] == pytest.approx(want, abs=TOL)


# -------------------------------------------------------------------------------- aggregate


def test_aggregate_matches_fsum_means_and_independent_counts():
    rng = random.Random(51)
    queries = random_protocol_a(rng, 800)
    run, qrels = frames_a(queries)
    frame = ev.evaluate_frame(run, qrels, cutoffs=(4, 10), allow_missing=True, allow_unjudged=True)
    summary = ev.aggregate(frame)
    no_exact = sum("E" not in judged.values() for _, judged in queries.values())
    all_zero = sum(set(judged.values()) == {"I"} for _, judged in queries.values())
    assert summary["n"] == len(queries) and summary["n_zero_idcg"] == all_zero
    assert summary["excluded"] == {"exact_p@4": no_exact, "exact_p@10": no_exact}
    assert not any(
        key.startswith(("n_", "idcg")) for key in summary if key not in ("n", "n_zero_idcg")
    )
    for column in frame.columns:
        if column == "query_id" or column.startswith(("n_", "idcg")):
            continue
        values = [v for v in frame[column].to_list() if v is not None]
        assert close(summary[column], math.fsum(values) / len(values)), column

    _catalog, judged_b, ranked = random_protocol_b(rng, n_queries=300)
    run_b, qrels_b = frames_b(judged_b, ranked)
    per_query = ev.evaluate_retrieval(run_b, qrels_b, k_list=(10, 100))
    summary_b = ev.aggregate(per_query)
    no_e = sum("E" not in j.values() for j in judged_b.values())
    no_es = sum(not ({"E", "S"} & set(j.values())) for j in judged_b.values())
    zero = sum(set(j.values()) <= {"I"} for j in judged_b.values())
    assert summary_b["n_zero_idcg"] == zero
    assert summary_b["excluded"] == {
        "pool_recall_e@10": no_e,
        "pool_recall_e@100": no_e,
        "pool_recall_es@10": no_es,
        "pool_recall_es@100": no_es,
    }
    for column in ("dcg@10_lower", "ndcg@10_upper", "judged@10", "pool_recall_es@100"):
        values = [v for v in per_query[column].to_list() if v is not None]
        assert close(summary_b[column], math.fsum(values) / len(values)), column


# ------------------------------------------------------------------------------------ speed


def test_protocol_a_at_test_size_is_fast():
    # ~181,700 rows over 8,956 queries with heavy ties. Measured 0.05 s on DONG; the bound has
    # 30x headroom and only catches a per-query Python loop.
    rng = np.random.default_rng(1)
    sizes = np.clip(8 + rng.poisson(12.3, 8_956), 8, 95)
    query = np.repeat(np.arange(8_956), sizes)
    product = pl.Series(np.arange(len(query))).cast(pl.String)
    run = pl.DataFrame(
        {"query_id": query, "product_id": product, "score": rng.integers(0, 6, len(query)) * 1.0}
    )
    qrels = pl.DataFrame(
        {
            "query_id": query,
            "product_id": product,
            "esci_label": rng.choice(list("EEESSSCII"), len(query)),
        }
    )
    assert 175_000 < run.height < 190_000
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        ev.aggregate(ev.evaluate_frame(run, qrels, cutoffs=(4, 10)))
        timings.append(time.perf_counter() - start)
    assert min(timings) < 1.5, timings


def test_protocol_b_at_test_size_with_a_full_catalog_cluster_map_is_fast():
    # 8,956 queries x 500 ranks = 4.48M rows, 20 judged per query, clusters over 1,215,854
    # products. Measured 0.6 s plain and 1.5 s clustered on DONG before Protocol B became
    # tie-aware, about 1.0 s and 2.1 s after; 2.2 s and 4.9 s with every core busy elsewhere.
    n_queries, depth, catalog = 8_956, 500, 1_215_854
    rng = np.random.default_rng(2)
    query = np.repeat(np.arange(n_queries), depth)
    rank = np.tile(np.arange(1, depth + 1), n_queries)
    # r -> (q * 7919 + r * 104729) mod catalog is injective in r, so ids are distinct per query.
    product = (query * 7_919 + (rank - 1) * 104_729) % catalog
    run = pl.DataFrame(
        {
            "query_id": query,
            "product_id": pl.Series(product).cast(pl.String),
            "score": -rank.astype(np.float64),
            "rank": rank.astype(np.int32),
        }
    )
    judged_q = np.repeat(np.arange(n_queries), 20)
    slot = np.tile(
        np.r_[np.arange(0, 500, 50), np.arange(500, 510)], n_queries
    )  # 10 found, 10 missed
    qrels = pl.DataFrame(
        {
            "query_id": judged_q,
            "product_id": pl.Series((judged_q * 7_919 + slot * 104_729) % catalog).cast(pl.String),
            "esci_label": rng.choice(list("ESCI"), len(judged_q)),
        }
    )
    clusters = pl.DataFrame(
        {
            "product_id": pl.Series(np.arange(catalog)).cast(pl.String),
            "cluster_id": rng.integers(0, catalog // 2, catalog),
        }
    )
    plain = ev.evaluate_retrieval(run, qrels)
    assert (plain["n_ret"] == depth).all() and (plain["judged@10"] == 0.1).all()
    timings = []
    for _ in range(2):
        start = time.perf_counter()
        ev.aggregate(ev.evaluate_retrieval(run, qrels, clusters=clusters))
        timings.append(time.perf_counter() - start)
    assert min(timings) < 10.0, timings


# ------------------------------------------------------------- anchor: split discipline


def anchor_parser():
    from esci_search.commands import anchor

    parser = argparse.ArgumentParser(prog="esci")
    anchor.register(parser.add_subparsers(dest="command", required=True))
    return parser


def spy_parquet_reads(monkeypatch):
    """Record every path polars is asked to read, and still read it."""
    opened = []
    real_read, real_scan = pl.read_parquet, pl.scan_parquet

    def read(source, *args, **kwargs):
        opened.append(Path(source))
        return real_read(source, *args, **kwargs)

    def scan(source, *args, **kwargs):
        opened.append(Path(source))
        return real_scan(source, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", read)
    monkeypatch.setattr(pl, "scan_parquet", scan)
    return opened


@pytest.mark.parametrize(
    "argv",
    [
        ["anchor", "random"],
        ["anchor", "random", "--split", "train"],
        ["anchor", "random", "--split", "Test"],
    ],
)
def test_anchor_split_must_be_named_dev_or_test(argv, capsys):
    with pytest.raises(SystemExit):
        anchor_parser().parse_args(argv)


def test_anchor_dev_never_touches_test_data(tmp_path, monkeypatch, capsys):
    from esci_search import runs, sealing

    data = tmp_path / "data"
    (data / "prepared").mkdir(parents=True)
    (data / "sealed").mkdir()
    rng = random.Random(61)
    rows = []
    for q in range(40):
        role = "dev" if q % 2 else "train"  # train rows would move every mean if they leaked in
        alphabet = "ESCI" if role == "dev" else "I"
        for j in range(rng.randint(8, 30)):
            rows.append((q, f"q{q}p{j}", rng.choice(alphabet), role))
    prepared = pl.DataFrame(
        rows, schema=["query_id", "product_id", "esci_label", "role"], orient="row"
    ).with_columns(pl.col("query_id").cast(pl.Int64))
    prepared.write_parquet(data / "prepared" / "us_train_dev.parquet")
    # Canaries: opening either one means the dev path read test data.
    (data / "sealed" / "us_test_qrels.parquet").write_bytes(b"canary")
    (data / "prepared" / "us_test_candidates.parquet").write_bytes(b"canary")
    monkeypatch.setenv("ESCI_DATA", str(data))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "locks" / ".gpu.lock"))
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")

    def refuse(*args, **kwargs):
        raise AssertionError("the dev anchor called sealing.open_test_qrels")

    monkeypatch.setattr(sealing, "open_test_qrels", refuse)
    opened = spy_parquet_reads(monkeypatch)

    args = anchor_parser().parse_args(["anchor", "random", "--split", "dev"])
    assert args.func(args) == 0

    assert opened and all(
        p.resolve() == (data / "prepared" / "us_train_dev.parquet").resolve() for p in opened
    ), opened
    assert not (tmp_path / "ledger.jsonl").exists()
    saved = json.loads((tmp_path / "results" / "anchors.json").read_text(encoding="utf-8"))
    assert set(saved) == {"closed_form_random"} and set(saved["closed_form_random"]) == {"dev"}
    entry = saved["closed_form_random"]["dev"]
    assert "gate" not in entry and "not evaluated" in capsys.readouterr().out
    dev = prepared.filter(pl.col("role") == "dev")
    assert entry["n_queries"] == dev["query_id"].n_unique() and entry["n_judgments"] == dev.height
    lists = dev.group_by("query_id").agg("esci_label")["esci_label"].to_list()
    for name, table in ev.GAINS.items():
        values = []
        for labels in lists:
            gains = sorted((table[x] for x in labels), reverse=True)
            idcg = math.fsum(g * disc(r) for r, g in enumerate(gains, 1))
            disc_sum = math.fsum(disc(r) for r in range(1, len(gains) + 1))
            values.append(math.fsum(gains) / len(gains) * disc_sum / idcg if idcg > 0 else 0.0)
        assert close(entry["ndcg"][name], math.fsum(values) / len(values)), name
    assert runs.labels("dev").height == dev.height  # the same table the anchor read


def test_anchor_test_split_reads_only_through_the_declared_exception(tmp_path, monkeypatch, capsys):
    from esci_search import runs, sealing
    from esci_search.commands import anchor

    calls = []
    fake = pl.DataFrame(
        [
            (987_650_000 + q, f"ZZSECRET{q:03d}{j:02d}", label)
            for q in range(5)
            for j, label in enumerate("EEEESSSCIIIESSE")
        ],
        schema=QRELS,
        orient="row",
    )

    def sealed_read(purpose, run_files=(), note=""):
        calls.append((purpose, tuple(run_files)))
        return fake

    def refuse(*args, **kwargs):
        raise AssertionError("the test anchor read labels outside the sealed path")

    monkeypatch.setattr(sealing, "open_test_qrels", sealed_read)
    monkeypatch.setattr(runs, "labels", refuse)
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "no-data-here"))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setenv("GPU_LOCK", str(tmp_path / "locks" / ".gpu.lock"))
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    opened = spy_parquet_reads(monkeypatch)

    args = anchor_parser().parse_args(["anchor", "random", "--split", "test"])
    assert args.func(args) == 0

    assert calls == [(anchor.SEALED_PURPOSE, ())]
    assert anchor.SEALED_PURPOSE in sealing.DECLARED_EXCEPTIONS
    assert opened == []  # nothing read around the ledgered call
    entry = json.loads((tmp_path / "results" / "anchors.json").read_text(encoding="utf-8"))[
        "closed_form_random"
    ]["test"]
    printed = capsys.readouterr().out
    # Aggregates only: no list anywhere, no query or product id in the file or on stdout.
    stack = [entry]
    while stack:
        node = stack.pop()
        assert not isinstance(node, list)
        if isinstance(node, dict):
            stack.extend(node.values())
    for text in (json.dumps(entry), printed):
        assert "98765" not in text and "ZZSECRET" not in text
    assert set(entry["ndcg"]) == set(ev.GAINS) and "gate" in entry and "week-1 gate" in printed


# ---------------------------------------------------------------------------- real dev data

DEV = config.prepared_dir() / "us_train_dev.parquet"
ANCHORS = config.results_dir() / "anchors.json"


@pytest.mark.data
@pytest.mark.skipif(not DEV.exists() or not ANCHORS.exists(), reason="dev data or anchors missing")
def test_committed_dev_anchor_reproduces_with_independent_code():
    from esci_search import runs

    entry = json.loads(ANCHORS.read_text(encoding="utf-8")).get("closed_form_random", {}).get("dev")
    if entry is None:
        pytest.skip("no closed_form_random.dev entry yet")
    dev = runs.labels("dev")
    lists = dev.group_by("query_id").agg("esci_label")["esci_label"].to_list()
    discounts = 1.0 / np.log2(np.arange(2, 2 + max(len(x) for x in lists)))
    for name, table in ev.GAINS.items():
        full, at_10 = [], []
        for labels in lists:
            gains = np.sort(np.array([table[x] for x in labels]))[::-1]
            n = len(gains)
            idcg, idcg_10 = gains @ discounts[:n], gains[:10] @ discounts[: min(n, 10)]
            full.append(gains.mean() * discounts[:n].sum() / idcg if idcg > 0 else 0.0)
            at_10.append(
                gains.mean() * discounts[: min(n, 10)].sum() / idcg_10 if idcg_10 > 0 else 0.0
            )
        assert abs(entry["ndcg"][name] - math.fsum(full) / len(full)) <= 1e-12, name
        assert abs(entry["ndcg@10"][name] - math.fsum(at_10) / len(at_10)) <= 1e-12, name
    irrelevant = [1 - math.comb(len(x) - x.count("I"), 4) / math.comb(len(x), 4) for x in lists]
    exact_share = [x.count("E") / len(x) for x in lists]  # every dev list has >= 8 candidates
    assert min(len(x) for x in lists) >= 4
    assert abs(entry["irrelevant@4"] - math.fsum(irrelevant) / len(lists)) <= 1e-12
    assert abs(entry["exact_p@4"] - math.fsum(exact_share) / len(lists)) <= 1e-12
    assert entry["n_queries"] == len(lists) and entry["n_judgments"] == dev.height
