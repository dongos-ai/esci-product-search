"""Adversarial review 1 of evaluator.py: the math and the ties. Agent-written (2026-10-28).

Every expected value here comes from code that shares nothing with evaluator.py:
- consistent orderings are built as the product of the permutations inside each group of equal
  scores (not filtered out of all n!), and each metric is averaged over them; Exact-precision and
  Irrelevant@k are averaged as exact Fractions;
- IDCG is rebuilt from every judged label, including judged items the run never scored, and is
  checked against pytrec_eval on incomplete runs with unjudged products mixed in;
- the closed-form random is checked against all n! orderings, against an exact Latin-square
  design on dev, and against a 2,000-draw Monte Carlo through evaluate_frame (the plan's week-1
  exit criterion, "Monte Carlo matches the closed form to <1e-4");
- the four gain tables are rebuilt from their definitions (paper, official script, AIcrowd).

The last section holds the defects this review found. Each test failed against the first
version and now pins its fix (evaluator, anchor gate or study guide, fixed 2026-10-28); nothing
is marked xfail.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
from fractions import Fraction

import numpy as np
import polars as pl
import pytest

from esci_search import config
from esci_search import evaluator as ev

TOL = 1e-12
LABELS = ("E", "S", "C", "I")
KS = (None, 1, 2, 3, 4, 5, 7, 10)
CUTOFFS = tuple(k for k in KS if k is not None)
QREL_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "esci_label": pl.String}
RUN_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
RANK_SCHEMA = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64, "rank": pl.Int32}

# The four tables rebuilt from their definitions, not read from the module.
CORRECTED = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}  # Reddy et al. 2022, Sec. 3.1
SWAPPED = {"E": 1.0, "S": 0.01, "C": 0.1, "I": 0.0}  # what the official script computes
TABLES = {
    "linear_corrected": CORRECTED,
    "linear_swapped": SWAPPED,
    "exp_corrected": {label: math.pow(2.0, g) - 1.0 for label, g in CORRECTED.items()},
    "exp_swapped": {label: math.pow(2.0, g) - 1.0 for label, g in SWAPPED.items()},
}


# ------------------------------------------------------------------------- independent reference


def disc(rank: int) -> float:
    """1 / log2(rank + 1), written with natural logs so it shares no code with the module."""
    return math.log(2.0) / math.log(rank + 1.0)


def ideal(judged_labels, table, k):
    """IDCG@k from every judged label of the query, best first."""
    gains = sorted((table[label] for label in judged_labels), reverse=True)
    top = gains if k is None else gains[:k]
    return math.fsum(g * disc(r) for r, g in enumerate(top, start=1))


def random_ndcg(labels, table, k):
    """E[nDCG@k] of a uniformly random ordering, from linearity of expectation."""
    gains = [table[label] for label in labels]
    depth = len(gains) if k is None else min(k, len(gains))
    idcg = ideal(labels, table, k)
    if idcg == 0.0:
        return 0.0
    return math.fsum(gains) / len(gains) * math.fsum(disc(r) for r in range(1, depth + 1)) / idcg


def consistent_orderings(scores):
    """Every ordering that never puts a lower score above a higher one.

    Built as the product of the permutations inside each group of equal scores, best group
    first. set() merges -0.0 with 0.0 because they compare equal, which is the tie rule.
    """
    levels = sorted(set(scores), reverse=True)
    groups = [[i for i, s in enumerate(scores) if s == level] for level in levels]
    for parts in itertools.product(*(itertools.permutations(group) for group in groups)):
        yield [i for part in parts for i in part]


def brute_force(scores, labels, table, ks=KS):
    """Mean DCG@k, Exact-precision@k and Irrelevant@k over the consistent orderings.

    labels[i] is None for a scored product nobody judged: gain 0, neither E nor I.
    """
    gains = [0.0 if label is None else table[label] for label in labels]
    dcg_values = {k: [] for k in ks}
    exact = {k: 0 for k in ks if k is not None}
    shown_irrelevant = {k: 0 for k in ks if k is not None}
    count = 0
    for order in consistent_orderings(scores):
        count += 1
        terms = [gains[i] * disc(r) for r, i in enumerate(order, start=1)]
        first_i = next((r for r, i in enumerate(order, start=1) if labels[i] == "I"), math.inf)
        for k in ks:
            dcg_values[k].append(math.fsum(terms if k is None else terms[:k]))
            if k is not None:
                exact[k] += sum(1 for i in order[:k] if labels[i] == "E")
                shown_irrelevant[k] += first_i <= k
    return {
        "dcg": {k: math.fsum(v) / count for k, v in dcg_values.items()},
        "exact_p": {k: Fraction(exact[k], count * k) for k in exact},
        "irrelevant": {k: Fraction(shown_irrelevant[k], count) for k in shown_irrelevant},
    }


def random_case(rng):
    """One small query with heavy ties: (scores, labels of the scored products, labels missed).

    A None label is a scored product qrels does not judge; "missed" labels are judged products
    the run never scored, which still belong in IDCG.
    """
    n = rng.randint(1, 7)
    regime = rng.choice(
        ("two-level", "three-level", "all-tied", "mostly-tied", "infinite", "distinct")
    )
    draw = {
        "two-level": lambda: rng.choice((0.0, 1.0)),
        "three-level": lambda: rng.choice((-1.5, 0.0, 2.0)),
        "all-tied": lambda: 0.25,
        "mostly-tied": lambda: 3.0 if rng.random() < 0.75 else rng.choice((1.0, 5.0)),
        "infinite": lambda: rng.choice((-math.inf, 0.0, math.inf)),
        "distinct": lambda: rng.uniform(-3.0, 3.0),
    }[regime]
    scores = []
    for _ in range(n):
        score = draw()
        scores.append(-0.0 if score == 0.0 and rng.random() < 0.5 else score)
    labels = [rng.choice(("E", "S", "C", "I", "I", None)) for _ in range(n)]
    missed = [rng.choice(LABELS) for _ in range(rng.choice((0, 0, 1, 2)))]
    if all(label is None for label in labels) and not missed:
        labels[0] = "S"  # a query exists only if qrels judges something
    return scores, labels, missed


CASES = [random_case(random.Random(f"review1/{seed}")) for seed in range(240)]
_BRUTE: dict[tuple[int, str], dict] = {}


def cases_for(table_name):
    """(case index, case) pairs: each table gets a quarter of the cases."""
    offset = list(TABLES).index(table_name)
    return [(i, CASES[i]) for i in range(offset, len(CASES), len(TABLES))]


def expected(index, table_name):
    key = (index, table_name)
    if key not in _BRUTE:
        scores, labels, _ = CASES[index]
        _BRUTE[key] = brute_force(scores, labels, TABLES[table_name])
    return _BRUTE[key]


# ---------------------------------------------------------------------------------- gain tables


def test_gain_tables_match_their_definitions():
    assert ev.LABELS == LABELS
    assert set(ev.GAINS) == set(TABLES)
    for name, table in TABLES.items():
        assert ev.GAINS[name] == table, name  # exact float equality
        assert ev.GAINS[name]["I"] == 0.0
        # The Protocol B upper bound gives unjudged products the E gain: E must be the maximum.
        assert ev.GAINS[name]["E"] == max(ev.GAINS[name].values())
    # The official script: E->4, S->2, C->3, I->1 and trec_eval -m ndcg.1=0,2=0.01,3=0.1,4=1.
    grade = {"E": 4, "S": 2, "C": 3, "I": 1}
    gain_of_grade = {1: 0.0, 2: 0.01, 3: 0.1, 4: 1.0}
    assert {label: gain_of_grade[g] for label, g in grade.items()} == ev.GAINS["linear_swapped"]
    # 2^rel - 1 on the linear gains, so log2(1 + exp gain) recovers the linear gain.
    for exp_name, lin_name in (
        ("exp_corrected", "linear_corrected"),
        ("exp_swapped", "linear_swapped"),
    ):
        for label in LABELS:
            recovered = math.log2(1.0 + ev.GAINS[exp_name][label])
            assert recovered == pytest.approx(ev.GAINS[lin_name][label], abs=1e-15)
    assert ev.GAINS["exp_corrected"]["S"] > ev.GAINS["exp_corrected"]["C"]
    assert ev.GAINS["exp_swapped"]["C"] > ev.GAINS["exp_swapped"]["S"]


# --------------------------------------------------------------- tie-aware metrics: brute force


@pytest.mark.parametrize("table_name", list(TABLES))
def test_scalar_metrics_equal_the_mean_over_consistent_orderings(table_name):
    table = TABLES[table_name]
    for index, (scores, labels, missed) in cases_for(table_name):
        gains = [0.0 if label is None else table[label] for label in labels]
        judged = [label for label in labels if label is not None] + missed
        judged_gains = [table[label] for label in judged]
        want = expected(index, table_name)
        for k in KS:
            where = (scores, labels, missed, k)
            assert ev.expected_dcg(scores, gains, k) == pytest.approx(want["dcg"][k], abs=TOL), (
                where
            )
            idcg = ideal(judged, table, k)
            ndcg = want["dcg"][k] / idcg if idcg > 0 else 0.0
            assert ev.ndcg(scores, gains, k, judged_gains=judged_gains) == pytest.approx(
                ndcg, abs=TOL
            ), where
            if k is not None:
                exact = float(want["exact_p"][k])
                irrelevant = float(want["irrelevant"][k])
                assert ev.exact_precision_at_k(scores, labels, k) == pytest.approx(
                    exact, abs=TOL
                ), where
                assert ev.irrelevant_at_k(scores, labels, k) == pytest.approx(
                    irrelevant, abs=TOL
                ), where


@pytest.mark.parametrize("table_name", list(TABLES))
def test_bulk_and_dict_paths_equal_the_brute_force(table_name):
    table = TABLES[table_name]
    cases = cases_for(table_name)
    run_rows, qrel_rows = [], []
    for q, (_, (scores, labels, missed)) in enumerate(cases):
        for j, (score, label) in enumerate(zip(scores, labels)):
            run_rows.append((q, f"r{j}", score))
            if label is not None:
                qrel_rows.append((q, f"r{j}", label))
        qrel_rows.extend((q, f"m{j}", label) for j, label in enumerate(missed))
    run = pl.DataFrame(run_rows, schema=RUN_SCHEMA, orient="row")
    qrels = pl.DataFrame(qrel_rows, schema=QREL_SCHEMA, orient="row")
    out = ev.evaluate_frame(
        run,
        qrels,
        gains=ev.GAINS[table_name],
        cutoffs=CUTOFFS,
        allow_missing=True,
        allow_unjudged=True,  # the cases score unjudged products on purpose
    )
    assert out["query_id"].to_list() == list(range(len(cases)))

    run_dict = {str(q): {} for q in range(len(cases))}
    for q, product, score in run_rows:
        run_dict[str(q)][product] = score
    qrel_dict: dict[str, dict[str, str]] = {}
    for q, product, label in qrel_rows:
        qrel_dict.setdefault(str(q), {})[product] = label
    dicts = {
        k: ev.evaluate(run_dict, qrel_dict, gains=ev.GAINS[table_name], cutoff=k) for k in (1, 4)
    }

    for row, (index, (_, labels, missed)) in zip(out.iter_rows(named=True), cases):
        judged = [label for label in labels if label is not None] + missed
        want = expected(index, table_name)
        where = (CASES[index], row["query_id"])
        assert row["n_judged"] == len(judged) and row["n_exact"] == judged.count("E"), where
        assert row["idcg"] == pytest.approx(ideal(judged, table, None), abs=TOL), where
        full = ideal(judged, table, None)
        assert row["ndcg"] == pytest.approx(
            want["dcg"][None] / full if full > 0 else 0.0, abs=TOL
        ), where
        for k in CUTOFFS:
            idcg = ideal(judged, table, k)
            assert row[f"dcg@{k}"] == pytest.approx(want["dcg"][k], abs=TOL), (where, k)
            assert row[f"ndcg@{k}"] == pytest.approx(
                want["dcg"][k] / idcg if idcg > 0 else 0.0, abs=TOL
            )
            assert row[f"irrelevant@{k}"] == pytest.approx(float(want["irrelevant"][k]), abs=TOL)
            if "E" in judged:
                assert row[f"exact_p@{k}"] == pytest.approx(float(want["exact_p"][k]), abs=TOL)
            else:
                assert row[f"exact_p@{k}"] is None, (where, k)
        for k, by_query in dicts.items():
            d = by_query[str(row["query_id"])]
            assert d["ndcg"] == pytest.approx(row["ndcg"], abs=TOL)
            assert d[f"irrelevant@{k}"] == pytest.approx(float(want["irrelevant"][k]), abs=TOL)
            if "E" in judged:
                assert d[f"exact_p@{k}"] == pytest.approx(float(want["exact_p"][k]), abs=TOL)
            else:
                assert f"exact_p@{k}" not in d


def test_ties_are_exact_float_equality_in_both_paths():
    tie = (1.0 + 1.0 / math.log2(3)) / 2  # E at rank 1 or 2, equally likely
    strict_wrong = 1.0 / math.log2(3)  # the I ranks first
    cases = [
        ([0.1 + 0.2, 0.3], strict_wrong),  # 0.30000000000000004 is one ulp above 0.3: no tie
        ([1.0, math.nextafter(1.0, 0.0)], strict_wrong),
        ([0.3, 0.3], tie),
        ([0.0, -0.0], tie),  # -0.0 == 0.0
        ([-0.0, 0.0], tie),
        ([math.inf, math.inf], tie),
        ([-math.inf, -math.inf], tie),
    ]
    labels = ["I", "E"]
    for scores, want in cases:
        assert ev.expected_dcg(scores, [0.0, 1.0]) == pytest.approx(want, abs=TOL), scores
        run = pl.DataFrame(
            {"query_id": [1, 1], "product_id": ["a", "b"], "score": scores}, schema=RUN_SCHEMA
        )
        qrels = pl.DataFrame(
            {"query_id": [1, 1], "product_id": ["a", "b"], "esci_label": labels}, schema=QREL_SCHEMA
        )
        row = ev.evaluate_frame(run, qrels, cutoffs=(1,)).row(0, named=True)
        assert row["ndcg"] == pytest.approx(want, abs=TOL), scores  # IDCG is 1
        assert row["irrelevant@1"] == pytest.approx(ev.irrelevant_at_k(scores, labels, 1), abs=TOL)
        assert row["exact_p@1"] == pytest.approx(
            ev.exact_precision_at_k(scores, labels, 1), abs=TOL
        )


def test_protocol_a_numbers_do_not_depend_on_product_ids():
    # trec_eval's failure mode: renaming products inside a query (consistently in run and qrels)
    # must not move any metric beyond float rounding, however heavy the ties.
    rng = random.Random("rename")
    run_rows, qrel_rows = [], []
    for q in range(300):
        for j in range(rng.randint(1, 25)):
            product = f"p{q}-{j:02d}"
            run_rows.append((q, product, float(rng.randint(0, 2))))
            qrel_rows.append((q, product, rng.choice(LABELS)))
    run = pl.DataFrame(run_rows, schema=RUN_SCHEMA, orient="row")
    qrels = pl.DataFrame(qrel_rows, schema=QREL_SCHEMA, orient="row")
    names = [f"n{i:05d}" for i in range(len(run_rows))]
    rng.shuffle(names)
    mapping = {product: name for (_, product, _), name in zip(run_rows, names)}
    renamed = ev.evaluate_frame(
        run.with_columns(pl.col("product_id").replace_strict(mapping)),
        qrels.with_columns(pl.col("product_id").replace_strict(mapping)),
        cutoffs=(1, 4, 10),
    )
    original = ev.evaluate_frame(run, qrels, cutoffs=(1, 4, 10))
    for column in original.columns:
        assert original[column].is_null().to_list() == renamed[column].is_null().to_list(), column
        gap = (original[column].cast(pl.Float64) - renamed[column].cast(pl.Float64)).abs().max()
        assert gap is None or gap <= TOL, column


# ------------------------------------------------------------------------- IDCG over all judged


@pytest.mark.parametrize(
    ("table_name", "grades"),
    [
        ("linear_corrected", {"E": 100, "S": 10, "C": 1, "I": 0}),
        ("linear_swapped", {"E": 100, "S": 1, "C": 10, "I": 0}),
    ],
)
def test_idcg_over_every_judged_item_matches_trec_eval_on_incomplete_runs(table_name, grades):
    # The builder's trec_eval check used complete runs, where "IDCG over all judged" and "IDCG
    # over what the run returned" coincide. Here each run misses judged products and scores
    # unjudged ones; trec_eval builds its ideal from the qrels alone.
    pytrec_eval = pytest.importorskip("pytrec_eval")
    rng = random.Random(f"incomplete/{table_name}")
    run_rows, qrel_rows = [], []
    for q in range(300):
        n = rng.randint(1, 30)
        judged = [(f"j{q}-{j}", rng.choice(LABELS)) for j in range(n)]
        qrel_rows.extend((q, product, label) for product, label in judged)
        scored = [product for product, _ in rng.sample(judged, rng.randint(1, n))]
        scored += [f"u{q}-{j}" for j in range(rng.randint(0, 3))]
        scores = rng.sample(range(100_000), len(scored))  # distinct: trec_eval breaks ties by docno
        run_rows.extend((q, product, s / 3.0) for product, s in zip(scored, scores))
    run = pl.DataFrame(run_rows, schema=RUN_SCHEMA, orient="row")
    qrels = pl.DataFrame(qrel_rows, schema=QREL_SCHEMA, orient="row")
    trec_qrels: dict[str, dict[str, int]] = {}
    for q, product, label in qrel_rows:
        trec_qrels.setdefault(str(q), {})[product] = grades[label]
    trec_run: dict[str, dict[str, float]] = {}
    for q, product, score in run_rows:
        trec_run.setdefault(str(q), {})[product] = score
    trec = pytrec_eval.RelevanceEvaluator(trec_qrels, {"ndcg", "ndcg_cut.1,4,10"}).evaluate(
        trec_run
    )
    out = ev.evaluate_frame(
        run,
        qrels,
        gains=ev.GAINS[table_name],
        cutoffs=(1, 4, 10),
        allow_missing=True,
        allow_unjudged=True,
    )
    assert out.height == len(trec) == 300
    for row in out.iter_rows(named=True):
        theirs = trec[str(row["query_id"])]
        assert row["ndcg"] == pytest.approx(theirs["ndcg"], abs=TOL)
        for k in (1, 4, 10):
            assert row[f"ndcg@{k}"] == pytest.approx(theirs[f"ndcg_cut_{k}"], abs=TOL)


# -------------------------------------------------------------------------- closed-form random


@pytest.mark.parametrize("table_name", list(TABLES))
def test_closed_form_random_equals_the_mean_over_all_n_factorial_orderings(table_name):
    table = TABLES[table_name]
    rng = random.Random(f"closed/{table_name}")
    lists = [[rng.choice(LABELS) for _ in range(rng.randint(1, 6))] for _ in range(30)]
    lists += [["E", "S", "C", "I", "E", "I", "S"], ["I", "I", "I"], ["C"]]  # 5,040 orders; IDCG 0
    for labels in lists:
        gains = [table[label] for label in labels]
        n = len(gains)
        prefixes = [
            list(itertools.accumulate(gains[i] * disc(r) for r, i in enumerate(perm, start=1)))
            for perm in itertools.permutations(range(n))
        ]
        for k in (None, 1, 2, 3, 4, 6, 10):
            depth = n if k is None else min(k, n)
            mean_dcg = math.fsum(p[depth - 1] for p in prefixes) / len(prefixes)
            idcg = ideal(labels, table, k)
            want = mean_dcg / idcg if idcg > 0 else 0.0
            assert ev.expected_random_ndcg(gains, k) == pytest.approx(want, abs=TOL), (labels, k)
            assert ev.expected_random_ndcg(gains, k) == pytest.approx(
                random_ndcg(labels, table, k), abs=TOL
            )


def test_all_tied_run_gives_the_hypergeometric_random_baselines():
    rng = random.Random("hypergeometric")
    rows, lists = [], {}
    for q in range(300):
        labels = [rng.choice("EESCII") for _ in range(rng.randint(1, 40))]
        lists[q] = labels
        rows.extend((q, f"p{j}", label) for j, label in enumerate(labels))
    qrels = pl.DataFrame(rows, schema=QREL_SCHEMA, orient="row")
    tied = qrels.select("query_id", "product_id", pl.lit(-0.0).alias("score"))
    out = ev.evaluate_frame(tied, qrels, cutoffs=(1, 4, 10, 50))
    for row in out.iter_rows(named=True):
        labels = lists[row["query_id"]]
        n, n_e, n_i = len(labels), labels.count("E"), labels.count("I")
        assert row["ndcg"] == pytest.approx(random_ndcg(labels, CORRECTED, None), abs=TOL)
        for k in (1, 4, 10, 50):
            m = min(k, n)
            no_irrelevant = Fraction(math.comb(n - n_i, m), math.comb(n, m))
            assert row[f"irrelevant@{k}"] == pytest.approx(float(1 - no_irrelevant), abs=TOL)
            if n_e:
                assert row[f"exact_p@{k}"] == pytest.approx(
                    float(Fraction(n_e * m, n * k)), abs=TOL
                )
            assert row[f"ndcg@{k}"] == pytest.approx(random_ndcg(labels, CORRECTED, k), abs=TOL)


def test_anchor_closed_form_random_matches_an_independent_recomputation():
    from esci_search.commands import anchor

    rng = random.Random("anchor")
    rows, lists = [], []
    for q in range(150):
        labels = [rng.choice("EESCII") for _ in range(rng.randint(8, 40))]
        if q % 10 == 0:
            labels = [rng.choice("SCI") for _ in labels]  # no judged E; some may be all I
        lists.append(labels)
        rows.extend((q, f"p{q}-{j}", label) for j, label in enumerate(labels))
    got = anchor.closed_form_random(pl.DataFrame(rows, schema=QREL_SCHEMA, orient="row"))
    assert got["n_queries"] == 150 and got["n_judgments"] == len(rows)
    for name, table in TABLES.items():
        for key, k in (("ndcg", None), ("ndcg@10", 10)):
            want = math.fsum(random_ndcg(labels, table, k) for labels in lists) / len(lists)
            assert got[key][name] == pytest.approx(want, abs=TOL), (name, key)
    irrelevant = [1 - math.comb(len(x) - x.count("I"), 4) / math.comb(len(x), 4) for x in lists]
    exact = [x.count("E") / len(x) for x in lists if "E" in x]
    assert got["irrelevant@4"] == pytest.approx(math.fsum(irrelevant) / len(irrelevant), abs=TOL)
    assert got["exact_p@4"] == pytest.approx(math.fsum(exact) / len(exact), abs=TOL)
    assert got["exact_p@4_excluded"] == sum(1 for x in lists if "E" not in x)
    assert got["n_zero_idcg"] == sum(1 for x in lists if set(x) == {"I"})


# ----------------------------------------------------------------------------- real dev data

DEV = config.prepared_dir() / "us_train_dev.parquet"
needs_dev = pytest.mark.skipif(
    not DEV.exists(), reason="prepared data missing (uv run esci data prepare)"
)


def dev_lists():
    from esci_search import runs

    return (
        runs.labels("dev")
        .group_by("query_id")
        .agg("esci_label")
        .sort("query_id")["esci_label"]
        .to_list()
    )


@pytest.mark.data
@needs_dev
def test_dev_anchor_numbers_in_results_are_reproduced_independently():
    path = config.results_dir() / "anchors.json"
    if not path.exists():
        pytest.skip("results/anchors.json not written yet")
    entry = json.loads(path.read_text(encoding="utf-8"))["closed_form_random"]["dev"]
    lists = dev_lists()
    assert entry["n_queries"] == len(lists) == 4068 and entry["n_judgments"] == 82_360
    for name, table in TABLES.items():
        for key, k in (("ndcg", None), ("ndcg@10", 10)):
            want = math.fsum(random_ndcg(labels, table, k) for labels in lists) / len(lists)
            assert entry[key][name] == pytest.approx(want, abs=TOL), (name, key)
    irrelevant = [1 - math.comb(len(x) - x.count("I"), 4) / math.comb(len(x), 4) for x in lists]
    assert entry["irrelevant@4"] == pytest.approx(math.fsum(irrelevant) / len(lists), abs=TOL)
    exact = [x.count("E") / len(x) for x in lists]
    assert entry["exact_p@4"] == pytest.approx(math.fsum(exact) / len(lists), abs=TOL)
    assert entry["n_zero_idcg"] == 0 and entry["exact_p@4_excluded"] == 0


@pytest.mark.data
@needs_dev
@pytest.mark.parametrize("system", ["L2-minilm-l12-zs", "L4-readme-s1"])
def test_dev_run_files_with_real_ties_match_the_brute_force(system):
    # Real fp32 runs tie: identical texts get identical scores (~260 groups over ~208 dev
    # queries, up to 8 products). Every dev query with a tie is enumerated exhaustively.
    from esci_search import runs

    if not runs.run_exists("A", "dev", system):
        pytest.skip(f"no dev run file for {system}")
    run = runs.read_run("A", "dev", system)
    qrels = runs.labels("dev")
    groups = run.group_by("query_id", "score").len()
    tied = groups.filter(pl.col("len") > 1)["query_id"].unique().to_list()
    assert tied
    out = ev.evaluate_frame(
        run.filter(pl.col("query_id").is_in(tied)),
        qrels.filter(pl.col("query_id").is_in(tied)),
        cutoffs=(4, 10),
    )
    joined = run.join(qrels, on=["query_id", "product_id"]).partition_by("query_id", as_dict=True)
    checked = 0
    for row in out.iter_rows(named=True):
        query = joined[(row["query_id"],)]
        scores, labels = query["score"].to_list(), query["esci_label"].to_list()
        sizes = query.group_by("score").len()["len"].to_list()
        if math.prod(math.factorial(g) for g in sizes) > 40_320:
            continue
        want = brute_force(scores, labels, CORRECTED, ks=(None, 4, 10))
        checked += 1
        full, at_10 = ideal(labels, CORRECTED, None), ideal(labels, CORRECTED, 10)
        assert row["ndcg"] == pytest.approx(want["dcg"][None] / full if full else 0.0, abs=TOL)
        assert row["ndcg@10"] == pytest.approx(want["dcg"][10] / at_10 if at_10 else 0.0, abs=TOL)
        assert row["irrelevant@4"] == pytest.approx(float(want["irrelevant"][4]), abs=TOL)
        if "E" in labels:
            assert row["exact_p@4"] == pytest.approx(float(want["exact_p"][4]), abs=TOL)
    assert checked >= 0.95 * out.height


@pytest.mark.data
@needs_dev
def test_dev_latin_square_of_strict_orderings_reproduces_the_closed_form_exactly():
    # Each query's n cyclic shifts of one random strict ordering put every candidate at every
    # position exactly once, so their mean DCG@k is mean(gain) * sum of discounts with no
    # sampling error. Through the real sorting path, per query, to 1e-12.
    lists = dev_lists()
    code = {"E": 0, "S": 1, "C": 2, "I": 3}
    rng = np.random.default_rng(0)
    queries, items, scores, codes = [], [], [], []
    for index, labels in enumerate(lists):
        n = len(labels)
        shift = np.arange(n)
        position = (rng.permutation(n)[None, :] + shift[:, None]) % n  # row s: positions in shift s
        queries.append(np.repeat(index * 1000 + shift, n))
        items.append(np.tile(np.arange(n), n))
        scores.append(-position.ravel().astype(np.float64))
        codes.append(np.tile(np.array([code[x] for x in labels]), n))
    frame = pl.DataFrame(
        {
            "query_id": np.concatenate(queries),
            "product_id": np.concatenate(items),
            "score": np.concatenate(scores),
            "esci_label": np.concatenate(codes),
        }
    ).with_columns(
        pl.col("product_id").cast(pl.String),
        pl.col("esci_label").replace_strict(
            {v: k for k, v in code.items()}, return_dtype=pl.String
        ),
    )
    out = ev.evaluate_frame(
        frame.select("query_id", "product_id", "score"),
        frame.select("query_id", "product_id", "esci_label"),
        cutoffs=(4, 10),
    )
    per_query = (
        out.group_by((pl.col("query_id") // 1000).alias("index"))
        .agg(pl.col("ndcg", "ndcg@10", "exact_p@4").mean())
        .sort("index")
    )
    worst = 0.0
    for row, labels in zip(per_query.iter_rows(named=True), lists, strict=True):
        worst = max(
            worst,
            abs(row["ndcg"] - random_ndcg(labels, CORRECTED, None)),
            abs(row["ndcg@10"] - random_ndcg(labels, CORRECTED, 10)),
            abs(row["exact_p@4"] - labels.count("E") / len(labels)),
        )
    assert worst <= TOL


@pytest.mark.data
@needs_dev
def test_dev_monte_carlo_through_evaluate_frame_is_within_1e4_of_the_closed_form():
    # Plan Sec. 2.8, week-1 exit gate: "Monte Carlo matches the closed form to <1e-4". The
    # builder's evidence (40 pytrec_eval draws: 0.743022 vs 0.743179, |diff| 1.6e-4, SE 2.4e-4)
    # cannot resolve 1e-4. One draw's dev mean has SD ~0.0015, so 2,000 draws give SE ~3.4e-5.
    # About a minute on DONG: the slowest test here.
    from esci_search import runs

    qrels = runs.labels("dev").sort("query_id", "product_id")
    closed = math.fsum(random_ndcg(labels, CORRECTED, None) for labels in dev_lists()) / 4068
    draws, batch = 2000, 100
    n_rows = qrels.height
    product = pl.Series("product_id", np.arange(n_rows).astype(str))
    big_qrels = pl.DataFrame(
        {
            "query_id": np.concatenate(
                [qrels["query_id"].to_numpy() * batch + r for r in range(batch)]
            ),
            "product_id": pl.concat([product] * batch),
            "esci_label": pl.concat([qrels["esci_label"]] * batch),
        }
    )
    draw_of = big_qrels["query_id"].unique().sort().to_numpy() % batch
    per_draw_count = np.bincount(draw_of, minlength=batch)
    rng = np.random.default_rng(0)
    means = []
    for _ in range(draws // batch):
        run = big_qrels.select("query_id", "product_id").with_columns(
            pl.Series("score", rng.random(n_rows * batch))
        )
        ndcg = ev.evaluate_frame(run, big_qrels, cutoffs=())["ndcg"].to_numpy()
        means.extend(np.bincount(draw_of, weights=ndcg, minlength=batch) / per_draw_count)
    means = np.asarray(means)
    standard_error = means.std(ddof=1) / math.sqrt(len(means))
    assert standard_error < 4e-5  # enough draws to resolve 1e-4
    assert abs(means.mean() - closed) < 1e-4, (means.mean(), closed, standard_error)


@pytest.mark.data
@needs_dev
def test_study_guide_list_length_claims():
    from esci_search import runs

    sizes = runs.labels("dev").group_by("query_id").len()["len"]
    assert sizes.median() == 16 and sizes.min() == 8 and sizes.max() == 188
    assert (sizes < 10).sum() == 26
    test_sizes = runs.candidates("test").group_by("query_id").len()["len"]  # no labels involved
    assert test_sizes.min() >= 8 and test_sizes.max() == 95 and (test_sizes < 10).sum() == 57


# ------------------------------------------------- defects this review found (now pin the fixes)


def test_protocol_b_metrics_are_tie_aware_like_every_other_metric():
    # docs/architecture.md: "Every metric is tie-aware"; plan Sec. 2.6: "tie-aware nDCG for every
    # system". evaluate_retrieval reads only the rank column, so how a retriever broke an exact
    # score tie (product_id, catalog row order) moves DCG@10 and pool recall, which is the
    # trec_eval docno dependence the study guide rejects. Here an E and an I share score 5.0.
    qrels = pl.DataFrame([(1, "a", "E"), (1, "b", "I")], schema=QREL_SCHEMA, orient="row")
    a_first = pl.DataFrame([(1, "a", 5.0, 1), (1, "b", 5.0, 2)], schema=RANK_SCHEMA, orient="row")
    b_first = pl.DataFrame([(1, "b", 5.0, 1), (1, "a", 5.0, 2)], schema=RANK_SCHEMA, orient="row")
    tie_aware = (1.0 + 1.0 / math.log2(3)) / 2  # the E is at rank 1 or 2, equally likely
    for run in (a_first, b_first):
        row = ev.evaluate_retrieval(run, qrels, k_list=(1,)).row(0, named=True)
        assert row["dcg@10_lower"] == pytest.approx(tie_aware, abs=TOL)
        assert row["pool_recall_e@1"] == pytest.approx(0.5, abs=TOL)


def test_cluster_mapping_with_null_cluster_ids_is_refused_in_both_forms():
    # The frame form refuses null cluster ids. The dict form runs str() first, so None becomes
    # the cluster "c:None" and every None-mapped product collapses into one cluster: two judged
    # Exacts become one (n_rel_e 1, DCG@10 1.0 instead of 1.63).
    qrels = pl.DataFrame([(1, "a", "E"), (1, "b", "E")], schema=QREL_SCHEMA, orient="row")
    run = pl.DataFrame([(1, "a", 2.0, 1), (1, "b", 1.0, 2)], schema=RANK_SCHEMA, orient="row")
    as_frame = pl.DataFrame(
        {"product_id": ["a", "b"], "cluster_id": [None, None]},
        schema={"product_id": pl.String, "cluster_id": pl.String},
    )
    with pytest.raises(ValueError, match="null"):
        ev.evaluate_retrieval(run, qrels, k_list=(2,), clusters=as_frame)
    with pytest.raises(ValueError, match="null"):
        ev.evaluate_retrieval(run, qrels, k_list=(2,), clusters={"a": None, "b": None})


def test_week_one_gate_defers_when_two_tables_fall_inside_the_tolerance():
    # Plan Sec. 2.8, week-1 exit gate: "If two variants fall inside the tolerance, the week-3 L4
    # diagnostic decides." gate() reports a plain pass when linear_corrected is merely closest.
    from esci_search.commands import anchor

    verdict = anchor.gate(
        {
            "linear_corrected": 0.7483,
            "exp_corrected": 0.7505,
            "linear_swapped": 0.7100,
            "exp_swapped": 0.7070,
        }
    )
    assert verdict["pass"] is not True


@pytest.mark.data
@needs_dev
def test_study_guide_dev_exact_share_claim():
    # docs/study/evaluator.md Sec. 3.2 said "43.3% of dev judgments are E". Dev is 35,619 /
    # 82,360 = 43.25%, which rounds to 43.2; 43.3% is the train+dev share (results/audit.md:
    # train 43.35, dev 43.25, both 43.33). The test reads the claim from the guide, so it checks
    # whatever the guide says now rather than hard-coding either number.
    from esci_search import runs

    guide = (config.REPO_ROOT / "docs" / "study" / "evaluator.md").read_text(encoding="utf-8")
    claims = re.findall(r"(\d+\.\d)% of dev judgments are E", guide)
    assert claims, "the guide no longer states the dev E share"
    dev = runs.labels("dev")
    share = round(100 * dev.filter(pl.col("esci_label") == "E").height / dev.height, 1)
    assert share == 43.2 and all(float(claim) == share for claim in claims), (claims, share)


def test_aggregate_of_the_dict_path_reports_zero_idcg_queries():
    # Module convention: a zero-IDCG query scores 0.0 "and the caller reports it". Study guide
    # Sec. 4: aggregate() "takes any per-query frame, or evaluate()'s dict, and returns {"n",
    # "n_zero_idcg", ...}". For evaluate()'s dict the key is missing: the all-I query is averaged
    # in as 0.0 with no count.
    qrels = {"all-irrelevant": {"a": "I", "b": "I"}, "fine": {"c": "E", "d": "S"}}
    run = {"all-irrelevant": {"a": 1.0, "b": 0.0}, "fine": {"c": 1.0, "d": 0.0}}
    summary = ev.aggregate(ev.evaluate(run, qrels))
    assert summary.get("n_zero_idcg") == 1
