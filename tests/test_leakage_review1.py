"""Adversarial review of leakage.py (review 1): leaky scorers the harness must catch, honest ones it
must pass, the name gate against the plan's leak list, and the cross-fitting key.

Agent-written (2026-10-28). Harness internals are re-derived by brute force on randomized inputs;
leaky scorers are written to dodge each perturbation (row order, list size, label priors through
group statistics, float accumulation order); data-marked tests recompute the guide's numbers from
ESCI_DATA/prepared with code of our own. Nothing here reads ESCI_DATA/sealed.

Tests whose docstring starts with DEFECT failed against the first version of the module on purpose;
they pass since the fix of 2026-10-28 and stay as regression tests, their docstrings describing the
defect they pin. Where the fix changed the contract, the test says how it was adapted. The scorer
stand-ins (lexical, semantic) hash the product's title, not its id, because id_relabel now fails
anything computed from the ids. The defects were:
- precomputed feature columns reach the scorer, so a list-size flag, a judged-list count, a
  within-list z-score or a per-query label prior with an allowed name passes BOTH gates;
- label and slice columns under other names (is_exact, esci, y_true, query_type) reach the scorer;
- query_id reaches every scorer, carries the hidden source tag on real data, and id-keyed lookups
  (labels, source) pass every perturbation;
- a memoized scorer (list statistics cached by query text, an index cached by catalog snapshot)
  defeats candidate_subset and catalog_order;
- one random cycle catches a position tie-break only when the tied pair happens to flip;
- the subset always keeps floor(n/2), so a size threshold at 20 survives 16- and 40-lists;
- checks that compare nothing (no perturbations, a skipped catalog shuffle, qrels from another
  split) pass;
- float-order nondeterminism across processes (set iteration under PYTHONHASHSEED) escapes the
  identity control;
- the allowlist's open tags and the ban list admit plan-listed leaks, ban honest names and miss
  PascalCase acronyms;
- the plan's "calibration data from train only" has no guard, and the guide's recipe passes test
  queries; normalize= replaces the default key instead of coarsening it; the real folds fail the
  audit's own coarser key;
- the guide's smallest-real-metric-change floor is twice too high.
"""

from __future__ import annotations

import functools
import hashlib
import math
import os
import re
import runpy
import subprocess
import sys
import zlib
from collections import Counter

import numpy as np
import polars as pl
import pytest

from esci_search import audit, config, evaluator, leakage, runs
from esci_search.data import normalize_query
from esci_search.leakage import (
    BANNED_FEATURES,
    PERTURBATIONS,
    LeakageError,
    assert_cross_fitted,
    assert_no_query_overlap,
    banned_reasons,
    check_feature_columns,
    perturbation_check,
)

GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
VOCAB = ["red", "blue", "shoe", "hat", "usb", "cable", "gluten", "free", "bread", "nut", "bar",
         "mouse", "pad", "wireless"]


# ------------------------------------------------------------------------------------ helpers


def u(*parts) -> float:
    """A deterministic pseudo-random number in [0, 1) from any key."""
    return zlib.crc32("|".join(map(str, parts)).encode()) / 2**32


def make_case(seed: int, n_queries: int = 12, max_size: int = 9, string_ids: bool = False):
    """(candidates, catalog, qrels): interleaved query rows, singleton lists, exact score ties.

    Titles come from a small pool, so content-identical products tie exactly, and the catalog
    holds products no query judges (they still move IDF and the average length).
    """
    rng = np.random.default_rng(seed)

    def words(most: int) -> str:
        return " ".join(rng.choice(VOCAB, size=int(rng.integers(1, most + 1)), replace=False))

    pool = [words(3) for _ in range(10)]
    rows, titles = [], {}
    for q in range(n_queries):
        query, source = words(2), ["other", "negations", "parse_pattern"][q % 3]
        qid = f"q{q:03d}" if string_ids else 1000 + q
        for _ in range(int(rng.integers(1, max_size + 1))):
            pid = f"p{len(titles):04d}"
            titles[pid] = pool[int(rng.integers(len(pool)))]
            rows.append({"query_id": qid, "query": query, "query_norm": query, "product_id": pid,
                         "source": source, "title": titles[pid]})
    for extra in range(25):
        titles[f"x{extra:03d}"] = pool[int(rng.integers(len(pool)))]
    frame = pl.DataFrame(rows)
    frame = frame[rng.permutation(frame.height)]
    catalog = pl.DataFrame({"product_id": list(titles), "product_title": list(titles.values())})
    labels = pl.Series("esci_label", rng.choice(list(GAIN), size=frame.height))
    return frame, catalog, frame.select("query_id", "product_id").with_columns(labels)


def bm25(cands: pl.DataFrame, products: pl.DataFrame, k1: float = 1.2, b: float = 0.75):
    """Honest title BM25: N, df and the total length are integer counts over the given catalog,
    exact in any order, and each pair adds its terms in query order."""
    docs = {p: t.split() for p, t in zip(products["product_id"], products["product_title"])}
    n_docs = len(docs)
    df = Counter(term for terms in docs.values() for term in set(terms))
    avgdl = sum(len(terms) for terms in docs.values()) / n_docs
    out = np.empty(cands.height)
    for i, (query, pid) in enumerate(zip(cands["query"], cands["product_id"])):
        terms = docs[pid]
        tf = Counter(terms)
        norm = k1 * (1 - b + b * len(terms) / avgdl)
        score = 0.0
        for term in query.split():
            if term in tf:
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * (k1 + 1) / (tf[term] + norm)
        out[i] = score
    return out


def _vec(text: str, dim: int = 16) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float32)
    for token in text.split():
        out += np.random.default_rng(zlib.crc32(token.encode())).standard_normal(dim).astype(
            np.float32)
    return out


def per_query_cosine(cands: pl.DataFrame, products: pl.DataFrame, noise: float = 1e-7):
    """Honest neural stand-in, batched as the guide recommends: one query per batch, rows sorted by
    product_id. noise x (the batch's longest title) stands in for padding, so a batch's content
    moves its scores (under the subset) while row and catalog order move nothing."""
    titles = dict(zip(products["product_id"], products["product_title"]))
    out = np.empty(cands.height)
    framed = cands.with_row_index("row").sort("query_id", "product_id")
    for _, batch in framed.group_by("query_id", maintain_order=True):
        q = np.stack([_vec(t) for t in batch["query"]])
        p = np.stack([_vec(titles[pid]) for pid in batch["product_id"]])
        norms = np.linalg.norm(q, axis=1) * np.linalg.norm(p, axis=1) + np.float32(1e-6)
        longest = max(len(titles[pid]) for pid in batch["product_id"])
        cosine = ((q * p).sum(axis=1) / norms).astype(np.float64)
        out[batch["row"].to_numpy()] = cosine + noise * longest
    return out


def within_query(cands: pl.DataFrame, values: np.ndarray, how: str) -> np.ndarray:
    frame = pl.DataFrame({"q": cands["query_id"], "v": values})
    expr = {"max": pl.col("v").max(), "mean": pl.col("v").mean(), "len": pl.len(),
            "pos": pl.int_range(pl.len())}[how]
    return frame.select(expr.over("q")).to_series().to_numpy().astype(np.float64)


def outcome(score_fn, frame, products, kind, **kwargs) -> set[str]:
    """Names of the failed perturbations; empty when the check passed."""
    try:
        perturbation_check(score_fn, frame, products, kind, **kwargs)
    except LeakageError as caught:
        return {r.name for r in caught.report.results if not r.passed}
    return set()


def lists_of(sizes: list[int], shared: int = 0) -> pl.DataFrame:
    """One query per size; with shared > 0 each list also holds 4 products judged in other lists."""
    rows = []
    for q, size in enumerate(sizes):
        own = [f"u{q}_{j}" for j in range(size - (4 if shared else 0))]
        common = [f"s{(q + j) % shared}" for j in range(4)] if shared else []
        rows += [{"query_id": q, "query": f"query {q}", "query_norm": f"query {q}",
                  "product_id": p, "title": f"title of {p}"} for p in own + common]
    return pl.DataFrame(rows)


def lexical(cands) -> np.ndarray:
    """A content stand-in: hashes the query and the product's title (its id would fail
    id_relabel, which now runs by default)."""
    return np.array([u("lex", q, t) for q, t in zip(cands["query"], cands["title"])])


def semantic(cands) -> np.ndarray:
    return np.array([u("sem", q, t) for q, t in zip(cands["query"], cands["title"])])


# ---------------------------------------------------------------- harness internals, brute force


@pytest.mark.parametrize("n", range(2, 11))
def test_cycle_is_one_orbit_through_every_row(n):
    rng = np.random.default_rng(100 + n)
    for _ in range(30):
        perm = leakage._cycle(n, rng)
        assert sorted(perm.tolist()) == list(range(n)) and not np.any(perm == np.arange(n))
        seen, i = {0}, int(perm[0])
        while i != 0:
            seen.add(i)
            i = int(perm[i])
        assert len(seen) == n


def test_cycle_is_uniform_over_the_24_five_cycles():
    rng = np.random.default_rng(1)
    counts = Counter(tuple(leakage._cycle(5, rng).tolist()) for _ in range(12_000))
    assert len(counts) == math.factorial(4)
    assert all(390 < c < 610 for c in counts.values()), counts  # 500 +- 5 sd


@pytest.mark.parametrize("seed", range(8))
def test_half_per_query_keeps_floor_half_of_each_query_uniformly(seed):
    """The first of candidate_subset's two draws since the fix (the second is the spread)."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 12, size=int(rng.integers(20, 90)))
    qcodes = np.unique(raw, return_inverse=True)[1].reshape(-1)
    kept = np.zeros(len(qcodes))
    for _ in range(400):
        rows = leakage._half_per_query(qcodes, rng)
        assert np.all(np.diff(rows) > 0)
        sizes = np.bincount(qcodes)
        assert np.array_equal(np.bincount(qcodes[rows], minlength=len(sizes)),
                              np.maximum(sizes // 2, 1))
        kept[rows] += 1
    expected = (np.maximum(np.bincount(qcodes) // 2, 1) / np.bincount(qcodes))[qcodes] * 400
    assert np.all(np.abs(kept - expected) < 5 * np.sqrt(400 * 0.25) + 1)  # each row equally likely


@pytest.mark.parametrize("seed", range(8))
def test_subset_per_query_keeps_1_to_n_minus_1_spread_over_each_list_size(seed):
    """Added with the fix for the floor(n/2) defect (below): candidate_subset's second draw keeps
    k in 1..n-1 of each query with n >= 2, and within each list size the m queries' k are a
    stratified spread: the j-th smallest lies in [1 + floor(j (n-1) / m), 1 + floor((j+1) (n-1) /
    m)]. Rows within a query are equally likely."""
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 12, size=int(rng.integers(20, 90)))
    qcodes = np.unique(raw, return_inverse=True)[1].reshape(-1)
    sizes = np.bincount(qcodes)
    kept = np.zeros(len(qcodes))
    for _ in range(400):
        rows = leakage._subset_per_query(qcodes, rng)
        assert np.all(np.diff(rows) > 0)
        counts = np.bincount(qcodes[rows], minlength=len(sizes))
        assert np.all(counts[sizes == 1] == 1)
        assert np.all((counts[sizes >= 2] >= 1) & (counts[sizes >= 2] <= sizes[sizes >= 2] - 1))
        for n in np.unique(sizes[sizes >= 2]):
            got = np.sort(counts[sizes == n])
            j = np.arange(len(got))
            assert np.all(got >= 1 + (j * (n - 1)) // len(got)), (n, got)
            assert np.all(got <= 1 + ((j + 1) * (n - 1)) // len(got)), (n, got)
        kept[rows] += 1
    for q in range(len(sizes)):  # within a query, every row is kept about equally often
        share = kept[qcodes == q]
        assert np.all(np.abs(share - share.mean()) < 5 * np.sqrt(400 * 0.25) + 1)


@pytest.mark.parametrize("seed", range(8))
def test_reordered_queries_matches_pairwise_signs(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 6, size=50)
    a = rng.integers(0, 3, size=50).astype(float)
    b = a.copy()
    flip = rng.random(50) < 0.2
    b[flip] = rng.integers(0, 3, size=int(flip.sum()))
    bad = {int(q[i]) for i in range(50) for j in range(50)
           if q[i] == q[j] and np.sign(a[i] - a[j]) != np.sign(b[i] - b[j])}
    assert leakage._reordered_queries(q, a, b) == len(bad)


@pytest.mark.parametrize("seed", range(8))
def test_max_metric_diff_matches_brute_force(seed):
    rng = np.random.default_rng(seed)

    def frame(ids):
        cols = {"query_id": ids}
        for c in ("ndcg", "exact_p@4"):
            v = rng.random(len(ids)).round(1)
            cols[c] = [None if (c == "exact_p@4" and x < 0.2) else float(x) for x in v]
        return pl.DataFrame(cols, schema={"query_id": pl.Int64, "ndcg": pl.Float64,
                                          "exact_p@4": pl.Float64})

    ids = list(range(10))
    ref = frame(ids)
    got = ref.clone() if seed % 3 == 0 else frame(ids if seed % 3 == 1 else ids[:-1])
    worst = 0.0
    g = {r["query_id"]: r for r in got.iter_rows(named=True)}
    for row in ref.iter_rows(named=True):
        other = g.get(row["query_id"])
        for c in ("ndcg", "exact_p@4"):
            x, y = row[c], None if other is None else other[c]
            if (x is None) != (y is None) or other is None:
                worst = math.inf
            elif x is not None:
                worst = max(worst, abs(x - y))
    assert leakage._max_metric_diff(ref, got)[0] == worst


def test_scores_contract():
    out = leakage._scores(np.array([-0.0, 1.0]), 2)
    assert not np.signbit(out[0]) and out.dtype == np.float64
    assert leakage._scores(pl.DataFrame({"score": [1.0, 2.0]}), 2).tolist() == [1.0, 2.0]
    for bad in ([1.0], [1.0, math.nan], [1.0, math.inf]):
        with pytest.raises(ValueError):
            leakage._scores(np.array(bad), 2)


# ------------------------------------------------------------------- honest scorers must pass


@pytest.mark.parametrize("seed", range(10))
def test_honest_bm25_passes_on_random_frames_through_the_real_evaluator(seed):
    frame, catalog, qrels = make_case(seed, string_ids=bool(seed % 2))
    scores = bm25(frame, catalog)
    pairs = Counter(zip(frame["query_id"], scores))
    assert any(c > 1 for c in pairs.values())  # exact ties exist for the checks to get wrong
    report = perturbation_check(bm25, frame, catalog, "lexical", qrels=qrels, seed=seed)
    assert report.metric_check == "evaluator.evaluate_frame"
    assert [r.name for r in report.results] == list(PERTURBATIONS)
    assert all(r.changed == 0 and r.max_metric_diff == 0.0 for r in report.results)
    assert report.hidden_columns == ["source"]


@pytest.mark.parametrize("seed", range(4))
def test_an_honest_ltr_with_in_scorer_features_passes_both_gates(seed):
    """A fixed linear LTR over allowed features computed pointwise inside score_fn."""
    frame, catalog, qrels = make_case(seed, n_queries=20)
    names = ["bm25_title", "match_coverage_title", "len_title_tokens", "len_query_tokens"]
    assert check_feature_columns(names) == names

    def features(c, p) -> np.ndarray:
        titles = dict(zip(p["product_id"], p["product_title"]))
        doc = [titles[x].split() for x in c["product_id"]]
        query = [q.split() for q in c["query"]]
        coverage = [sum(t in set(d) for t in q) / len(q) for q, d in zip(query, doc)]
        return np.column_stack([bm25(c, p), coverage, [len(d) for d in doc],
                                [len(q) for q in query]])

    def linear_ltr(c, p):
        return features(c, p) @ np.array([0.7, 1.3, -0.05, 0.01])

    report = perturbation_check(linear_ltr, frame, catalog, "ltr", qrels=qrels, seed=seed)
    assert all(r.changed == 0 and r.max_metric_diff == 0.0 for r in report.results)


@pytest.mark.parametrize("seed", range(4))
def test_honest_per_query_batched_neural_scorer_passes(seed):
    frame, catalog, qrels = make_case(seed, n_queries=18, max_size=8)
    report = perturbation_check(per_query_cosine, frame, catalog, "neural", qrels=qrels,
                                seed=seed)
    by_name = {r.name: r for r in report.results}
    assert all(by_name[n].changed == 0 for n in ("identity", "candidate_order", "catalog_order"))
    assert 0 < by_name["candidate_subset"].max_abs_diff <= 1e-5


# ---------------------------------------------------------- leaky scorers the harness catches


@pytest.mark.parametrize("seed", range(6))
def test_each_textbook_leak_fails_exactly_the_perturbation_built_for_it(seed):
    # 40 queries: a list maximum only moves when every row holding it is dropped, and the small
    # title pool ties maxima often, so a 16-query toy can keep a maximum in every list by luck.
    frame, catalog, _ = make_case(seed, n_queries=40, max_size=9)

    def global_row(c, p):  # a 1e-12 tie-break by row number
        return bm25(c, p) + 1e-12 * np.arange(c.height)

    def list_position(c, p):  # rank in the judged list, as the file lists it
        return bm25(c, p) + 1e-12 * within_query(c, np.zeros(c.height), "pos")

    def list_size(c, p):  # the 16-vs-40 leak, as an interaction with the lexical score
        return bm25(c, p) * (1 + 0.01 * within_query(c, np.zeros(c.height), "len"))

    def candidate_set_idf(c, p):  # IDF over the judged candidates instead of the catalog
        judged = p.join(c.select("product_id").unique(), on="product_id", how="semi")
        return bm25(c, judged)

    def catalog_row(c, p):  # bm25s/FAISS doc ids are catalog row positions
        row = {pid: i for i, pid in enumerate(p["product_id"])}
        return bm25(c, p) + 1e-12 * np.array([row[x] for x in c["product_id"]])

    def max_normalized(c, p):  # a within-list statistic
        s = bm25(c, p)
        top = within_query(c, s, "max")
        return np.divide(s, top, out=np.zeros_like(s), where=top > 0)

    def label_prior_proxy(c, p):  # the query's "Exact share" through a group statistic of a proxy
        titles = dict(zip(p["product_id"], p["product_title"]))
        full = np.array([set(q.split()) <= set(titles[x].split())
                         for q, x in zip(c["query"], c["product_id"])], dtype=float)
        return bm25(c, p) + within_query(c, full, "mean") * semantic(c)

    # candidate_reverse (added by the fix) flips every pair, so it catches both position leaks too.
    expected = {
        global_row: {"candidate_order", "candidate_reverse", "candidate_subset"},
        list_position: {"candidate_order", "candidate_reverse", "candidate_subset"},
        list_size: {"candidate_subset"},
        candidate_set_idf: {"candidate_subset"},
        catalog_row: {"catalog_order"},
        max_normalized: {"candidate_subset"},
        label_prior_proxy: {"candidate_subset"},
    }
    for score_fn, failed in expected.items():
        assert outcome(score_fn, frame, catalog, "lexical", seed=seed) == failed, score_fn.__name__


def test_a_softmax_over_the_list_is_caught_for_a_neural_scorer():
    """Listwise normalization (a softmax over the query's candidates) moves every score by far more
    than 1e-5 when half the list goes, so the neural tolerance still catches it under the subset."""
    frame, catalog, _ = make_case(2, n_queries=20, max_size=9)

    def list_softmax(c, p):
        s = per_query_cosine(c, p)
        z = np.exp(s - within_query(c, s, "max"))
        return z / pl.DataFrame({"q": c["query_id"], "z": z}).select(
            pl.col("z").sum().over("q")).to_series().to_numpy()

    assert outcome(list_softmax, frame, catalog, "neural") == {"candidate_subset"}


def test_a_product_judged_count_across_lists_is_caught():
    """Task-1 membership as a statistic: in how many judged lists a product appears."""
    frame = lists_of([12] * 10, shared=8)

    def judged_lists(c, p):
        return lexical(c) + 0.1 * c.select(pl.len().over("product_id")).to_series().to_numpy()

    assert outcome(judged_lists, frame, None, "ltr") == {"candidate_subset"}


@pytest.mark.parametrize("name", ["candidate_order", "catalog_order"])
def test_float_accumulation_order_is_caught_exactly_when_the_bits_move(name):
    """Rebuild the harness's permutation from its seed rule default_rng([seed, index]) and require a
    failure exactly when the scores' bits really moved: float32 pairwise sums depend on order."""
    frame, catalog, _ = make_case(3, n_queries=10)

    def float_order(c, p):
        # x[-4:] rather than x[1:]: catalog_order now renames ids to "~" + id (same sort order).
        raw = np.array([1.0 / (3.0 + int(x[-4:])) for x in c["product_id"]], dtype=np.float32)
        weights = np.array([1.0 / (7.0 + len(t)) for t in p["product_title"]], dtype=np.float32)
        return raw.astype(np.float64) / float(raw.sum()) * float(weights.sum())

    moved_seeds = 0
    for seed in range(12):
        rng = np.random.default_rng([seed, PERTURBATIONS.index(name)])
        base = float_order(frame, catalog)
        if name == "candidate_order":
            perm = leakage._cycle(frame.height, rng)
            got = np.empty(frame.height)
            got[perm] = float_order(frame[perm], catalog)
        else:
            got = float_order(frame, catalog[leakage._cycle(catalog.height, rng)])
        moved = bool(np.any(base != got))
        moved_seeds += moved
        assert (outcome(float_order, frame, catalog, "lexical", seed=seed,
                        perturbations=(name,)) == {name}) == moved, seed
    assert moved_seeds >= 4


def test_nondeterminism_fails_the_identity_control():
    frame, catalog, _ = make_case(5)
    rng = np.random.default_rng(0)

    def jitter(c, p):
        return bm25(c, p) + 1e-13 * rng.random(c.height)

    with pytest.raises(LeakageError, match="not deterministic") as caught:
        perturbation_check(jitter, frame, catalog, "ltr")
    assert not caught.value.report.results[0].passed


def test_in_scorer_versions_of_the_precomputed_leaks_are_caught():
    """Control for the precomputed-column defect: the same features computed inside score_fn fail
    candidate_subset, so the hole is specifically that columns precomputed upstream are trusted."""
    frame = lists_of([16] * 5 + [40] * 5, shared=8)
    in_scorer = {
        "list size flag": lambda c: within_query(c, np.zeros(c.height), "len") == 40,
        "judged-list count": lambda c: c.select(pl.len().over("product_id")).to_series()
        .to_numpy(),
        "within-list z-score": lambda c: (semantic(c) - within_query(c, semantic(c), "mean")),
    }
    for name, feature in in_scorer.items():
        def ltr(c, p, feature=feature):
            return lexical(c) + feature(c).astype(float) * semantic(c)

        assert outcome(ltr, frame, None, "ltr") == {"candidate_subset"}, name


# --------------------------------------------------------- defects: leaks the harness passes


def _precomputed(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    if column == "query_has_40_candidates":  # list size (allowed by query_has_<tag>)
        expr = (pl.len().over("query_id") == 40).cast(pl.Float64)
    elif column == "attr_judged_count":  # Task-1 membership statistic (allowed by attr_<tag>)
        expr = pl.len().over("product_id").cast(pl.Float64)
    elif column == "cos_minilm_l12_zscore":  # within-list statistic (allowed by cos_<tag>)
        s = pl.Series(semantic(frame))
        frame = frame.with_columns(_s=s)
        expr = (pl.col("_s") - pl.col("_s").mean().over("query_id")) / pl.col("_s").std().over(
            "query_id")
    else:  # attr_share_exact: the per-query Exact share from the labels (a label prior)
        labels = pl.Series([("E" if u("label", p) < 0.45 else "I") for p in frame["product_id"]])
        frame = frame.with_columns(_l=labels)
        expr = (pl.col("_l") == "E").cast(pl.Float64).mean().over("query_id")
    return frame.with_columns(expr.alias(column)).drop("_s", "_l", strict=False)


@pytest.mark.parametrize(
    "column",
    ["query_has_40_candidates", "attr_judged_count", "cos_minilm_l12_zscore", "attr_share_exact"],
)
def test_a_precomputed_feature_column_cannot_carry_a_plan_listed_leak_past_both_gates(column):
    """DEFECT (blocker). _scorer_view is default-allow: every column without a banned name reaches
    score_fn, and candidate_subset only drops rows, so a value computed upstream from the whole
    list (or from the labels) never changes. A feature table plus model.predict, the natural way to
    write the L5 check, then passes perturbation_check, and with an allowed name it also passes
    check_feature_columns. The four columns are the plan's own leaks: candidates per query, Task-1
    membership, a within-list statistic (guide 3.2: "deliberately not allowed") and a per-query
    label prior."""
    frame = _precomputed(lists_of([16] * 5 + [40] * 5, shared=8), column)

    def ltr_predict(c, p):  # e.g. LightGBM over the precomputed feature table
        return lexical(c) + c[column].to_numpy() * semantic(c)

    stopped = []
    try:
        check_feature_columns([column])
    except LeakageError:
        stopped.append("check_feature_columns")
    try:
        perturbation_check(ltr_predict, frame, None, "ltr")
    except (LeakageError, pl.exceptions.ColumnNotFoundError):
        stopped.append("perturbation_check")
    assert stopped, f"{column!r} carried a plan-listed leak past both gates"


@pytest.mark.parametrize("name", ["is_exact", "esci", "y_true", "relevant", "ESCILabel",
                                  "query_type"])
def test_label_and_slice_columns_never_reach_the_scorer_whatever_their_name(name):
    """DEFECT (major). Label refusal and slice hiding are name regexes over a default-allow view. A
    label stored as is_exact (plan ablation 5's binary target), esci, y_true, relevant or
    ESCILabel, or the source tag renamed query_type, reaches score_fn; reading it is pointwise, so
    the scorer passes all four perturbations. Guide 4.6 says a scorer that reads the source tag
    "crashes ... instead of passing"."""
    frame, catalog, qrels = make_case(4, n_queries=14)
    joined = frame.join(qrels, on=["query_id", "product_id"], how="left", maintain_order="left")
    if name == "query_type":
        column = joined["source"]
    elif name in ("is_exact", "relevant"):
        column = joined["esci_label"] == "E"
    else:
        column = joined["esci_label"]
    leaky = frame.with_columns(column.alias(name))

    def reads_it(c, p):
        values = c[name]
        if values.dtype == pl.String:
            values = values.replace_strict({**GAIN, "negations": 1.0, "other": 0.0,
                                            "parse_pattern": 0.0}, return_dtype=pl.Float64)
        return bm25(c, p) + values.cast(pl.Float64).to_numpy() * semantic(c)

    with pytest.raises((LeakageError, pl.exceptions.ColumnNotFoundError)):
        perturbation_check(reads_it, leaky, catalog, "lexical", qrels=qrels)


def _negation_frame():
    """Low query ids are the negation queries, as on real ESCI (see the data test)."""
    rows = []
    for q in range(12):
        qid = 100 + q if q < 6 else 60_000 + q
        query = f"energy bar without nuts {q}" if q < 6 else f"energy bar {q}"
        rows += [{"query_id": qid, "query": query, "query_norm": query, "product_id": f"p{q}_{j}",
                  "title": f"energy bar {q} {j}"} for j in range(8)]
    frame = pl.DataFrame(rows)
    labels = pl.Series("esci_label", [("E" if u("y", p) < 0.4 else "I") for p in frame["product_id"]])
    return frame, frame.select("query_id", "product_id").with_columns(labels)


@pytest.mark.parametrize("lookup", ["query_id threshold", "labels by key", "source by query_id"])
def test_a_scorer_that_reads_dataset_construction_through_the_ids_is_caught(lookup):
    """DEFECT (major). query_id and product_id reach every scorer. On real ESCI query_id carries the
    hidden source tag (pooled over the splits, ids below 5,000 are 45% negations against 5% above;
    the AUC for negations is 0.30-0.32 within each of train, dev and test; data test below),
    and a lookup keyed by the ids (labels, the source tag, a precomputed table) is pointwise,
    deterministic and order-free, so it passes every perturbation. An id-relabel perturbation
    (permute query_id and product_id consistently in candidates, products and qrels) catches all
    three while honest scorers, which join on the ids, are unchanged."""
    frame, qrels = _negation_frame()
    labels = {(q, p): GAIN[y] for q, p, y in qrels.iter_rows()}
    source = {q: ("negations" if q < 5000 else "other") for q in frame["query_id"].unique()}

    def scorer(c, p):
        ids = c["query_id"].to_numpy()
        if lookup == "query_id threshold":  # "negation handling" switched on by the id
            extra = (ids < 5000) * semantic(c)
        elif lookup == "labels by key":  # a label oracle read from a table keyed by the ids
            extra = np.array([labels[(q, x)] for q, x in zip(ids, c["product_id"])])
        else:  # the hidden source tag, re-read from a table keyed by query_id
            extra = np.array([source[q] == "negations" for q in ids]) * semantic(c)
        return lexical(c) + extra

    with pytest.raises(LeakageError) as caught:
        perturbation_check(scorer, frame, None, "lexical", qrels=qrels)
    assert {r.name for r in caught.value.report.results if not r.passed} == {"id_relabel"}
    perturbation_check(lambda c, p: lexical(c), frame, None, "lexical", qrels=qrels)  # control


def test_a_memoized_list_statistic_defeats_the_subset_check():
    """DEFECT (major). Every perturbation goes through the same score_fn object, the full frame
    first. A scorer that caches a per-query value the first time it sees the query (a feature
    cache keyed by query text, an lru_cache) keeps the full list's statistic when the subset
    arrives, so a within-list normalization the uncached scorer fails passes. Guide Q3: "A pass
    proves that the scores don't depend ... on the other candidates"."""
    frame, catalog, _ = make_case(6, n_queries=16, max_size=9)

    def max_normalized(c, p, cache=None):
        s = bm25(c, p)
        top = within_query(c, s, "max")
        if cache is not None:
            top = np.array([cache.setdefault(q, t) for q, t in zip(c["query"], top)])
        return np.divide(s, top, out=np.zeros_like(s), where=top > 0)

    assert outcome(max_normalized, frame, catalog, "lexical") == {"candidate_subset"}  # control
    memoized = functools.partial(max_normalized, cache={})
    assert outcome(memoized, frame, catalog, "lexical") == {"candidate_subset"}


_SNAPSHOTS: dict[str, dict[str, int]] = {}


def test_an_index_cached_by_catalog_snapshot_defeats_the_catalog_shuffle():
    """DEFECT (major). The plan keys index bundles by catalog snapshot, and a snapshot key is
    order-free by design, so a cached bm25s/FAISS index (doc ids = rows of the catalog it was
    built from) survives catalog_order and the shuffle compares the stale index with itself. The
    same row tie-break fails when the index is rebuilt per call. The docstring warns only about
    state read from disk."""
    _SNAPSHOTS.clear()
    frame, catalog, _ = make_case(7, n_queries=14)

    def indexed(c, p, cached):
        key = hashlib.sha256("\n".join(sorted(p["product_id"])).encode()).hexdigest()
        if not cached or key not in _SNAPSHOTS:
            _SNAPSHOTS[key] = {pid: i for i, pid in enumerate(p["product_id"])}
        doc_id = _SNAPSHOTS[key]
        return bm25(c, p) + 1e-12 * np.array([doc_id[x] for x in c["product_id"]])

    assert outcome(functools.partial(indexed, cached=False), frame, catalog, "lexical") == {
        "catalog_order"}  # control
    _SNAPSHOTS.clear()
    # Adapted to the fix: catalog_order renames the ids, so the snapshot key misses and the index
    # is rebuilt from the shuffled catalog; id_relabel keeps the id set, so the key hits and the
    # stale index serves other products' rows. Both catch it.
    assert outcome(functools.partial(indexed, cached=True), frame, catalog, "lexical") == {
        "catalog_order", "id_relabel"}


def test_a_position_tie_break_is_caught_for_every_seed():
    """DEFECT (minor). A random n-cycle moves every row, but it flips a given pair's relative order
    only about half the time. A neural scorer that breaks its exact ties (duplicate content) by
    row position passes whenever no tied pair flips: with one tied pair, about half the seeds. A
    reversed-order perturbation flips every pair, so it would catch this for every seed."""
    rows = []
    for q in range(15):
        titles = [f"title {q} {j}" for j in range(5)]
        if q == 0:
            titles[3] = titles[1]  # the one duplicate: an exact tie
        rows += [{"query_id": q, "query": f"query {q}", "product_id": f"p{q}_{j}", "title": t}
                 for j, t in enumerate(titles)]
    frame = pl.DataFrame(rows)

    def tie_break_by_position(c, p):
        content = np.array([u("ce", q, t) for q, t in zip(c["query"], c["title"])])
        return content + 1e-12 * within_query(c, content, "pos")

    survived = [seed for seed in range(40)
                if not outcome(tie_break_by_position, frame, None, "neural", seed=seed)]
    assert not survived, f"passed for {len(survived)} of 40 seeds: {survived}"


def test_a_list_size_threshold_is_caught_on_16_and_40_candidate_lists():
    """DEFECT (minor). candidate_subset always keeps floor(n/2), so any g(n) with g(n) == g(n // 2)
    on the frame's sizes passes. "Long list" (n >= 20) keeps its value from 40 to 20 and from 16 to
    8, so a ranking that flips on 40-lists passes. Full dev catches it only through its 17-39
    candidate lists (data test below)."""
    frame = lists_of([16] * 8 + [40] * 4)

    def long_list_flip(c, p):
        s = lexical(c)
        return np.where(within_query(c, s, "len") >= 20, -s, s)

    assert outcome(long_list_flip, frame, None, "lexical") != set()


@pytest.mark.parametrize("case", ["no perturbations", "catalog_order without a catalog",
                                  "qrels from another split"])
def test_a_check_that_compares_nothing_is_an_error(case, monkeypatch):
    """DEFECT (minor). A report with no results passes (all([]) is True), a requested catalog_order
    is skipped with only a note, and qrels that judge none of the candidates make every metric
    frame empty while the report still says metrics went through evaluate_frame."""
    frame = pl.DataFrame({"query_id": [1, 1, 1, 2, 2, 2], "query": ["a"] * 3 + ["b"] * 3,
                          "product_id": [f"p{i}" for i in range(6)]})
    matching = frame.select("query_id", "product_id").with_columns(
        esci_label=pl.Series(["E", "I", "S"] * 2))

    def row_order_evaluator(run, judged):  # breaks ties by row order, as a stable sort does
        joined = run.join(judged, on=["query_id", "product_id"], how="left", maintain_order="left")
        joined = joined.with_columns(g=pl.col("esci_label").replace_strict(GAIN, default=0.0))
        top = joined.filter(pl.col("score") == pl.col("score").max().over("query_id"))
        return top.group_by("query_id", maintain_order=True).agg(top=pl.col("g").first())

    def flat(c, p):
        return np.zeros(c.height)

    def row_index(c, p):
        return np.arange(c.height, dtype=float)

    with pytest.raises((ValueError, LeakageError)):
        if case == "no perturbations":
            perturbation_check(row_index, frame, None, "lexical", perturbations=())
        elif case == "catalog_order without a catalog":
            perturbation_check(row_index, frame, None, "lexical", perturbations=("catalog_order",))
        else:
            monkeypatch.setattr(evaluator, "evaluate_frame", row_order_evaluator)
            with pytest.raises(LeakageError, match="per-query metrics moved"):  # control
                perturbation_check(flat, frame, None, "lexical", qrels=matching)
            other = matching.with_columns(pl.col("query_id") + 100)
            perturbation_check(flat, frame, None, "lexical", qrels=other)


SET_BM25 = '''"""BM25 that dedupes query terms with set(): its float sum follows the str hash order."""
import math
from collections import Counter

TITLES = {f"p{i}": " ".join(["usb"] * (1 + i % 3) + ["cable", "fast"][: 1 + i % 2]
                             + ["charging", "braided", "nylon", "long"][i % 4:]) for i in range(24)}
QUERIES = ["usb cable fast charging braided nylon", "nylon braided long usb cable",
           "fast usb charging cable long", "long braided nylon cable usb fast charging"]
ROWS = [(q, f"p{(3 * j + 5 * k) % 24}") for k, q in enumerate(QUERIES) for j in range(6)]


def set_bm25(rows, titles, k1=1.2, b=0.75):
    docs = {p: t.split() for p, t in titles.items()}
    df = Counter(term for terms in docs.values() for term in set(terms))
    avgdl = sum(len(t) for t in docs.values()) / len(docs)
    out = []
    for query, pid in rows:
        tf = Counter(docs[pid])
        norm = k1 * (1 - b + b * len(docs[pid]) / avgdl)
        score = 0.0
        for term in set(query.split()):  # set iteration order follows PYTHONHASHSEED
            if term in tf:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * (1 + len(term) / 7) * tf[term] * (k1 + 1) / (tf[term] + norm)
        out.append(score)
    return out


def score(c, p):
    """The scorer interface perturbation_check imports by spec ("set_bm25.py:score")."""
    titles = dict(zip(p["product_id"], p["product_title"]))
    return set_bm25(list(zip(c["query"], c["product_id"])), titles)


if __name__ == "__main__":
    print(" ".join(x.hex() for x in set_bm25(ROWS, TITLES)))
'''


def test_float_order_nondeterminism_across_processes_is_caught(tmp_path):
    """DEFECT (minor). The identity control reruns score_fn in the same process, so float-order
    nondeterminism that changes between processes passes. Summing BM25 terms over set(query terms)
    is deterministic within a process but follows PYTHONHASHSEED across processes, so the run file
    written by one process and a re-score in another differ in the last bits, and a re-score can
    never reproduce a run-file sha256 committed for the plan's commit-reveal.

    Adapted to the fix: no in-process check can change str hashing, so the harness can only catch
    this by rerunning the scorer in fresh interpreters, which needs an importable scorer. A
    callable still passes, with a note that cross-process determinism was not checked; the same
    scorer given as an import spec fails the new_process check (PYTHONHASHSEED 1 and 2 give
    different sums here, so the catch does not depend on this process's random hash seed)."""
    script = tmp_path / "set_bm25.py"
    script.write_text(SET_BM25, encoding="utf-8")
    outputs = set()
    for seed in range(6):
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                             check=True, env=env)
        outputs.add(out.stdout.strip())
    assert len(outputs) > 1  # the scorer really is nondeterministic across processes

    space = runpy.run_path(str(script))  # run_name is not __main__, so nothing prints
    frame = pl.DataFrame([{"query_id": k, "query": q, "product_id": p}
                          for k, q in enumerate(space["QUERIES"])
                          for qq, p in space["ROWS"] if qq == q])
    catalog = pl.DataFrame({"product_id": list(space["TITLES"]),
                            "product_title": list(space["TITLES"].values())})

    def set_scorer(c, p):
        titles = dict(zip(p["product_id"], p["product_title"]))
        return np.array(space["set_bm25"](list(zip(c["query"], c["product_id"])), titles))

    report = perturbation_check(set_scorer, frame, catalog, "lexical")  # in process: blind
    assert any(note.startswith("new_process skipped") for note in report.notes)
    with pytest.raises(LeakageError) as caught:
        perturbation_check(f"{script}:score", frame, catalog, "lexical")
    failed = {r.name for r in caught.value.report.results if not r.passed}
    assert failed == {"new_process"}
    assert "sorted(set(" in caught.value.report.results[-1].hint


# ------------------------------------------------------------------------- the name gate


def _variants(example: str) -> list[str]:
    tokens = leakage.normalize_feature_name(example).split("_")
    out = ["_".join(t.upper() for t in tokens), "-".join(tokens), " ".join(tokens),
           "__" + "_".join(tokens) + "__"]
    if all(t.isalpha() for t in tokens):
        out.append(tokens[0] + "".join(t.capitalize() for t in tokens[1:]))  # camelCase
        out.append("".join(t.capitalize() for t in tokens))  # PascalCase
    return out


def test_every_spelling_of_every_ban_example_hits_its_ban():
    """DEFECT (minor). normalize_feature_name splits only lower-to-upper boundaries, so a
    single-letter token is glued to the next word: NCandidates -> ncandidates, EShare -> eshare,
    queryNProducts -> query_nproducts. The usual camel-to-snake rule (split before the last capital
    of an acronym run) fixes it."""
    misses = [(key, variant) for key, ban in BANNED_FEATURES.items() for example in ban.examples
              for variant in _variants(example) if key not in banned_reasons(variant)]
    assert not misses, misses


@pytest.mark.parametrize(
    ("name", "leak"),
    [
        ("query_has_40_candidates", "candidates per query"),
        ("query_has_large_list", "candidates per query"),
        ("attr_candidate_count", "candidates per query"),
        ("attr_judged_count", "Task-1 membership"),
        ("attr_is_judged", "Task-1 membership"),
        ("found_by_judged_list", "Task-1 membership"),
        ("attr_share_exact", "label prior"),
        ("xfit_frac_exact", "label prior"),
        ("cos_minilm_l12_zscore", "within-list statistic"),
        ("zs_msmarco_minus_query_max", "within-list statistic"),
        ("rank_pct", "within-list statistic"),
        ("rank_input_order", "row order"),
    ],
)
def test_the_allowlist_admits_no_name_for_a_plan_listed_leak(name, leak):
    """DEFECT (major). 8 of the 12 FEATURE_ALLOWLIST patterns end in an open tag ([a-z0-9_]+), so
    for attr_, neg_, query_has_, cos_, zs_, rank_, rrf_, fused_, found_by_ and xfit_ names the
    "default-deny" gate is the ban list alone. Guide 3.1 ("a new feature needs a written pattern
    and reason before it can exist") and 3.2 ("within-list features ... are deliberately not
    allowed") do not hold."""
    with pytest.raises(LeakageError):
        check_feature_columns([name])


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("candidate_count", "candidates_per_query"),
        ("judged_count", "candidates_per_query"),
        ("is_judged", "task1_membership"),
        ("share_exact", "label_prior"),
        ("pct_exact", "label_prior"),
        ("frac_irrelevant", "label_prior"),
        ("is_exact", "label_prior"),
        ("bm25_zscore_in_query", "query_group_stats"),
        ("query_max_bm25", "query_group_stats"),
        ("orig_rank", "row_order"),
        ("sort_order", "row_order"),
    ],
)
def test_bans_alone_stop_natural_names_of_the_plan_listed_leaks(monkeypatch, name, key):
    """DEFECT (major). Guide Q2: bans win over any pattern, "so a later edit that loosens the
    allowlist cannot let a known leak through". With the allowlist at .*, these spellings of the
    plan's own leaks (count after the noun, stat before the label, z-scores and maxima over the
    query, original or sort order) hit no ban."""
    monkeypatch.setattr(leakage, "FEATURE_ALLOWLIST", {r".*": "anything"})
    assert key in banned_reasons(name)
    with pytest.raises(LeakageError):
        check_feature_columns([name])


@pytest.mark.parametrize(
    "name",
    [
        "xfit_teacher_expected_gain",  # plan L6 ranks by P(E) + 0.1 P(S) + 0.01 P(C): an expected gain
        "zs_relevance_logit",
        "attr_grade_match",  # "medical grade", "food grade"
        "attr_model_id_match",  # the query names the product's model id
        "attr_n_items_match",  # a pack-count constraint: a plan hard-query type
        "attr_usb_hub_match",  # "usb hub"
        "query_has_price_pattern",  # parsed from the text; price_pattern is not an ESCI source
        "cos_hf_minilm",
    ],
)
def test_honest_feature_names_are_not_banned(name):
    """DEFECT (minor). Single-word bans hit honest names (gain, relevance, grade, id, n_items, hub,
    hf, price_pattern). Since a ban always wins, none of these can ever be allowlisted. The ESCI
    sources are behavioral, negations, nlqec, other and parse_pattern."""
    assert banned_reasons(name) == {}


# --------------------------------------------------------------------------- cross-fitting


def _spelled(q: str, rng: np.random.Generator) -> str:
    """The same normalize_query string, spelled with case, whitespace and NFKC compatibility forms."""
    out = []
    for ch in q:
        r = rng.random()
        if ch == " ":
            out.append(str(rng.choice([" ", "  ", "\t", " ", "　", " \n "])))
        elif r < 0.25 and "!" <= ch <= "~":
            out.append(chr(ord(ch) + 0xFEE0))  # full-width
        elif r < 0.5:
            out.append(ch.upper())
        else:
            out.append(ch)
    text = "".join(out)
    return text.replace("fi", "ﬁ") if rng.random() < 0.5 else text  # the "fi" ligature


@pytest.mark.parametrize("seed", range(10))
def test_the_cross_fit_guard_is_keyed_on_normalized_strings_not_ids(seed):
    rng = np.random.default_rng(seed)
    pool = [" ".join(rng.choice(VOCAB + ["filter", "wifi"], size=3, replace=False)) + f" {i}"
            for i in range(60)]
    trained, scored = pool[:30], pool[30:]
    assert assert_cross_fitted(scored, trained) == {"scored": 30, "trained": 30, "shared": 0}
    leaked = trained[int(rng.integers(30))]
    variant = _spelled(leaked, rng)
    assert variant != leaked and normalize_query(variant) == leaked
    with pytest.raises(LeakageError, match=re.escape(repr(leaked))):
        assert_cross_fitted(scored + [variant], trained)
    same_ids = pl.DataFrame({"query_id": [1, 2], "query": scored[:2]})
    assert assert_cross_fitted(same_ids, pl.DataFrame({"query_id": [1, 2], "query": trained[:2]}))
    with pytest.raises(LeakageError):  # a new id, the same normalized string
        assert_cross_fitted(pl.DataFrame({"query_id": [99], "query": [variant]}), trained)


def test_the_guides_calibration_recipe_enforces_train_only():
    """DEFECT (major, missing requirement). Plan 2.2: "Quantization calibration data comes from
    train only." The module has no train-only guard, and the guide's recipe (section 5,
    assert_no_query_overlap(calibration, dev)) passes calibration sets that include test queries.
    int8 calibration needs no labels, so the label-free test candidates in prepared/ are the
    tempting mistake.

    Adapted to the fix: the guide's recipe is now assert_train_only(calibration). The old recipe
    still passes test queries (it checks disjointness from dev only), which is why it was
    replaced; the new one names the test query."""
    train = ["usb c cable 6 ft", "gluten free bread"]
    dev = ["running shoes men"]
    test = ["energy bar without nuts"]
    assert assert_no_query_overlap(train + test, dev, what="int8 calibration")["shared"] == 0
    assert leakage.assert_train_only(train, train_queries=train)["outside_train"] == 0
    with pytest.raises(LeakageError, match="energy bar without nuts"):
        leakage.assert_train_only(train + test, what="int8 calibration", train_queries=train)
    with pytest.raises(LeakageError, match="running shoes men"):
        leakage.assert_train_only(["Gluten  FREE bread"] + dev, train_queries=train)


def test_a_coarser_key_keeps_the_default_folding():
    """DEFECT (minor). normalize= replaces normalize_query instead of composing with it, so a
    "coarser" bag-of-words key that forgets to lowercase misses a pair the default catches."""
    def bag_of_words(q: str) -> str:
        return " ".join(sorted(q.split()))

    with pytest.raises(LeakageError):
        assert_no_query_overlap(["Wireless  Mouse"], ["wireless mouse"])
    with pytest.raises(LeakageError):
        assert_no_query_overlap(["Wireless  Mouse"], ["wireless mouse"], normalize=bag_of_words)


# ------------------------------------------------------------------ the metric tolerance claim


def test_the_guides_smallest_real_metric_change_is_a_floor():
    """DEFECT (minor, doc). The METRIC_ATOL comment and guide 4.4 put the smallest real per-query
    change at a C/I swap of ranks 187-188 (DCG 1.34e-6, nDCG ~8.1e-8). With tie-aware metrics a
    C/I tie at those ranks that splits is a real change of half that (bottom ties at score 0 are
    common: 15,714 dev rows under title BM25). 1e-9 still sits ~40x below, so detection holds.

    Adapted to the fix: the comment and the guide now give the tie split as the floor (DCG 6.7e-7,
    nDCG 4.1e-8 at the longest list's IDCG of 16.5), so the test pins those numbers."""
    n = 188
    labels = ["E"] * 65 + ["S"] * 65 + ["C"] * 49 + ["I"] * 7 + ["C", "I"]
    qrels = pl.DataFrame({"query_id": [1] * n, "product_id": [f"x{i:03d}" for i in range(n)],
                          "esci_label": labels})
    tied = np.arange(n, 0, -1).astype(float)
    tied[-1] = tied[-2]
    split = tied.copy()
    split[-1] -= 0.5
    run = qrels.select("query_id", "product_id")
    a = evaluator.evaluate_frame(run.with_columns(score=pl.Series(tied)), qrels)
    b = evaluator.evaluate_frame(run.with_columns(score=pl.Series(split)), qrels)
    dcg_change = abs(a["ndcg"][0] - b["ndcg"][0]) * a["idcg"][0]
    swap = 0.01 * (1 / math.log2(188) - 1 / math.log2(189))  # C and I trading ranks 187 and 188
    assert math.isclose(dcg_change, swap / 2, rel_tol=1e-6)
    assert math.isclose(dcg_change, 6.68e-7, rel_tol=0.01), f"{dcg_change:.4g}"
    assert dcg_change / 16.5 > 40 * leakage.METRIC_ATOL  # nDCG floor on the real longest list


# ------------------------------------------------------------------------------ data tests

PREPARED = config.prepared_dir()
have_prepared = all((PREPARED / name).exists() for name in (
    "us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet"))
needs_prepared = pytest.mark.skipif(not have_prepared, reason="needs `uv run esci data prepare`")


def _auc(score: np.ndarray, positive: np.ndarray) -> float:
    ranks = pl.Series(score.astype(np.float64)).rank("average").to_numpy()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@pytest.mark.data
@needs_prepared
def test_query_id_carries_the_hidden_source_tag_in_every_split():
    """Evidence for the id defect: the harness hides `source` but hands every scorer query_id."""
    td = pl.read_parquet(PREPARED / "us_train_dev.parquet", columns=["query_id", "source", "role"])
    test = pl.read_parquet(PREPARED / "us_test_candidates.parquet", columns=["query_id", "source"])
    queries = pl.concat([td.select("query_id", "source", split=pl.col("role")).unique(),
                         test.select("query_id", "source", split=pl.lit("test")).unique()])
    for split in ("train", "dev", "test"):
        s = queries.filter(pl.col("split") == split)
        neg = (s["source"] == "negations").to_numpy()
        assert _auc(s["query_id"].to_numpy(), neg) < 0.35, split
    low = queries.filter(pl.col("query_id") < 5000)
    high = queries.filter(pl.col("query_id") >= 5000)
    assert (low["source"] == "negations").mean() > 0.4  # measured 0.449 (2,080 queries)
    assert (high["source"] == "negations").mean() < 0.06  # measured 0.050
    nlqec = (queries["source"] == "nlqec").to_numpy()
    assert _auc(queries["query_id"].to_numpy(), nlqec) < 0.15


@pytest.mark.data
@needs_prepared
def test_the_guides_catalog_order_numbers_recompute():
    products = pl.read_parquet(PREPARED / "us_products.parquet", columns=["product_id"])
    td = pl.read_parquet(PREPARED / "us_train_dev.parquet",
                         columns=["query_id", "product_id", "esci_label", "role"])
    test = pl.read_parquet(PREPARED / "us_test_candidates.parquet", columns=["product_id"])
    flags = products.with_row_index("row").with_columns(
        td=pl.col("product_id").is_in(td["product_id"].unique().implode()),
        te=pl.col("product_id").is_in(test["product_id"].unique().implode()),
    )
    judged = (flags["td"] | flags["te"]).to_numpy()
    assert (int(judged.sum()), flags.height) == (482_105, 1_215_854)
    assert round(_auc(flags["row"].to_numpy(), judged), 3) == 0.588
    deciles = flags.with_columns(d=pl.col("row") * 10 // flags.height).group_by("d").agg(
        s=(pl.col("td") | pl.col("te")).mean()).sort("d")["s"].to_list()
    assert all(0.285 <= s < 0.325 for s in deciles[:5]) and all(0.415 <= s < 0.605
                                                                 for s in deciles[5:])
    only = flags.filter(pl.col("td") ^ pl.col("te"))
    assert (int(only["te"].sum()), int(only["td"].sum())) == (130_144, 317_205)
    assert round(_auc(only["row"].to_numpy(), only["te"].to_numpy()), 3) == 0.486

    train = td.filter(pl.col("role") == "train").with_columns(
        pos=pl.int_range(pl.len()).over("query_id") + 1)
    for label, want in (("E", 0.491), ("I", 0.516)):
        per_query = (
            train.with_columns(y=pl.col("esci_label") == label)
            .group_by("query_id")
            .agg(npos=pl.col("y").sum(), n=pl.len(), rsum=pl.col("pos").filter(pl.col("y")).sum())
            .filter((pl.col("npos") > 0) & (pl.col("npos") < pl.col("n")))
            .with_columns(auc=(pl.col("rsum") - pl.col("npos") * (pl.col("npos") + 1) / 2)
                          / (pl.col("npos") * (pl.col("n") - pl.col("npos"))))
        )
        assert round(per_query["auc"].mean(), 3) == want, label


@pytest.mark.data
@needs_prepared
def test_the_guides_list_size_numbers_recompute():
    td = pl.read_parquet(PREPARED / "us_train_dev.parquet",
                         columns=["query_id", "esci_label", "role"])
    sizes = td.filter(pl.col("role") == "dev").group_by("query_id").len()["len"]
    assert (sizes.len(), int(sizes.sum()), int((sizes == 16).sum()), int((sizes == 40).sum())) == (
        4_068, 82_360, 2_963, 510)
    assert (sizes.min(), sizes.median(), sizes.max()) == (8, 16, 188)
    shares = (
        td.filter(pl.col("role") == "train")
        .with_columns(n=pl.len().over("query_id"))
        .with_columns(bucket=pl.when(pl.col("n") == 16).then(0).when(pl.col("n") == 40).then(1)
                      .otherwise(2))
        .group_by("bucket")
        .agg(i=(pl.col("esci_label") == "I").mean(), e=(pl.col("esci_label") == "E").mean())
        .sort("bucket")
    )
    assert [round(x, 3) for x in shares["i"]] == [0.149, 0.181, 0.216]
    assert [round(x, 3) for x in shares["e"]] == [0.430, 0.436, 0.442]


@pytest.mark.data
@needs_prepared
def test_the_guides_title_bm25_tie_and_metric_numbers_recompute():
    """Our own title BM25 (Lucene IDF over the catalog, [a-z0-9]+ tokens, k1 1.2, b 0.75)."""
    dev = runs.candidates("dev")
    qrels = runs.labels("dev")
    titles = pl.read_parquet(PREPARED / "us_products.parquet",
                             columns=["product_id", "product_title"]).select(
        "product_id", terms=pl.col("product_title").fill_null("").str.to_lowercase()
        .str.extract_all(r"[a-z0-9]+"))
    n_docs = titles.height
    avgdl = int(titles["terms"].list.len().sum()) / n_docs
    vocab = set(re.findall(r"[a-z0-9]+", " ".join(dev["query"].str.to_lowercase())))
    df = dict(titles.select(pl.col("terms").list.unique()).explode("terms")
              .filter(pl.col("terms").is_in(list(vocab))).group_by("terms").len().iter_rows())
    doc = dict(titles.join(dev.select("product_id").unique(), on="product_id", how="semi")
               .iter_rows())
    scores = np.empty(dev.height)
    for i, (query, pid) in enumerate(zip(dev["query"].str.to_lowercase(), dev["product_id"])):
        terms = doc.get(pid) or []
        tf = Counter(terms)
        norm = 1.2 * (1 - 0.75 + 0.75 * len(terms) / avgdl)
        s = 0.0
        for term in re.findall(r"[a-z0-9]+", query):
            if term in tf:
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                s += idf * tf[term] * (1.2 + 1) / (tf[term] + norm)
        scores[i] = s
    run = dev.select("query_id", "product_id").with_columns(score=pl.Series(scores))
    per_q = run.group_by("query_id").agg(
        any_tie=pl.col("score").is_duplicated().any(),
        top_tie=(pl.col("score") == pl.col("score").max()).sum() > 1,
        tied=pl.col("score").is_duplicated().sum(), zero=(pl.col("score") == 0).sum())
    assert (int(per_q["any_tie"].sum()), int(per_q["top_tie"].sum()),
            int(per_q["tied"].sum()), int(per_q["zero"].sum())) == (3_585, 387, 31_779, 15_714)
    tie_aware = evaluator.evaluate_frame(run, qrels)
    file_order = evaluator.evaluate_frame(
        run.with_columns(pl.col("score") + 1e-9 * pl.int_range(pl.len())), qrels)
    assert round(tie_aware["ndcg"].mean(), 4) == 0.8122
    assert round(file_order["ndcg"].mean(), 4) == 0.8119
    assert (round(tie_aware["irrelevant@4"].mean(), 4),
            round(file_order["irrelevant@4"].mean(), 4)) == (0.2725, 0.2738)


@pytest.mark.data
@needs_prepared
def test_the_long_list_flag_is_caught_on_full_dev():
    """Calibrates the floor(n/2) defect: dev's 17-39 candidate lists cross 20 when halved."""
    dev = runs.candidates("dev")
    sizes = dev.group_by("query_id").len()["len"]
    assert int(((sizes >= 20) & (sizes < 40)).sum()) > 0

    def long_list_flip(c, p):
        s = np.array([u("lex", x) for x in c["product_id"]])
        return np.where(within_query(c, s, "len") >= 20, -s, s)

    assert outcome(long_list_flip, dev, None, "lexical",
                   perturbations=("candidate_subset",)) == {"candidate_subset"}


@pytest.mark.data
@needs_prepared
def test_the_real_folds_pass_the_coarser_key_the_guide_recommends():
    """DEFECT (minor). Guide section 5: near-duplicates ("iphone 12 case" / "case iphone 12") are
    missed, "use a coarser key". fold_of hashes query_norm, so near-duplicates straddle the folds:
    with audit.token_set, the audit's own near-duplicate key, 9 fold-1 train strings have a fold-0
    twin ("otterbox case iphone 8" / "iphone 8 case otterbox", "dyson v11" / "v11 dyson"), and the
    real 2-fold teacher fails the check the guide points to."""
    train = runs.candidates("train")
    strings = train["query_norm"].unique().to_list()
    folds = {k: [q for q in strings if runs.fold_of(q) == k] for k in (0, 1)}
    assert assert_cross_fitted(folds[1], folds[0])["shared"] == 0  # exact strings: clean
    # Adapted to the fix. The folds come from runs.fold_of, which hashes query_norm (runs.py is
    # not the leakage module's to change), so the guide now calls the coarser key a report on
    # the real folds, not a gate. This pins the report: 9 token-set twins straddle the folds.
    with pytest.raises(LeakageError, match="9 normalized queries are on both sides") as caught:
        assert_cross_fitted(folds[1], folds[0], normalize=audit.token_set)
    assert "8 case iphone otterbox" in str(caught.value)
