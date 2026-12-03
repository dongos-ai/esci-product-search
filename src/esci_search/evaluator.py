"""Ranking metrics for the ESCI ladder: the only implementation of every metric in the project.

Agent-written (2026-10-28). The owner waived the plan's hand-write rule for this build; the
derivations, design choices and the questions an interviewer will drill on are in
docs/study/evaluator.md. tests/test_evaluator_spec.py pins every convention below, and
tests/test_evaluator_extra.py checks them against brute-force enumeration, Monte Carlo, trec_eval
and the bulk path.

Conventions:
- Ranks are 1-based, and discount(r) = 1 / log2(r + 1).
- Gains are linear (paper Sec. 3.1): E=1.0, S=0.1, C=0.01, I=0.0.
- IDCG uses ALL judged gains for the query, sorted descending, not only the items a run returned.
- Ties: every metric is the expected value over the orderings consistent with the scores,
  uniform within each group of exactly equal scores (McSherry & Najork, ECIR 2008). Rank on
  logits, never on sigmoid outputs: sigmoid saturates and manufactures ties. Protocol B keeps the
  served rank order and ties only runs of consecutive ranks with exactly equal scores.
- Content clusters are optional in both protocols: each cluster is credited once, at its
  first-ranked member, and IDCG holds one gain per judged cluster. Protocol A headline numbers
  are per product, as the official metric is; the cluster-once number is a sensitivity row.
- A query whose IDCG is 0 scores 0.0, and the caller reports it rather than silently dropping it.
- Exact-based metrics only exist for queries with at least one judged Exact. Report how many
  queries that excludes.
- Protocol C (TREC 2023 Product Search) goes through evaluate_retrieval too: TREC_LABELS maps
  the NIST grades onto LABELS and TREC_GAINS gives trec_eval's gains.

Two paths compute the same numbers. The scalar functions (discount ... evaluate) are the readable
reference, one query at a time. evaluate_frame (Protocol A), evaluate_retrieval (Protocol B),
evaluate_flags and aggregate are the vectorized path that run files go through; the tests hold
the two to 1e-12, and check what has no scalar twin (clusters, Protocol B ties) against every
ordering the ties allow.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Hashable, Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import polars as pl

LABELS = ("E", "S", "C", "I")

_LINEAR_CORRECTED = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
_LINEAR_SWAPPED = {"E": 1.0, "S": 0.01, "C": 0.1, "I": 0.0}

GAINS: dict[str, dict[str, float]] = {
    # The paper's definition (Reddy et al. 2022, Sec. 3.1). Use this one.
    "linear_corrected": _LINEAR_CORRECTED,
    # What the official evaluation computes: ranking/prepare_trec_eval_files.py grades S 2 and C 3,
    # and launch-predictions-task1.sh gives grade 2 the gain 0.01 and grade 3 0.1, so S and C swap
    # (issues #9 and #18; PR #26 unmerged as of 2026-10-27). Kept to reproduce the README's 0.83.
    "linear_swapped": _LINEAR_SWAPPED,
    # The AIcrowd page writes DCG with (2^rel - 1). These two exist to rule that reading out.
    "exp_corrected": {k: 2.0**v - 1.0 for k, v in _LINEAR_CORRECTED.items()},
    "exp_swapped": {k: 2.0**v - 1.0 for k, v in _LINEAR_SWAPPED.items()},
}

# Protocol C (TREC 2023 Product Search, optional): NIST grades 3 perfectly relevant, 2 highly
# relevant (substitute-like), 1 related (complement-like), 0 irrelevant. Map them onto LABELS and
# score with evaluate_retrieval(gains=TREC_GAINS): trec_eval's default gain is the grade, and the
# track counts grades 3 and 2 as relevant for binary metrics (Campos et al. 2023), so its R@100
# is pool_recall_es@100 and its nDCG@10 is ndcg@10_lower. Not in GAINS: it is not an ESCI table.
TREC_LABELS = {3: "E", 2: "S", 1: "C", 0: "I"}
TREC_GAINS = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}

# Metrics that are undefined (null) for some queries; aggregate() always reports how many it drops.
_UNDEFINED_PREFIXES = ("exact_p@", "pool_recall_")


# ------------------------------------------------------------------------------ scalar reference


def _cutoff(k, allow_none: bool = True) -> int | None:
    """Validate a cutoff: a positive integer, or None (the full list) where that makes sense."""
    if k is None:
        if allow_none:
            return None
        raise ValueError("this metric needs an integer cutoff k")
    if isinstance(k, bool):
        raise TypeError("k must be an integer, not a bool")
    k = operator.index(k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    return k


def _tie_groups(scores: Sequence[float]) -> list[tuple[list[int], int, int]]:
    """Groups of exactly equal scores, best first, as (member indices, first position, last
    position).

    Positions are 1-based. Python's == treats -0.0 and 0.0 as one score, as the bulk path does.
    """
    if any(math.isnan(s) for s in scores):
        raise ValueError("scores contain NaN")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    groups = []
    start = 0
    for end in range(1, len(order) + 1):
        if end == len(order) or scores[order[end]] != scores[order[start]]:
            groups.append((order[start:end], start + 1, end))
            start = end
    return groups


def discount(rank: int) -> float:
    """Position discount for a 1-based rank: 1 / log2(rank + 1)."""
    if rank < 1:
        raise ValueError(f"ranks are 1-based, got {rank}")
    return 1.0 / math.log2(rank + 1)


def dcg(gains_in_rank_order: Sequence[float], k: int | None = None) -> float:
    """DCG of gains that are already in rank order, truncated at k (None means the full list)."""
    k = _cutoff(k)
    total = 0.0
    for rank, gain in enumerate(gains_in_rank_order, start=1):
        if k is not None and rank > k:
            break
        total += gain * discount(rank)
    return total


def ideal_dcg(judged_gains: Sequence[float], k: int | None = None) -> float:
    """IDCG: all judged gains for the query sorted descending, truncated at k."""
    return dcg(sorted(judged_gains, reverse=True), k)


def expected_dcg(scores: Sequence[float], gains: Sequence[float], k: int | None = None) -> float:
    """Tie-aware DCG of the items a run scored.

    Sort by score, descending. A group of equally scored items occupying positions a..b
    contributes (sum of the group's gains) * (mean discount over positions a..b), where
    positions beyond k count as discount 0. With no ties this reduces to dcg().
    """
    k = _cutoff(k)
    if len(scores) != len(gains):
        raise ValueError(f"{len(scores)} scores but {len(gains)} gains")
    total = 0.0
    for members, a, b in _tie_groups(scores):
        last = b if k is None else min(b, k)
        if a > last:  # this group, and every later one, starts below the cutoff
            break
        discount_sum = sum(discount(r) for r in range(a, last + 1))
        total += sum(gains[i] for i in members) * discount_sum / (b - a + 1)
    return total


def ndcg(
    scores: Sequence[float],
    gains: Sequence[float],
    k: int | None = None,
    judged_gains: Sequence[float] | None = None,
) -> float:
    """expected_dcg(scores, gains, k) / ideal_dcg(judged_gains, k), or 0.0 when IDCG is 0.

    judged_gains defaults to gains (Protocol A: the run scores every judged candidate).
    """
    run_dcg = expected_dcg(scores, gains, k)  # validates the inputs even when IDCG is 0
    ideal = ideal_dcg(gains if judged_gains is None else judged_gains, k)
    if ideal == 0.0:
        return 0.0
    return run_dcg / ideal


def expected_random_ndcg(gains: Sequence[float], k: int | None = None) -> float:
    """Closed form for a uniformly random ordering of all judged candidates.

    Every position holds mean(gains) in expectation, so
        E[DCG@k] = mean(gains) * sum over r = 1..min(k, n) of discount(r)
    and E[nDCG@k] = E[DCG@k] / ideal_dcg(gains, k). Derive it on paper before you code it.
    The division is exact in expectation because IDCG does not depend on the ordering.
    """
    k = _cutoff(k)
    ideal = ideal_dcg(gains, k)
    if ideal == 0.0:  # also covers an empty list
        return 0.0
    n = len(gains)
    last = n if k is None else min(k, n)
    return (sum(gains) / n) * sum(discount(r) for r in range(1, last + 1)) / ideal


def exact_precision_at_k(scores: Sequence[float], labels: Sequence[str], k: int) -> float:
    """Tie-aware expected share of Exact ("E") items among the top k (divide by k).

    An item in a tie group at positions a..b lands in the top k with probability
    (number of the group's positions <= k) / (b - a + 1). Lists shorter than k still divide by k.
    """
    k = _cutoff(k, allow_none=False)
    if len(scores) != len(labels):
        raise ValueError(f"{len(scores)} scores but {len(labels)} labels")
    expected = 0.0
    for members, a, b in _tie_groups(scores):
        if a > k:
            break
        n_exact = sum(1 for i in members if labels[i] == "E")
        expected += n_exact * (min(b, k) - a + 1) / (b - a + 1)
    return expected / k


def flagged_at_k(scores: Sequence[float], flags: Sequence[bool], k: int) -> float:
    """Tie-aware probability that at least one flagged item is in the top k.

    Only the tie group that straddles position k is uncertain: its m open slots take a uniformly
    random m-subset of its g members, and C(g - n_flagged, m) of the C(g, m) subsets hold no
    flagged item. irrelevant_at_k is this with flag = "labeled I". The negation slice's error
    (plan 2.5) is this at k = 1 with flag = "the product text contains the negated term".
    """
    k = _cutoff(k, allow_none=False)
    if len(scores) != len(flags):
        raise ValueError(f"{len(scores)} scores but {len(flags)} flags")
    for members, a, b in _tie_groups(scores):
        if a > k:
            break
        n_flagged = sum(1 for i in members if flags[i])
        if n_flagged == 0:
            continue
        if b <= k:  # the whole group is inside the top k, so a flagged item is certainly shown
            return 1.0
        # The group straddles k: its m open slots take a uniformly random m-subset of its g
        # members. All C(g, m) subsets are equally likely; C(g - n_flagged, m) hold none.
        size, slots = b - a + 1, k - a + 1
        return 1.0 - math.comb(size - n_flagged, slots) / math.comb(size, slots)
    return 0.0


def irrelevant_at_k(scores: Sequence[float], labels: Sequence[str], k: int) -> float:
    """Tie-aware probability that at least one Irrelevant ("I") item is in the top k.

    Its mean over queries is the headline metric. Hint: only the tie group that straddles
    position k is uncertain; count the ways to fill its open slots with no "I" (flagged_at_k).
    """
    k = _cutoff(k, allow_none=False)
    if len(scores) != len(labels):
        raise ValueError(f"{len(scores)} scores but {len(labels)} labels")
    return flagged_at_k(scores, [label == "I" for label in labels], k)


def pool_recall_at_k(ranked_ids: Sequence[Hashable], relevant_ids: set[Hashable], k: int) -> float:
    """|top k of ranked_ids that are in relevant_ids| / |relevant_ids|, for Protocol B.

    Call it pool recall in every table. The relevant set is Amazon's judged pool, so the number
    is biased toward Amazon-like retrievers. It is not a lower bound on true recall.
    ranked_ids is one strict order. A run with tied scores has many; evaluate_retrieval scores it
    as the mean of this over the orders its ties allow.
    An id listed twice in the top k counts once. With no relevant ids recall is undefined,
    so this raises; evaluate_retrieval reports such queries as null.
    """
    k = _cutoff(k, allow_none=False)
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("pool recall is undefined for a query with no relevant ids")
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


class PerQueryMetrics(dict):
    """evaluate()'s result: {query_id: {metric: value}}, plus what aggregate() needs to report it.

    metrics: every metric name evaluate() emits at its cutoff. exact_p@k is omitted for a query
    with no judged E, so without this a slice with no judged E would lose the metric entirely.
    n_zero_idcg: queries whose judged gains are all 0; they score 0.0 and stay in every mean.
    """

    def __init__(self, rows=(), *, metrics: Sequence[str] = (), n_zero_idcg: int = 0):
        super().__init__(rows)
        self.metrics = tuple(metrics)
        self.n_zero_idcg = n_zero_idcg


def evaluate(
    run: Mapping[str, Mapping[str, float]],
    qrels: Mapping[str, Mapping[str, str]],
    gains: Mapping[str, float] = GAINS["linear_corrected"],
    cutoff: int = 4,
) -> PerQueryMetrics:
    """Per-query metrics for a run.

    run:   {query_id: {product_id: score}}
    qrels: {query_id: {product_id: label}}, labels in LABELS
    Returns {query_id: {"ndcg": full-list nDCG, f"exact_p@{cutoff}": ..., f"irrelevant@{cutoff}":
    ...}}, a dict that also carries the metric names and the zero-IDCG count for aggregate().
    The exact_p entry is omitted for queries with no judged Exact. Products the run scored but
    the qrels do not judge get gain 0 and label None. Protocol A runs score only judged
    candidates, so that matters only in Protocol B.
    Every query in qrels gets a row (a query the run skipped scores 0, as with trec_eval -c);
    run queries that qrels does not judge are ignored.
    """
    table = _gain_table(gains)
    cutoff = _cutoff(cutoff, allow_none=False)
    out = PerQueryMetrics(metrics=("ndcg", f"exact_p@{cutoff}", f"irrelevant@{cutoff}"))
    for query_id, judged in qrels.items():
        scored = run.get(query_id, {})
        products = list(scored)
        scores = [scored[p] for p in products]
        labels = [judged.get(p) for p in products]
        run_gains = [0.0 if label is None else table[label] for label in labels]
        judged_gains = [table[v] for v in judged.values()]
        row = {"ndcg": ndcg(scores, run_gains, judged_gains=judged_gains)}
        if any(v == "E" for v in judged.values()):
            row[f"exact_p@{cutoff}"] = exact_precision_at_k(scores, labels, cutoff)
        row[f"irrelevant@{cutoff}"] = irrelevant_at_k(scores, labels, cutoff)
        out[query_id] = row
        # With non-negative gains, IDCG is 0 exactly when every judged gain is 0.
        out.n_zero_idcg += not any(g > 0.0 for g in judged_gains)
    return out


# ----------------------------------------------------------------------------------- bulk path


def _gain_table(gains: Mapping[str, float]) -> dict[str, float]:
    """A gain for every label, finite and >= 0 (so IDCG >= 0 and "IDCG is 0" is well defined)."""
    missing = [label for label in LABELS if label not in gains]
    if missing:
        raise ValueError(f"gain table has no entry for {missing}")
    table = {label: float(gains[label]) for label in LABELS}
    if not all(math.isfinite(v) and v >= 0.0 for v in table.values()):
        raise ValueError(f"gains must be finite and non-negative: {table}")
    return table


def _cutoff_list(cutoffs) -> tuple[int, ...]:
    out = tuple(_cutoff(k, allow_none=False) for k in cutoffs)
    if len(set(out)) != len(out):
        raise ValueError(f"duplicate cutoffs in {out}")
    return out


def _discount_table(n: int) -> np.ndarray:
    """discount(1..n) as an array (index r - 1 holds rank r), built from the scalar function so
    the two paths use bit-identical discounts."""
    import numpy as np

    return np.array([discount(r) for r in range(1, n + 1)], dtype=np.float64)


def _positions(sorted_query: np.ndarray) -> np.ndarray:
    """1-based position of each row within its query, for rows already sorted by query."""
    import numpy as np

    n = len(sorted_query)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, sorted_query[1:] != sorted_query[:-1]])
    sizes = np.diff(np.r_[starts, n])
    return np.arange(n, dtype=np.int64) - np.repeat(starts, sizes) + 1


def _segment_sum(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sum of values over the contiguous segments that begin at `starts`."""
    import numpy as np

    if len(starts) == 0:
        return np.zeros(0, dtype=values.dtype)
    return np.add.reduceat(values, starts)


def _sum_by(index: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
    """Per-query sums of weights (index is the dense query index), float64 even when empty.

    np.bincount returns int64 for empty input, which would turn a metric column into integers.
    """
    import numpy as np

    return np.bincount(index, weights=weights, minlength=n).astype(np.float64, copy=False)


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num / den, and 0.0 where den is 0 (a zero-IDCG query scores 0.0)."""
    import numpy as np

    return np.divide(num, den, out=np.zeros_like(num, dtype=np.float64), where=den > 0)


def _group_rows(tied: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tie groups over rows sorted by query, then position.

    tied[i] says row i continues row i - 1's group (False for row 0 and at every new query).
    Returns (group index of each row, first row of each group, group sizes).
    """
    import numpy as np

    new = ~tied
    starts = np.flatnonzero(new)
    size = np.diff(np.r_[starts, len(tied)]).astype(np.int64)
    return np.cumsum(new) - 1, starts, size


def _judged(qrels: pl.DataFrame, table: dict[str, float]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Validate qrels and return (judged rows with gain and label flags, the query index).

    The query index maps each judged query_id, sorted, to a dense integer q. Every output frame
    has exactly one row per judged query, in that order.
    """
    import polars as pl

    need = ["query_id", "product_id", "esci_label"]
    absent = [c for c in need if c not in qrels.columns]
    if absent:
        raise ValueError(f"qrels is missing columns {absent}")
    frame = qrels.select(
        pl.col("query_id"), pl.col("product_id").cast(pl.String), pl.col("esci_label")
    )
    if any(frame[c].null_count() for c in need):
        raise ValueError("qrels has nulls")
    unknown = (
        frame.filter(~pl.col("esci_label").is_in(list(LABELS)))["esci_label"].unique().to_list()
    )
    if unknown:
        raise ValueError(f"qrels has labels outside {LABELS}: {sorted(unknown)[:5]}")
    if frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item():
        raise ValueError("qrels has duplicate (query_id, product_id) rows")
    queries = frame.select("query_id").unique().sort("query_id").with_row_index("q")
    judged = frame.join(queries, on="query_id", how="inner").with_columns(
        pl.col("q").cast(pl.Int64),
        pl.col("esci_label").replace_strict(table, return_dtype=pl.Float64).alias("gain"),
        (pl.col("esci_label") == "E").alias("is_e"),
        (pl.col("esci_label") == "S").alias("is_s"),
        (pl.col("esci_label") == "I").alias("is_i"),
    )
    return judged, queries.with_columns(pl.col("q").cast(pl.Int64))


def _run_rows(run: pl.DataFrame, queries: pl.DataFrame, extra: Mapping) -> pl.DataFrame:
    """Validate a run and keep the rows of the indexed queries, with q attached.

    extra maps the columns besides the keys to their dtypes, e.g. {"score": pl.Float64}. NaN
    scores are refused. Run queries absent from the index are dropped, so evaluating a slice is
    just passing the slice's qrels.
    """
    import polars as pl

    need = ["query_id", "product_id", *extra]
    absent = [c for c in need if c not in run.columns]
    if absent:
        raise ValueError(f"run is missing columns {absent}")
    frame = run.select(
        pl.col("query_id").cast(queries["query_id"].dtype),
        pl.col("product_id").cast(pl.String),
        *[pl.col(c).cast(dtype) for c, dtype in extra.items()],
    )
    if any(frame[c].null_count() for c in need):
        raise ValueError("run has nulls")
    if "score" in extra and frame["score"].is_nan().any():
        raise ValueError("run has NaN scores")
    if frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item():
        raise ValueError("run has duplicate (query_id, product_id) rows")
    return frame.join(queries, on="query_id", how="inner")


def _check_coverage(
    judged: pl.DataFrame, ranked: pl.DataFrame, allow_missing: bool, allow_unjudged: bool
) -> None:
    """A Protocol A run scores exactly the judged candidates, no more and no fewer."""
    missing = judged.join(ranked, on=["q", "product_id"], how="anti")
    if missing.height and not allow_missing:
        raise ValueError(
            f"run is missing {missing.height} judged rows over {missing['q'].n_unique()} queries; "
            "a Protocol A run scores every judged candidate (pass allow_missing=True to rank "
            "only what it scored)"
        )
    unjudged = ranked.join(judged, on=["q", "product_id"], how="anti")
    if unjudged.height and not allow_unjudged:
        raise ValueError(
            f"run has {unjudged.height} rows over {unjudged['q'].n_unique()} queries that qrels "
            "does not judge; a Protocol A run scores only judged candidates (pass "
            "allow_unjudged=True to rank them at gain 0)"
        )


def _is_missing(value) -> bool:
    """None or NaN (any float type): ids that str() would turn into a real cluster name."""
    if value is None:
        return True
    try:
        return math.isnan(value)
    except TypeError:  # not a number, so not NaN
        return False


def _cluster_map(clusters) -> pl.DataFrame:
    """(product_id, cluster) from a {product_id: cluster_id} mapping or a frame with those columns.

    Cluster keys get a "c:" prefix and unmapped products later become "p:<product_id>"
    singletons, so a cluster id can never collide with a product id. Ids are compared as strings,
    so null and NaN ids, and different ids that print alike (7 and "7"), are refused: either
    would silently merge unrelated products into one cluster.
    """
    import polars as pl

    if isinstance(clusters, pl.DataFrame):
        absent = [c for c in ("product_id", "cluster_id") if c not in clusters.columns]
        if absent:
            raise ValueError(f"clusters frame is missing columns {absent}")
        ids = clusters["cluster_id"]
        if ids.dtype.is_float() and ids.is_nan().any():
            raise ValueError("clusters has nulls (NaN cluster ids)")
        frame = clusters.select(
            pl.col("product_id").cast(pl.String), pl.col("cluster_id").cast(pl.String)
        )
    else:
        printed: dict[str, object] = {}
        for value in clusters.values():
            if _is_missing(value):
                raise ValueError("clusters has nulls (None or NaN cluster ids)")
            seen = printed.setdefault(str(value), value)
            if seen != value:
                raise ValueError(
                    f"cluster ids {seen!r} and {value!r} differ but print alike; use one type"
                )
        frame = pl.DataFrame(
            {
                "product_id": [str(p) for p in clusters],
                "cluster_id": [str(c) for c in clusters.values()],
            },
            schema={"product_id": pl.String, "cluster_id": pl.String},
        )
    if frame["product_id"].null_count() or frame["cluster_id"].null_count():
        raise ValueError("clusters has nulls")
    if frame["product_id"].is_duplicated().any():
        raise ValueError("clusters maps a product_id more than once")
    return frame.select(
        "product_id", pl.concat_str([pl.lit("c:"), pl.col("cluster_id")]).alias("cluster")
    )


def _with_cluster(frame: pl.DataFrame, cluster_map: pl.DataFrame | None) -> pl.DataFrame:
    import polars as pl

    if cluster_map is None:
        return frame.with_columns(pl.col("product_id").alias("cluster"))
    return frame.join(cluster_map, on="product_id", how="left").with_columns(
        pl.coalesce(pl.col("cluster"), pl.concat_str([pl.lit("p:"), pl.col("product_id")])).alias(
            "cluster"
        )
    )


def _cluster_pool(judged: pl.DataFrame, cluster_map: pl.DataFrame | None) -> pl.DataFrame:
    """One row per judged (q, cluster): gain, has_e, has_es and all_i.

    A cluster's gain is the best judged gain among its members (a property of the pool, not of
    any system). It counts as Exact, or Exact-or-Substitute, if any member is, and as Irrelevant
    only if every judged member is. Without a cluster map every product is its own cluster.
    """
    import polars as pl

    frame = _with_cluster(judged, cluster_map)
    if cluster_map is None:  # (q, product_id) is unique, so there is nothing to merge
        return frame.select(
            "q",
            "cluster",
            "gain",
            pl.col("is_e").alias("has_e"),
            (pl.col("is_e") | pl.col("is_s")).alias("has_es"),
            pl.col("is_i").alias("all_i"),
        )
    return frame.group_by("q", "cluster").agg(
        pl.col("gain").max(),
        pl.col("is_e").any().alias("has_e"),
        (pl.col("is_e") | pl.col("is_s")).any().alias("has_es"),
        pl.col("is_i").all().alias("all_i"),
    )


def _first_members(rows: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """One row per (q, cluster): its first tie group, how many members share that group (m),
    the position of its first member, and `columns` (constant within a cluster).

    rows hold q, cluster, pos and group, where group grows with pos within each query. Members in
    later groups always rank below the first group, so only that group decides where the
    cluster's first member lands. Sorted by (q, pos), an order that depends on neither product
    nor cluster names, so the float sums are too.
    """
    import polars as pl

    return (
        rows.filter(pl.col("group") == pl.col("group").min().over("q", "cluster"))
        .group_by("q", "cluster")
        .agg(
            pl.col("pos").min(),
            pl.len().alias("m"),
            pl.col("group").first(),
            *[pl.col(c).first() for c in columns],
        )
        .sort("q", "pos")
    )


def _first_member_discount(
    group_disc: np.ndarray,
    a: np.ndarray,
    g: np.ndarray,
    m: np.ndarray,
    k: int | None,
    disc: np.ndarray,
) -> np.ndarray:
    """Expected discount at a cluster's first-ranked member, with discount 0 past k (None: none).

    The cluster's first tie group holds g items at positions a..a+g-1, m of them the cluster's.
    Its first member sits at a + J, J the smallest of m offsets drawn without replacement from
    0..g-1, so P(J = j) = C(g-j-1, m-1) / C(g, m) for j = 0..g-m. With m = 1 this is the plain
    tie rule, the mean discount over the group: group_disc (the group's discount sum up to k) / g.
    For m > 1 the recurrence P(J = 0) = m/g, P(J = j+1) = P(J = j) (g-m-j) / (g-1-j) runs over
    the offsets that can still score. disc is the discount table, index r - 1 for rank r.
    """
    import numpy as np

    out = group_disc / g
    multi = np.flatnonzero(m > 1)
    if len(multi):
        a, g, m = a[multi], g[multi], m[multi]
        last = g - m if k is None else np.minimum(g - m, k - a)  # the last offset that can score
        p = m / g
        total = np.zeros(len(multi))
        for j in range(int(last.max()) + 1):
            live = j <= last
            total += np.where(live, p * disc[np.where(live, a + j, 1) - 1], 0.0)
            p = p * (g - m - j) / np.maximum(g - 1 - j, 1)
        out[multi] = total
    return out


def _first_member_within(a: np.ndarray, g: np.ndarray, m: np.ndarray, k: int) -> np.ndarray:
    """P(a cluster's first-ranked member lands in the top k).

    s of its first tie group's g positions lie within the top k. The first member misses the top
    k exactly when all m members fall in the other g - s positions, which has probability
    C(g-s, m) / C(g, m): the hypergeometric of Irrelevant@k. With m = 1 the answer is s/g.
    """
    import numpy as np

    s = np.clip(np.minimum(a + g - 1, k) - a + 1, 0, None)
    out = s / g
    multi = np.flatnonzero(m > 1)
    if len(multi):
        g, m, s = g[multi], m[multi], s[multi]
        p_miss = np.ones(len(multi))
        for i in range(int(m.max())):
            live = i < m
            ratio = np.where(live, g - s - i, 1) / np.where(live, g - i, 1)
            p_miss *= np.clip(ratio, 0.0, None)
        out[multi] = 1.0 - p_miss
    return out


def _any_in_top(
    k: int,
    a: np.ndarray,
    b: np.ndarray,
    size: np.ndarray,
    n_flagged: np.ndarray,
    gq: np.ndarray,
    n_queries: int,
) -> np.ndarray:
    """Per-query P(at least one flagged item in the top k) from the tie groups (flagged_at_k)."""
    import numpy as np

    # A group wholly inside the top k that holds a flagged item makes the event certain.
    certain = np.bincount(gq[(b <= k) & (n_flagged > 0)], minlength=n_queries) > 0
    # At most one group per query straddles k. Its m open slots hold none with probability
    # C(g - n_flagged, m) / C(g, m) = prod over j < m of (g - n_flagged - j) / (g - j).
    p_none = np.ones(n_queries)
    straddle = (a <= k) & (b > k) & (n_flagged > 0)
    if straddle.any():
        g = size[straddle].astype(np.float64)[:, None]
        bad = n_flagged[straddle].astype(np.float64)[:, None]
        slots = (k - a[straddle] + 1)[:, None]
        j = np.arange(int(slots.max()))[None, :]
        active = j < slots
        ratio = np.where(active, g - bad - j, 1.0) / np.where(active, g - j, 1.0)
        p_none[gq[straddle]] = np.clip(ratio, 0.0, None).prod(axis=1)
    return np.where(certain, 1.0, 1.0 - p_none)


def evaluate_frame(
    run: pl.DataFrame,
    qrels: pl.DataFrame,
    gains: Mapping[str, float] = GAINS["linear_corrected"],
    cutoffs: Sequence[int] = (4, 10),
    allow_missing: bool = False,
    allow_unjudged: bool = False,
    clusters: Mapping[str, Hashable] | pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Per-query Protocol A metrics for a whole run, vectorized. Same numbers as the scalar path.

    run:   (query_id, product_id, score), higher is better.
    qrels: (query_id, product_id, esci_label).
    Returns one row per query in qrels, sorted by query_id: query_id, n_judged, n_exact and
    n_irrelevant (judged products), idcg (full list), ndcg (full list), then for each k in
    cutoffs: ndcg@k, dcg@k (expected DCG@k), exact_p@k (null when the query has no judged E) and
    irrelevant@k.

    A Protocol A run scores exactly the judged candidates (docs/architecture.md). Judged rows the
    run lacks raise unless allow_missing=True; then a missing item is simply not ranked, and
    still counts in IDCG. Run rows qrels does not judge raise unless allow_unjudged=True; then
    they get gain 0 and no label, exactly as in evaluate(), and still take a position.

    clusters ({product_id: cluster_id}, or a frame with those columns) credits each content
    cluster once, by evaluate_retrieval's rules: a cluster's gain is the best judged gain among
    its members, only its first-ranked member earns it and counts toward Exact-precision, and
    IDCG ranks one gain per judged cluster. Irrelevant@k asks whether any member of an
    all-Irrelevant cluster is shown, which repeats cannot change. The headline is the official
    per-product number; with clusters this is the sensitivity row (plan 2.2).
    """
    import numpy as np
    import polars as pl

    table = _gain_table(gains)
    cutoffs = _cutoff_list(cutoffs)
    judged, queries = _judged(qrels, table)
    n_queries = queries.height
    ranked = _run_rows(run, queries, {"score": pl.Float64})
    _check_coverage(judged, ranked, allow_missing, allow_unjudged)
    cluster_map = None if clusters is None else _cluster_map(clusters)
    pool = _cluster_pool(judged, cluster_map)

    # Every row takes its cluster's judged values (its own, without clusters); an unjudged row
    # gets gain 0 and no label. Sort best score first. product_id is only a deterministic final
    # key: the expected values do not depend on order within a tie group, but this makes the
    # float sums bit-identical however the input rows are shuffled.
    rows = (
        _with_cluster(ranked, cluster_map)
        .join(pool, on=["q", "cluster"], how="left")
        .with_columns(
            pl.col("gain").fill_null(0.0),
            pl.col("has_e").fill_null(False),
            pl.col("all_i").fill_null(False),
        )
        .sort(["q", "score", "product_id"], descending=[False, True, False])
    )
    q = rows["q"].to_numpy().astype(np.int64)
    score = rows["score"].to_numpy()
    pos = _positions(q)
    disc_table = _discount_table(int(pos.max()) if len(pos) else 0)
    disc = disc_table[pos - 1]

    # Tie groups: a new group starts at a new query or a new score. Group g covers positions
    # a..b of query gq and holds `size` items.
    tied = np.zeros(len(q), dtype=bool)
    tied[1:] = (q[1:] == q[:-1]) & (score[1:] == score[:-1])
    group, starts, size = _group_rows(tied)
    a = pos[starts]
    b = a + size - 1
    gq = q[starts]
    n_i = _segment_sum(rows["all_i"].to_numpy().astype(np.int64), starts)

    def group_disc_at(k: int | None) -> np.ndarray:
        # Each group's discount sum over its positions, with discount 0 past k.
        return _segment_sum(disc if k is None else np.where(pos <= k, disc, 0.0), starts)

    if cluster_map is None:
        gain_sum = _segment_sum(rows["gain"].to_numpy(), starts)
        n_e = _segment_sum(rows["has_e"].to_numpy().astype(np.int64), starts)

        def expected_dcg_at(k: int | None) -> np.ndarray:
            # Group contribution = gain sum * mean discount over a..b, with discount 0 past k.
            return _sum_by(gq, gain_sum * group_disc_at(k) / size, n_queries)

        def expected_exact_at(k: int) -> np.ndarray:
            # Each item of a group lands in the top k with probability (its positions <= k) / size.
            in_top = np.clip(np.minimum(b, k) - a + 1, 0, None)
            return _sum_by(gq, n_e * in_top / size, n_queries)

    else:
        # Only each cluster's first-ranked member earns gain and a place in Exact-precision.
        first = _first_members(
            rows.with_columns(pl.Series("pos", pos), pl.Series("group", group)), ("gain", "has_e")
        )
        eq = first["q"].to_numpy().astype(np.int64)
        eg = first["group"].to_numpy().astype(np.int64)
        em = first["m"].to_numpy().astype(np.int64)
        e_gain = first["gain"].to_numpy()
        e_exact = first["has_e"].to_numpy()

        def expected_dcg_at(k: int | None) -> np.ndarray:
            expected = _first_member_discount(
                group_disc_at(k)[eg], a[eg], size[eg], em, k, disc_table
            )
            return _sum_by(eq, e_gain * expected, n_queries)

        def expected_exact_at(k: int) -> np.ndarray:
            within = _first_member_within(a[eg], size[eg], em, k)
            return _sum_by(eq, np.where(e_exact, within, 0.0), n_queries)

    # The ideal ordering: every judged gain (one per judged cluster), best first.
    ideal = pool.sort(["q", "gain"], descending=[False, True])
    iq = ideal["q"].to_numpy().astype(np.int64)
    ipos = _positions(iq)
    ideal_disc = _discount_table(int(ipos.max()) if len(ipos) else 0)
    ideal_terms = ideal["gain"].to_numpy() * ideal_disc[ipos - 1]

    def ideal_dcg_at(k: int | None) -> np.ndarray:
        terms = ideal_terms if k is None else np.where(ipos <= k, ideal_terms, 0.0)
        return _sum_by(iq, terms, n_queries)

    jq = judged["q"].to_numpy().astype(np.int64)
    n_exact = np.bincount(
        jq, weights=judged["is_e"].to_numpy().astype(np.float64), minlength=n_queries
    )
    idcg = ideal_dcg_at(None)
    columns = {
        "query_id": queries["query_id"],
        "n_judged": np.bincount(jq, minlength=n_queries).astype(np.int64),
        "n_exact": n_exact.astype(np.int64),
        "n_irrelevant": np.bincount(
            jq, weights=judged["is_i"].to_numpy().astype(np.float64), minlength=n_queries
        ).astype(np.int64),
        "idcg": idcg,
        "ndcg": _safe_ratio(expected_dcg_at(None), idcg),
    }
    for k in cutoffs:
        run_dcg = expected_dcg_at(k)
        columns[f"ndcg@{k}"] = _safe_ratio(run_dcg, ideal_dcg_at(k))
        columns[f"dcg@{k}"] = run_dcg
        columns[f"exact_p@{k}"] = pl.Series(
            f"exact_p@{k}",
            np.where(n_exact > 0, expected_exact_at(k) / k, np.nan),
            nan_to_null=True,
        )
        columns[f"irrelevant@{k}"] = _any_in_top(k, a, b, size, n_i, gq, n_queries)
    return pl.DataFrame(columns)


def evaluate_flags(
    run: pl.DataFrame, cutoffs: Sequence[int] = (1,), flag: str = "flag"
) -> pl.DataFrame:
    """Per-query tie-aware P(at least one flagged item in the top k), for any per-row flag.

    run: (query_id, product_id, score) plus a Boolean column named by `flag`, one row per ranked
    item. irrelevant@k is this with flag = "labeled I". The negation slice's error, the share of
    queries whose top-1 product contains a negated term (plan 2.5), is the mean of flagged@1
    with flag = text.negation_violated(query, product text).
    Returns one row per query in the run, sorted by query_id: query_id, n_ranked, n_flagged, then
    flagged@k for each k in cutoffs.
    """
    import numpy as np
    import polars as pl

    cutoffs = _cutoff_list(cutoffs)
    if flag in run.columns and run[flag].dtype != pl.Boolean:
        raise ValueError(f"the flag column {flag!r} must be Boolean, not {run[flag].dtype}")
    if "query_id" not in run.columns:
        raise ValueError("run is missing columns ['query_id']")
    queries = (
        run.select("query_id")
        .unique()
        .sort("query_id")
        .with_row_index("q")
        .with_columns(pl.col("q").cast(pl.Int64))
    )
    rows = _run_rows(run, queries, {"score": pl.Float64, flag: pl.Boolean}).sort(
        ["q", "score", "product_id"], descending=[False, True, False]
    )
    q = rows["q"].to_numpy().astype(np.int64)
    score = rows["score"].to_numpy()
    flagged = rows[flag].to_numpy().astype(np.int64)
    pos = _positions(q)
    tied = np.zeros(len(q), dtype=bool)
    tied[1:] = (q[1:] == q[:-1]) & (score[1:] == score[:-1])
    _, starts, size = _group_rows(tied)
    a = pos[starts]
    n_flagged = _segment_sum(flagged, starts)
    n_queries = queries.height
    columns = {
        "query_id": queries["query_id"],
        "n_ranked": np.bincount(q, minlength=n_queries).astype(np.int64),
        "n_flagged": np.bincount(q, weights=flagged, minlength=n_queries).astype(np.int64),
    }
    for k in cutoffs:
        columns[f"flagged@{k}"] = _any_in_top(
            k, a, a + size - 1, size, n_flagged, q[starts], n_queries
        )
    return pl.DataFrame(columns)


def evaluate_retrieval(
    run_b: pl.DataFrame,
    qrels: pl.DataFrame,
    gains: Mapping[str, float] = GAINS["linear_corrected"],
    k_list: Sequence[int] = (10, 100, 500),
    clusters: Mapping[str, Hashable] | pl.DataFrame | None = None,
    dcg_k: int = 10,
    ties: str = "score",
    allow_empty: bool = False,
) -> pl.DataFrame:
    """Per-query Protocol B metrics for a full-catalog run, vectorized and tie-aware.

    run_b: (query_id, product_id, rank, score), rank 1-based and exactly 1..n within each query.
    The rank column is the order the system serves; the score column only says which neighbours
    are tied. A tie group is a maximal run of consecutive ranks with exactly equal scores (the
    Protocol A equality: -0.0 == 0.0, NaN refused), and every metric is the expectation over
    the orders within the groups, as in Protocol A. Because only consecutive ranks can tie, a
    pipeline whose score column mixes stages can at worst tie two neighbours that two stages
    happened to score identically. ties="rank" scores the rank order exactly as served (no
    score column needed). A group cut by the run's own depth (top K) is scored as returned.
    Returns one row per query in qrels, sorted by query_id:
    - n_judged, n_exact (judged products), n_ret (rows the run returned), n_rel_e and n_rel_es
      (the recall denominators: how many judged-E, and judged E-or-S, products the query has,
      counted as clusters when clustered);
    - pool_recall_e@k and pool_recall_es@k for k in k_list (null when the denominator is 0);
    - idcg@10 over the judged gains; dcg@10_lower (unjudged gain 0), dcg@10_upper (unjudged
      gain = the E gain), ndcg@10_lower and ndcg@10_upper (both over that same idcg@10, so the
      upper bound can exceed 1); judged@10 (expected share of the 10 slots holding a judged
      item); tied@10 (share of the 10 slots inside a tie group of two or more, i.e. how much of
      the top 10 the tie rule rather than the system orders).
    A query the run returned nothing for scores 0 on everything, and aggregate() counts it in
    n_no_results. A run that returns nothing for every judged query (a wrong split, or a
    query_id format mismatch) raises unless allow_empty=True.

    clusters ({product_id: cluster_id}, or a frame with those columns) credits each content
    cluster once. Products absent from the mapping are singletons. The cluster is the unit on
    both sides of every ratio:
    - a judged cluster's gain is the max over its judged members (an E/S flag: any member);
    - in the ranking only a cluster's first-ranked member earns gain or recall, and it earns the
      cluster's judged gain even if that member was not itself judged; later members earn 0
      under both bounds but still fill their slot (and count as judged for judged@10). When m
      members share the cluster's first tie group of g items at positions a..a+g-1, the first
      member sits at a + J with P(J = j) = C(g-j-1, m-1) / C(g, m);
    - IDCG ranks one gain per judged cluster, and recall divides by relevant clusters.
    """
    import numpy as np
    import polars as pl

    if ties not in ("score", "rank"):
        raise ValueError(f"ties must be 'score' or 'rank', not {ties!r}")
    table = _gain_table(gains)
    k_list = _cutoff_list(k_list)
    dcg_k = _cutoff(dcg_k, allow_none=False)
    judged, queries = _judged(qrels, table)
    n_queries = queries.height
    if ties == "score" and "score" not in run_b.columns:
        raise ValueError(
            "run is missing columns ['score'], which Protocol B needs to find ties (pass "
            "ties='rank' to score the served order as given)"
        )
    extra = {"rank": pl.Int64, "score": pl.Float64} if ties == "score" else {"rank": pl.Int64}
    ranked = _run_rows(run_b, queries, extra)

    # n distinct ranks from 1 up to n are exactly 1..n.
    shape = ranked.group_by("q").agg(
        pl.len().alias("n"),
        pl.col("rank").n_unique().alias("distinct"),
        pl.col("rank").min().alias("lo"),
        pl.col("rank").max().alias("hi"),
    )
    bad = (pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("distinct") != pl.col("n"))
    if shape.filter(bad).height:
        raise ValueError("Protocol B ranks must be exactly 1..n within each query")
    n_ret = np.bincount(ranked["q"].to_numpy().astype(np.int64), minlength=n_queries)
    if n_queries and not n_ret.any() and not allow_empty:
        raise ValueError(
            f"the run returned nothing for any of the {n_queries} judged queries: a wrong split "
            "or a query_id format mismatch? (pass allow_empty=True if that is intended)"
        )

    # Tie groups follow the served order: runs of consecutive ranks with equal scores. Groups
    # that start past the deepest cutoff cannot score, so they are dropped whole; a group that
    # straddles a cutoff keeps every member.
    rows = ranked.sort("q", "rank")
    q = rows["q"].to_numpy().astype(np.int64)
    tied = np.zeros(len(q), dtype=bool)
    if ties == "score":
        score = rows["score"].to_numpy()
        tied[1:] = (q[1:] == q[:-1]) & (score[1:] == score[:-1])
    group, starts, _ = _group_rows(tied)
    keep = (rows["rank"].to_numpy()[starts] <= max((*k_list, dcg_k)))[group]
    rows = rows.filter(pl.Series(keep))
    q, tied = q[keep], tied[keep]
    rank = rows["rank"].to_numpy().astype(np.int64)
    group, starts, size = _group_rows(tied)
    a = rank[starts]
    b = a + size - 1
    disc_table = _discount_table(int(rank.max()) if len(rank) else 0)
    group_disc = _segment_sum(np.where(rank <= dcg_k, disc_table[rank - 1], 0.0), starts)

    cluster_map = None if clusters is None else _cluster_map(clusters)
    pool = _cluster_pool(judged, cluster_map)
    rows = (
        _with_cluster(rows.with_columns(pl.Series("group", group)), cluster_map)
        .join(pool, on=["q", "cluster"], how="left")
        .with_columns(pl.col("rank").alias("pos"))
        .sort("q", "rank")
    )
    is_judged = rows["gain"].is_not_null().to_numpy()

    # Gain and recall go to each cluster's first-ranked member only.
    if cluster_map is None:  # every product is its own cluster, alone in its group
        first = rows
        em = np.ones(rows.height, dtype=np.int64)
    else:
        first = _first_members(rows, ("gain", "has_e", "has_es"))
        em = first["m"].to_numpy().astype(np.int64)
    eq = first["q"].to_numpy().astype(np.int64)
    eg = first["group"].to_numpy().astype(np.int64)
    e_judged = first["gain"].is_not_null().to_numpy()
    e_gain = first["gain"].fill_null(0.0).to_numpy()
    expected = _first_member_discount(group_disc[eg], a[eg], size[eg], em, dcg_k, disc_table)
    dcg_lower = _sum_by(eq, e_gain * expected, n_queries)
    dcg_upper = _sum_by(eq, np.where(e_judged, e_gain, table["E"]) * expected, n_queries)

    # judged@k and tied@k count slots, repeats included; a slot is judged when its cluster is.
    slots = np.clip(np.minimum(b, dcg_k) - a + 1, 0, None)  # each group's positions <= dcg_k
    judged_at = _sum_by(q, np.where(is_judged, slots[group] / size[group], 0.0), n_queries) / dcg_k
    tied_slots = ((size[group] > 1) & (rank <= dcg_k)).astype(np.float64)
    tied_at = _sum_by(q, tied_slots, n_queries) / dcg_k

    ideal = pool.sort(["q", "gain"], descending=[False, True])
    iq = ideal["q"].to_numpy().astype(np.int64)
    ipos = _positions(iq)
    ideal_disc = _discount_table(int(ipos.max()) if len(ipos) else 0)
    ideal_terms = ideal["gain"].to_numpy() * ideal_disc[ipos - 1]
    idcg = _sum_by(iq, np.where(ipos <= dcg_k, ideal_terms, 0.0), n_queries)
    n_rel_e = np.bincount(
        iq, weights=ideal["has_e"].to_numpy().astype(np.float64), minlength=n_queries
    )
    n_rel_es = np.bincount(
        iq, weights=ideal["has_es"].to_numpy().astype(np.float64), minlength=n_queries
    )

    jq = judged["q"].to_numpy().astype(np.int64)
    columns = {
        "query_id": queries["query_id"],
        "n_judged": np.bincount(jq, minlength=n_queries),
        "n_exact": np.bincount(
            jq, weights=judged["is_e"].to_numpy().astype(np.float64), minlength=n_queries
        ).astype(np.int64),
        "n_ret": n_ret.astype(np.int64),
        "n_rel_e": n_rel_e.astype(np.int64),
        "n_rel_es": n_rel_es.astype(np.int64),
    }
    within = {k: _first_member_within(a[eg], size[eg], em, k) for k in k_list}
    for name, flag, denominator in (("e", "has_e", n_rel_e), ("es", "has_es", n_rel_es)):
        relevant = first[flag].fill_null(False).to_numpy()
        for k in k_list:
            hits = _sum_by(eq, np.where(relevant, within[k], 0.0), n_queries)
            ratio = np.where(
                denominator > 0, hits / np.where(denominator > 0, denominator, 1.0), np.nan
            )
            columns[f"pool_recall_{name}@{k}"] = pl.Series(
                f"pool_recall_{name}@{k}", ratio, nan_to_null=True
            )
    columns[f"idcg@{dcg_k}"] = idcg
    columns[f"dcg@{dcg_k}_lower"] = dcg_lower
    columns[f"dcg@{dcg_k}_upper"] = dcg_upper
    columns[f"ndcg@{dcg_k}_lower"] = _safe_ratio(dcg_lower, idcg)
    columns[f"ndcg@{dcg_k}_upper"] = _safe_ratio(dcg_upper, idcg)
    columns[f"judged@{dcg_k}"] = judged_at
    columns[f"tied@{dcg_k}"] = tied_at
    return pl.DataFrame(columns)


def aggregate(per_query: pl.DataFrame | Mapping[str, Mapping[str, float]]) -> dict:
    """Means over queries, with n and what each undefined-for-some-queries metric leaves out.

    per_query: the frame from evaluate_frame, evaluate_retrieval or evaluate_flags, or
    evaluate()'s result.
    Returns {"n": queries, "n_zero_idcg": queries scored 0.0 because IDCG is 0 (kept in every
    mean, as trec_eval does), "n_no_results": queries the run returned nothing for (Protocol B
    frames only), "excluded": {metric: queries left out of its mean}, then metric: mean for
    every metric column}. n_zero_idcg needs an idcg column or evaluate()'s result; a hand-built
    dict carries neither, and then the key is absent. Exact-based and pool-recall metrics are
    always listed in "excluded", even at 0, and one that no query has (exact_p@k on a slice
    without a judged E) gets a null mean. Count columns (n_*) and idcg columns are not averaged.
    """
    import polars as pl

    frame = per_query if isinstance(per_query, pl.DataFrame) else _frame_from_dicts(per_query)
    metrics = [c for c in frame.columns if c != "query_id" and not c.startswith(("n_", "idcg"))]
    out: dict = {"n": frame.height}
    idcg_columns = [c for c in frame.columns if c.startswith("idcg")]
    if idcg_columns:
        # With non-negative gains, IDCG@k is 0 exactly when every judged gain is 0, for any k.
        out["n_zero_idcg"] = int((frame[idcg_columns[0]] == 0.0).sum())
    elif isinstance(per_query, PerQueryMetrics):
        out["n_zero_idcg"] = per_query.n_zero_idcg
    if "n_ret" in frame.columns:
        out["n_no_results"] = int((frame["n_ret"] == 0).sum())
    out["excluded"] = {
        c: frame[c].null_count()
        for c in metrics
        if c.startswith(_UNDEFINED_PREFIXES) or frame[c].null_count()
    }
    for c in metrics:
        mean = frame[c].mean()
        out[c] = None if mean is None else float(mean)
    return out


def _frame_from_dicts(per_query: Mapping[str, Mapping[str, float]]) -> pl.DataFrame:
    """evaluate()'s {query_id: {metric: value}} as a frame; an omitted metric becomes null.

    evaluate()'s result names every metric it can emit, so a metric no query has still gets a
    (null) column.
    """
    import polars as pl

    names: list[str] = list(getattr(per_query, "metrics", ()))
    for metrics in per_query.values():
        names.extend(m for m in metrics if m not in names)
    data = {"query_id": [str(q) for q in per_query]}
    for name in names:
        data[name] = [metrics.get(name) for metrics in per_query.values()]
    schema = {"query_id": pl.String, **{name: pl.Float64 for name in names}}
    return pl.DataFrame(data, schema=schema)
