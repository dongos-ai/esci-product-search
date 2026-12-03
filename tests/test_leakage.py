"""Tests for leakage.py: the allowlist, the perturbation harness and the cross-fitting guard.

Agent-written (2026-10-28). The default tests are synthetic and never call the real evaluator
(they stub evaluate_frame), so they pass whatever state evaluator.py is in. The data tests read
only prepared/ and skip until `uv run esci data prepare` has run.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import zlib
from collections import Counter

import numpy as np
import polars as pl
import pytest

from esci_search import config, leakage, runs
from esci_search.leakage import (
    BANNED_FEATURES,
    LeakageError,
    assert_cross_fitted,
    assert_no_query_overlap,
    banned_reasons,
    check_feature_columns,
    perturbation_check,
)

# --------------------------------------------------------------------------------- toy data

TITLES = {
    "p01": "gluten free white bread",
    "p02": "whole wheat bread loaf",
    "p03": "gluten free bread mix",
    "p04": "stainless bread knife",
    "p05": "gluten free white bread",  # same content as p01: an exact score tie
    "p06": "energy bar with nuts",
    "p07": "energy bar nut free",
    "p08": "protein bar chocolate",
    "p09": "trail mix with peanuts",  # no term in common with its query: ties at 0
    "p10": "usb c charging cable 6 ft",
    "p11": "usb c to lightning cable",
    "p12": "hdmi cable 6 ft",
    "p13": "wireless mouse black",
    "p14": "wireless keyboard and mouse combo",
    "p15": "mouse pad large",
    "p16": "cat toy mouse",
    "p17": "running shoes men",
    "p18": "track pants men",  # ties at 0 with p20
    "p19": "trail running shoes women",
    "p20": "shoe laces",
    # In the catalog but never a candidate: they still move IDF and the average title length.
    "p21": "bread maker machine",
    "p22": "gluten free pasta",
    "p23": "usb wall charger",
    "p24": "black running socks",
}
QUERIES = {  # query_id: (query, ESCI source tag, {product_id: label})
    101: (
        "gluten free bread", "negations",
        {"p01": "E", "p02": "I", "p03": "S", "p04": "C", "p05": "S"},
    ),
    102: ("energy bar without nuts", "negations", {"p06": "I", "p07": "E", "p08": "S", "p09": "I"}),
    103: ("usb c cable 6 ft", "parse_pattern", {"p10": "E", "p11": "S", "p12": "S"}),
    104: ("wireless mouse", "other", {"p13": "E", "p14": "S", "p15": "C", "p16": "I"}),
    105: (
        "running shoes", "other",
        {"p17": "E", "p18": "C", "p19": "E", "p20": "C", "p24": "C"},
    ),
}


def catalog() -> pl.DataFrame:
    return pl.DataFrame({"product_id": list(TITLES), "product_title": list(TITLES.values())})


def candidates(drop: tuple[str, ...] = ()) -> pl.DataFrame:
    rows = [
        {"query_id": qid, "query": query, "query_norm": query, "product_id": pid, "source": source}
        for qid, (query, source, judged) in QUERIES.items()
        for pid in judged
        if pid not in drop
    ]
    return pl.DataFrame(rows)


def qrels() -> pl.DataFrame:
    rows = [
        {"query_id": qid, "product_id": pid, "esci_label": label}
        for qid, (_, _, judged) in QUERIES.items()
        for pid, label in judged.items()
    ]
    return pl.DataFrame(rows)


# -------------------------------------------------------------------------------- scorers


def toy_bm25(cands: pl.DataFrame, products: pl.DataFrame, k1=1.2, b=0.75) -> np.ndarray:
    """BM25 over titles with N, df and the average length counted from the catalog it is given.

    Those are integer counts, exact in any order, and each pair's score adds its terms in query
    order, so no floating-point operation depends on row order: bit-identity is achievable.
    """
    docs = {p: t.split() for p, t in zip(products["product_id"], products["product_title"])}
    n_docs = len(docs)
    df = Counter(term for terms in docs.values() for term in set(terms))
    avgdl = sum(len(terms) for terms in docs.values()) / n_docs
    scores = []
    for query, pid in zip(cands["query"], cands["product_id"]):
        terms = docs[pid]
        tf = Counter(terms)
        length_norm = k1 * (1 - b + b * len(terms) / avgdl)
        score = 0.0
        for term in query.split():
            if term in tf:
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * (k1 + 1) / (tf[term] + length_norm)
        scores.append(score)
    return np.array(scores)


def row_tiebreak(cands, products):
    """BM25 with ties broken by row position, the classic accidental position leak."""
    return toy_bm25(cands, products) + 1e-9 * np.arange(cands.height)


def list_size_leak(cands, products):
    """BM25 plus the number of candidates in the query's list (the KDD 16-vs-40 leak)."""
    n_q = cands.select(pl.len().over("query_id"))["len"].to_numpy()
    return toy_bm25(cands, products) + 0.01 * n_q


def catalog_position_leak(cands, products):
    """BM25 with ties broken by the product's row in the catalog file."""
    row = {pid: i for i, pid in enumerate(products["product_id"])}
    return toy_bm25(cands, products) + 1e-9 * np.array([row[p] for p in cands["product_id"]])


def _vector(text: str, dim: int = 16) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float32)
    for token in text.split():
        rng = np.random.default_rng(zlib.crc32(token.encode()))
        out += rng.standard_normal(dim).astype(np.float32)
    return out


def toy_neural(cands, products, noise: float = 1e-7, batch: int = 3) -> np.ndarray:
    """A bi-encoder stand-in: float32 cosine of hashed bag-of-words vectors, scored in batches of
    consecutive rows. Each batch adds noise x (its longest title), standing in for rounding that
    changes with padding: move a row to another batch and its score moves by about noise x 30.
    """
    titles = dict(zip(products["product_id"], products["product_title"]))
    q = np.stack([_vector(text) for text in cands["query"]])
    p = np.stack([_vector(titles[pid]) for pid in cands["product_id"]])
    cosine = (q * p).sum(axis=1) / (np.linalg.norm(q, axis=1) * np.linalg.norm(p, axis=1))
    lengths = np.array([len(titles[pid]) for pid in cands["product_id"]])
    starts = np.arange(0, len(lengths), batch)
    batch_longest = np.maximum.reduceat(lengths, starts)[np.arange(len(lengths)) // batch]
    return cosine.astype(np.float64) + noise * batch_longest


def within_query_gaps(cands, scores) -> np.ndarray:
    frame = pl.DataFrame({"q": cands["query_id"], "s": scores}).sort("q", "s")
    return frame.select(pl.col("s").diff().over("q")).drop_nulls()["s"].to_numpy()


# ----------------------------------------------------------------------- feature allowlist

BAN_EXAMPLES = [(key, name) for key, ban in BANNED_FEATURES.items() for name in ban.examples]

PLANNED_FEATURES = [
    "bm25_title", "bm25_brand", "bm25_color", "bm25_bullets", "bm25_description",
    "bm25f_all", "bm25_title_brand_color", "bm25_title_tuned", "tfidf_title",
    "match_coverage_title", "match_exact_title", "match_overlap_brand",
    "len_query_tokens", "len_title_chars", "missing_description", "missing_brand",
    "attr_brand_match", "attr_color_conflict", "attr_unit_match", "attr_size_match",
    "neg_term_in_title", "neg_term_in_bullets", "query_has_negation", "query_has_number",
    "cos_minilm_l12", "cos_bge_small", "zs_msmarco_minilm_l6",
    "rank_bm25", "rank_dense", "rrf_bm25_dense", "fused_score", "found_by_dense",
    "xfit_teacher",
]


@pytest.mark.parametrize(("key", "name"), BAN_EXAMPLES)
def test_every_banned_feature_is_rejected_with_its_reason(key, name):
    assert key in banned_reasons(name)
    with pytest.raises(LeakageError, match=key):
        check_feature_columns([name])


@pytest.mark.parametrize(("key", "name"), BAN_EXAMPLES)
def test_bans_win_even_over_an_allow_everything_list(monkeypatch, key, name):
    monkeypatch.setattr(leakage, "FEATURE_ALLOWLIST", {r".*": "anything"})
    with pytest.raises(LeakageError, match="is banned"):
        check_feature_columns([name])


def test_every_ban_reason_is_written_out():
    for key, ban in BANNED_FEATURES.items():
        assert len(ban.reason) > 80, key
        assert ban.examples, key


def test_planned_ltr_features_are_allowed():
    assert check_feature_columns(PLANNED_FEATURES) == PLANNED_FEATURES
    for name in PLANNED_FEATURES:
        assert banned_reasons(name) == {}, name


def test_a_frame_of_features_is_accepted():
    frame = pl.DataFrame({"bm25_title": [1.0], "cos_minilm_l12": [0.3]})
    assert check_feature_columns(frame) == ["bm25_title", "cos_minilm_l12"]


@pytest.mark.parametrize(
    "name", ["popularity", "price", "BM25_Title", "bm25_title_v2", "product_title"]
)
def test_unlisted_features_are_rejected(name):
    with pytest.raises(LeakageError, match="not on FEATURE_ALLOWLIST"):
        check_feature_columns([name])


OPEN_TAGS = {  # the first version's open-tag patterns, which let any suffix through
    r"(?:attr|neg|query_has|cos|zs|rank|rrf|fused|found_by|xfit)_[a-z0-9]+(?:_[a-z0-9]+)*": "open"
}


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("xfit_fold", "split_membership"),
        ("rank_in_list", "row_order"),
        ("cos_label_model", "label_prior"),
        ("neg_source_negations", "source_tag"),
        ("rank_row", "row_order"),
        ("zs_teacher_is_test", "split_membership"),
        # The twelve names the review found the open tags admitted:
        ("query_has_40_candidates", "candidates_per_query"),
        ("query_has_large_list", "candidates_per_query"),
        ("attr_candidate_count", "candidates_per_query"),
        ("attr_judged_count", "task1_membership"),
        ("attr_is_judged", "task1_membership"),
        ("found_by_judged_list", "task1_membership"),
        ("attr_share_exact", "label_prior"),
        ("xfit_frac_exact", "label_prior"),
        ("cos_minilm_l12_zscore", "query_group_stats"),
        ("zs_msmarco_minus_query_max", "query_group_stats"),
        ("rank_pct", "query_group_stats"),
        ("rank_input_order", "row_order"),
    ],
)
def test_a_ban_beats_a_matching_allowlist_pattern(monkeypatch, name, key):
    """With the open tags back, the bans alone still stop the leak."""
    assert leakage.allowlist_entry(name) is None  # the closed allowlist rejects it first
    monkeypatch.setattr(leakage, "FEATURE_ALLOWLIST", OPEN_TAGS)
    assert leakage.allowlist_entry(name) is not None
    with pytest.raises(LeakageError, match=key):
        check_feature_columns([name])


def allowlisted_names() -> list[str]:
    """Every name the closed allowlist admits, with fields limited to one field or "all"."""
    fields = ["title", "brand", "color", "bullets", "description", "all"]
    retrievers = sorted(leakage.RETRIEVERS)
    names = [f"{f}_{x}{t}" for f in ("bm25", "bm25f", "tfidf", "ql") for x in fields
             for t in ("", "_tuned", "_untuned")]
    names += [f"match_{s}_{x}" for s in ("coverage", "overlap", "jaccard", "exact", "phrase",
                                         "prefix", "bigram") for x in fields]
    names += [f"len_{x}_{u}" for x in ["query", *fields] for u in ("chars", "tokens", "words")]
    names += [f"missing_{x}" for x in fields] + [f"neg_term_in_{x}" for x in fields]
    names += [f"attr_{a}_{r}" for a in ("brand", "color", "size", "unit", "number", "pack")
              for r in ("match", "conflict")]
    names += [f"query_has_{f}" for f in ("negation", "number", "unit")]
    names += [f"cos_{m}" for m in leakage.ZERO_SHOT_BIENCODERS]
    names += [f"zs_{m}" for m in leakage.ZERO_SHOT_CROSS_ENCODERS]
    names += [f"{p}_{r}" for p in ("rank", "found_by") for r in retrievers]
    names += [f"rrf_{a}_{b}" for a in retrievers for b in retrievers]
    names += ["fused_score", "fused_rank"]
    names += [f"xfit_{m}{o}" for m in leakage.CROSS_FITTED_MODELS
              for o in ["", *(f"_{x}" for x in leakage.CROSS_FITTED_OUTPUTS)]]
    return names


def test_every_allowlisted_name_is_allowed_and_hits_no_ban():
    names = allowlisted_names()
    assert len(names) > 150
    assert check_feature_columns(names) == names


@pytest.mark.parametrize(
    "name",
    ["cos_minilm_l12_v2", "zs_msmarco_minilm_l6_x", "attr_brand_exact", "rank_bm25_dense",
     "found_by_bm25s", "xfit_student", "xfit_teacher_rank", "query_has_unit_price", "neg_title"],
)
def test_the_allowlist_is_closed(name):
    """A registered prefix no longer admits an arbitrary suffix: the tags are closed."""
    assert banned_reasons(name) == {}
    with pytest.raises(LeakageError, match="not on FEATURE_ALLOWLIST"):
        check_feature_columns([name])


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("smallVersion", "task1_membership"),
        ("__index_level_0__", "row_order"),
        ("Unnamed: 0", "row_order"),
        ("QueryID", "identifier"),
        ("Row-Index", "row_order"),
        ("N_CANDIDATES", "candidates_per_query"),
        ("isTest", "split_membership"),
    ],
)
def test_spelling_variants_hit_the_same_ban(name, key):
    assert key in banned_reasons(name)


@pytest.mark.parametrize(
    ("column", "key"),
    [
        ("query_id", "identifier"),
        ("query", "identifier"),
        ("query_norm", "identifier"),
        ("product_id", "identifier"),
        ("esci_label", "label_prior"),
        ("source", "source_tag"),
        ("role", "split_membership"),
        ("split", "split_membership"),
        ("small_version", "task1_membership"),
        ("large_version", "task1_membership"),
        ("example_id", "row_order"),
    ],
)
def test_raw_esci_columns_are_banned_as_features(column, key):
    assert key in banned_reasons(column)


def test_one_string_is_one_name():
    with pytest.raises(LeakageError, match="'rank'"):
        check_feature_columns("rank")


# ----------------------------------------------------------------------- perturbation test


def test_toy_bm25_passes_bit_identical():
    report = perturbation_check(toy_bm25, candidates(), catalog(), "lexical")
    assert report.passed
    assert [r.name for r in report.results] == list(leakage.PERTURBATIONS)
    assert all(r.changed == 0 and r.max_abs_diff == 0.0 for r in report.results)
    assert report.hidden_columns == ["source"]
    assert report.metric_check == "rankings (no qrels given)"
    # The toy data is built to have ties, so the checks cover them.
    assert (within_query_gaps(candidates(), toy_bm25(candidates(), catalog())) == 0).sum() >= 3


def test_a_row_position_tiebreak_fails():
    with pytest.raises(LeakageError) as caught:
        perturbation_check(row_tiebreak, candidates(), catalog(), "lexical")
    report = caught.value.report
    failed = {r.name for r in report.results if not r.passed}
    assert failed == {"candidate_order", "candidate_reverse", "candidate_subset"}
    order = next(r for r in report.results if r.name == "candidate_order")
    assert order.max_abs_diff < 1e-7  # tiny scores, but the tied candidates swap places
    assert order.reordered_queries >= 1
    assert "reads row order" in order.hint


@pytest.mark.parametrize("seed", range(20))
def test_a_position_leak_is_caught_on_a_tiny_frame_for_every_seed(seed):
    tiny = candidates().head(3)
    with pytest.raises(LeakageError, match="candidate_order"):
        perturbation_check(row_tiebreak, tiny, catalog(), "lexical", seed=seed,
                           perturbations=("candidate_order",))


def test_a_list_size_leak_survives_shuffles_but_not_the_subset():
    with pytest.raises(LeakageError) as caught:
        perturbation_check(list_size_leak, candidates(), catalog(), "lexical")
    failed = {r.name for r in caught.value.report.results if not r.passed}
    assert failed == {"candidate_subset"}


def test_a_catalog_position_leak_fails_only_the_catalog_shuffle():
    with pytest.raises(LeakageError) as caught:
        perturbation_check(catalog_position_leak, candidates(), catalog(), "lexical")
    failed = {r.name for r in caught.value.report.results if not r.passed}
    assert failed == {"catalog_order"}


def test_a_nondeterministic_scorer_fails_the_identity_control():
    rng = np.random.default_rng(0)

    def jittery(cands, products):
        return toy_bm25(cands, products) + 1e-12 * rng.random(cands.height)

    with pytest.raises(LeakageError, match="not deterministic") as caught:
        perturbation_check(jittery, candidates(), catalog(), "ltr")
    identity = caught.value.report.results[0]
    assert identity.name == "identity" and not identity.passed
    assert any("nondeterminism" in note for note in caught.value.report.notes)


def test_a_neural_scorer_with_float_noise_passes_within_tolerance():
    cands = candidates(drop=("p05",))  # no duplicate content: a real model ties duplicates exactly
    assert within_query_gaps(cands, toy_neural(cands, catalog())).min() > 1e-3  # no near-ties
    report = perturbation_check(toy_neural, cands, catalog(), "neural")
    assert report.passed
    order = next(r for r in report.results if r.name == "candidate_order")
    assert order.changed > 0 and 0 < order.max_abs_diff <= 1e-5  # the tolerance was exercised


def test_the_same_noise_fails_a_lexical_scorer():
    with pytest.raises(LeakageError, match="bit-identical"):
        perturbation_check(toy_neural, candidates(drop=("p05",)), catalog(), "lexical")


def test_noise_above_the_tolerance_fails_a_neural_scorer():
    def noisy(cands, products):
        return toy_neural(cands, products, noise=1e-4)

    with pytest.raises(LeakageError, match="moved more than 1e-05"):
        perturbation_check(noisy, candidates(drop=("p05",)), catalog(), "neural")


def near_tie_frame(n_queries: int = 30) -> pl.DataFrame:
    """Four candidates per query in two near-tied pairs: scores j // 2, plus 1e-8 for odd j."""
    rows = [
        {"query_id": q, "query": f"query {q}", "product_id": f"p{q}_{j}"}
        for q in range(n_queries)
        for j in range(4)
    ]
    return pl.DataFrame(rows)


def near_tie_base(cands: pl.DataFrame) -> np.ndarray:
    j = cands["product_id"].str.split("_").list.get(1).cast(pl.Int64).to_numpy()
    return (j // 2) + 1e-8 * (j % 2)


def row_position_noise(cands, products):
    """Up to 5e-6 of noise that grows with the row's position: under the tolerance, but it decides
    every 1e-8 near-tie by which row comes first."""
    return near_tie_base(cands) + 5e-6 * np.arange(cands.height) / cands.height


def list_size_noise(cands, products):
    """Up to 1e-6 of noise that depends on how many candidates share the batch, like padding."""
    n_q = cands.select(pl.len().over("query_id"))["len"].to_numpy()
    weight = np.array([1 + zlib.crc32(p.encode()) % 1000 / 1000 for p in cands["product_id"]])
    return near_tie_base(cands) + 1e-6 * np.sin(n_q * weight)


def test_order_noise_that_flips_a_near_tie_fails_with_a_near_tie_message():
    with pytest.raises(LeakageError, match="near-tie") as caught:
        perturbation_check(row_position_noise, near_tie_frame(), None, "neural",
                           perturbations=("candidate_order",))
    result = caught.value.report.results[0]
    assert result.max_abs_diff <= 1e-5 and result.reordered_queries > 0
    assert "canonicalize" in result.hint


def test_subset_noise_that_flips_a_near_tie_is_reported_not_failed():
    report = perturbation_check(list_size_noise, near_tie_frame(), None, "neural",
                                perturbations=("candidate_order", "candidate_subset"))
    order, subset = report.results
    assert report.passed and order.changed == 0
    assert subset.reordered_queries > 0 and subset.max_abs_diff <= 1e-5
    assert any("near-tie" in note for note in subset.notes)


def test_labels_are_refused_and_banned_columns_are_hidden():
    labelled = candidates().join(qrels(), on=["query_id", "product_id"])
    with pytest.raises(LeakageError, match="esci_label"):
        perturbation_check(toy_bm25, labelled, catalog(), "lexical")

    def reads_source(cands, products):
        return toy_bm25(cands, products) + (cands["source"] == "negations").to_numpy()

    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        perturbation_check(reads_source, candidates(), catalog(), "lexical")


def test_score_contract_violations_are_errors_not_passes():
    def one_too_many(cands, products):
        return np.zeros(cands.height + 1)

    def nan_scores(cands, products):
        return np.full(cands.height, np.nan)

    with pytest.raises(ValueError, match="one per row"):
        perturbation_check(one_too_many, candidates(), catalog(), "lexical")
    with pytest.raises(ValueError, match="NaN"):
        perturbation_check(nan_scores, candidates(), catalog(), "lexical")
    with pytest.raises(ValueError, match="kind"):
        perturbation_check(toy_bm25, candidates(), catalog(), "dense")


def test_the_catalog_shuffle_is_skipped_without_a_catalog():
    def no_catalog(cands, products):
        return np.array([len(q) for q in cands["query"]], dtype=float)

    report = perturbation_check(no_catalog, candidates(), None, "lexical")
    assert "catalog_order" not in {r.name for r in report.results}
    assert any("catalog_order skipped" in note for note in report.notes)


# ------------------------------------------------------ what a scorer may read: default-deny


@pytest.mark.parametrize(
    "column", ["bm25_title", "score", "query_has_40_candidates", "is_exact", "attr_judged_count"]
)
def test_a_candidate_column_beyond_ids_and_text_is_refused(column):
    """A precomputed column rides through every perturbation unchanged, whatever its name."""
    frame = candidates().with_columns(pl.lit(1.0).alias(column))
    with pytest.raises(LeakageError, match=column):
        perturbation_check(toy_bm25, frame, catalog(), "lexical")


def test_catalog_columns_beyond_text_are_refused_and_text_columns_pass():
    with pytest.raises(LeakageError, match="judged_count"):
        perturbation_check(
            toy_bm25, candidates(), catalog().with_columns(judged_count=pl.lit(1)), "lexical"
        )
    # Cleaned field names (text.product_frame) pass in the catalog and in the candidates.
    titled = candidates().join(catalog().rename({"product_title": "title"}), on="product_id")

    def title_length(c, p):
        return np.array([len(t) for t in c["title"]], dtype=float)

    report = perturbation_check(title_length, titled, catalog(), "lexical")
    assert report.passed and report.hidden_columns == ["source"]


def test_dataset_columns_are_hidden_not_refused():
    frame = candidates().with_columns(role=pl.lit("dev"), split=pl.lit("train"))
    products = catalog().with_columns(product_locale=pl.lit("us"))
    report = perturbation_check(toy_bm25, frame, products, "lexical")
    assert report.hidden_columns == ["source", "role", "split", "product_locale"]


# --------------------------------------------------------- a fresh scorer for every run


class MemoMaxScorer:
    """BM25 over the query's maximum, the maximum cached per query text at first sight."""

    def __init__(self):
        self.top: dict[str, float] = {}

    def __call__(self, cands, products):
        s = toy_bm25(cands, products)
        top = pl.DataFrame({"q": cands["query"], "s": s}).select(pl.col("s").max().over("q"))
        top = np.array([self.top.setdefault(q, t) for q, t in zip(cands["query"], top["s"])])
        return np.divide(s, top, out=np.zeros_like(s), where=top > 0)


def test_a_per_query_cache_cannot_hide_a_list_statistic():
    """Every run gets a fresh deep copy, so the cache can't carry the full list into the subset."""
    memo = MemoMaxScorer()
    with pytest.raises(LeakageError) as caught:
        perturbation_check(memo, candidates(), catalog(), "lexical")
    assert {r.name for r in caught.value.report.results if not r.passed} == {"candidate_subset"}
    assert memo.top == {}  # the caller's object is never called, only copies of it
    with pytest.raises(LeakageError, match="candidate_subset"):
        perturbation_check(None, candidates(), catalog(), "lexical", make_score_fn=MemoMaxScorer)


def test_make_score_fn_builds_a_scorer_for_every_run():
    built = []

    def make():
        built.append(1)
        return toy_bm25

    report = perturbation_check(None, candidates(), catalog(), "lexical", make_score_fn=make)
    # One scorer per run: the base, one per perturbation, and a second subset draw.
    assert report.passed and len(built) == 2 + len(report.results)
    assert report.scorer == "make_score_fn() for every run"


class Uncopyable:
    """A scorer holding something deepcopy can't copy, like an ONNX Runtime session."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot pickle 'InferenceSession' object")

    def __call__(self, cands, products):
        return toy_bm25(cands, products)


def test_a_scorer_that_cannot_be_copied_must_come_from_a_factory():
    with pytest.raises(TypeError, match="make_score_fn"):
        perturbation_check(Uncopyable(), candidates(), catalog(), "lexical")
    assert perturbation_check(None, candidates(), catalog(), "lexical", make_score_fn=Uncopyable)
    with pytest.raises(TypeError, match="exactly one"):
        perturbation_check(toy_bm25, candidates(), catalog(), "lexical", make_score_fn=Uncopyable)
    with pytest.raises(TypeError, match="make_score_fn"):  # a class is a factory, not a scorer
        perturbation_check(Uncopyable, candidates(), catalog(), "lexical")


# ------------------------------------------------------ ids, and the renamed catalog


def failed_names(score_fn, frame, products, kind="lexical", **kwargs) -> set[str]:
    try:
        perturbation_check(score_fn, frame, products, kind, **kwargs)
    except LeakageError as caught:
        return {r.name for r in caught.report.results if not r.passed}
    return set()


def test_a_query_id_threshold_fails_id_relabel():
    """On ESCI low query ids are mostly negation queries: an id switch reads the source tag."""

    def negation_switch(c, p):
        return toy_bm25(c, p) + (c["query_id"].to_numpy() < 103)

    assert failed_names(negation_switch, candidates(), catalog()) == {"id_relabel"}


def test_reading_product_ids_fails_the_renamed_catalog_and_id_relabel():
    def id_tiebreak(c, p):  # deterministic, order-free, and still a function of the id
        return toy_bm25(c, p) + 1e-9 * np.array([zlib.crc32(x.encode()) % 997 for x in
                                                  c["product_id"]])

    assert failed_names(id_tiebreak, candidates(), catalog()) == {"catalog_order", "id_relabel"}


def test_a_table_keyed_by_the_ids_fails_instead_of_raising():
    oracle_table = {(q, p): GAIN[y] for q, p, y in qrels().iter_rows()}

    def label_oracle(c, p):
        return np.array([oracle_table[(q, x)] for q, x in zip(c["query_id"], c["product_id"])])

    with pytest.raises(LeakageError) as caught:
        perturbation_check(label_oracle, candidates(), catalog(), "lexical")
    failed = {r.name: r for r in caught.value.report.results if not r.passed}
    assert set(failed) == {"catalog_order", "id_relabel"}
    assert "KeyError" in failed["catalog_order"].problems[0]
    assert math.isnan(failed["catalog_order"].max_abs_diff)


def test_the_renamed_catalog_keeps_product_id_order():
    cands, prods = leakage._renamed(candidates(), catalog())
    assert cands["product_id"].to_list() == [f"~{p}" for p in candidates()["product_id"]]
    assert prods["product_id"].sort().to_list() == [f"~{p}" for p in sorted(TITLES)]
    ints = pl.DataFrame({"product_id": [5, 1, 3]})
    renamed, _ = leakage._renamed(ints, ints)
    assert renamed["product_id"].to_list() == [10, 6, 8]  # shifted past the range, order kept


# ----------------------------------------------------------- reversal and the subset spread


def test_reversal_flips_a_single_tied_pair():
    """A random cycle flips a given pair only about half the time; reversal always does."""
    frame = pl.DataFrame({
        "query_id": [1] * 4 + [2] * 4, "query": ["a"] * 4 + ["b"] * 4,
        "product_id": [f"p{i}" for i in range(8)],
        "title": ["x", "y", "x", "z", "u", "v", "w", "t"],  # p0 and p2 tie exactly
    })

    def tie_by_position(c, p):
        content = np.array([zlib.crc32(f"{q}|{t}".encode()) / 2**32
                            for q, t in zip(c["query"], c["title"])])
        position = c.select(pl.int_range(pl.len()).over("query_id")).to_series().to_numpy()
        return content + 1e-12 * position

    assert failed_names(tie_by_position, frame, None, "neural",
                        perturbations=("candidate_reverse",)) == {"candidate_reverse"}


@pytest.mark.parametrize("seed", range(5))
def test_a_threshold_on_list_size_is_caught_on_16_and_40_lists(seed):
    """Halving keeps n >= 20 true for 40-lists and false for 16-lists; the spread crosses it."""
    frame = pl.DataFrame([
        {"query_id": q, "query": f"q{q}", "product_id": f"p{q}_{j}", "title": f"t{q}_{j}"}
        for q, size in enumerate([16] * 8 + [40] * 4) for j in range(size)
    ])

    def long_list_bonus(c, p):
        content = np.array([zlib.crc32(t.encode()) / 2**32 for t in c["title"]])
        return content + (c.select(pl.len().over("query_id")).to_series().to_numpy() >= 20)

    assert failed_names(long_list_bonus, frame, None, seed=seed) == {"candidate_subset"}


# ------------------------------------------------- a check that compares nothing is an error


def test_naming_no_perturbation_or_one_that_cannot_run_is_an_error():
    with pytest.raises(ValueError, match="no perturbation"):
        perturbation_check(toy_bm25, candidates(), catalog(), "lexical", perturbations=())
    with pytest.raises(ValueError, match="unknown"):
        perturbation_check(toy_bm25, candidates(), catalog(), "lexical", perturbations=["mix"])
    with pytest.raises(ValueError, match="catalog_order was requested"):
        perturbation_check(toy_bm25, candidates(), None, "lexical",
                           perturbations=("catalog_order",))
    with pytest.raises(ValueError, match="new_process was requested"):
        perturbation_check(toy_bm25, candidates(), catalog(), "lexical",
                           perturbations=("new_process",))
    singletons = candidates().unique("query_id", keep="first", maintain_order=True)
    with pytest.raises(ValueError, match="candidate_subset was requested"):
        perturbation_check(toy_bm25, singletons, catalog(), "lexical",
                           perturbations=("candidate_subset",))
    with pytest.raises(ValueError, match="repeat"):
        perturbation_check(toy_bm25, pl.concat([candidates(), candidates().head(1)]), catalog(),
                           "lexical")


def test_a_scorer_that_raises_on_a_perturbed_input_fails_that_perturbation():
    def needs_three(c, p):  # a listwise model that refuses short lists
        if c.select(pl.len().over("query_id")).to_series().min() < 3:
            raise RuntimeError("list too short")
        return toy_bm25(c, p)

    with pytest.raises(LeakageError) as caught:
        perturbation_check(needs_three, candidates(), catalog(), "lexical")
    failed = [r for r in caught.value.report.results if not r.passed]
    assert [r.name for r in failed] == ["candidate_subset"]
    assert "RuntimeError" in failed[0].problems[0] and "nan" in caught.value.report.summary()


# --------------------------------------------------------- the neural bound under the subset


def scaled_cosine(scale: float, drift: float):
    """Per-row cosine times `scale`, plus `drift` that follows the list size, like padding."""

    def score(cands, products):
        n_q = cands.select(pl.len().over("query_id")).to_series().to_numpy()
        return scale * toy_neural(cands, products, noise=0.0, batch=1) + drift * np.sin(n_q)

    return score


def test_the_neural_subset_bound_scales_with_the_largest_score():
    """Logits near 50 drift more in fp32 than cosines near 1, and the subset bound follows."""
    cands = candidates(drop=("p05",))
    big = scaled_cosine(50.0, 1e-4)
    report = perturbation_check(big, cands, catalog(), "neural")
    subset = next(r for r in report.results if r.name == "candidate_subset")
    assert subset.tolerance == pytest.approx(1e-5 * np.abs(big(cands, catalog())).max())
    assert 1e-5 < subset.max_abs_diff <= subset.tolerance
    for r in report.results:
        assert r.tolerance == (subset.tolerance if r.name in leakage.NEURAL_RECOMPUTED else 1e-5)
    with pytest.raises(LeakageError, match="moved more than 1e-05"):
        perturbation_check(scaled_cosine(1.0, 1e-4), cands, catalog(), "neural")


def batch_position_noise(cands, products):
    """Exact ties (same title) plus 1e-9 x the row's place in its batch sorted by product_id:
    rounding that depends on where a row sits in a batch, as one row of the real cross-encoder
    did under id_relabel (docs/study/leakage.md, 4.4)."""
    framed = cands.with_row_index("i").sort("query_id", "product_id")
    place = framed.select(pl.int_range(pl.len()).over("query_id")).to_series().to_numpy()
    noise = np.empty(cands.height)
    noise[framed["i"].to_numpy()] = 1e-9 * place
    return np.array([zlib.crc32(t.encode()) / 2**32 for t in cands["title"]]) + noise


def test_order_inside_a_batch_is_reported_not_failed_for_a_neural_id_relabel():
    """Batches sorted by product_id put their rows in another order once the ids are permuted,
    so exact ties may split: a report for neural, a failure for lexical."""
    report = perturbation_check(batch_position_noise, tied_frame(), None, "neural")
    relabel = next(r for r in report.results if r.name == "id_relabel")
    assert relabel.passed and relabel.reordered_queries > 0 and relabel.notes
    assert failed_names(batch_position_noise, tied_frame(), None) == {
        "candidate_subset", "id_relabel"}


# ------------------------------------------------------------------- a rerun in new processes

TOY_BM25_MODULE = '''"""toy_bm25 as an importable module, for the new_process check."""
import math
from collections import Counter


def score(cands, products, k1=1.2, b=0.75):
    docs = {p: t.split() for p, t in zip(products["product_id"], products["product_title"])}
    df = Counter(term for terms in docs.values() for term in set(terms))
    avgdl = sum(len(terms) for terms in docs.values()) / len(docs)
    out = []
    for query, pid in zip(cands["query"], cands["product_id"]):
        tf = Counter(docs[pid])
        norm = k1 * (1 - b + b * len(docs[pid]) / avgdl)
        total = 0.0
        for term in query.split():  # query order: no set iteration
            if term in tf:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                total += idf * tf[term] * (k1 + 1) / (tf[term] + norm)
        out.append(total)
    return out
'''


def test_an_importable_scorer_also_reruns_in_new_processes(tmp_path):
    module = tmp_path / "toy_bm25_module.py"
    module.write_text(TOY_BM25_MODULE, encoding="utf-8")
    report = perturbation_check(f"{module}:score", candidates(), catalog(), "lexical")
    assert [r.name for r in report.results] == [*leakage.PERTURBATIONS, "new_process"]
    assert report.passed and report.results[-1].changed == 0
    assert report.scorer.startswith(str(module))
    with pytest.raises(ValueError, match="import spec"):
        perturbation_check("toy_bm25", candidates(), catalog(), "lexical")


# ------------------------------------------------- metrics through a stub evaluate_frame

GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}


def tie_aware_top_gain(run: pl.DataFrame, judged: pl.DataFrame) -> pl.DataFrame:
    """Expected gain at rank 1 with ties broken uniformly: the mean gain of the top tie group."""
    joined = run.join(judged, on=["query_id", "product_id"], how="left").with_columns(
        gain=pl.col("esci_label").replace_strict(GAIN, default=0.0)
    )
    top = joined.filter(pl.col("score") == pl.col("score").max().over("query_id"))
    return top.group_by("query_id").agg(top_gain=pl.col("gain").mean())


def first_row_top_gain(run: pl.DataFrame, judged: pl.DataFrame) -> pl.DataFrame:
    """The same metric with ties broken by row order, as a stable sort would."""
    joined = run.join(judged, on=["query_id", "product_id"], how="left", maintain_order="left")
    joined = joined.with_columns(gain=pl.col("esci_label").replace_strict(GAIN, default=0.0))
    top = joined.filter(pl.col("score") == pl.col("score").max().over("query_id"))
    return top.group_by("query_id", maintain_order=True).agg(top_gain=pl.col("gain").first())


def test_metrics_go_through_evaluate_frame_when_it_exists(monkeypatch):
    from esci_search import evaluator

    monkeypatch.setattr(evaluator, "evaluate_frame", tie_aware_top_gain, raising=False)
    report = perturbation_check(toy_bm25, candidates(), catalog(), "lexical", qrels=qrels())
    assert report.metric_check == "evaluator.evaluate_frame"
    assert all(r.max_metric_diff == 0.0 for r in report.results)


def tied_frame(n_queries: int = 20) -> pl.DataFrame:
    """Three products per query; the first two have the same title, so they tie exactly."""
    rows = [
        {"query_id": q, "query": f"query {q}", "product_id": f"p{q}_{j}",
         "title": "top title" if j < 2 else "other title"}
        for q in range(n_queries)
        for j in range(3)
    ]
    return pl.DataFrame(rows)


def tied_qrels(frame: pl.DataFrame) -> pl.DataFrame:
    label = pl.col("product_id").str.slice(-1).replace_strict({"0": "E", "1": "I", "2": "S"})
    return frame.select("query_id", "product_id", esci_label=label)


def exact_and_irrelevant_tie(cands, products):
    """In every query an Exact and an Irrelevant share the top score exactly (same title)."""
    return (cands["title"] == "top title").cast(pl.Float64).to_numpy()


def test_an_evaluator_that_breaks_ties_by_row_order_is_caught(monkeypatch):
    from esci_search import evaluator

    frame, judged = tied_frame(), tied_qrels(tied_frame())
    monkeypatch.setattr(evaluator, "evaluate_frame", tie_aware_top_gain, raising=False)
    perturbation_check(exact_and_irrelevant_tie, frame, None, "lexical", qrels=judged)

    monkeypatch.setattr(evaluator, "evaluate_frame", first_row_top_gain, raising=False)
    with pytest.raises(LeakageError, match="per-query metrics moved") as caught:
        perturbation_check(exact_and_irrelevant_tie, frame, None, "lexical", qrels=judged)
    order = next(r for r in caught.value.report.results if r.name == "candidate_order")
    assert order.changed == 0 and order.max_metric_diff == 1.0  # scores held, the metric moved


def test_rankings_stand_in_while_evaluate_frame_is_unwritten(monkeypatch):
    from esci_search import evaluator

    def unwritten(run, judged):
        raise NotImplementedError("hand-write me")

    monkeypatch.setattr(evaluator, "evaluate_frame", unwritten, raising=False)
    report = perturbation_check(toy_bm25, candidates(), catalog(), "lexical", qrels=qrels())
    assert report.metric_check == "rankings (evaluator.evaluate_frame is not implemented yet)"
    assert all(r.max_metric_diff is None for r in report.results)

    monkeypatch.delattr(evaluator, "evaluate_frame", raising=False)
    report = perturbation_check(toy_bm25, candidates(), catalog(), "lexical", qrels=qrels())
    assert report.metric_check == "rankings (evaluator.evaluate_frame does not exist yet)"


def test_qrels_must_judge_every_candidate_row(monkeypatch):
    """qrels from another split used to make every metric frame empty while the report still
    said the metrics went through evaluate_frame."""
    from esci_search import evaluator

    monkeypatch.setattr(evaluator, "evaluate_frame", tie_aware_top_gain, raising=False)
    other_split = qrels().with_columns(pl.col("query_id") + 1000)
    with pytest.raises(ValueError, match="21 of the 21 candidate rows unjudged"):
        perturbation_check(toy_bm25, candidates(), catalog(), "lexical", qrels=other_split)
    partial = qrels().filter(pl.col("query_id") != 101)
    with pytest.raises(ValueError, match="5 of the 21"):
        perturbation_check(toy_bm25, candidates(), catalog(), "lexical", qrels=partial)
    report = perturbation_check(toy_bm25, candidates(), catalog(), "lexical", qrels=qrels())
    assert report.metric_queries == 5 and "evaluator.evaluate_frame on 5 queries" in report.summary()


def test_the_report_summarizes_and_serializes():
    report = perturbation_check(toy_bm25, candidates(), catalog(), "lexical")
    text = report.summary()
    assert text.startswith("perturbation check passed: kind=lexical (bit-identical)")
    assert "candidate_subset" in text and "id_relabel" in text
    assert report.as_dict()["passed"] is True
    assert report.metric_queries is None and report.scorer.startswith("a fresh deep copy")
    assert any(note.startswith("new_process skipped") for note in report.notes)
    json.dumps(report.as_dict())


# --------------------------------------------------------------------------- cross-fitting

QUERY_POOL = [f"query {i}" for i in range(400)] + ["gluten-free bread", "wireless mouse"]


def test_cross_fitted_folds_pass():
    folds = {k: [q for q in QUERY_POOL if runs.fold_of(q) == k] for k in (0, 1)}
    assert min(len(f) for f in folds.values()) > 150
    # The fold-0 model trains on fold 0 and scores fold 1, and the other way round.
    assert assert_cross_fitted(folds[1], folds[0]) == {
        "scored": len(folds[1]), "trained": len(folds[0]), "shared": 0
    }
    assert assert_cross_fitted(folds[0], folds[1])["shared"] == 0


def test_a_model_scoring_a_query_it_trained_on_fails_after_normalization():
    with pytest.raises(LeakageError, match="gluten-free bread"):
        assert_cross_fitted(["Gluten-FREE   Bread", "usb c cable"], ["gluten-free bread"])
    with pytest.raises(LeakageError, match="wireless mouse"):
        assert_cross_fitted(["ｗｉｒｅｌｅｓｓ mouse"], ["wireless mouse"])  # full-width folds


def test_frames_and_series_are_accepted():
    scored = pl.DataFrame({"query_norm": ["a b", "a b", "c d"]})
    trained = pl.Series(["e f"])
    assert assert_cross_fitted(scored, trained) == {"scored": 2, "trained": 1, "shared": 0}


def test_a_coarser_key_catches_reordered_words():
    def bag(q: str) -> str:
        return " ".join(sorted(q.lower().split()))

    assert_no_query_overlap(["iphone 12 case"], ["case iphone 12"])  # exact strings differ
    with pytest.raises(LeakageError):
        assert_no_query_overlap(["iphone 12 case"], ["case iphone 12"], normalize=bag)


def test_query_input_mistakes_are_errors():
    with pytest.raises(TypeError):
        assert_cross_fitted("gluten free bread", ["x"])
    with pytest.raises(ValueError, match="null"):
        assert_cross_fitted(["a", None], ["b"])


def test_a_coarser_key_composes_with_the_default_normalization():
    def bag(q: str) -> str:  # forgets to lowercase: normalize_query runs first anyway
        return " ".join(sorted(q.split()))

    with pytest.raises(LeakageError, match="'12 case iphone'"):
        assert_no_query_overlap(["Case  iPhone 12"], ["iphone 12 case"], normalize=bag)


def test_an_empty_key_matches_nothing():
    from esci_search import audit

    assert assert_no_query_overlap(["!!!"], ["???"], normalize=audit.token_set)["shared"] == 0


def test_calibration_queries_must_all_be_train_queries():
    train = ["usb c cable 6 ft", "gluten free bread"]
    frame = pl.DataFrame({"query": ["USB C  cable 6 ft"]})
    assert leakage.assert_train_only(frame, train_queries=train) == {
        "queries": 1, "train": 2, "outside_train": 0
    }
    with pytest.raises(LeakageError, match="1 of 2 distinct normalized queries are not train"):
        leakage.assert_train_only(["gluten free bread", "energy bar without nuts"],
                                  what="int8 calibration", train_queries=train)


# -------------------------------------------------------------------------- audit wrappers


def test_audit_wrappers_pass_through(monkeypatch):
    from esci_search import audit

    def overlap(train_dev_norm, test_norm):
        return {"shared_queries": len(set(train_dev_norm) & set(test_norm))}

    def clusters(products, pairs):
        return ("cluster map", products, pairs), {"summary": {}}

    monkeypatch.setattr(audit, "query_overlap", overlap)
    monkeypatch.setattr(audit, "content_duplicate_clusters", clusters)
    assert leakage.query_overlap(["a", "b"], ["b"]) == {"shared_queries": 1}
    assert leakage.duplicate_clusters("P", "Q") == (("cluster map", "P", "Q"), {"summary": {}})


def test_leakage_imports_without_importing_audit():
    code = "import sys, esci_search.leakage; print('esci_search.audit' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


# ------------------------------------------------------------------------------ data tests

PREPARED = config.prepared_dir()
have_prepared = all(
    (PREPARED / name).exists()
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet")
)
needs_prepared = pytest.mark.skipif(not have_prepared, reason="needs `uv run esci data prepare`")


@pytest.mark.data
@needs_prepared
def test_no_prepared_column_is_usable_as_a_feature():
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet"):
        for column in pl.read_parquet_schema(PREPARED / name):
            with pytest.raises(LeakageError):
                check_feature_columns([column])


TOKEN = r"[a-z0-9]+"


def catalog_bm25(cands: pl.DataFrame, products: pl.DataFrame, k1=1.2, b=0.75) -> np.ndarray:
    """Title BM25 with Lucene IDF from the catalog it is given (a reference scorer for this test,
    not the L1 system). Catalog counts are integers; each pair adds its terms in query order."""
    terms = pl.col("product_title").fill_null("").str.to_lowercase().str.extract_all(TOKEN)
    titles = products.select("product_id", terms=terms)
    n_docs = titles.height
    avgdl = int(titles["terms"].list.len().sum()) / n_docs
    vocab = cands["query"].str.to_lowercase().str.extract_all(TOKEN).explode().drop_nulls().unique()
    df = dict(
        titles.select(pl.col("terms").list.unique())
        .explode("terms")
        .filter(pl.col("terms").is_in(vocab.implode()))
        .group_by("terms")
        .len()
        .iter_rows()
    )
    wanted = titles.filter(pl.col("product_id").is_in(cands["product_id"].unique().implode()))
    doc_terms = dict(zip(wanted["product_id"], wanted["terms"].to_list()))
    scores = np.empty(cands.height)
    queries = cands["query"].str.to_lowercase().to_list()
    for i, (query, pid) in enumerate(zip(queries, cands["product_id"])):
        terms = doc_terms.get(pid) or []
        tf = Counter(terms)
        length_norm = k1 * (1 - b + b * len(terms) / avgdl)
        score = 0.0
        for term in re.findall(TOKEN, query):
            if term in tf:
                idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * (k1 + 1) / (tf[term] + length_norm)
        scores[i] = score
    return scores


@pytest.mark.data
@needs_prepared
def test_title_bm25_on_dev_is_bit_identical_and_a_row_tiebreak_is_not():
    dev = runs.candidates("dev")
    rng = np.random.default_rng(0)
    sample = rng.choice(dev["query_id"].unique().sort().to_numpy(), 500, replace=False)
    cands = dev.filter(pl.col("query_id").is_in(sample.tolist()))
    products = pl.read_parquet(
        PREPARED / "us_products.parquet", columns=["product_id", "product_title"]
    )
    judged = runs.labels("dev").join(cands, on=["query_id", "product_id"], how="semi")

    # Uses the real evaluator.evaluate_frame when it is written, rankings until then.
    report = perturbation_check(catalog_bm25, cands, products, "lexical", qrels=judged)
    assert report.passed and report.hidden_columns == ["source"]
    if report.metric_check == "evaluator.evaluate_frame":
        assert all(r.max_metric_diff == 0.0 for r in report.results)

    def tiebreak(c, p):
        return catalog_bm25(c, p) + 1e-9 * np.arange(c.height)

    with pytest.raises(LeakageError) as caught:
        perturbation_check(tiebreak, cands, products, "lexical", perturbations=("candidate_order",))
    assert caught.value.report.results[0].reordered_queries > 0


@pytest.mark.data
@needs_prepared
def test_train_folds_and_dev_never_share_a_query():
    train, dev = runs.candidates("train"), runs.candidates("dev")
    strings = train["query_norm"].unique().to_list()
    folds = {k: [q for q in strings if runs.fold_of(q) == k] for k in (0, 1)}
    assert assert_cross_fitted(folds[1], folds[0])["shared"] == 0
    assert assert_no_query_overlap(train, dev, what="train vs dev")["shared"] == 0


@pytest.mark.data
@needs_prepared
def test_calibration_from_dev_or_test_candidates_is_refused():
    """The label-free test candidates are the tempting mistake for int8 calibration."""
    assert leakage.assert_train_only(runs.candidates("train").head(2_000))["outside_train"] == 0
    for split in ("dev", "test"):
        with pytest.raises(LeakageError, match="not train queries"):
            leakage.assert_train_only(runs.candidates(split).head(20), what=f"{split} calibration")


@pytest.mark.data
@needs_prepared
def test_a_query_id_switch_on_real_dev_fails_id_relabel():
    """On dev, query ids below 5,000 are mostly negation queries; reading them must fail."""
    dev = runs.candidates("dev")

    def negation_switch(c, p):
        text = np.array([zlib.crc32(q.encode()) / 2**32 for q in c["query"]])
        return text + (c["query_id"].to_numpy() < 5_000)

    with pytest.raises(LeakageError) as caught:
        perturbation_check(negation_switch, dev, None, "lexical", perturbations=("id_relabel",))
    assert caught.value.report.results[0].reordered_queries == 0  # whole queries move together
    assert caught.value.report.results[0].changed > 1_000
