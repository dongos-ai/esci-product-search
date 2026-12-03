"""Leakage controls: the feature allowlist, the perturbation test and the cross-fitting guards.

Agent-written (2026-10-28). Plan section 2.2, "Leakage controls". Every check raises LeakageError,
so later stages call these from their own tests and a leak fails CI instead of inflating a number.
Offline evaluation is a backtest and these are its look-ahead tests: a model may use what a served
query would have (its text, the catalog), never how the dataset was built (which list a row came
from, its row number, its id, its split, its sampling source, its label).
"""

from __future__ import annotations

import copy
import importlib
import math
import os
import re
import runpy
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from esci_search.data import normalize_query


class LeakageError(AssertionError):
    """A leakage check failed. An AssertionError, so pytest reports a failure, not an error."""

    def __init__(self, message: str, report: PerturbationReport | None = None):
        super().__init__(message)
        self.report = report


# ------------------------------------------------------------------------------ feature names


@dataclass(frozen=True)
class Ban:
    """A banned feature family: a regex, why it leaks, and names it must catch.

    The regex is searched in "_" + normalize_feature_name(name) + "_", so "_row_" matches the
    token "row" anywhere in the name and "^_rank_$" matches only the bare name "rank".
    """

    pattern: str
    reason: str
    examples: tuple[str, ...]


# Token alternations shared by the bans. A label token next to a statistic is a label prior
# ("e_share", "share_exact"), a list token next to a statistic is a list statistic ("query_max").
_STAT = (
    "share|shares|rate|rates|frac|fraction|ratio|prior|priors|count|counts|cnt|mean|avg|average"
    "|pct|percent|prop|proportion|n|num|number|sum|freq|frequency"
)
_LABEL = (
    "e|s|c|i|exact|exacts|substitute|substitutes|complement|complements|irrelevant|irrelevants"
    "|relevant|esci"
)
_GRADE = "gain|gains|grade|grades|relevance"
_LIST = "query|qid|list|group|qgroup|query_group"
_LIST_STAT = "mean|avg|max|min|std|sum|median|pct|zscore|z|rank|top|best"
_POS = "rank|position|pos|index|idx|order|offset"

BANNED_FEATURES: dict[str, Ban] = {
    "task1_membership": Ban(
        r"_(?:small|large)_?version_|_task_?1_|_(?:is|in)_small_|_judged_"
        r"|_(?:is|was|in)_(?:annotated|labeled|labelled)_",
        "Task-1 list membership (small_version), or whether a product was judged at all. A "
        "KDD-era leak: ETS-Lab used the share of a query's products found in the Task-1 list "
        "(about +0.005 on Task 2). It records how the dataset was built; a served query has no "
        "such column.",
        (
            "small_version", "large_version", "in_task1_list", "task1_share", "isSmallVersion",
            "is_judged", "judged_lists",
        ),
    ),
    "row_order": Ban(
        r"_row(?:s|id|idx|num|nr|index|number|pos|position|order)?_"
        rf"|^_(?:{_POS})_$"
        r"|_(?:list|file|frame|table|catalog|candidate|candidates|cand|judged|examples?|input"
        rf"|orig|original|sort|sorted|raw)_(?:{_POS}|number|num|no)_"
        rf"|_(?:product|query)_(?:{_POS})_"
        rf"|_(?:{_POS})_(?:in|of|within)_(?:list|lists|query|qid|group|file|frame|table|catalog"
        r"|candidates|candidate|cands|judged|examples|example|results)_"
        rf"|_(?:{_POS})_(?:orig|original|input|sorted|raw)_"
        r"|_(?:cumcount|cum_count|ngroup|row_in_group)_"
        r"|_index_level_\d+_|_level_0_|_unnamed_\d+_"
        r"|_doc_?(?:id|idx|index|no|num)_|_example_id_",
        "Catalog row order or list position. ETS-Lab found the KDD catalog unshuffled (train, "
        "then private test, then public test); bm25s and FAISS return row positions, not product "
        "ids; pandas writes its index as a column. A served ranking can't depend on where a row "
        "sits in a file.",
        (
            "row_index", "row_idx", "rowid", "catalog_position", "list_position", "position",
            "rank", "candidate_rank", "rank_in_list", "cumcount", "__index_level_0__",
            "Unnamed: 0", "doc_id", "example_id", "orig_rank", "sort_order", "input_position",
        ),
    ),
    "candidates_per_query": Ban(
        r"_(?:n|num|number|count|cnt)_(?:of_)?(?:candidates|cands|cand|products|docs|documents"
        r"|judged|judgments|judgements|results|examples|rows)_"
        r"|_(?:n|num|number|count|cnt)_(?:of_)?items_(?:per|in)_(?:query|qid|list|group)_"
        r"|_(?:query|qid|list|group)_(?:n|num|number|count|cnt)_(?:of_)?items_"
        r"|_(?:candidates|cands|products|items|docs|results|judged|rows|examples)"
        r"_(?:per|in)_(?:query|qid|list|group)_"
        r"|_(?:candidate|candidates|cand|cands|judged|list|result|results|row|rows|example"
        r"|examples|group|query_group|qgroup|candidate_set|cand_set)"
        r"_(?:len|length|size|count|counts|cnt|n|num|number|total)_"
        r"|_(?:product|products)_(?:count|counts|cnt|n|num|total)_"
        r"|_(?:group_?size|list_?size|list_?len|qsize)_"
        r"|_\d+_(?:candidates|candidate|cands|judged|results|docs|products)_"
        r"|_(?:large|long|short|small|big|full|half)_(?:list|lists|group|groups)_"
        r"|^_(?:n|len|size|count|cnt)_$",
        "Candidates per query. A KDD-era leak: most Task-1 lists have 16 or 40 candidates, and "
        "the size tracks how the list was sampled (ETS-Lab's products-per-query feature, about "
        "+0.002). At serving the candidate count is the retriever's K, a constant.",
        (
            "n_candidates", "num_cands", "candidates_per_query", "products_per_query",
            "query_n_products", "list_size", "group_size", "len", "count", "candidate_count",
            "judged_count", "has_40_candidates", "large_list",
        ),
    ),
    "label_prior": Ban(
        r"_(?:esci_)?labels?_|_(?:target|targets|qrel|qrels)_|_priors?_"
        rf"|^_(?:{_GRADE}|relevant|y|y_true|y_label|esci)_$"
        rf"|_(?:{_LIST}|true|label|labels|esci|{_STAT})_(?:{_GRADE})_"
        rf"|_(?:{_GRADE})_(?:{_LIST}|label|labels|per|of|in|by|{_STAT})_"
        rf"|_(?:{_STAT})_(?:of_)?(?:{_LABEL})_|_(?:{_LABEL})_(?:{_STAT})_"
        rf"|_(?:is|has|any|all|was)_(?:{_LABEL})_"
        r"|_(?:target|mean|label)_enc(?:oding|oded)?_|_(?:ndcg|dcg|idcg|mrr)_",
        "The label, or a per-query statistic of labels (a label prior, a target encoding, the "
        "query's Exact share). A KDD-era leak; on test it would read the sealed labels, and a "
        "served query has none.",
        (
            "esci_label", "label", "gain", "label_prior", "query_exact_share", "e_share",
            "i_rate", "n_exact", "target_enc_query", "y", "share_exact", "pct_exact",
            "frac_irrelevant", "is_exact", "mean_gain",
        ),
    ),
    "query_group_stats": Ban(
        r"_(?:qgroup|query_group|group_stats?)_"
        rf"|_(?:{_LIST})_(?:{_LIST_STAT})_"
        rf"|_(?:{_LIST_STAT}|norm|normalized)_(?:in|over|per|by|within|of)_(?:{_LIST})_"
        r"|_(?:zscore|zscores|z_score|z_scores|softmax)_"
        r"|_minus_(?:query_|list_|group_)?(?:max|mean|min|median|top|best|first)_"
        r"|_(?:rank|score|position)_(?:pct|percentile|quantile|frac|fraction|norm|normalized"
        r"|ratio)_"
        r"|_(?:pct|percentile|quantile)_(?:rank|score|position)_",
        "A statistic over the query's candidate list: a list maximum, mean or z-score, a "
        "within-list percentile. ETS-Lab used query-group statistics (about +0.008). In "
        "Protocol A the list is Amazon's judged list, so its size and make-up encode how it was "
        "sampled; at serving the list is our own retriever's top K.",
        (
            "query_group_mean", "qgroup_max_bm25", "group_stat_cos", "list_mean_bm25",
            "bm25_zscore_in_query", "query_max_bm25", "minus_query_max", "rank_pct",
        ),
    ),
    "split_membership": Ban(
        r"_(?:split|splits|role|fold|folds|holdout|partition)_"
        r"|_(?:is|in|from)_(?:train|training|dev|valid|validation|val|test|testing|eval|holdout"
        r"|public|private)_"
        r"|_(?:train|training|dev|valid|val|test|eval|holdout)"
        r"_(?:flag|member|membership|set|only|query|queries)_"
        r"|_(?:public|private)_(?:test|lb|leaderboard)_|_seen_(?:in_)?(?:train|training|dev|test)_"
        r"|^_(?:train|dev|test|valid|eval)_$",
        "Split, role or fold membership. A split is how we evaluate, not a property of a query "
        "or a product, and every served query is a test query. The KDD Task 2/3 winners' "
        "LightGBM used a flag for 'in the Task-1 public test'.",
        (
            "split", "role", "fold", "is_test", "in_train", "seen_in_train", "train_flag",
            "in_public_test", "dev",
        ),
    ),
    "source_tag": Ban(
        r"_(?:source|sources|src|query_source|sampling)_"
        r"|_(?:behavioral|behavioural|negations|parse_pattern|nlqec)_",
        "ESCI's query-sampling tag (negations, parse_pattern, behavioral, nlqec, other). It is "
        "for slicing results only: production traffic has no such column, and 'behavioral' "
        "stands for click data ESCI never released. Parse negations and numbers from the query "
        "text instead.",
        ("source", "query_source", "source_negations", "is_parse_pattern", "src"),
    ),
    "mirror_split": Ban(
        r"_(?:mirror|hf|hugging_?face|hf_hub)_(?:split|splits|side|partition|subset)_"
        r"|_(?:in|from|is|on)_(?:mirror|hf|hugging_?face)_(?:test|train|training|dev|split)_"
        r"|_(?:mirror|hf|hugging_?face)_(?:test|train|training)"
        r"_(?:split|side|flag|member|membership|set)_",
        "Split membership from a Hugging Face mirror. milistu/amazon-esci-data ships its products "
        "in train and test splits, so the column can carry which side of the ESCI split a product "
        "was judged on; the plan concatenates both splits and drops it.",
        ("mirror_split", "hf_split", "in_hf_test", "huggingface_split"),
    ),
    "identifier": Ban(
        r"^_(?:id|ids|qid|qids|pid|pids|asin|asins|uuid|guid)_$"
        r"|_(?:query|product|example|item|doc|document|row|session|user|customer|parent)"
        r"_(?:id|ids)_"
        r"|^_(?:q|query|query_norm|query_text|query_string|query_str|product)_$",
        "An identifier used as a feature: query_id, product_id, an ASIN, or the query string as "
        "a category. A tree model memorizes per-id labels and splits on id ranges, which track "
        "catalog order, and on ESCI query_id tracks the sampling source. Ids are join keys, "
        "never features.",
        ("query_id", "product_id", "qid", "asin", "QueryID", "query_norm", "query"),
    ),
}

_ONE_FIELD = r"(?:title|brand|color|bullets|description)"
_FIELD = rf"(?:{_ONE_FIELD}|all)(?:_{_ONE_FIELD})*"  # one field, "all", or a fixed concatenation

# The names a model or retriever feature may carry. Registering one is a written change with a
# reason, like adding a pattern: every allowlist pattern is closed, so "cos_minilm_l12_zscore"
# or "found_by_judged_list" can't ride in on an allowed prefix.
ZERO_SHOT_BIENCODERS = {
    "minilm_l12": "sentence-transformers/all-MiniLM-L12-v2 (L2 anchor); its weights predate ESCI",
    "bge_small": "BAAI/bge-small-en-v1.5 (L2); external pretraining ESCI exposure is unverified",
}
ZERO_SHOT_CROSS_ENCODERS = {
    "msmarco_minilm_l6": "cross-encoder/ms-marco-MiniLM-L6-v2 (L3)",
    "msmarco_minilm_l12": "cross-encoder/ms-marco-MiniLM-L12-v2 (L3)",
    "bge_reranker_v2_m3": "BAAI/bge-reranker-v2-m3 (L3)",
}
RETRIEVERS = {
    "bm25": "bm25s over the US catalog (title, brand, color, bullets)",
    "dense": "bge-small query encoder and the FAISS HNSW index over the US catalog",
}
CROSS_FITTED_MODELS = {
    "teacher": "the L6 teacher, each train query scored by the fold model that did not train on it",
}
CROSS_FITTED_OUTPUTS = (
    "logit", "expected_gain", "p_exact", "p_substitute", "p_complement", "p_irrelevant",
)


def _names(registry) -> str:
    return "(?:" + "|".join(re.escape(name) for name in sorted(registry)) + ")"


_BIENCODER = _names(ZERO_SHOT_BIENCODERS)
_CROSS_ENCODER = _names(ZERO_SHOT_CROSS_ENCODERS)
_RETRIEVER = _names(RETRIEVERS)
_XFIT = _names(CROSS_FITTED_MODELS)
_XFIT_OUTPUT = _names(CROSS_FITTED_OUTPUTS)

# Default-deny: a feature name must fullmatch one of these, and the prefix says where the value
# comes from. Every pattern is closed: a field, an attribute or a registered model name, never
# an open tag. Anything computed from the query text and the catalog alone is safe by
# construction (perturbation_check still has to pass); xfit_ marks scores from models that saw
# ESCI labels, which must also pass assert_cross_fitted.
FEATURE_ALLOWLIST: dict[str, str] = {
    rf"(?:bm25|bm25f|tfidf|ql)_{_FIELD}(?:_(?:tuned|untuned))?": (
        "Lexical score of the query against one product field or a fixed concatenation of "
        "fields, with catalog statistics (Lucene IDF over the US catalog)"
    ),
    rf"match_(?:coverage|overlap|jaccard|exact|phrase|prefix|bigram)_{_FIELD}": (
        "Query-term match statistics against a field: the share of query terms present, the "
        "exact phrase present, and so on"
    ),
    rf"len_(?:query|{_FIELD})_(?:chars|tokens|words)": "Length of the query or of a product field",
    rf"missing_{_FIELD}": "The product field is null or blank",
    r"attr_(?:brand|color|size|unit|number|pack)_(?:match|conflict)": (
        "Attribute agreement between query and product: the brand, color, size, unit, number or "
        "pack count named in the query matches or conflicts with the product's"
    ),
    rf"neg_term_in_{_FIELD}": "A term the query negates ('without nuts') appears in the field",
    r"query_has_(?:negation|number|unit)": (
        "Flags parsed from the query text alone: a negation, a number, a unit"
    ),
    rf"cos_{_BIENCODER}": "Bi-encoder cosine from a registered zero-shot model (never on ESCI)",
    rf"zs_{_CROSS_ENCODER}": (
        "Cross-encoder logit from a registered zero-shot model (never trained on ESCI)"
    ),
    rf"rank_{_RETRIEVER}": (
        "A registered retriever's rank over the full catalog. Ties share the average rank: a "
        "product-id tie-break fails id_relabel, a row tie-break fails catalog_order"
    ),
    rf"rrf_{_RETRIEVER}(?:_{_RETRIEVER})+": "Reciprocal-rank fusion of registered retrievers",
    r"fused_(?:score|rank)": "The fused retrieval score or rank (plan 2.4, stage 2)",
    rf"found_by_{_RETRIEVER}": "The registered retriever returned the product in its top K",
    rf"xfit_{_XFIT}(?:_{_XFIT_OUTPUT})?": (
        "Score from a registered model trained on ESCI labels, cross-fitted: no query is scored "
        "by a model that trained on it (assert_cross_fitted)"
    ),
}


def normalize_feature_name(name: str) -> str:
    """Lowercase snake_case: "smallVersion", "Small-Version" and "__small_version__" all match.

    Acronym runs split before their last capital first, so "NCandidates" becomes n_candidates
    and "ESCILabel" esci_label, not ncandidates and escilabel.
    """
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", str(name))
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", snake)
    return re.sub(r"[^a-z0-9]+", "_", snake.lower()).strip("_")


def banned_reasons(name: str) -> dict[str, str]:
    """{ban key: reason} for every ban the name hits, empty if none."""
    wrapped = f"_{normalize_feature_name(name)}_"
    return {k: ban.reason for k, ban in BANNED_FEATURES.items() if re.search(ban.pattern, wrapped)}


def allowlist_entry(name: str) -> str | None:
    """The description of the allowlist pattern the exact name matches, or None.

    Matched on the raw name, so allowed names are canonical lowercase snake_case.
    """
    for pattern, description in FEATURE_ALLOWLIST.items():
        if re.fullmatch(pattern, name):
            return description
    return None


def check_feature_columns(columns) -> list[str]:
    """Raise LeakageError unless every column is an allowed feature; return the names.

    Pass exactly what the model sees (a frame of features, or LightGBM's feature_name list), not
    the keys or the label: query_id and esci_label are rejected here on purpose. A banned name is
    rejected even when an allowlist pattern also matches it, and a name on neither list is
    rejected too (default-deny), so a new feature needs a closed pattern, or a registered model
    name, and a reason first. A name proves nothing about the values: perturbation_check, run on
    a scorer that builds the features itself, is the check on data.
    """
    if isinstance(columns, str):
        columns = [columns]
    names = list(columns.columns) if hasattr(columns, "columns") else [str(c) for c in columns]
    problems = []
    for name in names:
        bans = banned_reasons(name)
        if bans:
            problems.append(f"{name!r} is banned ({', '.join(bans)}). {' '.join(bans.values())}")
        elif allowlist_entry(name) is None:
            problems.append(
                f"{name!r} is not on FEATURE_ALLOWLIST. Features are default-deny: add a closed "
                "name pattern (or register the model) with a reason in leakage.py, then show it "
                "passes perturbation_check"
            )
    if problems:
        raise LeakageError(
            f"{len(problems)} of {len(names)} feature columns rejected:\n  " + "\n  ".join(problems)
        )
    return names


# ------------------------------------------------------------------------- perturbation test

# Lexical and LTR scores are exact functions of integer catalog counts and fixed-order sums, so
# they must not move at all. A neural scorer that batches one query at a time, sorted by
# product_id, computes exactly the same batches under identity, the candidate shuffles and the
# renamed catalog: 1e-5 is the plan's bound there, and the measured drift was 0.
TOLERANCES = {"lexical": 0.0, "ltr": 0.0, "neural": 1e-5}
# Three perturbations change the computation itself: candidate_subset the batch shapes,
# id_relabel the order inside a batch (sorted by the new ids), new_process the thread count.
# fp32 rounding then moves a neural score by an amount that scales with its activations, so the
# bound is NEURAL_BATCH_RTOL x max(1, the run's largest |score|), and ranking changes are reported,
# not failed. docs/study/leakage.md, section 4.4, has the measured drift.
NEURAL_BATCH_RTOL = 1e-5
NEURAL_RECOMPUTED = ("candidate_subset", "id_relabel", "new_process")
# Per-query metrics only see the ranking. Summing gains in another order moves a float64 metric
# by ~1e-15. The smallest real change on ESCI is a Complement/Irrelevant tie at ranks 187-188 of
# the longest list (188 items, IDCG 16.5) that splits: DCG moves by 6.7e-7 and nDCG by 4.1e-8
# (a full swap moves twice that). 1e-9 sits ~40x below it and six orders above the noise.
METRIC_ATOL = 1e-9
# identity is the control: a scorer that differs from itself on the same input is
# nondeterministic, and then no other row of the report can be read as an order effect.
PERTURBATIONS = (
    "identity", "candidate_order", "candidate_reverse", "catalog_order", "candidate_subset",
    "id_relabel",
)
NEW_PROCESS = "new_process"  # runs only for an import-spec score_fn; see perturbation_check

# What a scorer may read: the keys, the query text, and the product text (raw or cleaned names;
# text.product_frame() gives the cleaned ones). Anything else is refused: a column computed
# upstream rides through every perturbation unchanged, so it could carry any leak.
SCORER_KEYS = ("query_id", "product_id")
QUERY_TEXT = ("query", "query_norm")
PRODUCT_TEXT = (
    "product_title", "product_brand", "product_color", "product_bullet_point",
    "product_description", "title", "brand", "color", "bullets", "description",
)
CANDIDATE_INPUTS = (*SCORER_KEYS, *QUERY_TEXT, *PRODUCT_TEXT)
PRODUCT_INPUTS = ("product_id", *PRODUCT_TEXT)
# Dataset columns the project's own loaders carry (runs.candidates() returns source). They are
# hidden from the scorer, not refused, so the loaders' frames can be passed as they are.
DATASET_COLUMNS = (
    "source", "role", "split", "small_version", "large_version", "product_locale", "example_id",
)
REKEY_PREFIX = "~"  # catalog_order renames product ids to "~" + id: new names, the same sort order
_THREAD_VARS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS", "RAYON_NUM_THREADS",
)

_ORDER_HINT = (
    "the scorer reads row order: canonicalize before batching (one query per batch, sorted by "
    "product_id)"
)
_HINTS = {
    "identity": "the scorer is not deterministic on identical input: seed it, use deterministic "
    "kernels",
    "candidate_order": _ORDER_HINT,
    "candidate_reverse": _ORDER_HINT,
    "catalog_order": "the scorer reads catalog row order, or keeps catalog state keyed by product "
    "ids or by a catalog snapshot (a cached or prebuilt index): join on product_id, and rebuild "
    "catalog state from the products it is given",
    "candidate_subset": "the scorer reads the other candidates: list size, list statistics, a "
    "per-query cache, or for a neural model the batch composition",
    "id_relabel": "the scorer reads the ids themselves: an id threshold, a table or cache keyed by "
    "query_id or product_id, a product-id tie-break. Join on the ids; never compute from them",
    NEW_PROCESS: "the scores depend on the process: iterate sorted(set(...)) rather than a set, "
    "pin thread counts, seed every RNG",
}


@dataclass
class PerturbationResult:
    """One perturbation compared against the unperturbed scores, on the rows both runs scored."""

    name: str
    rows: int
    changed: int  # scores that differ at all (IEEE equality, so bit-identity up to the sign of 0)
    max_abs_diff: float  # NaN when the scorer raised
    reordered_queries: int  # queries whose within-query ordering, ties included, changed
    max_metric_diff: float | None  # None when per-query metrics were not computed
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    hint: str | None = None  # the usual cause, when the result failed
    tolerance: float = 0.0  # the score bound this perturbation was held to

    @property
    def passed(self) -> bool:
        return not self.problems


@dataclass
class PerturbationReport:
    kind: str
    tolerance: float
    seed: int
    rows: int
    queries: int
    metric_check: str
    metric_queries: int | None  # queries the per-query metric check covered (None: rankings)
    scorer: str  # how each run got its scorer
    hidden_columns: list[str]
    results: list[PerturbationResult]
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    def summary(self) -> str:
        rule = "bit-identical" if self.tolerance == 0 else f"|diff| <= {self.tolerance:g}"
        recomputed = [r for r in self.results if self.kind == "neural" and (
            r.name in NEURAL_RECOMPUTED)]
        if recomputed:
            names = ", ".join(r.name for r in recomputed)
            bound = max(r.tolerance for r in recomputed)
            rule += f"; {names} |diff| <= {bound:.2g}, rankings reported"
        verdict = "passed" if self.passed else "FAILED"
        metrics = self.metric_check
        if self.metric_queries is not None:
            metrics += f" on {self.metric_queries:,} queries"
        head = (
            f"perturbation check {verdict}: kind={self.kind} ({rule}), {self.rows:,} rows, "
            f"{self.queries:,} queries, seed {self.seed}; metrics: {metrics}; "
            f"scorer: {self.scorer}"
        )
        columns = (
            f"  {'perturbation':17} {'rows':>9} {'changed':>9} {'max |diff|':>10} "
            f"{'reordered q':>11} {'max metric diff':>15}  result"
        )
        lines = [head, columns]
        for r in self.results:
            metric = "-" if r.max_metric_diff is None else f"{r.max_metric_diff:.2g}"
            lines.append(
                f"  {r.name:17} {r.rows:>9,} {r.changed:>9,} {r.max_abs_diff:>10.2g} "
                f"{r.reordered_queries:>11,} {metric:>15}  {'ok' if r.passed else 'FAIL'}"
            )
        for r in self.results:
            lines += [f"  FAIL {r.name}: {p}" for p in r.problems]
            lines += [f"  hint {r.name}: {r.hint}"] if r.hint else []
            lines += [f"  note {r.name}: {n}" for n in r.notes]
        lines += [f"  note: {n}" for n in self.notes]
        if self.hidden_columns:
            hidden = ", ".join(self.hidden_columns)
            lines.append(f"  hidden from the scorer (dataset columns): {hidden}")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "tolerance": self.tolerance,
            "seed": self.seed,
            "rows": self.rows,
            "queries": self.queries,
            "metric_check": self.metric_check,
            "metric_queries": self.metric_queries,
            "scorer": self.scorer,
            "hidden_columns": self.hidden_columns,
            "passed": self.passed,
            "notes": self.notes,
            "results": [{**vars(r), "passed": r.passed} for r in self.results],
        }


def perturbation_check(
    score_fn: Callable | str | None,
    candidates: pl.DataFrame,
    products: pl.DataFrame | None,
    kind: str,
    *,
    qrels: pl.DataFrame | None = None,
    seed: int = 0,
    perturbations: Iterable[str] | None = None,
    make_score_fn: Callable[[], Callable] | None = None,
) -> PerturbationReport:
    """Rerun a scorer on perturbed inputs and require the same scores. Raises LeakageError.

    score_fn(candidates, products) returns one finite score per candidate row, aligned to the
    rows it was given. It sees only the ids, the query text and the product text; any other
    column raises, because a value computed upstream (a feature table, a list statistic, a
    label) rides through every perturbation unchanged. An LTR model must therefore rebuild its
    features inside score_fn, or each feature builder must be checked on its own. Everything
    catalog-dependent (IDF, indexes, embeddings) must be built from `products`.

    score_fn must be stateless. Each run gets a fresh scorer: make_score_fn() when that is given,
    else a deep copy of score_fn taken before the first call, so a per-query cache in the object
    can't carry the full list's answer into the subset. State a copy can't reach (module globals,
    closures, files) is not reset: keep none; id_relabel and the renamed catalog catch the id-
    and snapshot-keyed kinds. A score_fn that can't be deep-copied (an ONNX session) raises
    TypeError: pass make_score_fn. score_fn may also be an import spec, "module:function" or
    "file.py:function", which adds the new_process check.

    Perturbations (perturbations=None runs every one that applies; an empty list, or a named
    one that can't run, is a ValueError, since a check that compares nothing passes anything):
      identity           the same inputs again: the nondeterminism control, within this process
      candidate_order    candidate rows in a random cyclic order (every row moves); realigned
      candidate_reverse  candidate rows reversed: flips every pair, which one cycle may not
      catalog_order      catalog rows in a random cyclic order, and product ids renamed with
                         their sort order kept, so state keyed by the old ids or by an order-free
                         snapshot of the catalog can't stand in for the shuffled catalog
      candidate_subset   two draws, each compared on its kept rows: a random half of every
                         list, and k of n candidates with 1 <= k <= n - 1, the k spread over
                         1..n-1 across the queries of each list size. Shuffles keep every set
                         intact, so only this catches list-size and list-statistic leaks; the
                         half moves list statistics most often, the spread crosses any
                         threshold on n (halving keeps "n >= 20" for both 16- and 40-lists)
      id_relabel         query_id permuted among the queries and product_id among the products,
                         alike in candidates and catalog (metrics are taken under the original
                         ids, the same run). On ESCI query_id tracks the sampling source, so an
                         id threshold, a table keyed by the ids or an id-keyed cache moves; an
                         honest scorer only joins on the ids
      new_process        import-spec scorers only: two reruns in fresh interpreters with other
                         PYTHONHASHSEED values and thread counts (set iteration, thread-dependent
                         float order). identity can't see these
    A scorer that raises under a perturbation fails it.

    Rules: lexical and ltr scores must be bit-identical everywhere. neural scores may move by
    1e-5 with identical within-query rankings (ties included) under identity, the candidate
    shuffles and the renamed catalog, which recompute the same batches. Under candidate_subset,
    id_relabel and new_process the computation itself changes (batch shapes, the order inside a
    batch sorted by the new ids, the thread count), so the bound is NEURAL_BATCH_RTOL x max(1,
    the largest |score|) and ranking changes are reported, not failed (a flip there needs two
    scores already within twice the bound). With qrels (query_id, product_id, esci_label), which
    must judge every candidate row, per-query metrics from evaluator.evaluate_frame must agree
    to 1e-9; the evaluator sees each perturbed run in the order the scorer produced it. Until
    evaluate_frame exists, rankings stand in for metrics.

    Dataset columns the loaders carry (source, role, ...) are hidden from the scorer; label
    columns are refused, since labels go in through qrels only.
    """
    if kind not in TOLERANCES:
        raise ValueError(f"kind must be one of {sorted(TOLERANCES)}, not {kind!r}")
    fresh, scorer_label, spec = _scorer_source(score_fn, make_score_fn)
    names, explicit = _requested(perturbations)
    missing = [c for c in SCORER_KEYS if c not in candidates.columns]
    if missing:
        raise ValueError(f"candidates need columns {missing}")
    if candidates.height < 2:
        raise ValueError("candidates need at least 2 rows: one row cannot be reordered")
    if products is not None and "product_id" not in products.columns:
        raise ValueError("products need a product_id column")

    tolerance = TOLERANCES[kind]
    cands, hidden = _scorer_view(candidates, CANDIDATE_INPUTS, "candidate")
    prods, hidden_products = None, []
    if products is not None:
        prods, hidden_products = _scorer_view(products, PRODUCT_INPUTS, "product")
    keys = cands.select(SCORER_KEYS)
    if keys.is_duplicated().any():
        raise ValueError("candidates repeat a (query_id, product_id) pair; a run scores each once")
    n = cands.height
    qcodes = np.unique(cands["query_id"].to_numpy(), return_inverse=True)[1].reshape(-1)
    judged = None
    if qrels is not None:
        unjudged = keys.join(qrels, on=list(SCORER_KEYS), how="anti").height
        if unjudged:
            raise ValueError(
                f"qrels leave {unjudged:,} of the {n:,} candidate rows unjudged: pass the qrels "
                "of the same split (Protocol A judges every candidate), or qrels=None to compare "
                "rankings"
            )
        judged = qrels.join(keys, on=list(SCORER_KEYS), how="semi")

    cannot = {
        "catalog_order": None if prods is not None and prods.height >= 2
        else "no catalog with 2+ rows was given",
        "candidate_subset": None if np.bincount(qcodes).max() >= 2
        else "every query has one candidate, so no list can shrink",
        NEW_PROCESS: None if spec else "score_fn is a Python object, not an import spec "
        "('module:function'), so no rerun in a new process (another PYTHONHASHSEED and thread "
        "count) was done; identity covers this process only",
    }
    notes: list[str] = []
    runnable = []
    for name in names:
        reason = cannot.get(name)
        if reason is None:
            runnable.append(name)
        elif explicit:
            raise ValueError(f"{name} was requested but compares nothing: {reason}")
        else:
            notes.append(f"{name} skipped: {reason}")

    def score(c: pl.DataFrame, p: pl.DataFrame | None, rows: int) -> np.ndarray:
        return _scores(fresh()(c, p), rows)

    def perturbed(name: str, rng: np.random.Generator | None) -> list[tuple]:
        """[(label, kept rows or None, scores aligned to the rows, the run as produced)]."""
        if name in ("candidate_order", "candidate_reverse"):
            perm = _cycle(n, rng) if name == "candidate_order" else np.arange(n)[::-1].copy()
            produced = score(cands[perm], prods, n)
            got = np.empty(n)
            got[perm] = produced  # realigned for the score comparison
            return [("", None, got, (keys[perm], produced))]
        if name == "catalog_order":
            got = score(*_renamed(cands, prods[_cycle(prods.height, rng)]), n)
            return [("", None, got, (keys, got))]
        if name == "candidate_subset":
            # Two draws: halving is the one most likely to move a list statistic, the spread
            # crosses any threshold on the list size.
            out = []
            for label, rows in (("half", _half_per_query(qcodes, rng)),
                                ("spread", _subset_per_query(qcodes, rng))):
                got = score(cands[rows], prods, len(rows))
                out.append((label, rows, got, (keys[rows], got)))
            return out
        if name == "id_relabel":
            # Scored under the new ids, evaluated under the old ones: the relabeling is a
            # bijection on the same rows, and the evaluator's product_id tie key would
            # otherwise reorder its float sums inside tie groups (last-bit noise).
            got = score(*_relabeled(cands, prods, rng), n)
            return [("", None, got, (keys, got))]
        if name == NEW_PROCESS:
            got = _in_new_processes(spec, cands, prods, base)
        else:  # identity
            got = score(cands, prods, n)
        return [("", None, got, (keys, got))]

    base = score(cands, prods, n)
    evaluate, metric_check, base_metrics = _metric_setup(judged, keys, base)

    results = []
    for name in runnable:
        rng = np.random.default_rng([seed, PERTURBATIONS.index(name)]) if (
            name in PERTURBATIONS) else None
        try:
            runs_of_name = perturbed(name, rng)
        except Exception as error:  # noqa: BLE001 - raising on a perturbed input fails it
            results.append(_crashed(name, n, error))
            continue
        recomputed = kind == "neural" and name in NEURAL_RECOMPUTED
        bound = tolerance
        if recomputed:
            bound = max(tolerance, NEURAL_BATCH_RTOL * float(np.abs(base).max()))
        strict = not recomputed
        parts = []
        for label, rows, got, (run_keys, produced) in runs_of_name:
            ref = base if rows is None else base[rows]
            metric_diff, metric_col = None, None
            if evaluate is not None:
                ref_metrics = base_metrics if rows is None else _metrics(
                    evaluate, keys[rows], ref, judged)
                # The evaluator gets the perturbed run in the order the scorer produced it, so
                # an evaluator that breaks ties by row order fails here too.
                got_metrics = _metrics(evaluate, run_keys, produced, judged)
                metric_diff, metric_col = _max_metric_diff(ref_metrics, got_metrics)
            q = qcodes if rows is None else qcodes[rows]
            part = _judge(name, kind, bound, ref, got, q, metric_diff, metric_col, strict)
            parts.append((label, part))
        results.append(_merged(parts))

    if any(r.name == "identity" and not r.passed for r in results):
        notes.append(
            "identity failed, so order and subset effects can't be told apart from "
            "nondeterminism: fix determinism first"
        )
    report = PerturbationReport(
        kind=kind,
        tolerance=tolerance,
        seed=seed,
        rows=n,
        queries=int(qcodes.max()) + 1,
        metric_check=metric_check,
        metric_queries=None if base_metrics is None else base_metrics.height,
        scorer=scorer_label,
        hidden_columns=hidden + hidden_products,
        results=results,
        notes=notes,
    )
    if not report.passed:
        raise LeakageError(report.summary(), report)
    return report


def _scorer_source(score_fn, make_score_fn) -> tuple[Callable[[], Callable], str, str | None]:
    """(a function that returns a fresh scorer for each run, how, the import spec or None)."""
    if (score_fn is None) == (make_score_fn is None):
        raise TypeError("pass exactly one of score_fn and make_score_fn")
    if make_score_fn is not None:

        def made() -> Callable:
            scorer = make_score_fn()
            if not callable(scorer):
                raise TypeError("make_score_fn() must return a scorer, f(candidates, products)")
            return scorer

        return made, "make_score_fn() for every run", None
    spec = score_fn if isinstance(score_fn, str) else None
    if spec is not None:
        score_fn = _resolve(spec)
    if isinstance(score_fn, type):
        raise TypeError(f"{score_fn.__name__} is a class: pass it as make_score_fn=")
    if not callable(score_fn):
        raise TypeError("score_fn must be callable, f(candidates, products), or an import spec")
    try:
        template = copy.deepcopy(score_fn)
    except Exception as error:
        raise TypeError(
            f"score_fn can't be deep-copied ({type(error).__name__}: {error}), so a run can't "
            "start from a fresh scorer: pass make_score_fn, a function that builds one"
        ) from error
    label = "a fresh deep copy of score_fn for every run"
    if spec is not None:
        label = f"{spec} (a fresh deep copy for every run)"
    return (lambda: copy.deepcopy(template)), label, spec


def _requested(perturbations) -> tuple[tuple[str, ...], bool]:
    """(perturbation names in run order, whether the caller named them)."""
    every = (*PERTURBATIONS, NEW_PROCESS)
    if perturbations is None:
        return every, False
    if isinstance(perturbations, str):
        perturbations = (perturbations,)
    names = set(perturbations)
    if not names:
        raise ValueError("no perturbation requested: a check that compares nothing passes anything")
    unknown = sorted(names - set(every))
    if unknown:
        raise ValueError(f"unknown perturbations {unknown}; choose from {every}")
    return tuple(p for p in every if p in names), True


def _scorer_view(
    frame: pl.DataFrame, allowed: tuple[str, ...], side: str
) -> tuple[pl.DataFrame, list[str]]:
    """The columns a scorer may read: default-deny. Dataset columns hidden, labels refused.

    A per-query constant such as `source` survives every shuffle, and a precomputed feature
    survives every subset, so the only safe view is the one that lists what may pass.
    """
    labels = [c for c in frame.columns if c not in allowed and "label_prior" in banned_reasons(c)]
    if labels:
        raise LeakageError(
            f"{side} columns {labels} hold labels: pass them as qrels=, a scorer must never see "
            "them"
        )
    other = [c for c in frame.columns if c not in allowed and c not in DATASET_COLUMNS]
    if other:
        raise LeakageError(
            f"{side} columns {other} are not scorer inputs. A scorer sees only "
            f"{', '.join(allowed)}: a column computed upstream (a feature table, a score, a list "
            "statistic, an id lookup) rides through every perturbation unchanged, so the check "
            "could not see a leak in it. Build features inside score_fn, or check each feature "
            "builder as a scorer of its own"
        )
    hidden = [c for c in frame.columns if c in DATASET_COLUMNS]
    return frame.drop(hidden), hidden


def _scores(out, n: int) -> np.ndarray:
    """score_fn's output as finite float64, one per row. Adding 0.0 copies and maps -0.0 to 0.0."""
    if isinstance(out, pl.DataFrame):
        out = out["score"]
    scores = np.asarray(out, dtype=np.float64).reshape(-1) + 0.0
    if scores.shape != (n,):
        raise ValueError(
            f"score_fn returned {scores.size} scores for {n} rows; it must return one per row"
        )
    if not np.isfinite(scores).all():
        raise ValueError("score_fn returned NaN or infinite scores; run files forbid them")
    return scores


def _cycle(n: int, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random n-cycle, used as a row order, so every row moves.

    A plain shuffle leaves about one row in place, and on a 3-row frame it is the identity one
    time in six, which would pass a leaky scorer without testing it.
    """
    order = rng.permutation(n)
    perm = np.empty(n, dtype=np.int64)
    perm[order] = np.roll(order, -1)
    return perm


def _half_per_query(qcodes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row numbers to keep, ascending: a random half of each query's candidates, at least one.

    Halving gives a list statistic its best chance to move: a list maximum moves only when every
    row holding it goes and a smaller nonzero score stays, which is likeliest at k = n / 2.
    """
    n = len(qcodes)
    order = np.lexsort((rng.random(n), qcodes))  # grouped by query, random within each query
    sizes = np.bincount(qcodes)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    position = np.arange(n) - np.repeat(starts, sizes)
    keep = position < np.repeat(np.maximum(sizes // 2, 1), sizes)
    return np.sort(order[keep])


def _subset_per_query(qcodes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row numbers to keep, ascending: k of each query's n candidates, 1 <= k <= n - 1.

    Within each list size the m queries take k = 1 + floor((j + u) (n - 1) / m) for j = 0..m-1
    in random order, u uniform: a stratified spread over 1..n-1. So every list with n >= 2
    changes size, and every threshold on n above the smallest k of its size class is crossed:
    halving alone keeps "n >= 20" true for 40-lists and false for 16-lists. Rows within a query
    are drawn uniformly; a 1-row query keeps its row.
    """
    sizes = np.bincount(qcodes)
    keep_count = np.ones(len(sizes), dtype=np.int64)
    for size in np.unique(sizes[sizes >= 2]):
        group = np.flatnonzero(sizes == size)
        strata = (rng.permutation(len(group)) + rng.random()) * (size - 1) / len(group)
        keep_count[group] = 1 + np.floor(strata).astype(np.int64)
    n = len(qcodes)
    order = np.lexsort((rng.random(n), qcodes))  # grouped by query, random within each query
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    position = np.arange(n) - np.repeat(starts, sizes)
    keep = position < np.repeat(keep_count, sizes)
    return np.sort(order[keep])


def _renamed(cands: pl.DataFrame, prods: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Both frames with product ids in a fresh namespace that keeps their sort order.

    A cache keyed by the old ids, or by an order-free snapshot of the catalog (a hash of its
    sorted ids, the way bundles are keyed), then misses, and the scorer has to build its state
    from the shuffled catalog it was given. Sorting by product_id still gives the same order.
    """
    dtype = cands.schema["product_id"]
    if dtype.is_integer():
        both = pl.concat([cands["product_id"], prods["product_id"].cast(dtype)])
        rename = pl.col("product_id") + (int(both.max()) - int(both.min()) + 1)
    else:
        rename = pl.concat_str(pl.lit(REKEY_PREFIX), pl.col("product_id").cast(pl.String))
    rename = rename.alias("product_id")
    return cands.with_columns(rename), prods.with_columns(rename)


def _relabeled(
    cands: pl.DataFrame, prods: pl.DataFrame | None, rng: np.random.Generator
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Candidates and catalog after id_relabel, the same ids handed to other rows.

    One random cycle over the distinct query ids and one over the product ids (candidates and
    catalog together), so with two or more of a kind every id changes, and the ids stay the
    same set: a cache keyed by the set of ids hits and serves the wrong rows.
    """
    queries = cands["query_id"].unique().sort()
    new_queries = queries.gather(_cycle(len(queries), rng)) if len(queries) > 1 else queries
    pool = cands["product_id"]
    if prods is not None:
        pool = pl.concat([pool, prods["product_id"].cast(pool.dtype)])
    products = pool.unique().sort()
    new_products = products.gather(_cycle(len(products), rng)) if len(products) > 1 else products
    relabeled = cands.with_columns(
        pl.col("query_id").replace_strict(queries, new_queries),
        pl.col("product_id").replace_strict(products, new_products),
    )
    if prods is None:
        return relabeled, None
    return relabeled, prods.with_columns(pl.col("product_id").replace_strict(products, new_products))


def _in_new_processes(spec: str, cands: pl.DataFrame, prods: pl.DataFrame | None, base):
    """Scores from two fresh interpreters, returning the run farther from base.

    The children get other PYTHONHASHSEED values than this process (1 and 2, or 3) and 1 and 2
    threads for every pool, so set-iteration order and thread-count reduction order change.
    """
    taken = os.environ.get("PYTHONHASHSEED")
    hashseeds = [s for s in ("1", "2", "3") if s != taken][:2]
    runs = []
    with tempfile.TemporaryDirectory(prefix="esci-leakage-") as tmp:
        folder = Path(tmp)
        cands.write_parquet(folder / "candidates.parquet")
        if prods is not None:
            prods.write_parquet(folder / "products.parquet")
        code = (
            "import sys; from esci_search.leakage import _score_in_child; "
            "_score_in_child(sys.argv[1], sys.argv[2])"
        )
        for threads, hashseed in enumerate(hashseeds, start=1):
            env = {**os.environ, "PYTHONHASHSEED": hashseed}
            env.update({var: str(threads) for var in _THREAD_VARS})
            done = subprocess.run(
                [sys.executable, "-c", code, spec, str(folder)],
                env=env, capture_output=True, text=True, check=False,
            )
            if done.returncode != 0:
                tail = done.stderr.strip().splitlines()[-1:] or ["no stderr"]
                raise RuntimeError(f"the scorer failed in a new process: {tail[0]}")
            runs.append(_scores(np.load(folder / "scores.npy"), cands.height))
    return max(runs, key=lambda s: (int(np.count_nonzero(s != base)), float(np.abs(s - base).max())))


def _score_in_child(spec: str, directory: str) -> None:
    """The new_process child: score the saved frames with a freshly imported scorer."""
    folder = Path(directory)
    cands = pl.read_parquet(folder / "candidates.parquet")
    path = folder / "products.parquet"
    prods = pl.read_parquet(path) if path.exists() else None
    np.save(folder / "scores.npy", _scores(_resolve(spec)(cands, prods), cands.height))


def _resolve(spec: str) -> Callable:
    """The callable an import spec names: "package.module:function" or "path/file.py:function"."""
    target, colon, name = spec.rpartition(":")
    if not colon or not target or not name:
        raise ValueError(f"an import spec is 'module:function' or 'file.py:function', not {spec!r}")
    if target.endswith(".py"):
        obj = runpy.run_path(target)[name]
    else:
        obj = importlib.import_module(target)
        for part in name.split("."):
            obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec} is not callable")
    return obj


def _merged(parts: list[tuple[str, PerturbationResult]]) -> PerturbationResult:
    """One result from a perturbation's draws: counts summed, maxima kept, messages labelled."""
    if len(parts) == 1:
        return parts[0][1]
    first = parts[0][1]
    metric = [p.max_metric_diff for _, p in parts if p.max_metric_diff is not None]
    problems = [f"{label} draw: {m}" for label, p in parts for m in p.problems]
    notes = [f"{label} draw: {m}" for label, p in parts for m in p.notes]
    return PerturbationResult(
        first.name,
        sum(p.rows for _, p in parts),
        sum(p.changed for _, p in parts),
        max(p.max_abs_diff for _, p in parts),
        max(p.reordered_queries for _, p in parts),
        max(metric) if metric else None,
        problems,
        notes,
        _HINTS[first.name] if problems else None,
        first.tolerance,
    )


def _crashed(name: str, rows: int, error: Exception) -> PerturbationResult:
    """A perturbation whose scorer raised: a failure, since the plain input scored fine."""
    message = f"score_fn raised {type(error).__name__} on the perturbed input: {error}"
    return PerturbationResult(name, rows, 0, math.nan, 0, None, [message], [], _HINTS[name])


def _reordered_queries(qcodes: np.ndarray, a: np.ndarray, b: np.ndarray) -> int:
    """Queries whose weak ordering differs. Equal dense ranks mean the same ranking with ties."""
    ranks = pl.DataFrame({"q": qcodes, "a": a, "b": b}).select(
        "q",
        pl.col("a").rank("dense", descending=True).over("q").alias("ra"),
        pl.col("b").rank("dense", descending=True).over("q").alias("rb"),
    )
    return ranks.filter(pl.col("ra") != pl.col("rb"))["q"].n_unique()


def _judge(
    name: str,
    kind: str,
    tolerance: float,
    ref: np.ndarray,
    got: np.ndarray,
    qcodes: np.ndarray,
    metric_diff: float | None,
    metric_col: str | None,
    strict: bool,
) -> PerturbationResult:
    diff = np.abs(ref - got)
    changed = int(np.count_nonzero(ref != got))
    max_diff = float(diff.max()) if diff.size else 0.0
    reordered = _reordered_queries(qcodes, ref, got) if changed else 0
    problems: list[str] = []
    notes: list[str] = []
    if tolerance == 0.0 and changed:
        problems.append(
            f"{changed:,} of {len(ref):,} scores changed (max |diff| {max_diff:.3g}); {kind} "
            "scores must be bit-identical"
        )
    elif max_diff > tolerance:
        over = int(np.count_nonzero(diff > tolerance))
        problems.append(
            f"{over:,} of {len(ref):,} scores moved more than {tolerance:g} (max {max_diff:.3g})"
        )
    if reordered:
        noun = "query" if reordered == 1 else "queries"
        message = f"{reordered:,} {noun} changed the within-query ordering (ties included)"
        if max_diff <= tolerance:
            message += (
                f"; no score moved more than {max_diff:.2g}, so every flipped pair was a near-tie "
                f"(baseline gap <= {2 * max_diff:.2g})"
            )
        (problems if strict else notes).append(message)
    if metric_diff is not None and metric_diff > METRIC_ATOL:
        (problems if strict else notes).append(
            f"per-query metrics moved by up to {metric_diff:.3g} in {metric_col} "
            f"(limit {METRIC_ATOL:g})"
        )
    hint = _HINTS[name] if problems else None
    return PerturbationResult(
        name, len(ref), changed, max_diff, reordered, metric_diff, problems, notes, hint, tolerance
    )


def _metric_setup(judged, keys: pl.DataFrame, base: np.ndarray):
    """(evaluate_frame or None, how metrics are compared, baseline per-query metrics)."""
    if judged is None:
        return None, "rankings (no qrels given)", None
    from esci_search import evaluator

    evaluate = getattr(evaluator, "evaluate_frame", None)
    if evaluate is None:
        return None, "rankings (evaluator.evaluate_frame does not exist yet)", None
    try:
        return evaluate, "evaluator.evaluate_frame", _metrics(evaluate, keys, base, judged)
    except NotImplementedError:
        return None, "rankings (evaluator.evaluate_frame is not implemented yet)", None


def _metrics(evaluate, keys: pl.DataFrame, scores: np.ndarray, judged: pl.DataFrame) -> pl.DataFrame:
    """Per-query metrics of one run over `keys`, judged against the qrels of those rows only."""
    run = keys.with_columns(score=pl.Series("score", scores, dtype=pl.Float64))
    judged = judged.join(keys, on=list(SCORER_KEYS), how="semi")
    out = evaluate(run, judged)
    if isinstance(out, dict):  # {query_id: {metric: value}}, the shape evaluator.evaluate returns
        rows = [{"query_id": str(q), **metrics} for q, metrics in out.items()]
        out = pl.DataFrame(rows, infer_schema_length=None)
    if not isinstance(out, pl.DataFrame) or "query_id" not in out.columns:
        raise TypeError("evaluate_frame must return per-query metrics with a query_id column")
    numeric = [c for c, t in out.schema.items() if c != "query_id" and t.is_numeric()]
    return out.select("query_id", *[pl.col(c).cast(pl.Float64).fill_nan(None) for c in numeric])


def _max_metric_diff(ref: pl.DataFrame, got: pl.DataFrame) -> tuple[float, str | None]:
    """(largest per-query metric difference, its column); inf when queries or nulls differ."""
    if ref.columns != got.columns:
        return math.inf, "the metric columns"
    joined = ref.join(got, on="query_id", how="full", coalesce=True, suffix="__got")
    worst, worst_col = 0.0, None
    for col in ref.columns[1:]:
        a, b = joined[col], joined[f"{col}__got"]
        if (a.is_null() ^ b.is_null()).any():
            return math.inf, col
        largest = (a - b).abs().max()
        if largest is not None and float(largest) > worst:
            worst, worst_col = float(largest), col
    return worst, worst_col


# ------------------------------------------------------------------------------ cross-fitting


def _normalized_queries(queries, normalize: Callable[[str], str] | None) -> set[str]:
    """Distinct keys: normalize_query, then the coarser `normalize` on top of it when given."""
    if isinstance(queries, str):
        raise TypeError("pass a collection of query strings, not one string")
    if isinstance(queries, pl.DataFrame):
        queries = queries["query_norm" if "query_norm" in queries.columns else "query"]
    if isinstance(queries, pl.Series):
        queries = queries.unique().to_list()
    raw = set(queries)
    if None in raw:
        raise ValueError("a query string is null")
    keys = {normalize_query(q) for q in raw}
    return keys if normalize is None else {normalize(k) for k in keys}


def assert_no_query_overlap(
    a, b, *, what: str = "query overlap", normalize: Callable[[str], str] | None = None
) -> dict[str, int]:
    """Raise LeakageError if a normalized query string is on both sides. Returns the set sizes.

    a and b: iterables of query strings, polars Series, or frames with query_norm (else query).
    Keyed on normalize_query strings, not query_id: one query typed twice gets two ids, and the
    normalization also folds case, spacing and full-width forms. Near-duplicates ("iphone 12
    case" vs "case iphone 12") still differ; `normalize` adds a coarser key on top of
    normalize_query (audit.token_set, say), never in place of it. An empty key matches nothing.
    """
    left, right = _normalized_queries(a, normalize), _normalized_queries(b, normalize)
    shared = (left & right) - {""}
    if shared:
        examples = ", ".join(repr(q) for q in sorted(shared)[:5])
        raise LeakageError(
            f"{what}: {len(shared):,} normalized queries are on both sides "
            f"({len(left):,} vs {len(right):,} distinct), e.g. {examples}"
        )
    return {"left": len(left), "right": len(right), "shared": 0}


def assert_cross_fitted(
    scored_queries, model_train_queries, *, normalize: Callable[[str], str] | None = None
) -> dict[str, int]:
    """No query gets a score from a model that trained on it. Call once per model.

    scored_queries: queries whose scores from this model feed another model (an LTR feature, a
    distillation pseudo-label). model_train_queries: the queries this model trained on. With the
    2-fold teacher, the fold-k model trains on queries with runs.fold_of(q) != k and scores only
    those with fold_of(q) == k; identical normalized strings share a fold, so they can't straddle.
    Near-duplicates can: fold_of hashes query_norm, so a coarser `normalize` is a report on the
    real folds (9 fold-1 strings have a fold-0 twin under audit.token_set), not a gate.
    """
    sizes = assert_no_query_overlap(
        scored_queries,
        model_train_queries,
        what="not cross-fitted: a model scored queries it trained on",
        normalize=normalize,
    )
    return {"scored": sizes["left"], "trained": sizes["right"], "shared": 0}


def assert_train_only(
    queries,
    *,
    what: str = "calibration data",
    train_queries=None,
    normalize: Callable[[str], str] | None = None,
) -> dict[str, int]:
    """Raise LeakageError unless every query is a train query. Returns the set sizes.

    Plan 2.2: quantization calibration data comes from train only. Calibration needs no labels,
    so dev and the label-free test candidates in prepared/ are the tempting mistake, and a
    disjointness check against dev alone passes test queries. train_queries defaults to the
    normalized queries of runs.candidates("train"); the splits share no normalized string, so
    membership in train excludes dev and test.
    """
    keys = _normalized_queries(queries, normalize)
    if train_queries is None:
        from esci_search import runs

        train_queries = runs.candidates("train").select("query_norm")
    train = _normalized_queries(train_queries, normalize)
    outside = keys - train
    if outside:
        examples = ", ".join(repr(q) for q in sorted(outside)[:5])
        raise LeakageError(
            f"{what}: {len(outside):,} of {len(keys):,} distinct normalized queries are not "
            f"train queries, e.g. {examples}. Plan 2.2 takes it from train only"
        )
    return {"queries": len(keys), "train": len(train), "outside_train": 0}


# ------------------------------------------------------------------------------- audit numbers


def query_overlap(train_dev_norm, test_norm):
    """audit.query_overlap, imported on call so this module never needs audit at import time."""
    from esci_search import audit

    return audit.query_overlap(train_dev_norm, test_norm)


def duplicate_clusters(products, pairs):
    """audit.content_duplicate_clusters, imported on call."""
    from esci_search import audit

    return audit.content_duplicate_clusters(products, pairs)
