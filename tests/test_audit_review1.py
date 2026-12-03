"""Adversarial review of audit.py (review 1): data correctness and the sealed read.

Agent-written (2026-10-28). Each claim of the module is re-derived independently and compared with
it: brute force in plain Python (an explicit Unicode White_Space set, exact fractions, dict
grouping without blocking, enumeration of every ordering), on randomized inputs; tripwires around
the sealed directory; and data-marked recomputations of the published numbers from
ESCI_DATA/prepared with polars and Python code of our own.

Nothing here reads ESCI_DATA/sealed or calls the real sealing.open_test_qrels. An autouse fixture
replaces it with a tripwire and points ESCI_LEDGER at a temporary file; the tests that exercise
--include-test install a fake that returns a miniature dataset's labels from memory.

Every published number checked here reproduces exactly (splits, label mix, Exact share,
closed-form random nDCG, NaN/empty/placeholder counts, the cluster map, within-query duplicates,
label conflicts, split spanning, query overlap). The tests below failed on purpose, each on a
defect, until the audit was fixed the same day; they pass now and guard against a regression.
Three tests changed with the fix, where they encoded the old interface: the pair-token brute force
(the student template), the sealed-stats signature (no cluster map) and the description check
(the raw number moved to fields_raw). The defects:
- test_student_pair_lengths_use_the_shared_doc_template and
  test_real_student_pair_truncation_matches_the_shared_template: the pair lengths presented as the
  served student's input join raw fields with spaces, but the student reads text.doc_text "tbc"
  ("Title. Brand: X. Color: Y." on cleaned fields). On train+dev that moves p50 38 -> 44, the share
  over 64 tokens 3.88% -> 9.16% and the longest pair per query (p50) 58 -> 64.
- test_real_description_tokens_count_the_cleaned_text_models_read: field token counts are taken on
  raw HTML text; judged descriptions have p50 203 / p99 686 raw but 163 / 510 after
  text.clean_field.
- test_report_has_test_candidate_product_missingness_and_tokens and
  test_real_report_has_a_test_candidate_product_population: plan 2.2 asks for NaN/empty rates and
  tokens per field on the US test; no population is restricted to the 164,900 test-candidate
  products (NaN: brand 5.37%, color 31.35%, bullets 12.52%, description 48.94%).
- test_fragment_agrees_with_the_evaluator_on_cluster_crediting: the README fragment says
  "Evaluation credits each cluster once"; the evaluator's headline Protocol A numbers are per
  product and cluster-once is a sensitivity row.
- test_sealed_read_computes_only_what_plan_2_2_sanctions: the stats:test-label-mix read also
  computes duplicate-label conflicts, split by title-only cluster, from the test labels.
- test_write_outputs_keeps_the_json_record_when_a_renderer_fails: all three texts are rendered
  before anything is written, so a renderer error after a ledgered read loses the read.
- test_carried_over_test_section_matches_the_current_inputs: a later run without the flag carries
  an old test section over without checking that it describes the current data.
- test_second_include_test_run_does_not_read_again: --include-test reads again (and adds a ledger
  line) even when a completed test section exists.
- test_sealed_read_flag_cannot_be_abbreviated: argparse prefix matching turns `esci audit --i`
  (or --inc, --include) into a sealed read.
- test_token_set_overlap_never_matches_empty_keys: two punctuation-only queries share the empty
  token set and are counted as a near-duplicate (no real query has an empty key, so the published
  22 stands).
- test_empty_pattern_agrees_with_python_strip_for_every_python_whitespace: the regex is said to be
  pinned to str.strip(), but the two disagree on U+001C..U+001F (absent from the real catalog).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import inspect
import itertools
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import polars as pl
import pytest

from esci_search import audit, config, data, evaluator, sealing, text

# Unicode White_Space, the 25 code points (Rust's \s and str::trim use exactly this set): U+0009
# to U+000D, space, NEL, NBSP, Ogham space mark, U+2000 to U+200A, the line and paragraph
# separators, narrow NBSP, medium mathematical space and ideographic space.
_WHITE_SPACE_CODES = (*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B))
WHITE_SPACE = "".join(map(chr, (*_WHITE_SPACE_CODES, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000)))
assert len(WHITE_SPACE) == 25
_WS_RUN = re.compile("[" + re.escape(WHITE_SPACE) + "]+")
SPACE_RUNS = [
    " ",
    "  ",
    "\t",
    "\xa0",
    "\N{IDEOGRAPHIC SPACE}",
    "\n",
    "\N{LINE SEPARATOR}",
    "\x85",
    " \r\n ",
    "\N{THIN SPACE}",
]
BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
LABELS = "ESCI"
PLAN_GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}  # plan 2.3, linear_corrected
REPO = Path(__file__).resolve().parents[1]


def ws_norm(value: str | None) -> str:
    """One field of the cluster key, by hand: NaN -> "", White_Space runs -> " ", ends stripped."""
    return "" if value is None else _WS_RUN.sub(" ", value).strip(WHITE_SPACE)


def ws_empty(value: str | None) -> bool:
    """Missing to a model: NaN, or nothing left once White_Space is stripped."""
    return value is None or value.strip(WHITE_SPACE) == ""


class _Encoding:
    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n


class WhitespaceTokenizer:
    """Stands in for tokenizers.Tokenizer: one token per whitespace-separated word."""

    def encode_batch(self, inputs, add_special_tokens=False):
        out = []
        for item in inputs:
            if isinstance(item, tuple):
                n = len(item[0].split()) + len(item[1].split()) + (3 if add_special_tokens else 0)
            else:
                n = len(item.split()) + (2 if add_special_tokens else 0)
            out.append(_Encoding(n))
        return out


def products_frame(rows) -> pl.DataFrame:
    """rows: (product_id, title, brand, color, bullets, description)."""
    return pl.DataFrame(
        rows,
        schema={"product_id": pl.String, **{f: pl.String for f in audit.TEXT_FIELDS}},
        orient="row",
    )


def pairs_frame(rows) -> pl.DataFrame:
    """rows: (split, query_id, product_id, esci_label or None)."""
    schema = {"split": pl.String, "query_id": pl.Int64, "product_id": pl.String}
    return pl.DataFrame(rows, schema={**schema, "esci_label": pl.String}, orient="row")


def labels_frame(lists: dict[int, list[str]]) -> pl.DataFrame:
    return pl.DataFrame(
        [(q, label) for q, labels in lists.items() for label in labels],
        schema={"query_id": pl.Int64, "esci_label": pl.String},
        orient="row",
    )


def exact_quantile(sorted_values, q: float):
    """Inverted CDF by hand: x_(ceil(n q)), with q read as an exact decimal."""
    n = len(sorted_values)
    return sorted_values[max(1, math.ceil(Fraction(str(q)) * n)) - 1]


def harmonic_discounts(j: int) -> float:
    """H(j): the sum of the first j position discounts 1 / log2(r + 1)."""
    return math.fsum(1 / math.log2(r + 1) for r in range(1, j + 1))


def summary_by_hand(counts: list[int]) -> dict:
    """audit._token_summary, re-derived: n, mean, inverted-CDF p50/p90/p99 and max."""
    ordered = sorted(counts)
    if not ordered:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}
    return {
        "n": len(ordered),
        "mean": pytest.approx(sum(ordered) / len(ordered)),
        **{f"p{q * 100:g}": float(exact_quantile(ordered, q)) for q in (0.5, 0.9, 0.99)},
        "max": ordered[-1],
    }


@pytest.fixture(autouse=True)
def _sealed_tripwire(monkeypatch, tmp_path):
    """No test may reach the real sealed read; a test that needs one installs a fake."""
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger" / "access_ledger.jsonl"))

    def tripwire(*args, **kwargs):
        raise AssertionError("sealing.open_test_qrels was called without a fake in place")

    monkeypatch.setattr(sealing, "open_test_qrels", tripwire)


# =============================================================== randomized brute-force checks


def jitter(rng: random.Random, s: str | None) -> str | None:
    """The same text with random White_Space runs between words and at the ends."""
    if s is None:
        return None
    s = re.sub(" ", lambda m: rng.choice(SPACE_RUNS), s)
    if rng.random() < 0.3:
        s = rng.choice(SPACE_RUNS) + s
    if rng.random() < 0.3:
        s = s + rng.choice(SPACE_RUNS)
    return s


POOLS = {
    # ("a", "bc") and ("ab", "c") join to one string: a key without a separator would merge them.
    "product_title": ["Gluten Free Bread", "Episode 1", "ab", "a", "Wheat Bread", "wheat bread"],
    "product_brand": [None, None, "", " ", "Acme", "acme", "c", "bc", "N/A"],
    # zero-width space and BOM are not White_Space: they are text
    "product_color": [None, None, "", "red", "Red", "\N{ZERO WIDTH SPACE}", BOM + "red"],
    "product_bullet_point": [None, None, "soft loaf", "soft\nloaf", "x"],
    "product_description": [None, None, None, "", "<b>x</b>", "x", "\N{IDEOGRAPHIC SPACE}"],
}


def random_catalog(rng: random.Random, n: int):
    ids = [f"p{i:03d}" for i in range(n)]
    rng.shuffle(ids)
    return [(pid, *[jitter(rng, rng.choice(POOLS[f])) for f in audit.TEXT_FIELDS]) for pid in ids]


def brute_clusters(rows) -> dict[str, tuple[str, int, bool]]:
    """Group on the full five-field key with a dict: no blocking, no hashing, no separator."""
    groups = defaultdict(list)
    for pid, *values in rows:
        groups[tuple(ws_norm(v) for v in values)].append(pid)
    out = {}
    for key, members in groups.items():
        title_only = len(members) > 1 and all(k == "" for k in key[1:])
        for pid in members:
            out[pid] = (min(members), len(members), title_only)
    return out


@pytest.mark.parametrize("seed", range(25))
def test_cluster_products_matches_unblocked_brute_force(seed, tmp_path, monkeypatch):
    rng = random.Random(seed)
    rows = random_catalog(rng, rng.randint(5, 80))
    frame = products_frame(rows)
    got = audit.cluster_products(frame)
    assert {r[0]: tuple(r[1:]) for r in got.iter_rows()} == brute_clusters(rows)
    # the parquet path reads in row batches; batch boundaries must not matter
    monkeypatch.setattr(audit, "_BATCH_ROWS", rng.randint(1, 9))
    path = tmp_path / "products.parquet"
    frame.write_parquet(path)
    assert audit.cluster_products(path).equals(got)
    # nor may row order
    assert audit.cluster_products(frame.sample(fraction=1.0, shuffle=True, seed=seed)).equals(got)


def test_cluster_products_on_a_catalog_without_duplicate_titles():
    rows = [("p2", "b", "x", None, None, None), ("p1", "a", None, None, None, None)]
    got = audit.cluster_products(products_frame(rows))
    assert got.rows() == [("p1", "p1", 1, False), ("p2", "p2", 1, False)]


VALUE_POOL = [
    None,
    "",
    " ",
    "\t\n",
    "\xa0",
    "\N{IDEOGRAPHIC SPACE}",
    "\N{LINE SEPARATOR}",
    "\x85",
    "\N{ZERO WIDTH SPACE}",
    "\N{ZERO WIDTH NO-BREAK SPACE}",
    "nan",
    " NaN ",
    "NAN.",
    "N/A",
    "n/a\N{IDEOGRAPHIC SPACE}",
    "n/a/",
    "na",
    "nana",
    "-",
    "--",
    ".",
    "..",
    "null",
    "None",
    "none!",
    "x",
    " x ",
]


@pytest.mark.parametrize("seed", range(10))
def test_field_missingness_matches_brute_force(seed, tmp_path, monkeypatch):
    rng = random.Random(100 + seed)
    n = rng.randint(1, 60)
    rows = [(f"p{i:03d}", *[rng.choice(VALUE_POOL) for _ in audit.TEXT_FIELDS]) for i in range(n)]
    frame = products_frame(rows)
    ids = pl.Series([r[0] for r in rows if rng.random() < 0.5] or [rows[0][0]])
    for subset in (None, ids):
        wanted = None if subset is None else set(subset.to_list())
        keep = [r for r in rows if wanted is None or r[0] in wanted]
        got = audit.field_missingness(frame, ids=subset)
        assert got["n"] == len(keep)
        for j, f in enumerate(audit.TEXT_FIELDS, start=1):
            values = [r[j] for r in keep]
            nan = sum(v is None for v in values)
            empty = sum(v is not None and v.strip(WHITE_SPACE) == "" for v in values)
            placeholder = sum(
                v is not None and v.strip(WHITE_SPACE).lower() in audit.PLACEHOLDERS for v in values
            )
            g = got["fields"][f]
            assert (g["nan"], g["empty"], g["placeholder"]) == (nan, empty, placeholder), f
            assert g["missing_share"] == pytest.approx((nan + empty) / len(keep))
    monkeypatch.setattr(audit, "_BATCH_ROWS", 7)
    path = tmp_path / "products.parquet"
    frame.write_parquet(path)
    assert audit.field_missingness(path) == audit.field_missingness(frame)
    assert audit.field_missingness(path, ids=ids) == audit.field_missingness(frame, ids=ids)


TOKEN_POOL = [None, "", "  ", "\xa0", "a", "b c", "d e f", "x\ty", "q r s t u", "Acme"]


@pytest.mark.parametrize("seed", range(10))
def test_tokens_per_field_match_brute_force(seed, tmp_path, monkeypatch):
    """Counts cover the non-missing values only, of the requested products, in any batch size."""
    rng = random.Random(150 + seed)
    rows = [
        (f"p{i:03d}", *[rng.choice(TOKEN_POOL) for _ in audit.TEXT_FIELDS])
        for i in range(rng.randint(1, 50))
    ]
    frame = products_frame(rows)
    ids = pl.Series([r[0] for r in rows if rng.random() < 0.6] or [rows[-1][0]])
    keep = [r for r in rows if r[0] in set(ids.to_list())]
    got = audit.tokens_per_field(frame, WhitespaceTokenizer(), ids=ids)
    for j, f in enumerate(audit.TEXT_FIELDS, start=1):
        counts = [len(r[j].split()) for r in keep if not ws_empty(r[j])]
        assert got[f] == summary_by_hand(counts), f
    monkeypatch.setattr(audit, "_BATCH_ROWS", rng.randint(1, 6))
    path = tmp_path / "products.parquet"
    frame.write_parquet(path)
    assert audit.tokens_per_field(path, WhitespaceTokenizer(), ids=ids) == got


def tbc_words(row: dict) -> int:
    """Whitespace tokens of text.doc_text(..., "tbc") by hand: "Title. Brand: X. Color: Y.".

    TOKEN_POOL holds no markup, so cleaning a value only collapses its whitespace. A present brand
    or color adds its label as one more whitespace token ("Brand:"); periods stick to a word.
    """
    assert text.TEMPLATES["tbc"] == ("title", "brand", "color")
    values = [" ".join((row[f] or "").split()) for f in audit.TEXT_FIELDS[:3]]
    return sum(len(v.split()) + (i > 0) for i, v in enumerate(values) if v)


@pytest.mark.parametrize("seed", range(15))
def test_pair_tokens_match_brute_force(seed):
    """[CLS] q [SEP] doc [SEP] per judged pair, the per-query maximum, and the query alone.

    Fixed after review 1: the "text" template is the shared tbc string (tbc_words), no longer raw
    fields joined by spaces; the "raw" template keeps the raw-field join."""
    rng = random.Random(170 + seed)
    rows = [
        (f"p{i:02d}", *[rng.choice(TOKEN_POOL) for _ in audit.TEXT_FIELDS])
        for i in range(rng.randint(1, 12))
    ]
    by_id = {r[0]: dict(zip(audit.TEXT_FIELDS, r[1:])) for r in rows}
    queries = ["q", "q w", "a b c d", "x"]
    pairs = []
    for qid in range(1, rng.randint(1, 6) + 1):
        query = rng.choice(queries)
        for pid in rng.sample(sorted(by_id), rng.randint(1, len(by_id))):
            pairs.append((qid, query, pid))
    frame = pl.DataFrame(pairs, schema=["query_id", "query", "product_id"], orient="row")
    max_lens = (4, 6, 8)
    got = audit.pair_tokens(frame, products_frame(rows), WhitespaceTokenizer(), max_lens=max_lens)
    assert set(got) == {*audit.PAIR_TEMPLATES, "query"}
    for name, (kind, spec) in audit.PAIR_TEMPLATES.items():
        counts, per_query = [], defaultdict(int)
        for qid, query, pid in pairs:
            row = by_id[pid]
            if kind == "raw":
                words = sum(len(row[f].split()) for f in spec if not ws_empty(row[f]))
            else:
                assert (kind, spec) == ("text", "tbc")
                words = tbc_words(row)
            n = 3 + len(query.split()) + words
            counts.append(n)
            per_query[qid] = max(per_query[qid], n)
        g = got[name]
        assert {k: g[k] for k in ("n", "mean", "p50", "p90", "p99", "max")} == summary_by_hand(
            counts
        ), name
        assert g["over_max_len"] == {
            str(m): pytest.approx(sum(c > m for c in counts) / len(counts)) for m in max_lens
        }
        assert g["per_query_max"] == summary_by_hand(list(per_query.values()))
    distinct = {qid: query for qid, query, _ in pairs}
    assert got["query"] == summary_by_hand([len(q.split()) for q in distinct.values()])


def random_label_lists(rng: random.Random, n_queries: int) -> dict[int, list[str]]:
    out = {}
    for q in range(1, n_queries + 1):
        n = rng.choice([1, 2, 3, 7, 10, 16, 16, 20, 30, 40, rng.randint(1, 60)])
        p_exact = rng.random()
        out[q] = ["E" if rng.random() < p_exact else rng.choice("SCI") for _ in range(n)]
    return out


@pytest.mark.parametrize("seed", range(15))
def test_exact_share_matches_exact_fractions(seed):
    rng = random.Random(200 + seed)
    lists = random_label_lists(rng, rng.randint(1, 300))
    got = audit.exact_share_per_query(labels_frame(lists))
    shares = [Fraction(ls.count("E"), len(ls)) for ls in lists.values()]
    sizes = sorted(len(ls) for ls in lists.values())
    assert got["n_queries"] == len(lists)
    assert got["mean"] == pytest.approx(float(sum(shares) / len(shares)), abs=1e-12)
    ordered = sorted(shares)
    for q in audit.QUANTILES:
        key = f"p{q * 100:g}"
        assert got["quantiles"][key] == pytest.approx(float(exact_quantile(ordered, q)), abs=1e-15)
        assert got["candidates_per_query"][key] == exact_quantile(sizes, q)
    hist = Counter()
    for s in shares:
        if s == 0:
            hist["0"] += 1
        elif s == 1:
            hist["1"] += 1
        else:  # bin b holds (b-1)/10 < s <= b/10, closed on the right
            hist[audit.EXACT_SHARE_BINS[math.ceil(s * 10)]] += 1
    assert got["histogram"] == {b: hist[b] for b in audit.EXACT_SHARE_BINS}
    assert got["queries_without_exact"] == hist["0"] and got["queries_all_exact"] == hist["1"]


@pytest.mark.parametrize("seed", range(20))
def test_quantiles_are_the_inverted_cdf_by_hand(seed):
    rng = random.Random(300 + seed)
    n = rng.choice([1, 2, 3, 10, 30, 99, 100, 101, rng.randint(1, 3000)])
    values = [rng.randint(0, 50) for _ in range(n)]
    qs = (*audit.QUANTILES, *audit.TOKEN_QUANTILES)
    ordered = sorted(values)
    assert audit.quantiles(values, qs) == {
        f"p{q * 100:g}": float(exact_quantile(ordered, q)) for q in qs
    }


def test_quantiles_are_the_inverted_cdf_for_every_n_up_to_400():
    """numpy computes n*q - 1 in floats; a rounding error at an exact n*q would move the order
    statistic by one. Distinct values 0..n-1 make the k-th smallest value k - 1."""
    qs = (*audit.QUANTILES, *audit.TOKEN_QUANTILES)
    for n in range(1, 401):
        want = {f"p{q * 100:g}": float(max(1, math.ceil(Fraction(str(q)) * n)) - 1) for q in qs}
        assert audit.quantiles(list(range(n)), qs) == want, n


def ndcg_over_every_ordering(labels: list[str]) -> float:
    """E[nDCG] of a uniformly random ordering, by enumerating all n! orderings."""
    gains = [PLAN_GAINS[x] for x in labels]
    ideal = math.fsum(g / math.log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)))
    if ideal == 0:
        return 0.0
    values = [
        math.fsum(gains[j] / math.log2(i + 2) for i, j in enumerate(order)) / ideal
        for order in itertools.permutations(range(len(gains)))
    ]
    return math.fsum(values) / len(values)


@pytest.mark.parametrize("seed", range(20))
def test_random_ndcg_is_the_mean_over_every_ordering(seed):
    """The audit's random baseline, against brute-force enumeration (no closed form involved)."""
    rng = random.Random(800 + seed)
    lists = {
        q: [rng.choice(LABELS) for _ in range(rng.randint(1, 6))]
        for q in range(1, rng.randint(1, 8) + 1)
    }
    got = audit.random_ndcg_per_query(labels_frame(lists))
    want = [ndcg_over_every_ordering(ls) for ls in lists.values()]
    assert got["status"] == "ok" and got["n_queries"] == len(lists)
    assert got["mean"] == pytest.approx(math.fsum(want) / len(want), abs=1e-12)
    zero = sum(all(x == "I" for x in ls) for ls in lists.values())
    assert got["queries_with_zero_idcg"] == zero


def random_clusters_and_pairs(rng: random.Random):
    n_products = rng.randint(4, 40)
    products = [f"p{i:02d}" for i in range(n_products)]
    cluster_of = {p: f"c{rng.randint(0, max(1, n_products // 3))}" for p in products}
    members = Counter(cluster_of.values())
    flag = {c: rng.random() < 0.4 and members[c] > 1 for c in members}
    clusters = pl.DataFrame(
        {
            "product_id": products,
            "cluster_id": [cluster_of[p] for p in products],
            "cluster_size": [members[cluster_of[p]] for p in products],
            "title_only_cluster": [flag[cluster_of[p]] for p in products],
        }
    ).with_columns(pl.col("cluster_size").cast(pl.Int32))
    rows, qid = [], 0
    for split in ("train", "dev", "test"):
        for _ in range(rng.randint(0, 8)):
            qid += 1
            for p in rng.sample(products, rng.randint(1, min(12, n_products))):
                rows.append((split, qid, p, None if split == "test" else rng.choice(LABELS)))
    if not rows:
        rows.append(("train", 1, products[0], "E"))
    return clusters, pairs_frame(rows), cluster_of, flag


@pytest.mark.parametrize("seed", range(30))
def test_within_query_duplicates_and_conflicts_match_brute_force(seed):
    rng = random.Random(400 + seed)
    clusters, pairs, cluster_of, flag = random_clusters_and_pairs(rng)
    groups = defaultdict(list)
    for split, q, p, label in pairs.iter_rows():
        groups[(split, q, cluster_of[p])].append(label)
    want_within, want_conf = {}, {}
    for split in ("train", "dev", "test"):
        g = {k: v for k, v in groups.items() if k[0] == split}
        if not g:
            continue
        dup = {k: v for k, v in g.items() if len(v) >= 2}
        queries = {k[1] for k in g}
        want_within[split] = {
            "queries": len(queries),
            "pairs": sum(len(v) for v in g.values()),
            "duplicate_groups": len(dup),
            "duplicate_groups_title_only": sum(flag[k[2]] for k in dup),
            "queries_with_duplicates": len({k[1] for k in dup}),
            "queries_with_duplicates_share": len({k[1] for k in dup}) / len(queries),
            "excess_pairs": sum(len(v) - 1 for v in g.values()),
        }
        if split == "test":
            continue
        conflict = {k: v for k, v in dup.items() if len(set(v)) >= 2}
        want_conf[split] = {
            "queries": len(queries),
            "duplicate_groups": len(dup),
            "conflicting_groups": len(conflict),
            "conflicting_groups_title_only": sum(flag[k[2]] for k in conflict),
            "queries_with_conflict": len({k[1] for k in conflict}),
            "queries_with_conflict_share": len({k[1] for k in conflict}) / len(queries),
            "pairs_in_conflicting_groups": sum(len(v) for v in conflict.values()),
            "label_sets": dict(
                Counter("/".join(sorted(set(v), key=LABELS.index)) for v in conflict.values())
            ),
        }
    if "train" in want_conf and "dev" in want_conf:
        t, d = want_conf["train"], want_conf["dev"]
        pooled = {k: t[k] + d[k] for k in t if k != "label_sets"}
        pooled["queries_with_conflict_share"] = pooled["queries_with_conflict"] / pooled["queries"]
        pooled["label_sets"] = dict(Counter(t["label_sets"]) + Counter(d["label_sets"]))
        want_conf["train_dev"] = pooled
    assert audit.within_query_duplicates(pairs, clusters) == want_within
    got_conf = audit.label_conflicts(pairs, clusters)
    assert set(got_conf) == set(want_conf)
    for split, want in want_conf.items():
        got = got_conf[split]
        share = "queries_with_conflict_share"
        assert {k: v for k, v in got.items() if k != share} == {
            k: v for k, v in want.items() if k != share
        }, split
        assert got[share] == pytest.approx(want[share])


@pytest.mark.parametrize("seed", range(30))
def test_cluster_split_span_matches_brute_force(seed):
    rng = random.Random(500 + seed)
    clusters, pairs, cluster_of, _ = random_clusters_and_pairs(rng)
    td = {p for s, q, p, label in pairs.iter_rows() if s != "test"}
    te = {p for s, q, p, label in pairs.iter_rows() if s == "test"}
    by_cluster = defaultdict(set)
    for p, c in cluster_of.items():
        by_cluster[c].add(p)
    multi = {c: ms for c, ms in by_cluster.items() if len(ms) > 1}
    spanning = [c for c, ms in multi.items() if ms & td and ms & te]
    across = [c for c in spanning if any(a != b for a in multi[c] & td for b in multi[c] & te)]
    twins = [p for p in te if any(o != p and o in td for o in by_cluster[cluster_of[p]])]
    assert audit.cluster_split_span(clusters, pairs) == {
        "train_dev_products": len(td),
        "test_products": len(te),
        "nonsingleton_clusters_with_judged_products": sum(
            bool(ms & (td | te)) for ms in multi.values()
        ),
        "spanning_clusters": len(spanning),
        "spanning_clusters_across_ids": len(across),
        "test_products_also_judged_in_train_dev": len(td & te),
        "test_products_with_other_id_twin_in_train_dev": len(twins),
    }


@pytest.mark.parametrize("seed", range(20))
def test_query_overlap_matches_brute_force(seed):
    rng = random.Random(600 + seed)
    pool = [f"q{i}" for i in range(rng.randint(1, 30))]
    td = [rng.choice(pool) for _ in range(rng.randint(0, 40))]
    test = [rng.choice(pool + ["novel"]) for _ in range(rng.randint(1, 40))]
    got = audit.query_overlap(td, test)
    shared = sum(q in set(td) for q in test)
    assert got["test_queries"] == len(test) and got["shared_queries"] == shared
    assert got["share"] == shared / len(test)
    assert got["shared_distinct_strings"] == len(set(test) & set(td))
    assert got["novel_rule_triggers"] == (Fraction(shared, len(test)) > Fraction(1, 100))


# ================================================================ study-guide claims, checked


@pytest.mark.parametrize("seed", range(10))
def test_random_ndcg_bounds_in_study_guide_4_2(seed):
    """Exact share <= (m/n) H(n)/H(m) <= E[nDCG_random] <= 1, with the real S and C gains."""
    rng = random.Random(700 + seed)
    for labels in random_label_lists(rng, 200).values():
        m, n = labels.count("E"), len(labels)
        if m == 0:
            continue
        value = evaluator.expected_random_ndcg([PLAN_GAINS[x] for x in labels])
        binary = (m / n) * harmonic_discounts(n) / harmonic_discounts(m)
        assert m / n <= binary + 1e-12 and binary <= value + 1e-12 and value <= 1 + 1e-12


def test_worked_numbers_in_study_guide_4_2():
    h = harmonic_discounts
    assert (round(h(16), 4), round(h(6), 4), round(h(15), 4)) == (6.106, 3.3047, 5.8613)
    assert round((1 / 16) * h(16), 4) == 0.3816
    assert round((6 / 16) * h(16) / h(6), 4) == 0.6929
    assert round((15 / 16) * h(16) / h(15), 4) == 0.9766
    gains = [PLAN_GAINS[x] for x in "E" * 6 + "S" * 6 + "C" + "I" * 3]
    assert round(evaluator.expected_random_ndcg(gains), 4) == 0.7236


def test_float_ceil_claim_in_study_guide_4_4():
    """'ceil(10 * (k / n)) in floats happens to give the same bins for every k/n with n <= 200'."""
    for n in range(1, 201):
        for k in range(1, n):
            assert math.ceil(10 * (k / n)) == -(-10 * k // n), (k, n)


def test_spanning_across_ids_identity_in_study_guide_4_7():
    """'a in TD, b in T with a != b exists exactly when |TD u T| >= 2', for non-empty TD and T,
    checked over every pair of non-empty subsets of a 4-product cluster."""
    members = range(4)
    subsets = [
        set(c) for r in range(1, 5) for c in itertools.combinations(members, r)
    ]  # fmt: skip
    for td, te in itertools.product(subsets, repeat=2):
        assert any(a != b for a in td for b in te) == (len(td | te) >= 2)


# ===================================================================== a miniature ESCI_DATA


MINI_PRODUCTS = [
    ("p01", "Gluten Free Bread", "Acme", None, "soft  loaf", None),
    ("p02", " Gluten  Free\tBread ", "Acme", "", "soft loaf", "   "),  # = p01
    ("p03", "Gluten Free Bread", "Acme", "white", "soft loaf", None),
    ("p04", "Wheat Bread", None, None, None, None),
    ("p05", "Wheat Bread", "", " ", "", None),  # = p04, title only
    ("p06", "wheat bread", None, None, None, None),
    ("p07", "Energy Bar", "Kind", "red", "nuts", "bar"),
    ("p08", "Protein Bar", None, "N/A", None, "<p>Chocolate&amp;nuts</p>"),
    ("p09", "Unjudged Thing", None, None, None, None),
]
MINI_TRAIN_DEV = [  # query_id, query, product_id, label, role
    (1, "Gluten free bread", "p01", "E", "train"),
    (1, "Gluten free bread", "p02", "I", "train"),
    (1, "Gluten free bread", "p03", "S", "train"),
    (2, "wheat bread", "p04", "E", "train"),
    (2, "wheat bread", "p05", "E", "train"),
    (2, "wheat bread", "p06", "S", "train"),
    (7, "!!!", "p07", "I", "train"),  # a punctuation-only query: its token set is ""
    (7, "!!!", "p08", "E", "train"),
    (3, "energy bar without nuts", "p06", "I", "dev"),
    (3, "energy bar without nuts", "p07", "E", "dev"),
]
MINI_TEST = [  # query_id, query, product_id, sealed label
    (4, "Gluten  FREE bread", "p02", "E"),
    (4, "Gluten  FREE bread", "p03", "E"),
    (5, "protein bar", "p05", "I"),
    (5, "protein bar", "p07", "S"),
    (5, "protein bar", "p08", "E"),
    (6, "???", "p01", "S"),  # token set "" as well
    (6, "???", "p04", "I"),
]
SOURCES = {1: "other", 2: "negations", 3: "negations", 4: "other", 5: "behavioral", 6: "other"}
SOURCES |= {7: "other", 8: "other"}


def build_mini(root: Path, test_rows=MINI_TEST) -> pl.DataFrame:
    """prepared/ with the real schemas, plus a sealed/ qrels file as bait. Returns the qrels."""
    prepared, sealed = root / "prepared", root / "sealed"
    prepared.mkdir(parents=True)
    sealed.mkdir(parents=True)
    products_frame(MINI_PRODUCTS).write_parquet(prepared / "us_products.parquet")
    pl.DataFrame(
        [
            (q, query, p, label, data.normalize_query(query), SOURCES[q], role)
            for q, query, p, label, role in MINI_TRAIN_DEV
        ],
        schema={
            "query_id": pl.Int64,
            "query": pl.String,
            "product_id": pl.String,
            "esci_label": pl.String,
            "query_norm": pl.String,
            "source": pl.String,
            "role": pl.String,
        },
        orient="row",
    ).write_parquet(prepared / "us_train_dev.parquet")
    pl.DataFrame(
        [(q, query, p, data.normalize_query(query), SOURCES[q]) for q, query, p, _ in test_rows],
        schema={
            "query_id": pl.Int64,
            "query": pl.String,
            "product_id": pl.String,
            "query_norm": pl.String,
            "source": pl.String,
        },
        orient="row",
    ).write_parquet(prepared / "us_test_candidates.parquet")
    qrels = pl.DataFrame(
        [(q, p, label) for q, _, p, label in test_rows],
        schema={"query_id": pl.Int64, "product_id": pl.String, "esci_label": pl.String},
        orient="row",
    )
    qrels.write_parquet(sealed / "us_test_qrels.parquet")
    return qrels


@pytest.fixture
def mini(monkeypatch, tmp_path) -> pl.DataFrame:
    root = tmp_path / "esci-data"
    qrels = build_mini(root)
    monkeypatch.setenv("ESCI_DATA", str(root))
    return qrels


def install_fake_read(monkeypatch, qrels: pl.DataFrame, calls: list) -> None:
    """Stands in for sealing.open_test_qrels: logs a ledger line, returns qrels from memory."""

    def fake(purpose, run_files=(), note=""):
        calls.append(purpose)
        ledger = config.ledger_path()
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"purpose": purpose, "kind": "declared_exception"}) + "\n")
        return qrels.clone()

    monkeypatch.setattr(sealing, "open_test_qrels", fake)


def record_opens(monkeypatch) -> list[str]:
    """Every path opened through Python, polars or pyarrow from here on."""
    import pyarrow.parquet as pq

    seen: list[str] = []

    def note(path):
        if isinstance(path, (str, os.PathLike)):
            seen.append(os.path.normcase(os.path.abspath(os.fspath(path))))

    def wrap(fn):
        def wrapped(source, *args, **kwargs):
            note(source)
            return fn(source, *args, **kwargs)

        return wrapped

    def wrap_method(fn):
        def wrapped(self, *args, **kwargs):
            note(self)
            return fn(self, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(builtins, "open", wrap(builtins.open))
    monkeypatch.setattr(pl, "read_parquet", wrap(pl.read_parquet))
    monkeypatch.setattr(pl, "scan_parquet", wrap(pl.scan_parquet))
    monkeypatch.setattr(pq, "ParquetFile", wrap(pq.ParquetFile))
    monkeypatch.setattr(pq, "read_table", wrap(pq.read_table))
    for name in ("open", "read_text", "read_bytes"):
        monkeypatch.setattr(Path, name, wrap_method(getattr(Path, name)))
    return seen


def under(paths: list[str], directory: Path) -> list[str]:
    def norm(p) -> str:
        return os.path.normcase(os.path.abspath(os.fspath(p)))

    root = norm(directory)
    return [p for p in map(norm, paths) if p == root or p.startswith(root + os.sep)]


@pytest.fixture
def cli(monkeypatch, tmp_path, mini):
    """The `esci audit` handler run against the miniature, writing under tmp_path only."""
    from esci_search.commands import audit as command

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(audit, "load_tokenizer", lambda name=audit.TOKENIZER: WhitespaceTokenizer())

    def run(include_test: bool) -> dict:
        assert command._run(argparse.Namespace(include_test=include_test)) == 0
        return json.loads((config.results_dir() / "audit.json").read_text(encoding="utf-8"))

    return run


def run_mini(**kwargs) -> dict:
    return audit.run(
        tokenizer=WhitespaceTokenizer(), sample_size=5, log=lambda line: None, **kwargs
    )


def audit_parser() -> argparse.ArgumentParser:
    from esci_search.commands import audit as command

    parser = argparse.ArgumentParser()
    command.register(parser.add_subparsers(dest="command"))
    return parser


# ============================================================================ the sealed read


def test_default_run_opens_nothing_under_sealed(mini, monkeypatch):
    opened = record_opens(monkeypatch)
    report = run_mini()
    assert (config.sealed_dir() / "us_test_qrels.parquet").exists()  # the bait was there
    assert under(opened, config.prepared_dir()), "the recorder saw no reads at all"
    assert under(opened, config.sealed_dir()) == []
    assert report["test_labels"]["status"] == "not_read"
    assert not config.ledger_path().exists()


def test_cli_without_the_flag_never_reads_sealed_labels(cli, monkeypatch, tmp_path):
    real = REPO / "results" / "audit.json"
    before = real.stat().st_mtime_ns if real.exists() else None
    opened = record_opens(monkeypatch)
    report = cli(include_test=False)  # the autouse tripwire fails the test on any sealed read
    assert under(opened, config.sealed_dir()) == []
    assert report["test_labels"]["status"] == "not_read"
    assert not config.ledger_path().exists()
    assert under([os.fspath(config.results_dir())], tmp_path)  # wrote into tmp_path only
    assert (real.stat().st_mtime_ns if real.exists() else None) == before


def test_cli_flag_defaults_to_off():
    assert audit_parser().parse_args(["audit"]).include_test is False
    assert inspect.signature(audit.run).parameters["include_test"].default is False


def test_include_test_reads_once_with_the_declared_purpose_and_last(cli, mini, monkeypatch):
    calls, events = [], []
    install_fake_read(monkeypatch, mini, calls)
    fake = sealing.open_test_qrels

    def traced_read(*args, **kwargs):
        events.append("sealed read")
        return fake(*args, **kwargs)

    monkeypatch.setattr(sealing, "open_test_qrels", traced_read)

    def tracing(name, original):
        def traced(*args, **kwargs):
            events.append(name)
            return original(*args, **kwargs)

        return traced

    for name in (
        "load_pairs",
        "field_missingness",
        "content_duplicate_clusters",
        "write_clusters",
        "pair_tokens",
    ):
        monkeypatch.setattr(audit, name, tracing(name, getattr(audit, name)))
    report = cli(include_test=True)
    assert calls == [audit.TEST_PURPOSE] and audit.TEST_PURPOSE in sealing.DECLARED_EXCEPTIONS
    assert events[-1] == "sealed read" and events.count("sealed read") == 1, events
    assert report["test_labels"]["status"] == "ok"
    assert report["test_labels"]["label_counts"] == {"E": 3, "S": 2, "C": 0, "I": 2}
    assert len(sealing.ledger_entries()) == 1


def _calls_named(tree: ast.AST, name: str) -> list[ast.Call]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == name) or (
                isinstance(f, ast.Name) and f.id == name
            ):
                out.append(node)
    return out


def _owner(tree: ast.AST):
    """node -> name of the innermost function that contains it."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def owner(node):
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return None

    return owner


def test_only_read_sealed_label_stats_can_reach_the_sealed_labels():
    module = Path(inspect.getsourcefile(audit))
    sources = {
        "audit": module.read_text(encoding="utf-8"),
        "command": (module.parent / "commands" / "audit.py").read_text(encoding="utf-8"),
    }
    trees = {k: ast.parse(v) for k, v in sources.items()}
    owner = _owner(trees["audit"])
    reads = _calls_named(trees["audit"], "open_test_qrels")
    assert {owner(c) for c in reads} == {"read_sealed_label_stats"}
    assert _calls_named(trees["command"], "open_test_qrels") == []
    callers = _calls_named(trees["audit"], "read_sealed_label_stats")
    assert [owner(c) for c in callers] == ["run"]
    guarded = [
        node
        for node in ast.walk(trees["audit"])
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "include_test"
        and any(c in set(ast.walk(node)) for c in callers)
    ]
    assert guarded, "the sealed read is not behind `if include_test:`"
    for name, src in sources.items():  # no direct route into sealed/
        assert "sealed_dir" not in src and "us_test_qrels" not in src, name
    # nothing else in the package calls audit.run, so the flag is the only way in
    package = module.parent
    runners = [
        p.relative_to(package).as_posix()
        for p in package.rglob("*.py")
        if any(
            isinstance(c.func, ast.Attribute)
            and c.func.attr == "run"
            and isinstance(c.func.value, ast.Name)
            and c.func.value.id == "audit"
            for c in _calls_named(ast.parse(p.read_text(encoding="utf-8")), "run")
        )
    ]
    assert runners == ["commands/audit.py"], runners


def test_load_pairs_never_asks_for_test_labels(mini, monkeypatch):
    from esci_search import runs

    asked = []
    original = runs.labels
    monkeypatch.setattr(runs, "labels", lambda split: asked.append(split) or original(split))
    pairs = audit.load_pairs()
    assert asked == ["train", "dev"]
    assert pairs.filter(pl.col("split") == "test")["esci_label"].null_count() == len(MINI_TEST)


# ========================================== defects found in review 1 (fixed; regression guards)


def test_student_pair_lengths_use_the_shared_doc_template():
    """PAIR_TEMPLATES calls title_brand_color 'the served student's input', but the student reads
    text.doc_text(..., "tbc"), "Title. Brand: X. Color: Y.", built from text.clean_field output.
    On train+dev that template has p50 44 and 9.16% of pairs over 64 tokens, against the audit's
    p50 38 and 3.88% (the number the README uses to justify max_len 64)."""
    raw = ("p1", "Gluten Free Bread", "Acme", "white", None, None)
    query = "bread"
    pairs = pl.DataFrame({"query_id": [1], "query": [query], "product_id": ["p1"]})
    got = audit.pair_tokens(pairs, products_frame([raw]), WhitespaceTokenizer(), max_lens=(64,))
    fields = {"title": raw[1], "brand": raw[2], "color": raw[3]}
    served = text.doc_text({k: text.clean_field(v) for k, v in fields.items()}, "tbc")
    want = 3 + len(query.split()) + len(served.split())  # [CLS] q [SEP] d [SEP]
    assert got["title_brand_color"]["max"] == want, (
        f"audit counts {got['title_brand_color']['max']} tokens; the student's input "
        f"{served!r} has {want}"
    )


def test_report_has_test_candidate_product_missingness_and_tokens(mini):
    """Plan 2.2: 'Compute for the US test: the label mix, the per-query E-share, NaN and
    empty-string rates, and tokens per field.' The report has all-US and judged (train, dev and
    test pooled) populations, none restricted to the test candidates' products. On the real
    data the test products' NaN shares are brand 5.37%, color 31.35%, bullets 12.52%, description
    48.94% (n = 164,900), against 5.64 / 32.18 / 13.20 / 47.78% for the pooled judged set."""
    report = run_mini()
    n_test_products = len({p for _, _, p, _ in MINI_TEST})
    missing_ns = {
        k: v["n"] for k, v in report["missingness"].items() if isinstance(v, dict) and "n" in v
    }
    token_ns = {k: v["product_title"]["n"] for k, v in report["tokens"]["fields"].items()}
    assert n_test_products in missing_ns.values(), f"populations: {missing_ns}"
    assert n_test_products in token_ns.values(), f"populations: {token_ns}"


def test_fragment_agrees_with_the_evaluator_on_cluster_crediting(mini):
    """The evaluator: 'Protocol A headline numbers are per product, as the official metric is;
    the cluster-once number is a sensitivity row.' The README fragment tells readers the
    opposite ('Evaluation credits each cluster once')."""
    convention = " ".join((evaluator.__doc__ or "").split())
    assert "Protocol A headline numbers are per product" in convention
    fragment = audit.render_fragment(run_mini())
    assert "Evaluation credits each cluster once" not in fragment


def test_sealed_read_computes_only_what_plan_2_2_sanctions():
    """Plan 2.2 lists the labeled test statistics to compute: the label mix and the per-query
    E-share (the scaffold names the purpose stats:test-label-mix). The read also computes
    duplicate-label conflicts on test labels, split by title-only cluster: the numbers the
    builder's open question 1 (credit title-only clusters once or not) would be decided on."""
    # a and b are one content cluster with labels E and S: a conflict, if anything counted one.
    # The fix dropped the cluster map from the signature: the read no longer needs it.
    test_pairs = pl.DataFrame(
        {"query_id": [1, 1, 1], "product_id": ["a", "b", "c"], "esci_label": ["E", "S", "I"]}
    )
    out = audit.sealed_label_stats(test_pairs)
    assert "clusters" not in inspect.signature(audit.read_sealed_label_stats).parameters
    sanctioned = {"status", "label_counts", "label_mix", "exact_share"}
    extra = sorted(set(out) - sanctioned)
    assert extra == [], f"computed from sealed labels beyond plan 2.2: {extra}"


def test_write_outputs_keeps_the_json_record_when_a_renderer_fails(mini, monkeypatch, tmp_path):
    """write_outputs renders audit.md and the fragment before writing anything, so a renderer
    error after a ledgered --include-test read leaves no record of the read's numbers."""
    calls = []
    install_fake_read(monkeypatch, mini, calls)
    report = run_mini(include_test=True)
    assert calls == [audit.TEST_PURPOSE] and report["test_labels"]["status"] == "ok"

    def broken(report):
        raise RuntimeError("renderer bug")

    monkeypatch.setattr(audit, "render_fragment", broken)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError):
        audit.write_outputs(report, out / "results", out / "fragment.md")
    assert (out / "results" / "audit.json").exists(), "the sealed read's numbers were not saved"


def test_carried_over_test_section_matches_the_current_inputs(cli, mini, monkeypatch, tmp_path):
    """A run without --include-test copies the previous test section forward. Nothing records
    which inputs (or which cluster map) the section came from, so after the prepared data
    changes, the report pairs today's numbers with a stale test label mix."""
    calls = []
    install_fake_read(monkeypatch, mini, calls)
    cli(include_test=True)
    # the data is re-prepared: one more test query with two more candidates
    root = tmp_path / "esci-data-reprepared"
    build_mini(root, MINI_TEST + [(8, "kind bar", "p07", "E"), (8, "kind bar", "p09", "I")])
    monkeypatch.setenv("ESCI_DATA", str(root))
    report = cli(include_test=False)
    section = report["test_labels"]
    if section.get("status") == "ok":
        labeled = sum(section["label_counts"].values())
        assert labeled == report["splits"]["test"]["pairs"], (
            f"the carried test section describes {labeled} pairs; the test split now has "
            f"{report['splits']['test']['pairs']}"
        )


def test_second_include_test_run_does_not_read_again(cli, mini, monkeypatch):
    """The study guide: '--include-test ... is a ledgered read, run once' and 're-reading would
    add a ledger line for nothing'. The command prints the earlier count and reads again."""
    calls = []
    install_fake_read(monkeypatch, mini, calls)
    cli(include_test=True)
    cli(include_test=True)
    assert len(calls) == 1, f"{len(calls)} sealed reads; ledger: {sealing.ledger_entries()}"


def test_sealed_read_flag_cannot_be_abbreviated():
    """The audit parser keeps argparse's allow_abbrev=True, so any unambiguous prefix of
    --include-test (`--i`, `--inc`, `--include`) starts a ledgered read of the sealed labels."""
    parser = audit_parser()
    started = []
    for prefix in ("--i", "--inc", "--include"):
        try:
            if parser.parse_args(["audit", prefix]).include_test:
                started.append(prefix)
        except SystemExit:  # rejected: what a flag guarding a sealed read should do
            pass
    assert started == [], f"these prefixes start the sealed read: {started}"


def test_token_set_overlap_never_matches_empty_keys(mini):
    """token_set('!!!') == token_set('???') == '', so two unrelated punctuation-only (or emoji-only)
    queries count as one near-duplicate. Only test query 4 shares a real token set."""
    report = run_mini()
    td = {audit.token_set(data.normalize_query(q)) for _, q, *_ in MINI_TRAIN_DEV}
    test = {q: audit.token_set(data.normalize_query(query)) for q, query, *_ in MINI_TEST}
    want = sum(1 for key in test.values() if key and key in td)
    assert want == 1
    assert report["query_overlap"]["test_vs_train_dev_token_set"]["shared_queries"] == want


def test_empty_pattern_agrees_with_python_strip_for_every_python_whitespace():
    """The builder: 'Two regexes do these counts ... a test pins them to strip()/lower()'. Python's
    str.strip() also strips U+001C..U+001F; Rust's \\s does not, so the two definitions of empty
    differ (as do data.normalize_query, which uses str.split(), and the cluster key)."""
    spaces = [chr(c) for c in range(0x110000) if chr(c).isspace()]
    cases = [(s, v) for s in spaces for v in (s, f" {s} ", s * 3)]
    got = pl.Series([v for _, v in cases]).str.contains(audit.EMPTY_PATTERN).to_list()
    mismatches = sorted(
        {f"U+{ord(s):04X}" for (s, v), g in zip(cases, got) if g != (v.strip() == "")}
    )
    assert mismatches == []


# ================================================================== real data (prepared/ only)


have_prepared = all(
    (config.prepared_dir() / name).exists()
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet")
)
needs_prepared = pytest.mark.skipif(not have_prepared, reason="prepared files missing")


def published() -> dict:
    path = REPO / "results" / "audit.json"
    if not path.exists():
        pytest.skip("results/audit.json missing: run `uv run esci audit`")
    return json.loads(path.read_text(encoding="utf-8"))


def saved_clusters() -> pl.DataFrame:
    path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    if not path.exists():
        pytest.skip("run `uv run esci audit` first")
    return pl.read_parquet(path)


def judged_product_ids(*names: str) -> pl.DataFrame:
    prepared = config.prepared_dir()
    frames = [pl.read_parquet(prepared / name, columns=["product_id"]) for name in names]
    return pl.concat(frames).unique()


def token_set_by_hand(query_norm: str) -> str:
    return " ".join(sorted(set(re.findall(r"\w+", query_norm))))


@pytest.mark.data
@needs_prepared
def test_real_label_mix_exact_share_and_random_ndcg_recomputed():
    report = published()
    td = pl.read_parquet(config.prepared_dir() / "us_train_dev.parquet")
    for name, frame in (
        ("train", td.filter(pl.col("role") == "train")),
        ("dev", td.filter(pl.col("role") == "dev")),
        ("train_dev", td),
    ):
        counts = Counter(frame["esci_label"].to_list())
        assert {k: counts.get(k, 0) for k in LABELS} == report["label_mix"][name]["counts"]
        lists = defaultdict(list)
        for q, label in frame.select("query_id", "esci_label").iter_rows():
            lists[q].append(label)
        shares = sorted(Fraction(ls.count("E"), len(ls)) for ls in lists.values())
        published_quantiles = report["exact_share"][name]["quantiles"]
        for q in audit.QUANTILES:
            want = float(exact_quantile(shares, q))
            assert published_quantiles[f"p{q * 100:g}"] == pytest.approx(want)
        assert report["exact_share"][name]["mean"] == pytest.approx(
            float(sum(shares) / len(shares)), abs=1e-12
        )
        values = []
        for labels in lists.values():
            g = [PLAN_GAINS[x] for x in labels]
            ideal = math.fsum(x / math.log2(i + 2) for i, x in enumerate(sorted(g, reverse=True)))
            values.append(
                0.0 if ideal == 0 else math.fsum(g) / len(g) * harmonic_discounts(len(g)) / ideal
            )
        assert math.fsum(values) / len(values) == pytest.approx(
            report["random_ndcg"][name]["mean"], abs=1e-12
        )


@pytest.mark.data
@needs_prepared
def test_real_missingness_recomputed_from_parquet_statistics_and_polars():
    import pyarrow.parquet as pq

    report = published()
    path = config.prepared_dir() / "us_products.parquet"
    md = pq.ParquetFile(path).metadata
    nulls = Counter()
    for i in range(md.num_row_groups):
        for j in range(md.row_group(i).num_columns):
            column = md.row_group(i).column(j)
            nulls[column.path_in_schema] += column.statistics.null_count
    for f in audit.TEXT_FIELDS:
        stripped = pl.col(f).str.strip_chars()
        empty, placeholder = (
            pl.scan_parquet(path)
            .select(
                empty=(stripped == "").sum(),
                placeholder=stripped.str.to_lowercase().is_in(list(audit.PLACEHOLDERS)).sum(),
            )
            .collect(engine="streaming")
            .row(0)
        )
        pub = report["missingness"]["all"]["fields"][f]
        assert (nulls[f], empty, placeholder) == (pub["nan"], pub["empty"], pub["placeholder"]), f
    assert md.num_rows == report["missingness"]["all"]["n"] == 1_215_854


@pytest.mark.data
@needs_prepared
def test_real_catalog_has_no_characters_where_the_empty_rules_disagree():
    """U+001C..U+001F are whitespace to Python's strip() and split() but not to Rust's \\s. None
    occurs in the US catalog, so that disagreement moves no published count."""
    path = config.prepared_dir() / "us_products.parquet"
    hits = (
        pl.scan_parquet(path)
        .select([pl.col(f).str.contains(r"[\x1c-\x1f]").sum().alias(f) for f in audit.TEXT_FIELDS])
        .collect(engine="streaming")
        .row(0, named=True)
    )
    assert hits == {f: 0 for f in audit.TEXT_FIELDS}


@pytest.mark.data
@needs_prepared
def test_real_cluster_map_equals_an_unblocked_grouping():
    saved = saved_clusters()
    fields = list(audit.TEXT_FIELDS)

    def normalized(f):
        return pl.col(f).fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()

    keyed = (
        pl.scan_parquet(config.prepared_dir() / "us_products.parquet")
        .select(
            "product_id",
            *[normalized(f).hash(7).alias(f) for f in fields],
            rest_empty=pl.all_horizontal([normalized(f) == "" for f in fields[1:]]),
        )
        .collect(engine="streaming")
        .with_columns(
            mine=pl.col("product_id").min().over(fields),
            size=pl.len().over(fields).cast(pl.Int32),
        )
        .with_columns(flag=(pl.col("size") > 1) & pl.col("rest_empty"))
    )
    joined = keyed.join(saved, on="product_id", how="inner")
    assert joined.height == saved.height == 1_215_854
    assert joined.filter(pl.col("mine") != pl.col("cluster_id")).height == 0
    assert joined.filter(pl.col("size") != pl.col("cluster_size")).height == 0
    assert joined.filter(pl.col("flag") != pl.col("title_only_cluster")).height == 0


@pytest.mark.data
@needs_prepared
def test_real_duplicates_conflicts_and_overlap_recomputed():
    """Within-query duplicates, conflicts, split spanning and query overlap, with Python dicts and
    sets over the saved cluster map (itself checked against an unblocked grouping above)."""
    report = published()
    clusters = saved_clusters()
    cid = dict(zip(clusters["product_id"].to_list(), clusters["cluster_id"].to_list()))
    flag = dict(zip(clusters["cluster_id"].to_list(), clusters["title_only_cluster"].to_list()))
    prepared = config.prepared_dir()
    td = pl.read_parquet(prepared / "us_train_dev.parquet")
    test = pl.read_parquet(prepared / "us_test_candidates.parquet")
    rows = [
        (role, q, p, label)
        for q, p, label, role in td.select("query_id", "product_id", "esci_label", "role")
        .iter_rows()
    ]  # fmt: skip
    rows += [("test", q, p, None) for q, p in test.select("query_id", "product_id").iter_rows()]
    groups = defaultdict(list)
    for split, q, p, label in rows:
        groups[(split, q, cid[p])].append(label)
    d = report["duplicates"]
    for split in ("train", "dev", "test"):
        g = {k: v for k, v in groups.items() if k[0] == split}
        dup = {k: v for k, v in g.items() if len(v) >= 2}
        w = d["within_query"][split]
        assert (len(dup), sum(flag[k[2]] for k in dup), len({k[1] for k in dup})) == (
            w["duplicate_groups"],
            w["duplicate_groups_title_only"],
            w["queries_with_duplicates"],
        ), split
        assert sum(len(v) - 1 for v in g.values()) == w["excess_pairs"], split
    conflict = {
        k: v for k, v in groups.items() if k[0] != "test" and len(v) >= 2 and len(set(v)) >= 2
    }
    pub = d["conflicts"]["train_dev"]
    assert len(conflict) == pub["conflicting_groups"] == 127
    assert sum(flag[k[2]] for k in conflict) == pub["conflicting_groups_title_only"] == 91
    assert len({k[1] for k in conflict}) == pub["queries_with_conflict"] == 116
    sets = Counter("/".join(sorted(set(v), key=LABELS.index)) for v in conflict.values())
    assert dict(sets) == pub["label_sets"]
    # split spanning
    td_ids, te_ids = set(td["product_id"].to_list()), set(test["product_id"].to_list())
    judged = td_ids | te_ids
    members = defaultdict(set)
    for p, c in cid.items():
        members[c].add(p)
    multi = {c: m for c, m in members.items() if len(m) > 1}
    spanning = [c for c, m in multi.items() if m & td_ids and m & te_ids]
    twins = sum(1 for p in te_ids if (members[cid[p]] - {p}) & td_ids)
    span = d["split_span"]
    assert len(spanning) == span["spanning_clusters"] == 770
    across = sum(len(multi[c] & judged) >= 2 for c in spanning)
    assert across == span["spanning_clusters_across_ids"] == 655
    assert twins == span["test_products_with_other_id_twin_in_train_dev"] == 836
    assert len(td_ids & te_ids) == span["test_products_also_judged_in_train_dev"] == 34_756
    # query overlap, with the project's normalization and a token-set key of our own
    td_norm = {data.normalize_query(q) for q in td["query"].unique().to_list()}
    test_norm = [data.normalize_query(q) for q in test.unique("query_id")["query"].to_list()]
    overlap = report["query_overlap"]
    assert sum(q in td_norm for q in test_norm) == overlap["test_vs_train_dev"]["shared_queries"]
    td_keys = {token_set_by_hand(q) for q in td_norm}
    test_keys = [token_set_by_hand(q) for q in test_norm]
    shared = sum(k in td_keys for k in test_keys)
    assert shared == overlap["test_vs_train_dev_token_set"]["shared_queries"] == 22
    # no real query has an empty token set, so the empty-key defect does not touch the 22
    assert "" not in td_keys and "" not in test_keys


def _cached_tokenizer():
    hub = pytest.importorskip("huggingface_hub")
    tokenizers = pytest.importorskip("tokenizers")
    try:
        path = hub.hf_hub_download(audit.TOKENIZER, "tokenizer.json", local_files_only=True)
    except Exception:  # noqa: BLE001 - offline and not cached
        pytest.skip("cross-encoder tokenizer not cached")
    return tokenizers.Tokenizer.from_file(path)


def _cleaned(frame: pl.DataFrame, fields: dict[str, str]) -> pl.DataFrame:
    """text.clean_field over raw catalog columns: {cleaned name: raw column}."""
    return frame.select(
        "product_id",
        *[
            pl.Series(name, [text.clean_field(v) for v in frame[raw].to_list()], dtype=pl.String)
            for name, raw in fields.items()
        ],
    )


@pytest.mark.data
@needs_prepared
def test_real_tokenizer_json_counts_like_transformers_on_real_text():
    """load_tokenizer() skips transformers. Its counts must match AutoTokenizer's on real
    queries, titles and raw HTML descriptions, not only on the builder's five strings."""
    direct = _cached_tokenizer()
    try:
        from transformers import AutoTokenizer

        reference = AutoTokenizer.from_pretrained(audit.TOKENIZER, local_files_only=True)
    except Exception as e:  # noqa: BLE001 - transformers missing, or the model not cached
        pytest.skip(f"AutoTokenizer unavailable: {e}")
    prepared = config.prepared_dir()
    pairs = (
        pl.read_parquet(prepared / "us_train_dev.parquet", columns=["query", "product_id"])
        .sort("query", "product_id")
        .sample(n=3_000, seed=0)
    )
    products = (
        pl.scan_parquet(prepared / "us_products.parquet")
        .select("product_id", "product_title", "product_description")
        .join(pairs.lazy().select("product_id").unique(), on="product_id", how="semi")
        .collect()
    )
    joined = pairs.join(products, on="product_id", how="left")
    queries, titles = joined["query"].to_list(), joined["product_title"].to_list()
    descriptions = [d for d in joined["product_description"].to_list() if d]
    got = audit.token_counts(queries, direct, pairs_with=titles, special_tokens=True).tolist()
    assert got == [len(ids) for ids in reference(queries, titles)["input_ids"]]
    got = audit.token_counts(descriptions, direct).tolist()
    want = reference(descriptions, add_special_tokens=False)["input_ids"]
    assert got == [len(ids) for ids in want]


@pytest.mark.data
@needs_prepared
def test_real_student_pair_truncation_matches_the_shared_template():
    """Same dev pairs, same tokenizer: the audit's template (raw fields joined by spaces) against
    the one the student reads (text.doc_texts 'tbc' over text.clean_field output)."""
    tok = _cached_tokenizer()
    dev = audit.load_pairs().filter(pl.col("split") == "dev")
    products = config.prepared_dir() / "us_products.parquet"
    ours = audit.pair_tokens(dev, products, tok, max_lens=(64,))["title_brand_color"]
    raw = (
        pl.scan_parquet(products)
        .select("product_id", "product_title", "product_brand", "product_color")
        .filter(pl.col("product_id").is_in(dev["product_id"].unique().implode()))
        .collect()
    )
    clean = _cleaned(
        raw, {"title": "product_title", "brand": "product_brand", "color": "product_color"}
    )
    served = dev.select("query_id", "query", "product_id").join(clean, on="product_id", how="left")
    docs = text.doc_texts(served.select("title", "brand", "color"), "tbc")
    counts = audit.token_counts(served["query"], tok, pairs_with=docs, special_tokens=True)
    longest = (
        pl.DataFrame({"query_id": served["query_id"], "tokens": counts})
        .group_by("query_id")
        .agg(pl.col("tokens").max())["tokens"]
    )
    audit_share, served_share = ours["over_max_len"]["64"], float((counts > 64).mean())
    assert abs(served_share - audit_share) < 0.005, (
        f"dev pairs over 64 tokens: audit template {audit_share:.4f} (p50 {ours['p50']:.0f}, "
        f"longest per query p50 {ours['per_query_max']['p50']:.0f}); student template "
        f"{served_share:.4f} (p50 {audit.quantiles(counts, (0.5,))['p50']:.0f}, longest per query "
        f"p50 {audit.quantiles(longest.to_numpy(), (0.5,))['p50']:.0f})"
    )


@pytest.mark.data
@needs_prepared
def test_real_description_tokens_count_the_cleaned_text_models_read():
    """Field token counts are taken on raw text, HTML tags and entities included. The text layer
    every model template reads (text.clean_field, the 'tbcd' ablation included) strips them."""
    report = published()
    tok = _cached_tokenizer()
    judged = judged_product_ids("us_train_dev.parquet", "us_test_candidates.parquet")
    sample = (
        pl.scan_parquet(config.prepared_dir() / "us_products.parquet")
        .select("product_id", "product_description")
        .join(judged.lazy(), on="product_id", how="semi")
        .filter(pl.col("product_description").str.strip_chars() != "")
        .collect(engine="streaming")
        .sort("product_id")
        .sample(n=20_000, seed=0)
    )
    raw = sample["product_description"].to_list()
    cleaned = [c for c in map(text.clean_field, raw) if c]
    raw_p50 = audit.quantiles(audit.token_counts(raw, tok), (0.5,))["p50"]
    clean_p50 = audit.quantiles(audit.token_counts(cleaned, tok), (0.5,))["p50"]
    reported = report["tokens"]["fields"]["judged"]["product_description"]["p50"]
    # The sample reproduces the audit's raw number, now reported apart (fields_raw) since the fix.
    reported_raw = report["tokens"]["fields_raw"]["judged"]["product_description"]["p50"]
    assert abs(raw_p50 - reported_raw) / reported_raw < 0.05
    assert abs(clean_p50 - reported) / reported < 0.05, (
        f"judged description p50: reported {reported:.0f} (raw text), "
        f"{clean_p50:.0f} on the cleaned text models read"
    )


@pytest.mark.data
@needs_prepared
def test_real_report_has_a_test_candidate_product_population():
    """Plan 2.2 asks for NaN and empty-string rates for the US test; the report's populations are
    all US products and the pooled judged set."""
    report = published()
    test_ids = judged_product_ids("us_test_candidates.parquet")
    nulls = (
        pl.scan_parquet(config.prepared_dir() / "us_products.parquet")
        .select("product_id", *audit.TEXT_FIELDS)
        .join(test_ids.lazy(), on="product_id", how="semi")
        .select(pl.len().alias("n"), *[pl.col(f).null_count() for f in audit.TEXT_FIELDS])
        .collect(engine="streaming")
        .row(0, named=True)
    )
    n = nulls.pop("n")
    shares = {audit.SHORT_NAMES[f]: f"{100 * c / n:.2f}%" for f, c in nulls.items()}
    populations = {
        name: section["n"]
        for name, section in report["missingness"].items()
        if isinstance(section, dict) and "n" in section
    }
    assert n in populations.values(), (
        f"{n:,} test-candidate products (NaN {shares}) are not a reported population: {populations}"
    )


@pytest.mark.data
@needs_prepared
def test_real_report_is_internally_consistent():
    r = published()
    for split in ("train", "dev", "test"):
        w = r["duplicates"]["within_query"][split]
        assert (w["queries"], w["pairs"]) == (
            r["splits"][split]["queries"],
            r["splits"][split]["pairs"],
        )
    for name in ("train", "dev", "train_dev"):
        assert sum(r["label_mix"][name]["counts"].values()) == r["label_mix"][name]["pairs"]
        es = r["exact_share"][name]
        assert sum(es["histogram"].values()) == es["n_queries"]
    s = r["duplicates"]["summary"]
    removed = s["products_in_nonsingleton_clusters"] - s["nonsingleton_clusters"]
    assert removed == s["products_removed_by_dedup"]
    assert sum(s["size_histogram"].values()) == s["nonsingleton_clusters"]
    c = r["duplicates"]["conflicts"]
    for k in ("queries", "duplicate_groups", "conflicting_groups", "queries_with_conflict"):
        assert c["train_dev"][k] == c["train"][k] + c["dev"][k]
    judged = judged_product_ids("us_train_dev.parquet", "us_test_candidates.parquet").height
    assert r["missingness"]["judged"]["n"] == judged == 482_105
