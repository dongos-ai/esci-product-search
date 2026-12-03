"""Week-1 data audit: the numbers behind the README's Data section.

Agent-written (2026-10-28). Each function answers a question an interviewer will ask about the
data: the label mix, each query's share of Exact candidates (which fixes its random-ordering nDCG
and so its headroom), missing and empty fields, tokens per field (which set max_len and, through
the FLOP model, the latency budget), content-duplicate products, query overlap between splits, and
the query-source mix. docs/study/audit.md derives each one.

Everything is computed from ESCI_DATA/prepared: train and dev with labels, test candidates without
them (query text, product ids and `source` are not labels). Token counts are taken on the text the
models read, built by esci_search.text (cleaned fields, the shared document template). The test
labels are read only by read_sealed_label_stats(), through
sealing.open_test_qrels("stats:test-label-mix"), which logs the read. Only
`esci audit --include-test` calls it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, text

LABELS = ("E", "S", "C", "I")
SPLITS = ("train", "dev", "test")
LABELED = ("train", "dev", "train_dev")  # train_dev pools the two labeled splits

# Reddy et al. 2022, Table 3: Task 1 (the small version), all three locales, train + public test.
PAPER_TASK1_MIX = {"E": 0.4372, "S": 0.3433, "C": 0.0513, "I": 0.1682}

TEXT_FIELDS = (
    "product_title",
    "product_brand",
    "product_color",
    "product_bullet_point",
    "product_description",
)
SHORT_NAMES = {
    "product_title": "title",
    "product_brand": "brand",
    "product_color": "color",
    "product_bullet_point": "bullet points",
    "product_description": "description",
}

# NaN share over all 1,814,924 product rows, every locale, empty strings not counted (HF
# datasets-server statistics for milistu/amazon-esci-data; research note F16).
PUBLISHED_NAN_SHARE = {
    "product_title": 0.0,
    "product_brand": 0.079,
    "product_color": 0.381,
    "product_bullet_point": 0.168,
    "product_description": 0.484,
}

# Literal stand-ins for a missing value, matched after strip and lowercase. Counted on their own,
# never folded into "missing": they reach the model as text.
PLACEHOLDERS = ("nan", "none", "null", "n/a", "na", "-", ".")
# Whitespace as Python defines it (str.isspace, strip, split): Unicode White_Space plus the C0
# separators U+001C..U+001F. Polars' regex \s is White_Space only, so the four are added. Then
# "empty" and the cluster key agree with text.clean_field and data.normalize_query, which split
# on Python whitespace. The two tests below are regexes so that they count without materializing
# a stripped or lowercased copy of a column.
_SPACE = r"[\s\x1c-\x1f]"
EMPTY_PATTERN = rf"^{_SPACE}*$"
PLACEHOLDER_PATTERN = (
    rf"(?i)^{_SPACE}*(?:" + "|".join(re.escape(p) for p in PLACEHOLDERS) + rf"){_SPACE}*$"
)

QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
TOKEN_QUANTILES = (0.5, 0.9, 0.99)
MAX_LENS = (32, 48, 64, 96, 128, 256, 512)

# The document side of each query + document pair the audit measures, by name. ("raw", columns):
# the catalog columns as stored, joined by single spaces, missing ones skipped. ("text", name):
# text.doc_texts(name) with labels over cleaned fields, the string the text layer feeds a model.
PAIR_TEMPLATES = {
    # The raw title: the L2 anchor and the L4 README recipe read it, as they reproduce numbers.
    "title": ("raw", ("product_title",)),
    # "Title. Brand: X. Color: Y.": the cross-encoder default (plan 2.4, stage 0), which the
    # served student reads at training and serving time.
    "title_brand_color": ("text", "tbc"),
}

# Plan section 2.2: above this share of test queries seen in train/dev, the novel-query subset
# becomes the primary test metric.
NOVEL_QUERY_RULE = 0.01

TOKENIZER = "cross-encoder/ms-marco-MiniLM-L6-v2"
SAMPLE_SIZE = 200_000
SAMPLE_SEED = 0
TEST_PURPOSE = "stats:test-label-mix"

PREPARED_INPUTS = ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet")
# The test section depends on these prepared files only: the candidates the labels are joined to.
TEST_INPUTS = ("us_test_candidates.parquet",)
# Bump when the test section's keys change; a saved section of another schema is not carried over.
TEST_SECTION_SCHEMA = 2
TEST_SECTION_KEYS = (
    "status",
    "schema",
    "purpose",
    "read_utc",
    "inputs",
    "label_counts",
    "label_mix",
    "exact_share",
)

_CHUNK = 10_000  # texts per tokenizer call: bounds the memory held by Encoding objects
_BATCH_ROWS = 100_000  # catalog rows per read: bounds the memory held by a text column

# Histogram bins for a query's Exact share k/n. 0 and 1 get bins of their own: a query with no
# Exact drops out of Exact-based metrics, and one with only Exacts scores 1 under any ordering.
EXACT_SHARE_BINS = ("0", *(f"({b / 10:g}, {(b + 1) / 10:g}]" for b in range(9)), "(0.9, 1)", "1")


# ------------------------------------------------------------------------------------ helpers


def _lazy(frame) -> pl.LazyFrame:
    """A LazyFrame from a LazyFrame, a DataFrame or a parquet path."""
    if isinstance(frame, pl.LazyFrame):
        return frame
    if isinstance(frame, pl.DataFrame):
        return frame.lazy()
    return pl.scan_parquet(frame)


def _batches(products, columns: Iterable[str], ids: pl.Series | None = None):
    """The catalog's columns in row batches, optionally restricted to product ids.

    A parquet path is read _BATCH_ROWS rows at a time, so a full-catalog scan holds one slice of a
    text column, not the column (polars' parquet reader decodes whole columns: 2.5 GB vs 1.1 GB
    peak for the token counts here). An in-memory frame is one batch.
    """
    columns = list(dict.fromkeys(["product_id", *columns] if ids is not None else columns))
    if isinstance(products, (pl.DataFrame, pl.LazyFrame)):
        frames = [_lazy(products).select(columns).collect()]
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        reader = pq.ParquetFile(products).iter_batches(batch_size=_BATCH_ROWS, columns=columns)
        frames = (pl.from_arrow(batch) for batch in reader)
    try:
        for frame in frames:
            yield frame if ids is None else frame.filter(pl.col("product_id").is_in(ids.implode()))
    finally:
        if not isinstance(products, (pl.DataFrame, pl.LazyFrame)):
            pa.default_memory_pool().release_unused()  # hand Arrow's cached pages back to the OS


def _series(values, column: str) -> pl.Series:
    if isinstance(values, pl.LazyFrame):
        values = values.select(column).collect()
    if isinstance(values, pl.DataFrame):
        return values[column]
    if isinstance(values, pl.Series):
        return values
    return pl.Series(column, list(values), dtype=pl.String)


def _qname(q: float) -> str:
    return f"p{q * 100:g}"


def quantiles(values, qs: Iterable[float] = QUANTILES) -> dict[str, float | None]:
    """Inverted-CDF quantiles: the smallest observed value with at least a share q of the data at
    or below it. Every reported quantile is a value that occurs, such as a real token count."""
    qs = tuple(qs)
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {_qname(q): None for q in qs}
    return {_qname(q): float(v) for q, v in zip(qs, np.quantile(x, qs, method="inverted_cdf"))}


# ---------------------------------------------------------------------------------- labels


def label_counts(labels) -> dict[str, int]:
    """Count of each ESCI label. A null or unknown label raises: it means a broken join upstream."""
    s = _series(labels, "esci_label")
    if s.null_count():
        raise ValueError(f"{s.null_count()} null labels")
    counts = {label: int(n) for label, n in s.value_counts().iter_rows()}
    unknown = sorted(set(counts) - set(LABELS))
    if unknown:
        raise ValueError(f"unknown labels {unknown}")
    return {label: counts.get(label, 0) for label in LABELS}


def label_mix(labels) -> dict[str, float]:
    """Share of E, S, C and I.

    Compare it with the paper's Task-1 mix (E 43.72 / S 34.33 / C 5.13 / I 16.82), which pools all
    three locales and the train and public-test splits. This one is US only, per split.
    """
    counts = label_counts(labels)
    n = sum(counts.values())
    if n == 0:
        raise ValueError("no labels")
    return {label: c / n for label, c in counts.items()}


def _share_bins(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Index of k/n in EXACT_SHARE_BINS, in integer arithmetic.

    A share of exactly 0.3 then lands in (0.2, 0.3] by construction, not by float rounding
    (0.1 * 3 is 0.30000000000000004).
    """
    upper = -(-10 * k // n)  # ceil(10k / n), which is 1..10 when 0 < k < n
    return np.where(k == 0, 0, np.where(k == n, 11, upper))


def per_query_exact(pairs) -> pl.DataFrame:
    """query_id, n (judged candidates), n_exact and exact_share, one row per query."""
    return (
        _lazy(pairs)
        .group_by("query_id")
        .agg(n=pl.len(), n_exact=(pl.col("esci_label") == "E").sum())
        .with_columns(exact_share=pl.col("n_exact") / pl.col("n"))
        .sort("query_id")
        .collect()
    )


def exact_share_per_query(pairs) -> dict:
    """Distribution of each query's share of Exact candidates (quantiles plus a histogram).

    It sets each query's random-ordering nDCG, and so how much headroom each query has: with m
    Exacts among n candidates and the other gains near 0, random nDCG is about (m/n) H(n) / H(m),
    where H(j) sums the first j position discounts (docs/study/audit.md).
    """
    per_query = per_query_exact(pairs)
    if per_query.height == 0:
        raise ValueError("no queries")
    n = per_query["n"].to_numpy().astype(np.int64)
    k = per_query["n_exact"].to_numpy().astype(np.int64)
    share = k / n
    counts = np.bincount(_share_bins(k, n), minlength=len(EXACT_SHARE_BINS))
    return {
        "n_queries": int(n.size),
        "mean": float(share.mean()),
        "quantiles": quantiles(share),
        "queries_without_exact": int((k == 0).sum()),
        "queries_all_exact": int((k == n).sum()),
        "candidates_per_query": quantiles(n),
        "histogram": {b: int(c) for b, c in zip(EXACT_SHARE_BINS, counts)},
    }


def random_ndcg_per_query(pairs, gain_table: str = "linear_corrected") -> dict:
    """Closed-form random-ordering nDCG of each query's full judged list, and its distribution.

    evaluator.py is the only implementation of every metric, so this calls
    evaluator.expected_random_ndcg rather than re-deriving it. While that is still a stub, the
    result says so instead of failing.
    """
    from esci_search import evaluator

    gains = evaluator.GAINS[gain_table]
    lists = _lazy(pairs).group_by("query_id").agg(pl.col("esci_label")).sort("query_id").collect()
    label_lists = lists["esci_label"].to_list()
    values = []
    try:
        for labels in label_lists:
            values.append(float(evaluator.expected_random_ndcg([gains[label] for label in labels])))
    except NotImplementedError:
        return {
            "status": "skipped",
            "note": "evaluator.expected_random_ndcg is not implemented yet; "
            "re-run `esci audit` once it is",
        }
    x = np.asarray(values)
    return {
        "status": "ok",
        "gain_table": gain_table,
        "n_queries": int(x.size),
        "mean": float(x.mean()),
        "quantiles": quantiles(x),
        # IDCG = 0 (every candidate Irrelevant): the evaluator scores 0.0 and the mean keeps it.
        "queries_with_zero_idcg": sum(
            all(gains[label] == 0.0 for label in ls) for ls in label_lists
        ),
    }


# ---------------------------------------------------------------------------- missing fields


def field_missingness(
    products, fields: Iterable[str] = TEXT_FIELDS, ids: pl.Series | None = None
) -> dict:
    """Per text field, the share that is NaN AND the share that is empty or whitespace.

    The published rates (description ~48%, color ~38%, bullets ~17%, brand ~8%) count NaN only,
    over all 1.81M rows. These are US only and count three things separately: NaN (null in
    parquet), a string that is empty once whitespace is stripped, and a literal placeholder such as
    "N/A" (PLACEHOLDERS). A model sees the first two as no text; the third reaches it as text.
    Values the text layer's cleaning empties (markup only) are counted by run(), from the token
    counts. products: a parquet path or a frame; ids, if given, restricts the count to those
    products.
    """
    out: dict = {"n": None, "fields": {}}
    for f in fields:  # one column at a time, in row batches
        n = nan = empty = placeholder = 0
        for batch in _batches(products, [f], ids):
            column = batch[f]
            n += batch.height
            nan += column.null_count()
            empty += int(column.str.contains(EMPTY_PATTERN).sum())
            placeholder += int(column.str.contains(PLACEHOLDER_PATTERN).sum())
        if n == 0:
            raise ValueError("no products")
        out["n"] = n
        out["fields"][f] = {
            "nan": nan,
            "empty": empty,
            "placeholder": placeholder,
            "nan_share": nan / n,
            "empty_share": empty / n,
            "missing_share": (nan + empty) / n,
            "placeholder_share": placeholder / n,
        }
    return out


# ------------------------------------------------------------------------------------ tokens


def load_tokenizer(name: str = TOKENIZER):
    """The model repo's own tokenizer.json, as a Rust `tokenizers.Tokenizer`.

    transformers builds its fast tokenizer from this same file (checked for this model: identical
    normalizer, pre-tokenizer, vocab and pair template), but importing it pulls in torch, which
    costs ~10 s and ~0.5 GB here. A repo without tokenizer.json falls back to AutoTokenizer.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from tokenizers import Tokenizer

    try:
        return Tokenizer.from_file(hf_hub_download(name, "tokenizer.json"))
    except EntryNotFoundError:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(name)


def _counting_backend(tokenizer):
    """The tokenizer's fast (Rust) backend, copied, with truncation and padding switched off.

    Counting must see the full length, and the copy leaves the caller's tokenizer untouched. An
    object that only has encode_batch (the tests' stand-in) is used as it is.
    """
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    if hasattr(backend, "to_str"):
        backend = type(backend).from_str(backend.to_str())
        backend.no_truncation()
        backend.no_padding()
    return backend


def tokenizer_sha256(tokenizer) -> str | None:
    """sha256 of the serialized fast tokenizer (vocab, normalizer, templates), to pin it."""
    backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
    if not hasattr(backend, "to_str"):
        return None
    return hashlib.sha256(backend.to_str().encode("utf-8")).hexdigest()


def token_counts(texts, tokenizer, *, pairs_with=None, special_tokens: bool = False) -> np.ndarray:
    """Token count of each text, or of each (text, pairs_with) pair. Nothing is truncated.

    texts and pairs_with are lists or polars Series; they become Python strings one chunk at a
    time, so a column of bullet points is never held twice. special_tokens=True adds what the model
    adds: [CLS] x [SEP] for one text, [CLS] q [SEP] d [SEP] for a pair.
    """
    backend = _counting_backend(tokenizer)
    # encode_batch_fast skips character offsets, which a count does not need.
    encode = getattr(backend, "encode_batch_fast", None) or backend.encode_batch
    out = np.zeros(len(texts), dtype=np.int32)
    for start in range(0, len(texts), _CHUNK):
        chunk = list(texts[start : start + _CHUNK])
        if pairs_with is not None:
            chunk = list(zip(chunk, pairs_with[start : start + _CHUNK]))
        out[start : start + len(chunk)] = [
            len(e) for e in encode(chunk, add_special_tokens=special_tokens)
        ]
    return out


def _token_summary(counts: np.ndarray) -> dict:
    return {
        "n": int(counts.size),
        "mean": float(counts.mean()) if counts.size else None,
        **quantiles(counts, TOKEN_QUANTILES),
        "max": int(counts.max()) if counts.size else None,
    }


_CLEAN_NAMES = {raw: name for name, raw in text.PRODUCT_FIELDS.items()}  # product_title -> title


def clean_products(frame: pl.DataFrame, names: Iterable[str]) -> pl.DataFrame:
    """text.product_frame() columns for these raw catalog rows: product_id and each named field
    (title, brand, color, bullets, description), "" where empty.

    Each value goes through the function product_frame() applies to its column (clean_bullets for
    bullets, clean_field otherwise), so the strings are the ones every model reads. Cleaning only
    the rows a statistic needs, a batch at a time, keeps the audit off the shared products_clean
    cache: no rebuild, and no full-catalog frame in memory.
    """
    columns = {"product_id": frame["product_id"]}
    for name in names:
        clean = text.clean_bullets if name == "bullets" else text.clean_field
        values = frame[text.PRODUCT_FIELDS[name]].to_list()
        columns[name] = pl.Series(name, [clean(v) for v in values], dtype=pl.String)
    return pl.DataFrame(columns)


def field_token_counts(
    products,
    tokenizer,
    ids: pl.Series | None = None,
    fields: Iterable[str] = TEXT_FIELDS,
    clean: bool = True,
) -> pl.DataFrame:
    """product_id and each field's token count (no special tokens), null where the field is empty.

    clean=True counts the text the models read (clean_products: HTML tags, entities and invisible
    characters removed), and a field is empty when nothing is left once cleaned. clean=False counts
    the parquet value as stored, and a field is empty when it is NaN or whitespace only. One row
    per product, read in row batches; products and ids as in field_missingness.
    """
    fields = tuple(fields)
    parts = []
    for batch in _batches(products, ["product_id", *fields], ids):
        if clean:
            cleaned = clean_products(batch, [_CLEAN_NAMES[f] for f in fields])
            texts = {f: cleaned[_CLEAN_NAMES[f]] for f in fields}
            present = {f: texts[f] != "" for f in fields}
        else:
            texts = {f: batch[f] for f in fields}
            present = {
                f: batch[f].str.contains(EMPTY_PATTERN).not_().fill_null(False) for f in fields
            }
        columns = {"product_id": batch["product_id"]}
        for f in fields:
            counts = np.zeros(batch.height, dtype=np.int32)
            counts[present[f].to_numpy()] = token_counts(texts[f].filter(present[f]), tokenizer)
            columns[f] = (
                pl.DataFrame({"n": counts, "present": present[f]})
                .select(pl.when("present").then("n").alias(f))
                .to_series()
            )
        parts.append(pl.DataFrame(columns))
    schema = {"product_id": pl.String, **{f: pl.Int32 for f in fields}}
    return pl.concat(parts) if parts else pl.DataFrame(schema=schema)


def summarize_field_tokens(counts: pl.DataFrame, ids: pl.Series | None = None) -> dict[str, dict]:
    """n, mean, p50/p90/p99 and max per field of a field_token_counts() table, over the products
    in ids (every row if None). Empty fields are left out: missingness is reported on its own."""
    if ids is not None:
        counts = counts.filter(pl.col("product_id").is_in(ids.implode()))
    return {
        f: _token_summary(counts[f].drop_nulls().to_numpy())
        for f in counts.columns
        if f != "product_id"
    }


def tokens_per_field(
    products,
    tokenizer,
    fields: Iterable[str] = TEXT_FIELDS,
    ids: pl.Series | None = None,
    clean: bool = True,
) -> dict[str, dict]:
    """p50/p90/p99 token counts per field, using the cross-encoder's tokenizer.

    Counts exclude special tokens and cover the non-empty values only, on the cleaned text the
    models read unless clean=False (field_token_counts). This sets max_len, and through the FLOP
    model (K x tokens x ~22 MFLOP) the latency budget. products and ids as in field_missingness.
    """
    return summarize_field_tokens(field_token_counts(products, tokenizer, ids, fields, clean))


def largest_difference(a: dict, b: dict) -> dict:
    """The largest |a - b| over the fields and p50/p90/p99 of two tokens_per_field() results:
    how far a sample's token quantiles sit from a full population's."""
    diffs = [
        (abs(a[f][q] - b[f][q]), f, q)
        for f in a
        for q in ("p50", "p90", "p99")
        if a[f][q] is not None and b[f][q] is not None
    ]
    if not diffs:
        return {"max_abs_diff": None, "field": None, "quantile": None}
    d, f, q = max(diffs)
    return {"max_abs_diff": d, "field": f, "quantile": q}


def add_cleaning_empties(missing: dict, tokens: dict) -> None:
    """Add, per field of a field_missingness() result, the values the models see as empty.

    tokens is tokens_per_field() over the same products: its n counts the values with text left
    after cleaning. empty_after_cleaning = NaN + empty + emptied_by_cleaning, the last being values
    with only markup or invisible characters (an HTML-only description).
    """
    n = missing["n"]
    for f, m in missing["fields"].items():
        empty = n - tokens[f]["n"]
        emptied = empty - m["nan"] - m["empty"]
        if emptied < 0:  # an empty raw value always cleans to "": the definitions disagree
            raise ValueError(f"{f}: {-emptied} values are empty raw but not once cleaned")
        m["empty_after_cleaning"] = empty
        m["empty_after_cleaning_share"] = empty / n
        m["emptied_by_cleaning"] = emptied


def document_text(fields: Iterable[str]) -> pl.Expr:
    """Fields joined by single spaces, skipping NaN and whitespace-only ones."""
    parts = [
        pl.when(pl.col(f).str.contains(EMPTY_PATTERN)).then(None).otherwise(pl.col(f))
        for f in fields
    ]
    return pl.concat_str(parts, separator=" ", ignore_nulls=True).fill_null("")


def pair_documents(products, ids: pl.Series, templates: dict = PAIR_TEMPLATES) -> pl.DataFrame:
    """product_id and one document string per template (PAIR_TEMPLATES), for the products in ids.

    A "raw" template joins catalog columns as stored (document_text). A "text" template is
    text.doc_texts over clean_products(): the shared field template, byte for byte.
    """
    raw = [f for kind, spec in templates.values() if kind == "raw" for f in spec]
    names = [n for kind, spec in templates.values() if kind == "text" for n in text.TEMPLATES[spec]]
    names = list(dict.fromkeys(names))
    columns = list(dict.fromkeys(["product_id", *raw, *(text.PRODUCT_FIELDS[n] for n in names)]))
    frame = (
        _lazy(products).filter(pl.col("product_id").is_in(ids.implode())).select(columns).collect()
    )
    cleaned = clean_products(frame, names)
    docs = {"product_id": frame["product_id"]}
    for name, (kind, spec) in templates.items():
        if kind == "raw":
            docs[name] = frame.select(document_text(spec)).to_series().alias(name)
        elif kind == "text":
            docs[name] = text.doc_texts(cleaned, spec, labels=True).alias(name)
        else:
            raise ValueError(f"template {name!r}: unknown kind {kind!r}")
    return pl.DataFrame(docs)


def pair_tokens(
    pairs, products, tokenizer, templates: dict = PAIR_TEMPLATES, max_lens=MAX_LENS
) -> dict:
    """Tokens of the cross-encoder input [CLS] query [SEP] document [SEP], per document template.

    Reports quantiles, the share of pairs longer than each candidate max_len (those get
    truncated), and the per-query maximum: one query's candidates are scored as one padded batch,
    so the batch length, and the compute, follow the longest pair in it. Also the query alone.
    """
    pairs = _lazy(pairs).select("query_id", "query", "product_id").collect()
    docs = pair_documents(products, pairs["product_id"].unique(), templates)
    missing = pairs.join(docs, on="product_id", how="anti").height
    if missing:
        raise ValueError(f"{missing} pairs name a product missing from the catalog")
    joined = pairs.join(docs, on="product_id", how="left")
    out: dict = {}
    for name in templates:
        counts = token_counts(
            joined["query"], tokenizer, pairs_with=joined[name], special_tokens=True
        )
        per_query_max = (
            pl.DataFrame({"query_id": joined["query_id"], "tokens": counts})
            .group_by("query_id")
            .agg(pl.col("tokens").max())["tokens"]
            .to_numpy()
        )
        out[name] = {
            **_token_summary(counts),
            "over_max_len": {str(m): float((counts > m).mean()) for m in max_lens},
            "per_query_max": _token_summary(per_query_max),
        }
    distinct = pairs.select("query_id", "query").unique(subset="query_id")
    out["query"] = _token_summary(token_counts(distinct["query"], tokenizer))
    return out


def sample_product_ids(products, n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> pl.Series:
    """A uniform sample of n product ids, without replacement.

    The ids are sorted before sampling, so the sample depends only on the set of ids and the seed,
    not on the catalog's row order.
    """
    ids = _lazy(products).select("product_id").collect()["product_id"].sort()
    if n >= ids.len():
        return ids
    rng = np.random.default_rng(seed)
    return ids.gather(np.sort(rng.choice(ids.len(), size=n, replace=False)))


# -------------------------------------------------------------------------------- duplicates


def _normalized(column: str) -> pl.Expr:
    """NaN becomes empty, every run of whitespace (_SPACE) becomes one space, and the ends are
    stripped."""
    space_runs = pl.col(column).fill_null("").str.replace_all(rf"{_SPACE}+", " ")
    return space_runs.str.strip_chars(" ").alias(column)


def cluster_products(products, fields: Iterable[str] = TEXT_FIELDS) -> pl.DataFrame:
    """product_id, cluster_id, cluster_size and title_only_cluster for every product.

    Products share a cluster when every text field is identical after _normalized(). Identical
    content needs an identical title, so only products whose normalized title is shared are
    compared on all fields (blocking). The exact grouping then runs on a few percent of the
    catalog, and no step holds more than one full text column. cluster_id is the smallest
    product_id in the cluster, so it does not depend on row order.

    title_only_cluster marks a cluster of two or more whose members have no text but the title
    (152 products titled "Episode 1"). Those are identical to a text model, not necessarily the
    same product, so the report counts them apart.
    """
    fields = tuple(fields)
    if fields[0] != "product_title":
        raise ValueError("the title must come first: it is the blocking key")
    lf = _lazy(products)
    titles = lf.select("product_id", _normalized("product_title")).collect()
    if titles["product_id"].is_duplicated().any():
        raise ValueError("product_id is not unique in the catalog")
    blocked = titles.filter(pl.col("product_title").is_duplicated())["product_id"]
    content = pl.concat(
        [
            b.select("product_id", *map(_normalized, fields))
            for b in _batches(products, fields, blocked)
        ]
    )
    members = (
        content.group_by(list(fields))
        .agg(
            cluster_id=pl.col("product_id").min(),
            member=pl.col("product_id"),
            cluster_size=pl.len(),
        )
        .with_columns(
            title_only_cluster=(pl.col("cluster_size") > 1)
            & (pl.all_horizontal([pl.col(f) == "" for f in fields[1:]]) if fields[1:] else True)
        )
        .explode("member")
        .select(
            pl.col("member").alias("product_id"), "cluster_id", "cluster_size", "title_only_cluster"
        )
    )
    return (
        titles.select("product_id")
        .join(members, on="product_id", how="left")
        .with_columns(
            cluster_id=pl.coalesce("cluster_id", "product_id"),
            cluster_size=pl.col("cluster_size").fill_null(1).cast(pl.Int32),
            title_only_cluster=pl.col("title_only_cluster").fill_null(False),
        )
        .sort("product_id")
    )


def _title_only(clusters: pl.DataFrame) -> pl.Expr:
    """The title_only_cluster flag, or False for a cluster map saved without it."""
    if "title_only_cluster" in clusters.columns:
        return pl.col("title_only_cluster")
    return pl.lit(False).alias("title_only_cluster")


def cluster_summary(clusters: pl.DataFrame) -> dict:
    """Cluster count, products in clusters of two or more, and the size distribution."""
    per_cluster = clusters.group_by("cluster_id").agg(
        size=pl.len(), title_only=_title_only(clusters).first()
    )
    sizes = per_cluster["size"].to_numpy()
    multi = sizes[sizes > 1]
    title_only = per_cluster.filter("title_only")
    return {
        "products": int(clusters.height),
        "clusters": int(sizes.size),
        "nonsingleton_clusters": int(multi.size),
        "products_in_nonsingleton_clusters": int(multi.sum()),
        "products_removed_by_dedup": int(clusters.height - sizes.size),
        "title_only_clusters": int(title_only.height),
        "products_in_title_only_clusters": int(title_only["size"].sum()),
        "largest_cluster": int(sizes.max()) if sizes.size else 0,
        "size_histogram": {
            "2": int((multi == 2).sum()),
            "3-5": int(((multi >= 3) & (multi <= 5)).sum()),
            "6-10": int(((multi >= 6) & (multi <= 10)).sum()),
            "11+": int((multi >= 11).sum()),
        },
    }


def _with_clusters(pairs, clusters: pl.DataFrame) -> pl.DataFrame:
    """pairs with each product's cluster_id and title_only_cluster flag."""
    flags = clusters.select("product_id", "cluster_id", _title_only(clusters))
    out = _lazy(pairs).collect().join(flags, on="product_id", how="left")
    missing = out["cluster_id"].null_count()
    if missing:
        raise ValueError(f"{missing} judged pairs name a product missing from the catalog")
    return out


def cluster_split_span(clusters: pl.DataFrame, pairs) -> dict:
    """How content-duplicate clusters connect train/dev candidates with test candidates.

    A cluster spans the split when one member is judged in train or dev and one is judged in test.
    "Across ids" means two different products make that link. The same product judged in both
    splits, for different queries, is ordinary catalog reuse and is counted on its own line.
    """
    pairs = _lazy(pairs).select("split", "product_id").collect()
    td_ids = pairs.filter(pl.col("split") != "test")["product_id"].unique()
    test_ids = pairs.filter(pl.col("split") == "test")["product_id"].unique()
    judged = clusters.with_columns(
        td=pl.col("product_id").is_in(td_ids.implode()),
        test=pl.col("product_id").is_in(test_ids.implode()),
    )
    per_cluster = (
        judged.filter(pl.col("cluster_size") > 1)
        .group_by("cluster_id")
        .agg(
            n_td=pl.col("td").sum().cast(pl.Int64),
            n_test=pl.col("test").sum().cast(pl.Int64),
            n_judged=(pl.col("td") | pl.col("test")).sum().cast(pl.Int64),
        )
    )
    spanning = per_cluster.filter((pl.col("n_td") >= 1) & (pl.col("n_test") >= 1))
    test_side = (
        judged.filter(pl.col("test"))
        .join(per_cluster.select("cluster_id", "n_td"), on="cluster_id", how="left")
        .with_columns(other_td=pl.col("n_td").fill_null(0) - pl.col("td").cast(pl.Int64))
    )
    return {
        "train_dev_products": int(td_ids.len()),
        "test_products": int(test_ids.len()),
        "nonsingleton_clusters_with_judged_products": int(
            per_cluster.filter(pl.col("n_judged") >= 1).height
        ),
        "spanning_clusters": int(spanning.height),
        "spanning_clusters_across_ids": int(spanning.filter(pl.col("n_judged") >= 2).height),
        "test_products_also_judged_in_train_dev": int(
            judged.filter(pl.col("td") & pl.col("test")).height
        ),
        "test_products_with_other_id_twin_in_train_dev": int(
            test_side.filter(pl.col("other_td") >= 1).height
        ),
    }


def within_query_duplicates(pairs, clusters: pl.DataFrame) -> dict:
    """Per split: judged candidate lists that hold two or more products from one cluster.

    Crediting each cluster once collapses each such group to one item; excess_pairs counts the rows
    that removes. Needs no labels, so it runs on test candidates too.
    """
    groups = (
        _with_clusters(pairs, clusters)
        .group_by("split", "query_id", "cluster_id")
        .agg(n=pl.len(), title_only=pl.col("title_only_cluster").first())
    )
    out = {}
    for split in SPLITS:
        g = groups.filter(pl.col("split") == split)
        if g.height == 0:
            continue
        dup = g.filter(pl.col("n") >= 2)
        queries = g["query_id"].n_unique()
        out[split] = {
            "queries": int(queries),
            "pairs": int(g["n"].sum()),
            "duplicate_groups": int(dup.height),
            "duplicate_groups_title_only": int(dup["title_only"].sum()),
            "queries_with_duplicates": int(dup["query_id"].n_unique()),
            "queries_with_duplicates_share": dup["query_id"].n_unique() / queries,
            "excess_pairs": int(g["n"].sum() - g.height),
        }
    return out


def label_conflicts(pairs, clusters: pl.DataFrame) -> dict:
    """Per labeled split: one query's judged products from one cluster that carry different labels.

    A model that reads only product text gives content-identical products identical scores, so a
    conflict is a disagreement no text ranker can resolve; the tie-aware metric gives such a tie
    its expected credit. In a title-only cluster it can be a real difference the text lacks (two
    shows' "Episode 1"), so those are counted apart. Rows without a label (test candidates before
    --include-test) are skipped.
    """
    x = _with_clusters(pairs, clusters).filter(pl.col("esci_label").is_not_null())
    groups = x.group_by("split", "query_id", "cluster_id").agg(
        n=pl.len(),
        labels=pl.col("esci_label").unique(),
        title_only=pl.col("title_only_cluster").first(),
    )
    out = {}
    for split in SPLITS:
        queries = x.filter(pl.col("split") == split)["query_id"].n_unique()
        if queries == 0:
            continue
        dup = groups.filter((pl.col("split") == split) & (pl.col("n") >= 2))
        conflict = dup.filter(pl.col("labels").list.len() >= 2)
        label_sets = Counter(
            "/".join(sorted(ls, key=LABELS.index)) for ls in conflict["labels"].to_list()
        )
        out[split] = {
            "queries": int(queries),
            "duplicate_groups": int(dup.height),
            "conflicting_groups": int(conflict.height),
            "conflicting_groups_title_only": int(conflict["title_only"].sum()),
            "queries_with_conflict": int(conflict["query_id"].n_unique()),
            "queries_with_conflict_share": conflict["query_id"].n_unique() / queries,
            "pairs_in_conflicting_groups": int(conflict["n"].sum()),
            "label_sets": dict(label_sets.most_common()),
        }
    if "train" in out and "dev" in out:  # query sets are disjoint, so the pooled numbers are sums
        pooled = {
            k: out["train"][k] + out["dev"][k] for k in out["train"] if k not in ("label_sets",)
        }
        pooled["queries_with_conflict_share"] = pooled["queries_with_conflict"] / pooled["queries"]
        pooled["label_sets"] = dict(
            (Counter(out["train"]["label_sets"]) + Counter(out["dev"]["label_sets"])).most_common()
        )
        out["train_dev"] = pooled
    return out


def content_duplicate_clusters(products, pairs) -> tuple[pl.DataFrame, dict]:
    """Group products whose title, brand, color, bullets and description are all identical.

    Returns the product_id -> cluster_id map and a report: the cluster count, how many clusters
    span train/dev and test, the judged lists that hold one cluster twice, and the queries where
    one cluster carries conflicting labels. The evaluator's headline Protocol A numbers are per
    product, as the official metric is; this map feeds its cluster-once sensitivity row.
    pairs: every judged pair, with `split` and `esci_label` (null where labels are sealed).
    """
    clusters = cluster_products(products)
    report = {
        "definition": "identical title, brand, color, bullet points and description after "
        "whitespace normalization (runs of whitespace, as Python's str.split() reads it, become "
        "one space; ends stripped); NaN counts as empty; case and HTML are kept",
        "summary": cluster_summary(clusters),
        "split_span": cluster_split_span(clusters, pairs),
        "within_query": within_query_duplicates(pairs, clusters),
        "conflicts": label_conflicts(pairs, clusters),
    }
    return clusters, report


def largest_clusters(clusters: pl.DataFrame, products, top: int = 5) -> list[dict]:
    """The largest clusters with their title and title-only flag, for the report."""
    biggest = (
        clusters.filter(pl.col("cluster_size") > 1)
        .select("cluster_id", "cluster_size", _title_only(clusters))
        .unique()
        .sort(["cluster_size", "cluster_id"], descending=[True, False])
        .head(top)
    )
    titles = (
        _lazy(products)
        .filter(pl.col("product_id").is_in(biggest["cluster_id"].implode()))
        .select(pl.col("product_id").alias("cluster_id"), "product_title")
        .collect()
    )
    rows = biggest.join(titles, on="cluster_id", how="left").sort(
        ["cluster_size", "cluster_id"], descending=[True, False]
    )
    return [
        {
            "cluster_id": cid,
            "size": int(size),
            "title_only": bool(flag),
            "title": (title or "")[:80],
        }
        for cid, size, flag, title in rows.iter_rows()
    ]


CLUSTER_COLUMNS = ["product_id", "cluster_id", "cluster_size", "title_only_cluster"]


def write_clusters(clusters: pl.DataFrame, path: Path | None = None) -> Path:
    """Save product_id -> cluster_id, cluster_size: the map the evaluator's cluster-once
    sensitivity row reads.

    title_only_cluster rides along, so that row can be computed with or without those clusters.
    """
    path = path or config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    clusters.select(CLUSTER_COLUMNS).write_parquet(tmp, compression="zstd")
    tmp.replace(path)
    return path


# ------------------------------------------------------------------------- queries and sources


def token_set(query_norm: str) -> str:
    r"""A looser key than the normalized string: its distinct \w+ tokens, sorted.

    "frame without mat 11x14" and "11x14 frame, without mat" share it. A check on near-duplicate
    queries, reported beside the rule; the rule itself uses data.normalize_query.
    """
    return " ".join(sorted(set(re.findall(r"\w+", query_norm))))


def query_overlap(train_dev_norm, test_norm) -> dict[str, float]:
    """Normalized query strings shared between train/dev and test, as a count and a share.

    test_norm holds one string per test query (query_id), so `share` is a share of test queries,
    the unit every metric averages over; the share of distinct strings is reported beside it. If
    `share` exceeds 1%, the novel-query subset becomes the primary test metric. That rule is in
    the plan; write it into prereg.yaml in week 2.

    An empty key matches nothing: "!!!" and "???" share the empty token set, and nothing else.
    empty_keys counts the second side's queries whose key is empty.
    """
    seen = set(train_dev_norm) - {""}
    test = list(test_norm)
    distinct = set(test)
    shared = sum(q in seen for q in test)
    shared_distinct = len(distinct & seen)
    share = shared / len(test) if test else 0.0
    return {
        "test_queries": len(test),
        "shared_queries": shared,
        "share": share,
        "test_distinct_strings": len(distinct),
        "shared_distinct_strings": shared_distinct,
        "share_distinct": shared_distinct / len(distinct) if distinct else 0.0,
        "empty_keys": sum(q == "" for q in test),
        "novel_rule_threshold": NOVEL_QUERY_RULE,
        "novel_rule_triggers": share > NOVEL_QUERY_RULE,
    }


def source_mix(pairs) -> dict:
    """Queries per ESCI sampling source and split, each query counted once.

    `source` is for slicing results only, never a model feature: production traffic has no such
    column.
    """
    q = _lazy(pairs).select("split", "query_id", "source").unique().collect()
    if q["query_id"].is_duplicated().any():
        raise ValueError("a query_id has more than one source or split")
    order = (
        q.group_by("source")
        .len()
        .sort(["len", "source"], descending=[True, False])["source"]
        .to_list()
    )
    out = {}
    for split in SPLITS:
        s = q.filter(pl.col("split") == split)
        if s.height == 0:
            continue
        counts = dict(s.group_by("source").len().iter_rows())
        out[split] = {
            "queries": int(s.height),
            "counts": {src: int(counts.get(src, 0)) for src in order},
            "shares": {src: counts.get(src, 0) / s.height for src in order},
        }
    return out


# ------------------------------------------------------------------------------ sealed test


def sealed_label_stats(test_pairs) -> dict:
    """The labeled test statistics plan 2.2 asks for: the label mix and the per-query Exact share.

    test_pairs are the test candidates joined to the sealed labels. Nothing else is computed from
    them. Random nDCG on test is a separate declared exception (anchor:closed-form-random), and
    duplicate-label conflicts are measured on train and dev only, where the rule for crediting
    title-only clusters is decided.
    """
    pairs = _lazy(test_pairs).collect()
    return {
        "status": "ok",
        "label_counts": label_counts(pairs),
        "label_mix": label_mix(pairs),
        "exact_share": exact_share_per_query(pairs),
    }


def read_sealed_label_stats(test_candidates: pl.DataFrame, inputs: dict | None = None) -> dict:
    """Read the sealed test labels once, through the ledger, and summarize them.

    Only `esci audit --include-test` calls this, and the orchestrator runs that once. inputs are
    input_hashes(TEST_INPUTS) from before the read: they tie the section to the candidates it
    describes, so a later run can tell whether it still applies (carried_test_section).
    """
    from esci_search import sealing

    qrels = sealing.open_test_qrels(
        TEST_PURPOSE, note="esci audit --include-test: label mix and per-query Exact share"
    )
    read_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    joined = test_candidates.select("query_id", "product_id").join(
        qrels.select("query_id", "product_id", "esci_label"),
        on=["query_id", "product_id"],
        how="left",
    )
    unlabeled = joined["esci_label"].null_count()
    if unlabeled or qrels.height != test_candidates.height:
        raise ValueError(
            f"test labels do not cover the candidates: {unlabeled} unlabeled candidates, "
            f"{qrels.height} labels for {test_candidates.height} candidates"
        )
    return {
        **sealed_label_stats(joined),
        "schema": TEST_SECTION_SCHEMA,
        "purpose": TEST_PURPOSE,
        "read_utc": read_utc,
        "inputs": inputs or {},
    }


def stale_reason(section, inputs: dict) -> str | None:
    """Why a saved test section does not describe the current inputs, or None when it does.

    inputs: input_hashes() of the current prepared files (at least TEST_INPUTS).
    """
    if not isinstance(section, dict) or section.get("status") != "ok":
        return "no completed read"
    if section.get("schema") != TEST_SECTION_SCHEMA:
        return f"section schema {section.get('schema')!r}, current {TEST_SECTION_SCHEMA}"
    missing = [k for k in TEST_SECTION_KEYS if k not in section]
    if missing:
        return f"section lacks {', '.join(missing)}"
    for name in TEST_INPUTS:
        saved = (section["inputs"] or {}).get(name) or {}
        if saved.get("sha256") != inputs[name]["sha256"]:
            return f"{name} changed since the read"
    return None


def carried_test_section(inputs: dict, results_dir: Path | None = None) -> dict | None:
    """The test section a run without --include-test keeps from the last results/audit.json.

    A completed read of the current test candidates (same sha256, current schema) is kept as it
    is, marked carried_over: getting it back would cost another ledgered read. A read that no
    longer applies (the data was re-prepared, or the section has an older schema) becomes a
    "stale" section: the renderers show the test columns as not read, and the old numbers stay in
    the JSON under "previous", with the reason. None when no read was ever saved.
    """
    path = (results_dir or config.results_dir()) / "audit.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8")).get("test_labels")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(saved, dict):
        return None
    section = saved.get("previous") if saved.get("status") == "stale" else saved
    if not isinstance(section, dict) or section.get("status") != "ok":
        return None
    problem = stale_reason(section, inputs)
    if problem is None:
        return {**section, "carried_over": True}
    return {"status": "stale", "reason": problem, "previous": section}


# ----------------------------------------------------------------------------------- driver


def load_pairs() -> pl.DataFrame:
    """Every judged pair: query_id, query, query_norm, product_id, source, split, esci_label.

    esci_label is null on test: the candidates are prepared without labels.
    """
    from esci_search import runs

    frames = []
    for split in SPLITS:
        cand = runs.candidates(split).with_columns(split=pl.lit(split))
        if split == "test":
            cand = cand.with_columns(esci_label=pl.lit(None, dtype=pl.String))
        else:
            cand = cand.join(runs.labels(split), on=["query_id", "product_id"], how="left")
        frames.append(
            cand.select(
                "query_id", "query", "query_norm", "product_id", "source", "split", "esci_label"
            )
        )
    return pl.concat(frames)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def input_hashes(names: Iterable[str] = PREPARED_INPUTS) -> dict[str, dict]:
    """Bytes and sha256 of prepared files, so a report names exactly the data it read."""
    prepared = config.prepared_dir()
    return {
        name: {"bytes": (prepared / name).stat().st_size, "sha256": _sha256(prepared / name)}
        for name in names
    }


def _versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for package in ("polars", "numpy", "tokenizers", "huggingface_hub"):
        try:
            out[package] = version(package)
        except PackageNotFoundError:
            out[package] = None
    return out


def peak_memory_mb() -> float | None:
    """Peak resident memory of this process in MB, or None where it cannot be read."""
    try:
        import resource
        import sys

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024 if sys.platform != "darwin" else kb / 2**20  # macOS reports bytes
    except ImportError:
        pass
    try:  # Windows: PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return counters.PeakWorkingSetSize / 2**20
    except (AttributeError, OSError):
        pass
    return None


@contextmanager
def _stage(name: str, stages: dict, log: Callable[[str], None]):
    """Time a stage and record the process's peak memory once it ends."""
    log(f"audit: {name}")
    start = time.perf_counter()
    yield
    peak = peak_memory_mb()
    stages[name] = {
        "seconds": round(time.perf_counter() - start, 2),
        "peak_mb": peak and round(peak),
    }


def run(
    *,
    include_test: bool = False,
    tokenizer=None,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
    clusters_path: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Compute every audit section from ESCI_DATA/prepared and return the report.

    Writes the duplicate-cluster map (ESCI_DATA/artifacts/catalog/dup_clusters.parquet) on the
    way. With include_test, the last step reads the sealed test labels once (TEST_PURPOSE), after
    everything that could fail has run.
    """
    started = time.perf_counter()
    stages: dict[str, dict] = {}
    prepared = config.prepared_dir()
    products = prepared / "us_products.parquet"
    report: dict = {}

    with _stage("pairs", stages, log):
        inputs = input_hashes()  # hashed first, so the report names exactly the files it read
        pairs = load_pairs()
        frames = {
            "train": pairs.filter(pl.col("split") == "train"),
            "dev": pairs.filter(pl.col("split") == "dev"),
            "train_dev": pairs.filter(pl.col("split") != "test"),
        }
        report["splits"] = {
            split: {
                "queries": int(pairs.filter(pl.col("split") == split)["query_id"].n_unique()),
                "pairs": int(pairs.filter(pl.col("split") == split).height),
            }
            for split in SPLITS
        }

    with _stage("labels", stages, log):
        report["label_mix"] = {"paper_task1_all_locales": PAPER_TASK1_MIX}
        for name, frame in frames.items():
            report["label_mix"][name] = {
                "pairs": frame.height,
                "counts": label_counts(frame),
                "shares": label_mix(frame),
            }
        report["exact_share"] = {
            name: exact_share_per_query(frame) for name, frame in frames.items()
        }
        random = {name: random_ndcg_per_query(frame) for name, frame in frames.items()}
        if all(r["status"] == "ok" for r in random.values()):
            report["random_ndcg"] = {"status": "ok", "gain_table": "linear_corrected", **random}
        else:
            report["random_ndcg"] = next(r for r in random.values() if r["status"] != "ok")

    with _stage("queries", stages, log):
        test_q = (
            pairs.filter(pl.col("split") == "test")
            .select("query_id", "query", "query_norm")
            .unique()
        )
        td_q = (
            pairs.filter(pl.col("split") != "test")
            .select("query_id", "query", "query_norm")
            .unique()
        )
        train_q = pairs.filter(pl.col("split") == "train").select("query_id", "query_norm").unique()
        dev_q = pairs.filter(pl.col("split") == "dev").select("query_id", "query_norm").unique()
        td_norm, test_norm = td_q["query_norm"].to_list(), test_q["query_norm"].to_list()
        td_keys = {token_set(q) for q in td_norm} - {""}  # an empty key matches nothing
        report["query_overlap"] = {
            "normalization": "data.normalize_query: Unicode NFKC, lowercase, single spaces",
            "test_vs_train_dev": {
                **query_overlap(td_norm, test_norm),
                "examples": sorted(set(td_norm) & set(test_norm))[:10],
            },
            "test_vs_train_dev_raw": query_overlap(
                td_q["query"].to_list(), test_q["query"].to_list()
            ),
            "test_vs_train_dev_token_set": {
                **query_overlap(td_keys, [token_set(q) for q in test_norm]),
                "examples": sorted(q for q in test_norm if token_set(q) in td_keys)[:10],
            },
            "dev_vs_train": query_overlap(
                train_q["query_norm"].to_list(), dev_q["query_norm"].to_list()
            ),
            "dev_vs_train_token_set": query_overlap(
                [token_set(q) for q in train_q["query_norm"]],
                [token_set(q) for q in dev_q["query_norm"]],
            ),
        }
        report["source_mix"] = source_mix(pairs)

    judged_ids = pairs["product_id"].unique()  # judged in train, dev or test
    test_ids = pairs.filter(pl.col("split") == "test")["product_id"].unique()  # no label read

    with _stage("missingness", stages, log):
        report["missingness"] = {
            "all": field_missingness(products),
            "judged": field_missingness(products, ids=judged_ids),
            "test": field_missingness(products, ids=test_ids),
            "published_nan_share_all_locales": PUBLISHED_NAN_SHARE,
            "placeholders": list(PLACEHOLDERS),
        }

    with _stage("duplicates", stages, log):
        clusters, duplicates = content_duplicate_clusters(products, pairs)
        duplicates["largest"] = largest_clusters(clusters, products)
        artifact = write_clusters(clusters, clusters_path)
        duplicates["artifact"] = {
            "path": "ESCI_DATA/artifacts/catalog/dup_clusters.parquet",
            "rows": clusters.height,
            "columns": CLUSTER_COLUMNS,
            "cluster_id": "smallest product_id in the cluster",
            "title_only_cluster": "a cluster of 2+ whose members have no text but the title",
        }
        report["duplicates"] = duplicates
        log(f"audit: wrote {artifact}")

    with _stage("tokens", stages, log):
        tokenizer = tokenizer if tokenizer is not None else load_tokenizer()
        sample_ids = sample_product_ids(products, sample_size, seed)
        populations = {"sample": sample_ids, "judged": judged_ids, "test": test_ids}
        # One pass over every product a population needs (test is inside judged); each
        # population is then a filter of the table.
        needed = pl.concat([sample_ids, judged_ids]).unique()
        cleaned = field_token_counts(products, tokenizer, ids=needed)
        fields = {name: summarize_field_tokens(cleaned, ids) for name, ids in populations.items()}
        raw = field_token_counts(products, tokenizer, ids=judged_ids, clean=False)
        report["tokens"] = {
            "tokenizer": TOKENIZER,
            "tokenizer_sha256": tokenizer_sha256(tokenizer),
            "cleaning": {
                "functions": "text.clean_field; text.clean_bullets for bullet points",
                "clean_version": text.CLEAN_VERSION,
                "fingerprint": text.cleaning_fingerprint(),
            },
            "counting": "fields: no special tokens, non-empty values only, on the cleaned text "
            "the models read (fields_raw: the parquet value as stored); pairs: "
            "[CLS] query [SEP] document [SEP]; nothing truncated; quantiles are inverted-CDF",
            "sample": {
                "size": int(sample_ids.len()),
                "seed": seed,
                "of": int(pl.scan_parquet(products).select(pl.len()).collect().item()),
            },
            "fields": fields,
            "fields_raw": {"judged": summarize_field_tokens(raw)},
            "sample_vs_judged": largest_difference(fields["sample"], fields["judged"]),
            "pair_templates": {
                name: {"source": kind, "fields": list(spec)}
                if kind == "raw"
                else {
                    "source": kind,
                    "template": spec,
                    "labels": True,
                    "fields": list(text.TEMPLATES[spec]),
                }
                for name, (kind, spec) in PAIR_TEMPLATES.items()
            },
            "pairs": {
                "train_dev": pair_tokens(frames["train_dev"], products, tokenizer),
                "test": pair_tokens(pairs.filter(pl.col("split") == "test"), products, tokenizer),
            },
        }
        for name in ("judged", "test"):
            add_cleaning_empties(report["missingness"][name], fields[name])

    if include_test:
        with _stage("sealed test labels", stages, log):
            test_candidates = pairs.filter(pl.col("split") == "test").select(
                "query_id", "product_id"
            )
            test_inputs = {name: inputs[name] for name in TEST_INPUTS}
            report["test_labels"] = read_sealed_label_stats(test_candidates, test_inputs)
    else:
        report["test_labels"] = {
            "status": "not_read",
            "note": f"run `esci audit --include-test` (one ledgered read, purpose {TEST_PURPOSE})",
        }

    report["meta"] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": "agent-written",
        "inputs": inputs,
        "versions": _versions(),
        "stages": stages,
        "runtime_s": round(time.perf_counter() - started, 1),
    }
    return report


# ---------------------------------------------------------------------------------- outputs


def _pct(x, digits: int = 2) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _n(x) -> str:
    return "n/a" if x is None else f"{x:,}"


def _f(x, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _tok(x) -> str:
    return "n/a" if x is None else f"{x:,.0f}"


def _count_share(count: int, total: int, digits: int = 2) -> str:
    return f"{_n(count)} ({_pct(count / total if total else None, digits)})"


def _table(header: list[str], rows: list[list], align: str | None = None) -> str:
    """A markdown table. align has one letter per column, l or r; default: text first, numbers after."""
    align = align or "l" + "r" * (len(header) - 1)
    rule = "|" + "".join("---|" if a == "l" else "---:|" for a in align)
    lines = ["| " + " | ".join(header) + " |", rule]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _split_name(name: str) -> str:
    return "train+dev" if name == "train_dev" else name


def _input_name(template: dict) -> str:
    """A pair_templates entry as a table label, e.g. "query + tbc text"."""
    if template["source"] == "raw":
        return "query + raw " + " + ".join(SHORT_NAMES[f] for f in template["fields"])
    return f"query + {template['template']} text"


def _test_section(report: dict) -> dict | None:
    section = report.get("test_labels") or {}
    return section if section.get("status") == "ok" else None


_STATS = ["p50", "p90", "p99", "max"]
_POPULATIONS = {
    "all": "US products",
    "judged": "products judged in train, dev or test",
    "test": "products among the test candidates (no label read)",
}


def _md_header(report: dict, test: dict | None) -> list[str]:
    meta = report["meta"]
    out = [
        "# Data audit: ESCI US Task 1",
        "",
        (
            f"Generated by `uv run esci audit` at {meta['generated_utc']} from `ESCI_DATA/prepared`. "
            "Machine-readable copy: `results/audit.json`. Each share is over the population its table "
            "names. Agent-run; re-run it before quoting a number."
        ),
        "",
    ]
    if test:
        carried = (
            " Carried over from the previous results/audit.json."
            if test.get("carried_over")
            else ""
        )
        out.append(
            f"Test label columns come from one ledgered read (purpose `{test['purpose']}`) at "
            f"{test['read_utc']}.{carried}"
        )
    elif (report.get("test_labels") or {}).get("status") == "stale":
        stale = report["test_labels"]
        out.append(
            f"Test label columns are empty: the ledgered read at {stale['previous'].get('read_utc')} "
            f"no longer applies ({stale['reason']}); its numbers stay in the JSON under "
            "`test_labels.previous`. `esci audit --include-test` reads the current labels, through "
            "the ledger."
        )
    else:
        out.append(
            "Test label columns are empty: the test labels were not read. "
            "`esci audit --include-test` reads them once, through the ledger."
        )
    return out


def _md_splits(report: dict) -> list[str]:
    s = report["splits"]
    rows = [
        [
            name,
            _n(s[name]["queries"]),
            _n(s[name]["pairs"]),
            _f(s[name]["pairs"] / s[name]["queries"], 2),
        ]
        for name in SPLITS
    ]
    return ["## Splits", "", _table(["Split", "Queries", "Judged pairs", "Pairs per query"], rows)]


def _md_labels(report: dict, test: dict | None) -> list[str]:
    lm = report["label_mix"]
    rows = [
        [
            label,
            *[_pct(lm[name]["shares"][label]) for name in LABELED],
            _pct(test["label_mix"][label]) if test else "not read",
            _pct(lm["paper_task1_all_locales"][label]),
        ]
        for label in LABELS
    ]
    test_pairs = _n(sum(test["label_counts"].values())) if test else "not read"
    rows.append(["pairs", *[_n(lm[name]["pairs"]) for name in LABELED], test_pairs, "n/a"])
    return [
        "## Label mix",
        "",
        (
            "Share of judged pairs per label. The paper's Task-1 mix pools three locales and its train "
            "and public-test splits (Reddy et al. 2022, Table 3)."
        ),
        "",
        _table(["Label", "train", "dev", "train+dev", "test", "Paper, Task 1, all locales"], rows),
    ]


def _md_exact_share(report: dict, test: dict | None) -> list[str]:
    shares = dict(report["exact_share"])
    if test:
        shares["test"] = test["exact_share"]
    rows = []
    for name, e in shares.items():
        q, n = e["quantiles"], e["n_queries"]
        rows.append(
            [
                _split_name(name),
                _n(n),
                _f(e["mean"]),
                *[_f(q[k]) for k in ("p10", "p25", "p50", "p75", "p90")],
                _count_share(e["queries_without_exact"], n),
                _count_share(e["queries_all_exact"], n),
            ]
        )
    histogram = [
        [b, *[_count_share(e["histogram"][b], e["n_queries"], 1) for e in shares.values()]]
        for b in EXACT_SHARE_BINS
    ]
    sizes = [
        [
            _split_name(name),
            *[_tok(e["candidates_per_query"][k]) for k in ("p0", "p10", "p50", "p90", "p100")],
        ]
        for name, e in shares.items()
    ]
    header = [
        "Split",
        "Queries",
        "Mean",
        "p10",
        "p25",
        "p50",
        "p75",
        "p90",
        "No Exact",
        "All Exact",
    ]
    return [
        "## Per-query Exact share",
        "",
        (
            "Share of each query's judged candidates labeled Exact. Quantiles are inverted-CDF, so each "
            "is an observed value."
        ),
        "",
        _table(header, rows),
        "",
        _table(["Exact share", *[_split_name(name) for name in shares]], histogram),
        "",
        "Judged candidates per query:",
        "",
        _table(["Split", "min", "p10", "p50", "p90", "max"], sizes),
    ]


def _md_random(report: dict) -> list[str]:
    rn = report["random_ndcg"]
    out = ["## Closed-form random nDCG", ""]
    if rn["status"] != "ok":
        return out + [f"Skipped: {rn['note']}."]
    rows = [
        [
            _split_name(name),
            _n(rn[name]["n_queries"]),
            _f(rn[name]["mean"], 4),
            *[_f(rn[name]["quantiles"][k], 4) for k in ("p10", "p25", "p50", "p75", "p90")],
            _n(rn[name]["queries_with_zero_idcg"]),
        ]
        for name in LABELED
    ]
    return out + [
        (
            "Expected full-list nDCG of a uniformly random ordering of each query's judged list, gains "
            f"`{rn['gain_table']}`, from `evaluator.expected_random_ndcg`. Queries with IDCG 0 score 0 "
            "and stay in the mean. SQID reports 0.7483 on the test split."
        ),
        "",
        _table(["Split", "Queries", "Mean", "p10", "p25", "p50", "p75", "p90", "IDCG = 0"], rows),
    ]


def _md_missing(report: dict) -> list[str]:
    ms = report["missingness"]
    populations = [p for p in ("all", "judged", "test") if p in ms]
    shares = [
        [
            SHORT_NAMES[f],
            *[_pct(ms[p]["fields"][f]["nan_share"]) for p in populations],
            _pct(ms["published_nan_share_all_locales"][f], 1),
        ]
        for f in TEXT_FIELDS
    ]
    digits = {"nan": 2, "empty": 4, "placeholder": 3, "empty_after_cleaning": 2}
    counts = []
    for p in populations:
        for f in TEXT_FIELDS:
            m = ms[p]["fields"][f]
            cleaned = (
                _count_share(m["empty_after_cleaning"], ms[p]["n"], 2)
                if "empty_after_cleaning" in m
                else "not measured"
            )
            counts.append(
                [
                    p,
                    SHORT_NAMES[f],
                    *[_count_share(m[k], ms[p]["n"], digits[k]) for k in ("nan", "empty")],
                    _count_share(m["placeholder"], ms[p]["n"], 3),
                    cleaned,
                    _n(m["emptied_by_cleaning"]) if "emptied_by_cleaning" in m else "n/a",
                ]
            )
    placeholders = ", ".join(f"`{p}`" for p in ms["placeholders"])
    sizes = "; ".join(f"{p} = the {_n(ms[p]['n'])} {_POPULATIONS[p]}" for p in populations)
    return [
        "## Missing fields",
        "",
        (
            "NaN is null in parquet. Empty is a string with nothing left once whitespace (Python's: "
            "Unicode White_Space and U+001C..U+001F) is stripped. Placeholder is a literal stand-in "
            f"({placeholders}, any case), counted apart from missing. Empty after cleaning is what a "
            "model sees as no text: NaN, empty, or nothing left once `text.clean_field` "
            "(`clean_bullets` for bullets) removes tags, entities and invisible characters; it is "
            f"measured where the token counts clean the text. Populations: {sizes}. The published "
            "column counts NaN only, over 1,814,924 products in three locales."
        ),
        "",
        _table(["Field", *[f"NaN, {p}" for p in populations], "Published NaN"], shares),
        "",
        "Counts:",
        "",
        _table(
            [
                "Population",
                "Field",
                "NaN",
                "Empty",
                "Placeholder",
                "Empty after cleaning",
                "Emptied by cleaning",
            ],
            counts,
            align="llrrrrr",
        ),
    ]


def _md_tokens(report: dict) -> list[str]:
    tk, sample = report["tokens"], report["tokens"]["sample"]
    blocks = [(p, "cleaned", tk["fields"][p]) for p in tk["fields"]]
    blocks += [(p, "raw", fields) for p, fields in tk.get("fields_raw", {}).items()]
    rows = [
        [
            p,
            kind,
            SHORT_NAMES[f],
            _n(t[f]["n"]),
            _f(t[f]["mean"], 1),
            *[_tok(t[f][k]) for k in _STATS],
        ]
        for p, kind, t in blocks
        for f in TEXT_FIELDS
    ]
    gap = tk.get("sample_vs_judged") or {}
    gap_text = (
        f" On cleaned text the sample's p50/p90/p99 sit within {_tok(gap['max_abs_diff'])} tokens of "
        f"the judged products' (largest gap: {SHORT_NAMES[gap['field']]} {gap['quantile']})."
        if gap.get("max_abs_diff") is not None
        else ""
    )
    cleaning = tk["cleaning"]
    return [
        "## Tokens per field",
        "",
        (
            f"Tokenizer `{tk['tokenizer']}` (BERT WordPiece, uncased). Counts exclude special "
            "tokens and cover non-empty values. Cleaned = the text the models read: "
            f"{cleaning['functions']} (clean version {cleaning['clean_version']}, fingerprint "
            f"`{cleaning['fingerprint'][:16]}`), empty when nothing is left. Raw = the parquet value "
            f"as stored, HTML included. Sample = {_n(sample['size'])} products drawn uniformly from "
            f"{_n(sample['of'])} (seed {sample['seed']}, ids sorted first); judged = the products "
            f"judged in train, dev or test; test = the test-candidate products.{gap_text}"
        ),
        "",
        _table(["Population", "Text", "Field", "n", "mean", *_STATS], rows, align="lll" + "r" * 6),
    ]


def _md_pairs(report: dict) -> list[str]:
    tk = report["tokens"]
    lengths, longest, queries = [], [], []
    for population in ("train_dev", "test"):
        pairs = tk["pairs"][population]
        for name, template in tk["pair_templates"].items():
            p, m = pairs[name], pairs[name]["per_query_max"]
            lengths.append(
                [
                    _split_name(population),
                    _input_name(template),
                    _n(p["n"]),
                    _f(p["mean"], 1),
                    *[_tok(p[k]) for k in _STATS],
                    *[_pct(p["over_max_len"][str(m_len)]) for m_len in (32, 48, 64, 96, 128)],
                ]
            )
            longest.append(
                [
                    _split_name(population),
                    _input_name(template),
                    _n(m["n"]),
                    *[_tok(m[k]) for k in _STATS],
                ]
            )
        q = pairs["query"]
        queries.append(
            [_split_name(population), _n(q["n"]), _f(q["mean"], 2), *[_tok(q[k]) for k in _STATS]]
        )
    over = ["> 32", "> 48", "> 64", "> 96", "> 128"]
    return [
        "## Query + document pairs",
        "",
        (
            "Tokens of `[CLS] query [SEP] document [SEP]`, the cross-encoder input before truncation. "
            "Raw title: `product_title` as stored, which the L2 anchor and the L4 README recipe read. "
            "tbc text: `text.doc_text` template `tbc` with labels on cleaned fields "
            "(`Title. Brand: X. Color: Y.`, empty fields skipped with their label), the cross-encoder "
            "default that the served student reads. `> L` is the share of pairs that max_len L would "
            "truncate."
        ),
        "",
        _table(["Pairs", "Input", "n", "mean", *_STATS, *over], lengths, align="ll" + "r" * 11),
        "",
        (
            "Longest pair per query. One query's candidates are scored as one padded batch, so this is "
            "that batch's length before truncation:"
        ),
        "",
        _table(["Pairs", "Input", "Queries", *_STATS], longest, align="llrrrrr"),
        "",
        "Query tokens, no special tokens:",
        "",
        _table(["Queries", "n", "mean", *_STATS], queries),
    ]


def _md_duplicates(report: dict) -> list[str]:
    d = report["duplicates"]
    sm, sp, art = d["summary"], d["split_span"], d["artifact"]
    sizes = " / ".join(_n(sm["size_histogram"][k]) for k in ("2", "3-5", "6-10", "11+"))
    summary = [
        ["US products", _n(sm["products"])],
        ["Clusters", _n(sm["clusters"])],
        ["Clusters with 2+ products", _n(sm["nonsingleton_clusters"])],
        ["Products in clusters with 2+ products", _n(sm["products_in_nonsingleton_clusters"])],
        ["Products removed by keeping one per cluster", _n(sm["products_removed_by_dedup"])],
        ["Clusters (2+) with no text but the title", _n(sm["title_only_clusters"])],
        ["Products in them", _n(sm["products_in_title_only_clusters"])],
        ["Largest cluster", _n(sm["largest_cluster"])],
        ["Clusters of size 2 / 3-5 / 6-10 / 11+", sizes],
        [
            "Clusters (2+) with a judged product",
            _n(sp["nonsingleton_clusters_with_judged_products"]),
        ],
        ["Clusters (2+) judged in train/dev and in test", _n(sp["spanning_clusters"])],
        ["... of which through two different products", _n(sp["spanning_clusters_across_ids"])],
        ["Test candidate products", _n(sp["test_products"])],
        [
            "Test products also judged in train/dev (same id)",
            _count_share(sp["test_products_also_judged_in_train_dev"], sp["test_products"]),
        ],
        [
            "Test products with a different-id twin judged in train/dev",
            _count_share(
                sp["test_products_with_other_id_twin_in_train_dev"], sp["test_products"], 3
            ),
        ],
    ]
    out = [
        "## Content-duplicate clusters",
        "",
        (
            f"Definition: {d['definition']}. The map is saved to `{art['path']}` ({_n(art['rows'])} "
            f"rows; cluster_id is the {art['cluster_id']})."
        ),
        "",
        _table(["Quantity", "Value"], summary),
    ]
    if d.get("largest"):
        largest = [
            [
                c["cluster_id"],
                c["title"].replace("|", "\\|"),
                "yes" if c.get("title_only") else "no",
                _n(c["size"]),
            ]
            for c in d["largest"]
        ]
        out += [
            "",
            "Largest clusters:",
            "",
            _table(
                ["cluster_id", "Title, first 80 characters", "Title only", "Size"], largest, "lllr"
            ),
        ]
    out += [
        "",
        (
            "Headline Protocol A metrics are per product, as the official metric is. `evaluator.py` "
            "credits each cluster once, with this map, in a sensitivity row; the title-only flag "
            "lets that row be computed with or without the title-only clusters."
        ),
    ]
    within = [
        [
            name,
            _n(w["queries"]),
            _n(w["pairs"]),
            _n(w["duplicate_groups"]),
            _n(w["duplicate_groups_title_only"]),
            _count_share(w["queries_with_duplicates"], w["queries"]),
            _n(w["excess_pairs"]),
        ]
        for name, w in d["within_query"].items()
    ]
    conflicts = d["conflicts"]
    conflict_rows = [
        [
            _split_name(name),
            _n(c["queries"]),
            _n(c["duplicate_groups"]),
            _n(c["conflicting_groups"]),
            _n(c["conflicting_groups_title_only"]),
            _count_share(c["queries_with_conflict"], c["queries"], 3),
            _n(c["pairs_in_conflicting_groups"]),
            ", ".join(f"{k} {v}" for k, v in c["label_sets"].items()) or "none",
        ]
        for name, c in conflicts.items()
    ]
    return out + [
        "",
        "Judged lists that hold two or more products of one cluster (needs no labels):",
        "",
        _table(
            [
                "Split",
                "Queries",
                "Pairs",
                "Duplicate groups",
                "of which title-only",
                "Queries with one",
                "Pairs removed by crediting each cluster once",
            ],
            within,
        ),
        "",
        (
            "Conflicting labels: within one query, a group of two or more judged products from one "
            "cluster with more than one distinct label. Title-only groups can be different products "
            "whose difference the text lacks (two shows' `Episode 1`). Train and dev only: the "
            "sealed test read computes the label mix and the Exact share, nothing else (plan 2.2)."
        ),
        "",
        _table(
            [
                "Split",
                "Queries",
                "Duplicate groups",
                "Conflicting groups",
                "of which title-only",
                "Queries with a conflict",
                "Pairs in them",
                "Label sets",
            ],
            conflict_rows,
            align="lrrrrrrl",
        ),
    ]


def _md_overlap(report: dict) -> list[str]:
    qo = report["query_overlap"]
    tv, loose = qo["test_vs_train_dev"], qo.get("test_vs_train_dev_token_set")
    comparisons = [
        ("test vs train+dev, normalized string", tv),
        ("test vs train+dev, raw string", qo["test_vs_train_dev_raw"]),
        ("test vs train+dev, token set", loose),
        ("dev vs train, normalized string", qo["dev_vs_train"]),
        ("dev vs train, token set", qo.get("dev_vs_train_token_set")),
    ]
    rows = [
        [
            label,
            _n(o["test_queries"]),
            _n(o["shared_queries"]),
            _pct(o["share"], 3),
            _n(o["test_distinct_strings"]),
            _n(o["shared_distinct_strings"]),
            _pct(o["share_distinct"], 3),
        ]
        for label, o in comparisons
        if o is not None
    ]
    header = ["Comparison", "Queries", "Shared", "Share", "Distinct keys", "Shared keys", "Share"]
    verdict = "triggers" if tv["novel_rule_triggers"] else "does not trigger"
    out = [
        "## Query overlap",
        "",
        (
            f"Normalization: {qo['normalization']}. Token set: the distinct `\\w+` tokens of the "
            "normalized string, sorted, so word order, repeats and punctuation are ignored. Queries = "
            "query_ids of the second split; shared = those whose key occurs in the first. An empty "
            "key (a query with no `\\w` character, such as `!!!`) matches nothing; test queries with "
            f"an empty token set: {_n((loose or {}).get('empty_keys', 0))}. Dev is carved from train "
            "by a hash of the normalized string, so dev vs train on that key is 0 by construction."
        ),
        "",
        _table(header, rows),
        "",
        (
            "Novel-query rule (plan section 2.2: the novel-query subset becomes the primary test "
            "metric when the share of test queries whose normalized string occurs in train/dev "
            f"exceeds {_pct(tv['novel_rule_threshold'], 0)}): {verdict} ({_pct(tv['share'], 3)} of "
            f"{_n(tv['test_queries'])} test queries)."
        ),
    ]
    for label, o in (
        ("Shared normalized strings", tv),
        ("Test queries sharing a token set", loose),
    ):
        if o and o.get("examples"):
            examples = ", ".join(f"`{e}`" for e in o["examples"])
            out += ["", f"{label} (first 10, sorted): {examples}."]
    return out


def _md_sources(report: dict) -> list[str]:
    sx = report["source_mix"]
    sources = list(next(iter(sx.values()))["counts"])
    rows = [
        [src, *[_count_share(sx[split]["counts"][src], sx[split]["queries"]) for split in sx]]
        for src in sources
    ]
    rows.append(["queries", *[_n(sx[split]["queries"]) for split in sx]])
    return [
        "## Query source mix",
        "",
        (
            "ESCI's query-sampling strategy (`source`), one count per query. For slicing only, never a "
            "model feature."
        ),
        "",
        _table(["Source", *sx], rows),
    ]


def _md_run(report: dict) -> list[str]:
    meta, tk = report["meta"], report["tokens"]
    peak = f" Peak memory: {meta['peak_memory_mb']:,.0f} MB." if meta.get("peak_memory_mb") else ""
    stages = [
        [name, _f(stage["seconds"], 1), _n(stage["peak_mb"])]
        for name, stage in meta["stages"].items()
    ]
    return [
        "## Run",
        "",
        f"- Runtime: {meta['runtime_s']:.1f} s.{peak} Per stage (peak = process peak so far):",
        "",
        _table(["Stage", "Seconds", "Peak MB"], stages),
        "",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) + ".",
        (
            f"- Tokenizer: `{tk['tokenizer']}`, sha256 of its serialized form "
            f"`{(tk['tokenizer_sha256'] or 'n/a')[:16]}`."
        ),
        (
            f"- Text cleaning: clean version {tk['cleaning']['clean_version']}, "
            f"`text.cleaning_fingerprint()` `{tk['cleaning']['fingerprint'][:16]}`."
        ),
        "- Inputs: "
        + ", ".join(f"`{k}` sha256 `{v['sha256'][:16]}`" for k, v in meta["inputs"].items())
        + ".",
    ]


def render_markdown(report: dict) -> str:
    """results/audit.md: every table, with numbers and n, and no adjectives."""
    test = _test_section(report)
    sections = [
        _md_header(report, test),
        _md_splits(report),
        _md_labels(report, test),
        _md_exact_share(report, test),
        _md_random(report),
        _md_missing(report),
        _md_tokens(report),
        _md_pairs(report),
        _md_duplicates(report),
        _md_overlap(report),
        _md_sources(report),
        _md_run(report),
    ]
    return "\n\n".join("\n".join(lines) for lines in sections) + "\n"


def _headroom_sentence(report: dict, test: dict | None) -> str:
    td, rn = report["exact_share"]["train_dev"], report["random_ndcg"]
    q, n = td["quantiles"], td["n_queries"]
    size = td["candidates_per_query"]
    text = (
        f"**Headroom.** The median train+dev query has {_tok(size['p50'])} judged candidates "
        f"(p90 {_tok(size['p90'])}) and an Exact share of {_f(q['p50'])} (p10 {_f(q['p10'])}, "
        f"p90 {_f(q['p90'])})."
    )
    without, only = td["queries_without_exact"], td["queries_all_exact"]
    if without == 0 and only == 0:
        text += (
            " Every train+dev query has at least one Exact and one non-Exact candidate, so "
            "Exact-based metrics cover all of them."
        )
    else:
        text += (
            f" {_count_share(without, n)} queries have no Exact and drop out of Exact-based metrics; "
            f"{_count_share(only, n)} have only Exacts and score 1 under any ordering."
        )
    if test:
        te = test["exact_share"]
        text += (
            f" On test the median Exact share is {_f(te['quantiles']['p50'])}, and "
            f"{_n(te['queries_without_exact'])} queries have no Exact."
        )
    if rn["status"] == "ok":
        text += (
            f" A random ordering scores mean nDCG {_f(rn['dev']['mean'], 4)} on dev and "
            f"{_f(rn['train']['mean'], 4)} on train (closed form, `{rn['gain_table']}`); SQID "
            "reports 0.7483 on test."
        )
    return text


def render_fragment(report: dict) -> str:
    """docs/fragments/audit.md: the README's Data section, with the numbers."""
    test = _test_section(report)
    s, lm, ms, tk = report["splits"], report["label_mix"], report["missingness"], report["tokens"]
    d, qo, sx = report["duplicates"], report["query_overlap"], report["source_mix"]
    sm, sp, conf = d["summary"], d["split_span"], d["conflicts"]["train_dev"]
    pair, title_pair = (
        tk["pairs"]["train_dev"]["title_brand_color"],
        tk["pairs"]["train_dev"]["title"],
    )
    tv = qo["test_vs_train_dev"]
    queries = sum(s[x]["queries"] for x in SPLITS)
    pairs = sum(s[x]["pairs"] for x in SPLITS)

    splits = [
        ["train", _n(s["train"]["queries"]), _n(s["train"]["pairs"]), "fitting"],
        [
            "dev",
            _n(s["dev"]["queries"]),
            _n(s["dev"]["pairs"]),
            "tuning, model selection, error analysis",
        ],
        [
            "test",
            _n(s["test"]["queries"]),
            _n(s["test"]["pairs"]),
            "sealed; read through the ledger",
        ],
    ]
    labels = [
        [
            label,
            _pct(lm["train_dev"]["shares"][label]),
            _pct(test["label_mix"][label]) if test else "not read",
            _pct(lm["paper_task1_all_locales"][label]),
        ]
        for label in LABELS
    ]
    missing = [
        [
            SHORT_NAMES[f],
            *[_pct(ms[p]["fields"][f]["nan_share"]) for p in ("all", "judged", "test")],
            _pct(ms["published_nan_share_all_locales"][f], 1),
        ]
        for f in TEXT_FIELDS
    ]
    empties = [
        f"{_n(ms['all']['fields'][f]['empty'])} in {SHORT_NAMES[f]}"
        for f in TEXT_FIELDS
        if ms["all"]["fields"][f]["empty"]
    ]
    empty_text = "; ".join(empties) + ", none in the other fields" if empties else "none"
    emptied = [
        f"{_n(ms['judged']['fields'][f]['emptied_by_cleaning'])} judged {SHORT_NAMES[f]} values "
        f"({_n(ms['test']['fields'][f]['emptied_by_cleaning'])} among the test candidates)"
        for f in TEXT_FIELDS
        if ms["judged"]["fields"][f].get("emptied_by_cleaning")
    ]
    emptied_text = (
        f" Once the text layer cleans them (tags, entities, invisible characters), "
        f"{'; '.join(emptied)} are empty too: markup only."
        if emptied
        else ""
    )
    judged_tokens, test_tokens = tk["fields"]["judged"], tk["fields"]["test"]
    tokens = [
        [
            SHORT_NAMES[f],
            *[_tok(judged_tokens[f][k]) for k in ("p50", "p90", "p99")],
            *[_tok(test_tokens[f][k]) for k in ("p50", "p90", "p99")],
        ]
        for f in TEXT_FIELDS
    ]
    raw_description = tk.get("fields_raw", {}).get("judged", {}).get("product_description")
    raw_text = (
        f"On the raw text, HTML included, judged descriptions have p50 "
        f"{_tok(raw_description['p50'])} and p99 {_tok(raw_description['p99'])} tokens, against "
        f"{_tok(judged_tokens['product_description']['p50'])} and "
        f"{_tok(judged_tokens['product_description']['p99'])} cleaned."
        if raw_description
        else ""
    )
    longest = pair["per_query_max"]
    loose = qo.get("test_vs_train_dev_token_set")
    loose_text = (
        f" Ignoring word order, repeats and punctuation (token sets), {_n(loose['shared_queries'])} "
        f"test queries ({_pct(loose['share'], 3)}) match a train/dev query."
        if loose
        else ""
    )
    example = next((c for c in d.get("largest", []) if c.get("title_only")), None)
    title_only_example = (
        f", the largest being {_n(example['size'])} products titled `{example['title']}`"
        if example
        else ""
    )
    sources = "; ".join(
        f"{src} "
        + " / ".join(_pct(sx[split]["shares"][src], 1) for split in ("train", "dev", "test"))
        for src in sx["train"]["counts"]
    )
    out = [
        (
            "<!-- Generated by `uv run esci audit` from results/audit.json. "
            "Edit audit.render_fragment, not this file. -->"
        ),
        "## Data",
        "",
        (
            f"US Task 1 of the Shopping Queries Dataset (ESCI; Reddy et al. 2022): {_n(queries)} queries, "
            f"{_n(pairs)} judged query-product pairs labeled E/S/C/I, and {_n(sm['products'])} US "
            "products. The numbers below come from `uv run esci audit`; `results/audit.md` has every table."
        ),
        "",
        _table(["Split", "Queries", "Judged pairs", "Use"], splits, "lrrl"),
        "",
        "**Labels.** Share of judged pairs:",
        "",
        _table(["Label", "train+dev", "test", "Paper, Task 1, all locales"], labels),
        "",
        _headroom_sentence(report, test),
        "",
        (
            f"**Missing fields.** NaN share (null in parquet) over all {_n(ms['all']['n'])} US products, "
            f"the {_n(ms['judged']['n'])} judged ones and the {_n(ms['test']['n'])} products among the "
            f"test candidates. Empty or whitespace-only strings: {empty_text}.{emptied_text} The "
            "published rates count NaN over all three locales."
        ),
        "",
        _table(
            [
                "Field",
                "All US products",
                "Judged products",
                "Test-candidate products",
                "Published, all locales",
            ],
            missing,
        ),
        "",
        (
            f"**Tokens** per field (`{tk['tokenizer']}`, non-empty values, no special tokens) on the "
            "cleaned text the models read, for the judged and the test-candidate products:"
        ),
        "",
        _table(
            ["Field", "Judged p50", "p90", "p99", "Test p50", "p90", "p99"],
            tokens,
        ),
        "",
        *([raw_text, ""] if raw_text else []),
        (
            "The cross-encoder default input, query + `tbc` text (`text.doc_text`: "
            "`Title. Brand: X. Color: Y.` on cleaned fields), has p50 "
            f"{_tok(pair['p50'])}, p90 {_tok(pair['p90'])} and p99 {_tok(pair['p99'])} tokens as "
            f"`[CLS] q [SEP] d [SEP]` on train+dev. max_len 64 truncates "
            f"{_pct(pair['over_max_len']['64'])} of pairs, 96 truncates "
            f"{_pct(pair['over_max_len']['96'])} and 128 {_pct(pair['over_max_len']['128'])}. Query + "
            f"raw title, what the L2 anchor and the L4 recipe read: p99 {_tok(title_pair['p99'])}, "
            f"{_pct(title_pair['over_max_len']['64'])} over 64. Scored as one padded batch per query, "
            f"the longest `tbc` pair in a query's list has p50 {_tok(longest['p50'])} and p90 "
            f"{_tok(longest['p90'])} tokens."
        ),
        "",
        (
            f"**Duplicates.** {_n(sm['products_in_nonsingleton_clusters'])} products "
            f"({_pct(sm['products_in_nonsingleton_clusters'] / sm['products'])}) fall in "
            f"{_n(sm['nonsingleton_clusters'])} clusters of two or more with identical title, brand, "
            "color, bullets and description after whitespace normalization. "
            f"{_n(sm['title_only_clusters'])} of those clusters "
            f"({_n(sm['products_in_title_only_clusters'])} products) have no text but the title"
            f"{title_only_example}: identical to a text model, not necessarily the same product. "
            f"{_n(sp['spanning_clusters'])} clusters are judged in both train/dev and test, "
            f"{_n(sp['spanning_clusters_across_ids'])} of them through two different product ids, and "
            f"{_n(sp['test_products_with_other_id_twin_in_train_dev'])} test products have a "
            "different-id twin judged in train/dev. Within one query, a cluster carries conflicting "
            f"labels in {_count_share(conf['queries_with_conflict'], conf['queries'], 3)} train+dev "
            f"queries; {_n(conf['conflicting_groups_title_only'])} of those "
            f"{_n(conf['conflicting_groups'])} conflicting groups are title-only. Headline metrics "
            "are per product, as the official metric is; the evaluator credits each cluster once "
            "only in a sensitivity row, using this map "
            "(`ESCI_DATA/artifacts/catalog/dup_clusters.parquet`), whose title-only flag lets that "
            "row be computed with or without the title-only clusters."
        ),
        "",
        f"**Query overlap.** {_n(tv['shared_queries'])} of {_n(tv['test_queries'])} test queries "
        f"({_pct(tv['share'], 3)}) share a normalized string with train/dev, and dev shares "
        f"{_n(qo['dev_vs_train']['shared_queries'])} with train (0 by construction). The plan's "
        "rule (the novel-query subset becomes the primary test metric above 1%) "
        + ("triggers." if tv["novel_rule_triggers"] else "does not trigger.")
        + loose_text,
        "",
        (
            f"**Query sources** (one count per query, train / dev / test; for slicing only, never a "
            f"feature): {sources}."
        ),
    ]
    return "\n".join(out) + "\n"


def _write_atomically(path: Path, content: str) -> None:
    """UTF-8 with LF endings, through a .part file and a rename: a killed run leaves no torn file."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_outputs(
    report: dict, results_dir: Path | None = None, fragment_path: Path | None = None
) -> list[Path]:
    """Write results/audit.json, then results/audit.md and docs/fragments/audit.md.

    The JSON is written first, before anything is rendered: it holds the sealed read's numbers,
    and a renderer error after a ledgered read must not lose them.
    """
    results_dir = results_dir or config.results_dir()
    fragment_path = fragment_path or config.REPO_ROOT / "docs" / "fragments" / "audit.md"
    results_dir.mkdir(parents=True, exist_ok=True)
    fragment_path.parent.mkdir(parents=True, exist_ok=True)
    record = results_dir / "audit.json"
    _write_atomically(record, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    written = [record]
    for path, render in (
        (results_dir / "audit.md", render_markdown),
        (fragment_path, render_fragment),
    ):
        _write_atomically(path, render(report))
        written.append(path)
    return written
