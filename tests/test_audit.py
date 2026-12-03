"""Synthetic-fixture tests for the data audit. Agent-written (2026-10-28).

Every expected value below is worked out by hand in the comment beside it. The tests marked
`data` read the prepared ESCI files and skip when they are missing.
"""

import argparse
import json

import polars as pl
import pytest

from esci_search import audit, config, evaluator, sealing, text


class _Encoding:
    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n


class WhitespaceTokenizer:
    """Stands in for tokenizers.Tokenizer: one token per whitespace-separated word."""

    def __init__(self):
        self.calls = 0

    def encode_batch(self, inputs, add_special_tokens=False):
        self.calls += 1
        out = []
        for item in inputs:
            if isinstance(item, tuple):
                n = len(item[0].split()) + len(item[1].split()) + (3 if add_special_tokens else 0)
            else:
                n = len(item.split()) + (2 if add_special_tokens else 0)
            out.append(_Encoding(n))
        return out


def products_frame(rows):
    """rows: (product_id, title, brand, color, bullets, description)."""
    return pl.DataFrame(
        rows,
        schema={"product_id": pl.String, **{f: pl.String for f in audit.TEXT_FIELDS}},
        orient="row",
    )


def pairs_frame(rows):
    """rows: (split, query_id, product_id, esci_label or None)."""
    return pl.DataFrame(
        rows,
        schema={
            "split": pl.String,
            "query_id": pl.Int64,
            "product_id": pl.String,
            "esci_label": pl.String,
        },
        orient="row",
    )


def labels_frame(lists):
    """{query_id: [labels]} -> (query_id, esci_label) rows."""
    return pl.DataFrame(
        [(q, label) for q, labels in lists.items() for label in labels],
        schema={"query_id": pl.Int64, "esci_label": pl.String},
        orient="row",
    )


# ------------------------------------------------------------------------------------ labels


def test_label_mix_shares_in_esci_order():
    mix = audit.label_mix(pl.Series(["E", "E", "S", "I"]))
    assert list(mix) == ["E", "S", "C", "I"]
    assert mix == pytest.approx({"E": 0.5, "S": 0.25, "C": 0.0, "I": 0.25})
    assert audit.label_counts(["C", "C", "E"]) == {"E": 1, "S": 0, "C": 2, "I": 0}


def test_label_mix_reads_a_frame_column():
    frame = pl.DataFrame({"esci_label": ["E", "S", "S", "C"]})
    assert audit.label_mix(frame) == pytest.approx({"E": 0.25, "S": 0.5, "C": 0.25, "I": 0.0})


@pytest.mark.parametrize("labels", [["E", "X"], ["E", None], []])
def test_label_mix_rejects_unknown_null_and_empty(labels):
    with pytest.raises(ValueError):
        audit.label_mix(pl.Series(labels, dtype=pl.String))


# ------------------------------------------------------------------------------ Exact share

EXACT_LISTS = {
    1: ["E", "I", "S"],  # 1/3 -> (0.3, 0.4]
    2: ["E", "E", "I"],  # 2/3 -> (0.6, 0.7]
    3: ["I", "S"],  # 0 -> "0"
    4: ["E", "E"],  # 1 -> "1"
    5: ["E"] * 3 + ["S"] * 7,  # exactly 0.3 -> (0.2, 0.3], not (0.3, 0.4]
    6: ["E"] * 19 + ["I"],  # 0.95 -> (0.9, 1)
    7: ["E"] + ["C"] * 9,  # exactly 0.1 -> (0, 0.1]
}


def test_exact_share_per_query_table():
    table = audit.per_query_exact(labels_frame(EXACT_LISTS))
    assert table["query_id"].to_list() == [1, 2, 3, 4, 5, 6, 7]
    assert table["n"].to_list() == [3, 3, 2, 2, 10, 20, 10]
    assert table["n_exact"].to_list() == [1, 2, 0, 2, 3, 19, 1]


def test_exact_share_quantiles_and_histogram():
    out = audit.exact_share_per_query(labels_frame(EXACT_LISTS))
    assert out["n_queries"] == 7
    assert out["queries_without_exact"] == 1
    assert out["queries_all_exact"] == 1
    # (1/3 + 2/3 + 0 + 1 + 0.3 + 0.95 + 0.1) / 7 = 3.35 / 7
    assert out["mean"] == pytest.approx(3.35 / 7)
    # sorted shares 0, 0.1, 0.3, 1/3, 2/3, 0.95, 1; inverted CDF p50 = 4th value (ceil(3.5) = 4)
    assert out["quantiles"]["p0"] == 0.0
    assert out["quantiles"]["p50"] == pytest.approx(1 / 3)
    assert out["quantiles"]["p100"] == 1.0
    hist = out["histogram"]
    assert list(hist) == list(audit.EXACT_SHARE_BINS)
    assert hist["0"] == 1 and hist["1"] == 1
    assert hist["(0, 0.1]"] == 1
    assert hist["(0.2, 0.3]"] == 1
    assert hist["(0.3, 0.4]"] == 1
    assert hist["(0.6, 0.7]"] == 1
    assert hist["(0.9, 1)"] == 1
    assert sum(hist.values()) == 7


def test_exact_share_bins_are_exact_at_every_boundary():
    # k/n exactly b/10 must land in the bin closed on the right at b/10, for every b and n.
    for n in (10, 20, 30, 50):
        for b in range(1, 10):
            k = b * n // 10
            out = audit.exact_share_per_query(labels_frame({1: ["E"] * k + ["I"] * (n - k)}))
            assert out["histogram"][audit.EXACT_SHARE_BINS[b]] == 1, (n, b)


def test_bin_labels():
    assert audit.EXACT_SHARE_BINS[0] == "0"
    assert audit.EXACT_SHARE_BINS[1] == "(0, 0.1]"
    assert audit.EXACT_SHARE_BINS[9] == "(0.8, 0.9]"
    assert audit.EXACT_SHARE_BINS[10:] == ("(0.9, 1)", "1")


def test_quantiles_are_observed_values():
    q = audit.quantiles([1, 2, 3, 4], (0.5, 0.9, 0.99))
    assert q == {"p50": 2.0, "p90": 4.0, "p99": 4.0}  # ceil(4 * 0.5) = 2nd value; ceil(3.6) = 4th
    assert audit.quantiles([], (0.5,)) == {"p50": None}


# ---------------------------------------------------------------------------- random nDCG


def test_random_ndcg_skips_while_the_evaluator_is_a_stub(monkeypatch):
    def stub(gains, k=None):
        raise NotImplementedError("hand-write me")

    monkeypatch.setattr(evaluator, "expected_random_ndcg", stub)
    out = audit.random_ndcg_per_query(labels_frame(EXACT_LISTS))
    assert out["status"] == "skipped"
    assert "expected_random_ndcg" in out["note"]


def test_random_ndcg_summarizes_the_evaluator_values(monkeypatch):
    seen = []

    def fake(gains, k=None):
        seen.append(list(gains))
        return sum(gains) / len(gains)

    monkeypatch.setattr(evaluator, "expected_random_ndcg", fake)
    out = audit.random_ndcg_per_query(labels_frame({1: ["E", "I"], 2: ["I", "I"], 3: ["S"]}))
    assert out["status"] == "ok" and out["n_queries"] == 3
    assert seen == [[1.0, 0.0], [0.0, 0.0], [0.1]]  # linear_corrected gains, query order
    assert out["mean"] == pytest.approx((0.5 + 0.0 + 0.1) / 3)
    assert out["queries_with_zero_idcg"] == 1  # query 2 is all Irrelevant


def test_random_ndcg_matches_the_hand_value():
    try:
        evaluator.expected_random_ndcg([1.0, 0.0])
    except NotImplementedError:
        pytest.skip("evaluator.expected_random_ndcg is not written yet")
    # Two candidates, one Exact: mean gain 0.5 x (1 + 1/log2 3) / IDCG 1 = 0.815465
    out = audit.random_ndcg_per_query(labels_frame({1: ["E", "I"]}))
    assert out["mean"] == pytest.approx(0.815465, abs=1e-6)


# ------------------------------------------------------------------------- missing fields


NBSP, ZWSP = (
    chr(0x00A0),
    chr(0x200B),
)  # no-break space is Unicode whitespace; zero-width space is not
KELVIN = chr(0x212A)  # Kelvin sign: lowercases to an ASCII "k", so it checks case folding


def test_field_missingness_separates_nan_empty_and_placeholders():
    products = products_frame(
        [
            ("p1", "a", None, " nan ", "x", "x"),
            ("p2", "b", "", None, "x", "x"),
            ("p3", "c", "  \t", "red", "x", "x"),
            ("p4", "d", "N/A", "-", "x", "x"),
            ("p5", "e", NBSP, "blue", "x", "x"),  # empty
            ("p6", "f", ZWSP, "blue", "x", "x"),  # text
        ]
    )
    out = audit.field_missingness(products)
    assert out["n"] == 6
    brand = out["fields"]["product_brand"]
    assert (brand["nan"], brand["empty"], brand["placeholder"]) == (1, 3, 1)
    assert brand["missing_share"] == pytest.approx(4 / 6)
    color = out["fields"]["product_color"]
    assert (color["nan"], color["empty"], color["placeholder"]) == (1, 0, 2)  # " nan " and "-"
    assert out["fields"]["product_title"]["missing_share"] == 0.0


def test_patterns_match_strip_and_lowercase():
    # The regexes exist only to avoid copying columns; they must agree with the plain definition.
    values = [
        "",
        " ",
        "\t\n",
        NBSP,
        ZWSP,
        "a",
        " a ",
        "nan",
        " NaN ",
        "NAN.",
        "n/a",
        "N/A ",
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
        "x-",
        KELVIN,
        "\x1c",  # U+001C..U+001F: whitespace to Python, not to Rust's \s; the pattern adds them
        " \x1f ",
        "\x1dnan\x1e",
        "a\x1fb",
    ]
    frame = pl.DataFrame({"v": values})
    got = frame.select(
        empty=pl.col("v").str.contains(audit.EMPTY_PATTERN),
        placeholder=pl.col("v").str.contains(audit.PLACEHOLDER_PATTERN),
    )
    assert got["empty"].to_list() == [v.strip() == "" for v in values]
    assert got["placeholder"].to_list() == [v.strip().lower() in audit.PLACEHOLDERS for v in values]


def test_empty_inputs_raise():
    with pytest.raises(ValueError):
        audit.field_missingness(products_frame([]))
    with pytest.raises(ValueError):
        audit.exact_share_per_query(labels_frame({}))


def test_field_missingness_reads_a_lazy_frame():
    products = products_frame([("p1", "a", None, None, None, None)]).lazy()
    out = audit.field_missingness(products, fields=("product_title", "product_brand"))
    assert list(out["fields"]) == ["product_title", "product_brand"]
    assert out["fields"]["product_brand"]["nan_share"] == 1.0


# ---------------------------------------------------------------------------------- tokens


def test_token_counts_with_and_without_special_tokens():
    tok = WhitespaceTokenizer()
    assert audit.token_counts(["a b c", "", "x"], tok).tolist() == [3, 0, 1]
    assert audit.token_counts(["a b c"], tok, special_tokens=True).tolist() == [5]
    assert audit.token_counts(["q w"], tok, pairs_with=["a b c"], special_tokens=True).tolist() == [
        8
    ]
    texts, docs = pl.Series(["q", "q w"]), pl.Series(["a", "a b"])  # polars Series work too
    assert audit.token_counts(texts, tok, pairs_with=docs, special_tokens=True).tolist() == [5, 7]


def test_token_counts_run_in_chunks(monkeypatch):
    monkeypatch.setattr(audit, "_CHUNK", 2)
    tok = WhitespaceTokenizer()
    assert audit.token_counts(["a", "a b", "a b c", "a b c d", "e"], tok).tolist() == [
        1,
        2,
        3,
        4,
        1,
    ]
    assert tok.calls == 3


def test_counting_ignores_truncation_and_leaves_the_tokenizer_alone():
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tok = tokenizers.Tokenizer(WordLevel({"a": 0, "b": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.enable_truncation(max_length=2)
    assert audit.token_counts(["a b a b a"], tok).tolist() == [5]
    assert tok.truncation is not None  # the caller's tokenizer still truncates
    assert len(tok.encode("a b a b a")) == 2

    class HFLike:  # transformers' fast tokenizers expose the Rust tokenizer here
        backend_tokenizer = tok

    assert audit.token_counts(["a b a"], HFLike()).tolist() == [3]
    assert audit.tokenizer_sha256(HFLike()) == audit.tokenizer_sha256(tok)


def test_tokens_per_field_skips_missing_values():
    products = products_frame(
        [
            ("p1", "a b", None, "red", "x", None),
            ("p2", "c d e", "", "dark red", "x y", None),
            ("p3", None, "  ", None, "x", None),
        ]
    )
    out = audit.tokens_per_field(products, WhitespaceTokenizer())
    title = out["product_title"]
    assert title["n"] == 2 and title["p50"] == 2 and title["p90"] == 3 and title["max"] == 3
    assert out["product_brand"]["n"] == 0 and out["product_brand"]["p50"] is None
    assert out["product_color"]["mean"] == pytest.approx(1.5)
    assert out["product_description"]["n"] == 0


MARKUP_PRODUCTS = [
    # product_id, title, brand, color, bullets, description. p1's description is markup only, so
    # empty once cleaned; p2's is one raw word and two cleaned ones.
    ("p1", "Mug", None, None, "first line\nsecond line", "<br><br>"),
    ("p2", "Cup", "Acme", None, None, "a&nbsp;b"),
    ("p3", "Pot", None, None, None, None),
]


def test_field_tokens_count_the_cleaned_text_unless_raw():
    products = products_frame(MARKUP_PRODUCTS)
    tok = WhitespaceTokenizer()
    cleaned = audit.field_token_counts(products, tok)
    raw = audit.field_token_counts(products, tok, clean=False)
    assert cleaned.columns == ["product_id", *audit.TEXT_FIELDS]
    # "<br><br>" cleans to "" (null: no text); "a&nbsp;b" cleans to "a b"
    assert cleaned["product_description"].to_list() == [None, 2, None]
    assert raw["product_description"].to_list() == [1, 1, None]
    # clean_bullets: "first line. second line." is 4 words, as the two raw lines are
    assert cleaned["product_bullet_point"].to_list() == [4, None, None]
    assert audit.tokens_per_field(products, tok)["product_description"]["n"] == 1
    assert audit.tokens_per_field(products, tok, clean=False)["product_description"]["n"] == 2
    summary = audit.summarize_field_tokens(cleaned, pl.Series(["p2", "p3"]))
    assert summary["product_title"]["n"] == 2 and summary["product_description"]["max"] == 2


def test_add_cleaning_empties_counts_what_cleaning_removes():
    products = products_frame(MARKUP_PRODUCTS)
    missing = audit.field_missingness(products)
    audit.add_cleaning_empties(missing, audit.tokens_per_field(products, WhitespaceTokenizer()))
    description = missing["fields"]["product_description"]
    assert (description["nan"], description["empty"]) == (1, 0)
    assert description["empty_after_cleaning"] == 2  # p3 NaN and p1 markup only
    assert description["emptied_by_cleaning"] == 1
    assert description["empty_after_cleaning_share"] == pytest.approx(2 / 3)
    assert missing["fields"]["product_title"]["emptied_by_cleaning"] == 0
    tokens = {f: {"n": 3} for f in audit.TEXT_FIELDS}  # more text after cleaning than before
    with pytest.raises(ValueError):
        audit.add_cleaning_empties(audit.field_missingness(products), tokens)


def test_clean_products_matches_the_text_layer_cache(monkeypatch, tmp_path):
    """clean_products() must give text.product_frame()'s strings, byte for byte."""
    bullets = "one\ntwo.\n\n three"
    rows = [
        ("p1", "<b>Mug</b> &amp; Lid", "Acme&nbsp;Inc.", " red ", bullets, "<p>x</p>"),
        ("p2", "Cup\N{ZERO WIDTH SPACE}", "  ", None, None, "<br>"),
        ("p3", "Ｆｕｌｌ width", None, "Blue", "- dash\n", "&lt;p&gt;y&lt;/p&gt;"),
    ]
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    products_frame(rows).write_parquet(prepared / "us_products.parquet")
    monkeypatch.setenv("ESCI_DATA", str(tmp_path))
    expected = text.product_frame(rebuild=True).sort("product_id")
    got = audit.clean_products(products_frame(rows), list(text.PRODUCT_FIELDS))
    assert got.sort("product_id").equals(expected.select(got.columns))
    docs = audit.pair_documents(products_frame(rows), pl.Series(["p1", "p2", "p3"]))
    want = text.doc_texts(expected, "tbc", labels=True).to_list()
    assert docs.sort("product_id")["title_brand_color"].to_list() == want
    assert docs.sort("product_id")["title"].to_list() == [r[1] for r in rows]  # raw, as stored


def test_pair_tokens_templates_and_per_query_max():
    products = products_frame(
        [
            ("p1", "a b c", "Acme", None, "long bullets here", None),
            ("p2", "d", "  ", "red", None, None),
        ]
    )
    pairs = pl.DataFrame(
        {
            "query_id": [1, 1, 2],
            "query": ["q w", "q w", "z"],
            "product_id": ["p1", "p2", "p2"],
        }
    )
    out = audit.pair_tokens(pairs, products, WhitespaceTokenizer(), max_lens=(6, 8))
    # [CLS] q [SEP] d [SEP]: 3 + query + document tokens
    # title (raw): p1 -> 3 + 2 + 3 = 8; p2 (q1) -> 3 + 2 + 1 = 6; p2 (q2) -> 3 + 1 + 1 = 5
    title = out["title"]
    assert title["n"] == 3 and title["max"] == 8
    assert title["over_max_len"] == {"6": pytest.approx(1 / 3), "8": 0.0}
    # tbc text: p1 "a b c. Brand: Acme." -> 5 words -> 10; p2 "d. Color: red." (the whitespace
    # brand is skipped with its label) -> 3 words -> 8 for q1 and 7 for q2
    tbc = out["title_brand_color"]
    assert tbc["max"] == 10 and tbc["mean"] == pytest.approx((10 + 8 + 7) / 3)
    assert tbc["over_max_len"] == {"6": 1.0, "8": pytest.approx(1 / 3)}
    assert tbc["per_query_max"]["n"] == 2 and tbc["per_query_max"]["max"] == 10
    assert tbc["per_query_max"]["p50"] == 7  # query 2's only pair; query 1's max is 10
    assert out["query"]["n"] == 2 and out["query"]["max"] == 2


def test_pair_tokens_refuse_unknown_products():
    products = products_frame([("p1", "a", None, None, None, None)])
    pairs = pl.DataFrame({"query_id": [1], "query": ["q"], "product_id": ["p9"]})
    with pytest.raises(ValueError):
        audit.pair_tokens(pairs, products, WhitespaceTokenizer())


def test_document_text_joins_present_fields():
    frame = pl.DataFrame({"a": ["x", None, "  "], "b": ["y", "z", None]})
    assert frame.select(audit.document_text(["a", "b"]).alias("doc"))["doc"].to_list() == [
        "x y",
        "z",
        "",
    ]


def test_sample_is_seeded_and_ignores_row_order():
    products = pl.DataFrame({"product_id": [f"p{i:03d}" for i in range(100)]})
    shuffled = products.sample(fraction=1.0, shuffle=True, seed=7)
    a = audit.sample_product_ids(products, 10, seed=0)
    assert a.to_list() == audit.sample_product_ids(shuffled, 10, seed=0).to_list()
    assert a.len() == 10 and a.n_unique() == 10
    assert a.to_list() != audit.sample_product_ids(products, 10, seed=1).to_list()
    assert audit.sample_product_ids(products, 500).to_list() == products["product_id"].to_list()


# ------------------------------------------------------------------------------ duplicates

DUP_PRODUCTS = [
    ("p01", "Gluten Free Bread", "Acme", None, "soft  loaf", None),
    ("p02", " Gluten  Free\tBread ", "Acme", "", "soft loaf", "   "),  # = p01 after normalization
    ("p03", "Gluten Free Bread", "Acme", "white", "soft loaf", None),  # same title, other color
    ("p04", "Wheat Bread", None, None, None, None),
    ("p05", "Wheat Bread", "", " ", "", None),  # NaN and empty are the same: = p04
    ("p06", "wheat bread", None, None, None, None),  # case is kept: not p04
    ("p07", "Energy Bar", "Kind", "red", "nuts", "bar"),
]


def test_cluster_products_normalizes_whitespace_and_nan():
    clusters = audit.cluster_products(products_frame(DUP_PRODUCTS))
    assert clusters.columns == audit.CLUSTER_COLUMNS
    got = {pid: (cid, size, title_only) for pid, cid, size, title_only in clusters.iter_rows()}
    assert got == {
        "p01": ("p01", 2, False),
        "p02": ("p01", 2, False),
        "p03": ("p03", 1, False),
        "p04": ("p04", 2, True),  # "Wheat Bread" and nothing else: a title-only cluster
        "p05": ("p04", 2, True),
        "p06": ("p06", 1, False),  # a lone title-only product is not a title-only cluster
        "p07": ("p07", 1, False),
    }
    assert clusters["cluster_size"].dtype == pl.Int32


def test_cluster_key_reads_whitespace_as_python_does():
    # U+001C..U+001F split words for str.split() (and so for text.clean_field), not for Rust's \s
    rows = [("p1", "a\x1cb", None, None, None, None), ("p2", " a b\x1f", "\x1e", None, None, None)]
    clusters = audit.cluster_products(products_frame(rows))
    assert clusters["cluster_id"].to_list() == ["p1", "p1"]


def test_cluster_ids_do_not_depend_on_row_order():
    frame = products_frame(DUP_PRODUCTS)
    a = audit.cluster_products(frame)
    b = audit.cluster_products(frame.reverse())
    assert a.equals(b)


def test_cluster_products_refuses_duplicate_ids_and_a_non_title_key():
    with pytest.raises(ValueError):
        audit.cluster_products(products_frame(DUP_PRODUCTS + [DUP_PRODUCTS[0]]))
    with pytest.raises(ValueError):
        audit.cluster_products(
            products_frame(DUP_PRODUCTS), fields=("product_brand", "product_title")
        )


def test_cluster_summary_counts():
    out = audit.cluster_summary(audit.cluster_products(products_frame(DUP_PRODUCTS)))
    assert out["products"] == 7
    assert out["clusters"] == 5  # {p01, p02}, {p03}, {p04, p05}, {p06}, {p07}
    assert out["nonsingleton_clusters"] == 2
    assert out["products_in_nonsingleton_clusters"] == 4
    assert out["products_removed_by_dedup"] == 2
    assert out["title_only_clusters"] == 1 and out["products_in_title_only_clusters"] == 2
    assert out["largest_cluster"] == 2
    assert out["size_histogram"] == {"2": 2, "3-5": 0, "6-10": 0, "11+": 0}


# Hand-built clusters for the split, within-query and conflict arithmetic.
CLUSTERS = pl.DataFrame(
    {
        "product_id": ["a", "b", "c", "d", "e", "f"],
        "cluster_id": ["a", "a", "c", "c", "e", "f"],
        "cluster_size": [2, 2, 2, 2, 1, 1],
    }
).with_columns(pl.col("cluster_size").cast(pl.Int32))


def test_cluster_split_span():
    pairs = pairs_frame(
        [
            ("train", 1, "a", "E"),
            ("test", 9, "b", None),  # b's twin a is in train: spans through two ids
            ("train", 2, "c", "S"),
            ("test", 8, "c", None),  # c itself is in both splits; its twin d is unjudged
            ("test", 8, "e", None),
            ("dev", 3, "f", "I"),
            ("test", 7, "f", None),
        ]
    )
    out = audit.cluster_split_span(CLUSTERS, pairs)
    assert out["train_dev_products"] == 3  # a, c, f
    assert out["test_products"] == 4  # b, c, e, f
    assert out["nonsingleton_clusters_with_judged_products"] == 2
    assert out["spanning_clusters"] == 2  # {a, b} and {c, d}
    assert out["spanning_clusters_across_ids"] == 1  # only {a, b} links two different products
    assert out["test_products_also_judged_in_train_dev"] == 2  # c and f
    assert out["test_products_with_other_id_twin_in_train_dev"] == 1  # b


CONFLICT_PAIRS = pairs_frame(
    [
        ("train", 1, "a", "E"),
        ("train", 1, "b", "I"),  # one cluster, labels E and I: a conflict
        ("train", 1, "c", "S"),
        ("train", 2, "a", "E"),
        ("train", 2, "b", "E"),  # one cluster, same label: a duplicate, no conflict
        ("dev", 3, "c", "E"),
        ("dev", 3, "d", "S"),  # conflict E/S
        ("dev", 3, "e", "I"),
        ("test", 4, "a", None),
        ("test", 4, "b", None),  # a duplicate on test; no labels, so no conflict count
    ]
)


def test_within_query_duplicates():
    out = audit.within_query_duplicates(CONFLICT_PAIRS, CLUSTERS)
    assert out["train"] == {
        "queries": 2,
        "pairs": 5,
        "duplicate_groups": 2,
        "duplicate_groups_title_only": 0,  # CLUSTERS carries no flag: read as False
        "queries_with_duplicates": 2,
        "queries_with_duplicates_share": 1.0,
        "excess_pairs": 2,  # 5 pairs in 3 (query, cluster) groups
    }
    assert out["dev"]["duplicate_groups"] == 1 and out["dev"]["excess_pairs"] == 1
    assert out["test"]["duplicate_groups"] == 1 and out["test"]["excess_pairs"] == 1


def test_label_conflicts():
    out = audit.label_conflicts(CONFLICT_PAIRS, CLUSTERS)
    assert set(out) == {"train", "dev", "train_dev"}  # test has no labels yet
    train = out["train"]
    assert train["queries"] == 2 and train["duplicate_groups"] == 2
    assert train["conflicting_groups"] == 1
    assert train["queries_with_conflict"] == 1 and train["queries_with_conflict_share"] == 0.5
    assert train["pairs_in_conflicting_groups"] == 2
    assert train["label_sets"] == {"E/I": 1}
    assert out["dev"]["label_sets"] == {"E/S": 1}
    pooled = out["train_dev"]
    assert pooled["queries"] == 3 and pooled["conflicting_groups"] == 2
    assert pooled["queries_with_conflict_share"] == pytest.approx(2 / 3)
    assert pooled["label_sets"] == {"E/I": 1, "E/S": 1}


def test_label_sets_follow_esci_order():
    clusters = pl.DataFrame(
        {"product_id": ["x", "y", "z"], "cluster_id": ["x"] * 3, "cluster_size": [3] * 3}
    )
    pairs = pairs_frame([("train", 1, "x", "I"), ("train", 1, "y", "E"), ("train", 1, "z", "S")])
    assert audit.label_conflicts(pairs, clusters)["train"]["label_sets"] == {"E/S/I": 1}


def test_pairs_must_name_catalog_products():
    pairs = pairs_frame([("train", 1, "zz", "E")])
    with pytest.raises(ValueError):
        audit.within_query_duplicates(pairs, CLUSTERS)


def test_content_duplicate_clusters_returns_map_and_report():
    products = products_frame(DUP_PRODUCTS)
    pairs = pairs_frame(
        [
            ("train", 1, "p01", "E"),
            ("train", 1, "p02", "I"),  # conflict in a cluster with brand and bullets
            ("train", 3, "p04", "E"),
            ("train", 3, "p05", "I"),  # conflict in a title-only cluster
            ("test", 2, "p02", None),
            ("test", 2, "p03", None),
        ]
    )
    clusters, report = audit.content_duplicate_clusters(products, pairs)
    assert clusters.height == 7
    assert report["summary"]["nonsingleton_clusters"] == 2
    train = report["conflicts"]["train"]
    assert train["queries_with_conflict"] == 2
    assert (train["conflicting_groups"], train["conflicting_groups_title_only"]) == (2, 1)
    assert report["within_query"]["train"]["duplicate_groups_title_only"] == 1
    assert report["split_span"]["spanning_clusters_across_ids"] == 1  # p01 (train) ~ p02 (test)
    assert report["within_query"]["test"]["duplicate_groups"] == 0


def test_parquet_batches_match_the_in_memory_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_BATCH_ROWS", 2)  # 7 products are read as 4 batches
    frame = products_frame(DUP_PRODUCTS)
    path = tmp_path / "products.parquet"
    frame.write_parquet(path)
    ids = pl.Series(["p01", "p04", "p07"])
    tok = WhitespaceTokenizer()
    assert audit.field_missingness(path) == audit.field_missingness(frame)
    assert audit.field_missingness(path, ids=ids) == audit.field_missingness(frame, ids=ids)
    assert audit.field_missingness(path, ids=ids)["n"] == 3
    assert audit.tokens_per_field(path, tok, ids=ids) == audit.tokens_per_field(frame, tok, ids=ids)
    assert audit.tokens_per_field(path, tok, ids=ids)["product_title"]["n"] == 3
    assert audit.cluster_products(path).equals(audit.cluster_products(frame))


def test_write_clusters_round_trips(tmp_path):
    clusters = audit.cluster_products(products_frame(DUP_PRODUCTS))
    path = audit.write_clusters(clusters, tmp_path / "catalog" / "dup_clusters.parquet")
    assert pl.read_parquet(path).equals(clusters)
    assert not path.with_name(path.name + ".part").exists()


# ------------------------------------------------------------------- queries and sources


def test_query_overlap_arithmetic():
    out = audit.query_overlap(["a", "b", "c"], ["a", "a", "d", "e"])
    assert out["test_queries"] == 4
    assert out["shared_queries"] == 2  # both test queries whose string is "a"
    assert out["share"] == 0.5
    assert out["test_distinct_strings"] == 3
    assert out["shared_distinct_strings"] == 1
    assert out["share_distinct"] == pytest.approx(1 / 3)
    assert out["novel_rule_triggers"] is True


def test_query_overlap_never_matches_an_empty_key():
    out = audit.query_overlap(["", "a"], ["", "", "a", "b"])
    assert out["shared_queries"] == 1 and out["shared_distinct_strings"] == 1  # only "a"
    assert out["empty_keys"] == 2 and out["test_queries"] == 4
    assert out["share"] == 0.25


def test_token_set_ignores_order_repeats_and_punctuation():
    assert audit.token_set("11x14 frame, without mat") == audit.token_set("frame without mat 11x14")
    assert audit.token_set("a a b") == "a b"
    assert audit.token_set("-1 3/4'' drain") == "1 3 4 drain"
    assert audit.token_set("香奈儿") == "香奈儿"  # \w is Unicode, so non-Latin queries keep a key
    assert audit.token_set("!!") == ""


def test_novel_query_rule_is_strictly_above_one_percent():
    at = audit.query_overlap(["a"], ["a"] + [f"x{i}" for i in range(99)])
    assert at["share"] == 0.01 and at["novel_rule_triggers"] is False
    above = audit.query_overlap(["a", "b"], ["a", "b"] + [f"x{i}" for i in range(98)])
    assert above["share"] == 0.02 and above["novel_rule_triggers"] is True
    empty = audit.query_overlap(["a"], [])
    assert empty["share"] == 0.0 and empty["novel_rule_triggers"] is False


def test_source_mix_counts_each_query_once():
    pairs = pl.DataFrame(
        {
            "split": ["train", "train", "train", "dev", "test"],
            "query_id": [1, 1, 2, 3, 4],
            "source": ["negations", "negations", "other", "other", "other"],
        }
    )
    out = audit.source_mix(pairs)
    assert out["train"]["queries"] == 2
    assert out["train"]["counts"] == {"other": 1, "negations": 1}  # ordered by total count
    assert out["train"]["shares"]["negations"] == 0.5
    assert out["test"]["counts"] == {"other": 1, "negations": 0}


def test_source_mix_refuses_two_sources_for_one_query():
    pairs = pl.DataFrame(
        {"split": ["train", "train"], "query_id": [1, 1], "source": ["other", "negations"]}
    )
    with pytest.raises(ValueError):
        audit.source_mix(pairs)


# -------------------------------------------------------------------------- sealed test


def _fake_open(qrels, calls):
    def open_test_qrels(purpose, run_files=(), note=""):
        calls.append(purpose)
        return qrels

    return open_test_qrels


CANDIDATES_SHA = {"us_test_candidates.parquet": {"bytes": 10, "sha256": "aa"}}


def test_sealed_reads_go_through_the_ledger_purpose(monkeypatch, tmp_path):
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    candidates = pl.DataFrame({"query_id": [4, 4, 5], "product_id": ["a", "b", "e"]})
    qrels = pl.DataFrame(
        {"query_id": [4, 4, 5], "product_id": ["a", "b", "e"], "esci_label": ["E", "S", "I"]}
    )
    calls = []
    monkeypatch.setattr(sealing, "open_test_qrels", _fake_open(qrels, calls))
    out = audit.read_sealed_label_stats(candidates, CANDIDATES_SHA)
    assert calls == ["stats:test-label-mix"]
    assert out["status"] == "ok" and out["purpose"] == "stats:test-label-mix"
    assert out["label_counts"] == {"E": 1, "S": 1, "C": 0, "I": 1}
    assert out["exact_share"]["queries_without_exact"] == 1  # query 5
    # a (E) and b (S) share a cluster in CLUSTERS; the read computes no conflicts (plan 2.2)
    assert set(out) == set(audit.TEST_SECTION_KEYS)
    assert out["schema"] == audit.TEST_SECTION_SCHEMA and out["inputs"] == CANDIDATES_SHA
    assert audit.stale_reason(out, CANDIDATES_SHA) is None


def test_sealed_read_refuses_partial_label_coverage(monkeypatch):
    candidates = pl.DataFrame({"query_id": [4, 4], "product_id": ["a", "b"]})
    qrels = pl.DataFrame({"query_id": [4], "product_id": ["a"], "esci_label": ["E"]})
    monkeypatch.setattr(sealing, "open_test_qrels", _fake_open(qrels, []))
    with pytest.raises(ValueError):
        audit.read_sealed_label_stats(candidates)


def _saved_section(**changes):
    section = {
        "status": "ok",
        "schema": audit.TEST_SECTION_SCHEMA,
        "purpose": audit.TEST_PURPOSE,
        "read_utc": "t",
        "inputs": CANDIDATES_SHA,
        "label_counts": {"E": 1, "S": 0, "C": 0, "I": 0},
        "label_mix": {"E": 1.0, "S": 0.0, "C": 0.0, "I": 0.0},
        "exact_share": {},
    }
    return {k: v for k, v in {**section, **changes}.items() if v is not None}


def test_carried_test_section_keeps_only_a_read_of_the_current_inputs(tmp_path):
    def save(section):
        (tmp_path / "audit.json").write_text(json.dumps({"test_labels": section}))

    other = {"us_test_candidates.parquet": {"bytes": 12, "sha256": "bb"}}
    assert audit.carried_test_section(CANDIDATES_SHA, tmp_path) is None  # no file
    save({"status": "not_read"})
    assert audit.carried_test_section(CANDIDATES_SHA, tmp_path) is None
    save(_saved_section())
    kept = audit.carried_test_section(CANDIDATES_SHA, tmp_path)
    assert kept == {**_saved_section(), "carried_over": True}
    stale = audit.carried_test_section(other, tmp_path)  # the data was re-prepared
    assert stale["status"] == "stale" and "changed" in stale["reason"]
    assert stale["previous"] == _saved_section()  # the old numbers are kept, apart
    save(stale)  # a stale record is carried as it is, and restored if the inputs come back
    assert audit.carried_test_section(other, tmp_path) == stale
    assert audit.carried_test_section(CANDIDATES_SHA, tmp_path)["status"] == "ok"
    save(_saved_section(schema=None, conflicts={}))  # the schema before the fix
    assert "schema" in audit.carried_test_section(CANDIDATES_SHA, tmp_path)["reason"]
    save(_saved_section(exact_share=None))
    assert "exact_share" in audit.carried_test_section(CANDIDATES_SHA, tmp_path)["reason"]
    (tmp_path / "audit.json").write_text("{not json")
    assert audit.carried_test_section(CANDIDATES_SHA, tmp_path) is None


# ---------------------------------------------------------------------- whole pipeline


def write_prepared(root):
    """A miniature ESCI_DATA/prepared with the real schemas."""
    prepared = root / "prepared"
    prepared.mkdir(parents=True)
    products_frame(
        DUP_PRODUCTS + [("p08", "Unjudged Thing", None, None, None, None)]
    ).write_parquet(prepared / "us_products.parquet")
    train_dev = pl.DataFrame(
        [
            (1, "Gluten free bread", "p01", "E", "gluten free bread", "other", "train"),
            (1, "Gluten free bread", "p02", "I", "gluten free bread", "other", "train"),
            (1, "Gluten free bread", "p03", "S", "gluten free bread", "other", "train"),
            (2, "wheat bread", "p04", "E", "wheat bread", "negations", "train"),
            (2, "wheat bread", "p05", "E", "wheat bread", "negations", "train"),
            (
                3,
                "energy bar without nuts",
                "p06",
                "I",
                "energy bar without nuts",
                "negations",
                "dev",
            ),
            (
                3,
                "energy bar without nuts",
                "p07",
                "E",
                "energy bar without nuts",
                "negations",
                "dev",
            ),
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
    )
    train_dev.write_parquet(prepared / "us_train_dev.parquet")
    test = pl.DataFrame(
        [
            (4, "Gluten  FREE bread", "p02", "gluten free bread", "other"),
            (4, "Gluten  FREE bread", "p03", "gluten free bread", "other"),
            (5, "protein bar", "p05", "protein bar", "behavioral"),
            (5, "protein bar", "p07", "protein bar", "behavioral"),
        ],
        schema={
            "query_id": pl.Int64,
            "query": pl.String,
            "product_id": pl.String,
            "query_norm": pl.String,
            "source": pl.String,
        },
        orient="row",
    )
    test.write_parquet(prepared / "us_test_candidates.parquet")
    qrels = test.select("query_id", "product_id").with_columns(
        esci_label=pl.Series(["E", "E", "I", "S"])
    )
    return qrels


def test_run_end_to_end_on_a_miniature_catalog(monkeypatch, tmp_path):
    data = tmp_path / "esci-data"
    qrels = write_prepared(data)
    monkeypatch.setenv("ESCI_DATA", str(data))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    calls = []
    monkeypatch.setattr(sealing, "open_test_qrels", _fake_open(qrels, calls))

    report = audit.run(tokenizer=WhitespaceTokenizer(), sample_size=3, log=lambda line: None)
    assert calls == []  # no test-label read without include_test
    assert report["test_labels"]["status"] == "not_read"
    assert report["splits"]["train"] == {"queries": 2, "pairs": 5}
    assert report["label_mix"]["train_dev"]["counts"] == {"E": 4, "S": 1, "C": 0, "I": 2}
    assert (
        report["query_overlap"]["test_vs_train_dev"]["shared_queries"] == 1
    )  # "gluten free bread"
    assert report["query_overlap"]["test_vs_train_dev_raw"]["shared_queries"] == 0
    assert report["query_overlap"]["dev_vs_train"]["shared_queries"] == 0
    missing = report["missingness"]
    assert (missing["all"]["n"], missing["judged"]["n"], missing["test"]["n"]) == (8, 7, 4)
    # test products p02, p03, p05, p07: one NaN brand (p05 has ""), so 0 NaN, 1 empty
    assert missing["test"]["fields"]["product_brand"]["empty"] == 1
    assert missing["judged"]["fields"]["product_description"]["emptied_by_cleaning"] == 0
    assert report["duplicates"]["conflicts"]["train"]["queries_with_conflict"] == 1  # p01 E, p02 I
    tokens = report["tokens"]
    assert tokens["sample"]["size"] == 3
    assert {p: tokens["fields"][p]["product_title"]["n"] for p in tokens["fields"]} == {
        "sample": 3,
        "judged": 7,
        "test": 4,
    }
    assert tokens["fields_raw"]["judged"]["product_title"]["n"] == 7
    assert tokens["pair_templates"]["title_brand_color"]["template"] == "tbc"
    assert tokens["cleaning"]["fingerprint"] == text.cleaning_fingerprint()
    clusters = pl.read_parquet(data / "artifacts" / "catalog" / "dup_clusters.parquet")
    assert clusters.height == 8

    written = audit.write_outputs(report, tmp_path / "results", tmp_path / "fragment.md")
    assert [p.name for p in written] == ["audit.json", "audit.md", "fragment.md"]
    assert not list(tmp_path.rglob("*.part"))
    assert (
        json.loads((tmp_path / "results" / "audit.json").read_text(encoding="utf-8"))["splits"][
            "dev"
        ]["queries"]
        == 1
    )
    md = (tmp_path / "results" / "audit.md").read_text(encoding="utf-8")
    assert "## Label mix" in md and "not read" in md
    assert "\r\n" not in md
    fragment = (tmp_path / "fragment.md").read_text(encoding="utf-8")
    assert "## Data" in fragment and "per product" in fragment

    report = audit.run(
        include_test=True, tokenizer=WhitespaceTokenizer(), sample_size=3, log=lambda line: None
    )
    assert calls == ["stats:test-label-mix"]
    assert report["test_labels"]["label_counts"] == {"E": 2, "S": 1, "C": 0, "I": 1}
    assert "conflicts" not in report["test_labels"]
    inputs = report["meta"]["inputs"]
    assert report["test_labels"]["inputs"] == {"us_test_candidates.parquet": inputs[
        "us_test_candidates.parquet"
    ]}  # fmt: skip
    assert "stats:test-label-mix" in audit.render_markdown(report)
    assert "not read" not in audit.render_fragment(report)
    stale = {"status": "stale", "reason": "x changed", "previous": report["test_labels"]}
    assert "no longer applies" in audit.render_markdown({**report, "test_labels": stale})
    assert "not read" in audit.render_fragment({**report, "test_labels": stale})


def _command(monkeypatch, tmp_path):
    """The `esci audit` handler over write_prepared(), writing under tmp_path, with a fake read."""
    from esci_search.commands import audit as command

    qrels = write_prepared(tmp_path / "esci-data")
    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "esci-data"))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "repo")
    monkeypatch.setattr(audit, "load_tokenizer", lambda name=audit.TOKENIZER: WhitespaceTokenizer())
    calls = []

    def fake(purpose, run_files=(), note=""):
        calls.append(purpose)
        with open(config.ledger_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps({"purpose": purpose}) + "\n")
        return qrels

    monkeypatch.setattr(sealing, "open_test_qrels", fake)

    def run(*flags: str) -> dict:
        parser = argparse.ArgumentParser()
        command.register(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["audit", *flags])
        assert args.func(args) == 0
        return json.loads((config.results_dir() / "audit.json").read_text(encoding="utf-8"))

    return run, calls


def test_command_reads_once_keeps_the_section_and_rereads_on_request(monkeypatch, tmp_path):
    run, calls = _command(monkeypatch, tmp_path)
    first = run("--include-test")["test_labels"]
    assert calls == [audit.TEST_PURPOSE] and first["status"] == "ok"
    kept = run()["test_labels"]  # no flag: the read is carried over
    assert kept == {**first, "carried_over": True}
    again = run("--include-test")["test_labels"]  # already read for these inputs: no second read
    assert calls == [audit.TEST_PURPOSE] and again["read_utc"] == first["read_utc"]
    run("--include-test", "--reread")
    assert calls == [audit.TEST_PURPOSE] * 2 and len(sealing.ledger_entries()) == 2


def test_command_rejects_reread_without_include_test(monkeypatch, tmp_path):
    from esci_search.commands import audit as command

    _, calls = _command(monkeypatch, tmp_path)
    assert command._run(argparse.Namespace(include_test=False, reread=True)) == 2
    assert calls == []


def test_command_registers_the_flag():
    from esci_search.commands import audit as command

    parser = argparse.ArgumentParser()
    command.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["audit", "--include-test"])
    assert args.include_test is True and callable(args.func)
    assert parser.parse_args(["audit"]).include_test is False
    assert parser.parse_args(["audit", "--include-test", "--reread"]).reread is True
    with pytest.raises(SystemExit):  # no prefix of the flag starts a sealed read
        parser.parse_args(["audit", "--include"])


def test_peak_memory_is_readable():
    peak = audit.peak_memory_mb()
    assert peak is None or peak > 0


# ------------------------------------------------------------------------ real data

have_prepared = all(
    (config.prepared_dir() / name).exists()
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet", "us_products.parquet")
)
needs_prepared = pytest.mark.skipif(
    not have_prepared, reason="prepared files missing (uv run esci data prepare)"
)


@pytest.mark.data
@needs_prepared
def test_dev_shares_no_normalized_query_with_train():
    td = pl.read_parquet(
        config.prepared_dir() / "us_train_dev.parquet", columns=["query_norm", "role"]
    )
    train = td.filter(pl.col("role") == "train")["query_norm"].to_list()
    dev = td.filter(pl.col("role") == "dev")["query_norm"].unique().to_list()
    assert audit.query_overlap(train, dev)["shared_queries"] == 0


@pytest.mark.data
@needs_prepared
def test_every_judged_product_is_in_the_catalog():
    products = pl.scan_parquet(config.prepared_dir() / "us_products.parquet").select("product_id")
    for name in ("us_train_dev.parquet", "us_test_candidates.parquet"):
        judged = pl.scan_parquet(config.prepared_dir() / name).select("product_id").unique()
        assert judged.join(products, on="product_id", how="anti").collect().height == 0


@pytest.mark.data
def test_tokenizer_json_counts_like_transformers():
    """load_tokenizer() skips transformers; it must count exactly as AutoTokenizer does."""
    try:
        direct = audit.load_tokenizer()
        from transformers import AutoTokenizer

        reference = AutoTokenizer.from_pretrained(audit.TOKENIZER)
    except (ImportError, OSError, ValueError) as e:  # offline without a cached copy
        pytest.skip(f"tokenizer unavailable: {e}")
    texts = [
        "Gluten-FREE bread, 24 oz",
        "Café crème brûlée kit",
        "USB-C 3.1 cable (6ft)",
        "日本語 テスト",
        "",
    ]
    queries = ["energy bar without nuts"] * len(texts)
    assert (
        audit.token_counts(texts, direct).tolist() == audit.token_counts(texts, reference).tolist()
    )
    assert audit.token_counts(queries, direct, pairs_with=texts, special_tokens=True).tolist() == [
        len(ids) for ids in reference(queries, texts)["input_ids"]
    ]


@pytest.mark.data
def test_saved_cluster_map_covers_the_catalog():
    path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    if not path.exists():
        pytest.skip("run `uv run esci audit` first")
    clusters = pl.read_parquet(path)
    assert clusters.height == 1_215_854
    assert clusters["product_id"].n_unique() == clusters.height
    sizes = clusters.group_by("cluster_id").agg(n=pl.len(), size=pl.col("cluster_size").first())
    assert (sizes["n"] == sizes["size"]).all()
    # the cluster id is a member: the smallest product_id in the cluster
    assert clusters.filter(pl.col("product_id") == pl.col("cluster_id")).height == sizes.height
