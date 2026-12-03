"""Tests for esci_search.retrieval_lexical: Protocol B stage 1a (bm25s top-500).

Agent-written (2026-10-28). The default tests are synthetic and fast. They pin the score arrays
to bm25s.BM25.index() bit for bit, the top-k order and tie rule, the exactness of the sharded
(2-thread) path, independence from catalog row order, the bm25s save/load round trip and the
selection rule. The data-marked tests check the built artifacts and run files when they exist.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import pytest

bm25s = pytest.importorskip("bm25s")

from esci_search import config, text
from esci_search import retrieval_lexical as lex

DOCS = {
    "B000000003": "Red cotton T-Shirt, men's size L. Soft red cotton.",
    "B000000001": "Blue denim jeans 32x30 slim fit",
    "0000000002": "Stainless steel water bottle 32oz w/ lid",
    "B000000004": "Red cotton T-Shirt, men's size L. Soft red cotton.",  # duplicate: exact ties
    "B000000005": "",
    "B000000006": "the and of",  # stopwords only: an empty document
    "A000000007": "Gluten free bread loaf, whole grain bread",
    "B000000008": "Wireless mouse, 2.4 GHz, USB receiver, black",
    "B000000009": "Wireless keyboard and mouse combo, black, USB",
    "B000000010": "Energy bar without nuts, chocolate chip, 12 pack",
    "B000000011": "Red wine glasses, set of 4",
    "B000000012": "Cotton balls 200 count",
}


def _random_corpus(n_docs: int = 300, n_vocab: int = 40, seed: int = 0):
    """Random documents over a small vocabulary, so many scores tie exactly."""
    rng = random.Random(seed)
    words = [f"w{i}" for i in range(n_vocab)]
    pids = [f"P{rng.randrange(10**9):09d}" for _ in range(n_docs)]
    assert len(set(pids)) == n_docs
    tokens = [
        [rng.choice(words[: rng.randint(2, n_vocab)]) for _ in range(rng.randint(0, 25))]
        for _ in range(n_docs)
    ]
    return pids, tokens


def _bm25s_on_postings(postings, k1, b):
    """bm25s's own index() on the postings' documents and vocabulary (ids in doc order)."""
    flat_docs = []
    for d in range(postings.n_docs):
        flat_docs.append([])
    # Rebuild each document's token ids from the CSC arrays (tf copies of each term).
    indptr, indices, tf = (
        np.asarray(postings.indptr),
        np.asarray(postings.indices),
        np.asarray(postings.tf),
    )
    for t in range(postings.n_vocab):
        for j in range(indptr[t], indptr[t + 1]):
            flat_docs[indices[j]].extend([t] * int(tf[j]))
    vocab = {w: i for i, w in enumerate(postings.vocab)}
    retriever = bm25s.BM25(k1=k1, b=b, method="lucene")
    retriever.index(
        bm25s.tokenization.Tokenized(ids=flat_docs, vocab=vocab),
        create_empty_token=False,
        show_progress=False,
    )
    return retriever


def _ordered_tokens(pids, tokens):
    order = sorted(range(len(pids)), key=lambda i: pids[i])
    return [tokens[i] for i in order]


@pytest.mark.parametrize("k1,b", [(0.3, 0.6), (0.9, 0.4), (1.2, 0.75), (1.5, 0.75), (0.3, 0.9)])
def test_score_arrays_equal_bm25s_index_bit_for_bit(k1, b):
    pids, tokens = _random_corpus()
    postings = lex.postings_from_tokens(pids, tokens)
    ours = lex.bm25_scores(postings, k1, b)
    theirs = _bm25s_on_postings(postings, k1, b).scores
    assert ours.dtype == theirs["data"].dtype == np.float32
    assert np.array_equal(ours, theirs["data"])
    assert np.array_equal(postings.indices, theirs["indices"])
    assert postings.indices.dtype == theirs["indices"].dtype
    assert np.array_equal(postings.indptr, theirs["indptr"])
    assert postings.indptr.dtype == theirs["indptr"].dtype


def test_document_order_matches_bm25s_from_raw_documents():
    # bm25s indexing the token lists (its own vocabulary, in set order) scores every document
    # exactly as we do: the order of query tokens fixes the float32 sums, not the vocab ids.
    pids, tokens = _random_corpus(seed=3)
    postings = lex.postings_from_tokens(pids, tokens)
    index = lex.LexicalIndex.from_postings(postings, 0.9, 0.4)
    theirs = bm25s.BM25(k1=0.9, b=0.4, method="lucene")
    theirs.index(_ordered_tokens(pids, tokens), show_progress=False)
    rng = random.Random(1)
    for _ in range(50):
        query = [f"w{rng.randrange(45)}" for _ in range(rng.randint(1, 6))]  # some out of vocab
        assert np.array_equal(index.scores(index.token_ids(query)), theirs.get_scores(query))


def test_idf_equals_bm25s_lucene_idf():
    from bm25s.scoring import _score_idf_lucene

    df = np.array([1, 2, 7, 1000, 99_999, 500_000, 1_215_853])
    ours = lex.idf_lucene(df, 1_215_854)
    theirs = np.zeros(df.size, dtype=np.float32)
    for i, d in enumerate(df.tolist()):
        theirs[i] = _score_idf_lucene(d, N=1_215_854)
    assert np.array_equal(ours, theirs)


def test_chunk_sizes_do_not_change_the_arrays():
    pids, tokens = _random_corpus(seed=5)
    postings = lex.postings_from_tokens(pids, tokens)
    flat = np.array(
        [postings.vocab.index(t) for doc in _ordered_tokens(pids, tokens) for t in doc],
        dtype=np.int32,
    )
    for chunk in (1, 7, 50, 10**9):
        indptr, indices, tf = lex.csc_skeleton(flat, postings.doc_len, postings.n_vocab, chunk)
        assert np.array_equal(indptr, postings.indptr)
        assert np.array_equal(indices, postings.indices)
        assert np.array_equal(tf, postings.tf)
    whole = lex.bm25_scores(postings, 0.9, 0.4)
    for chunk in (1, 13, 10**9):
        assert np.array_equal(lex.bm25_scores(postings, 0.9, 0.4, chunk=chunk), whole)


def test_doc_chunks_cover_every_document_once():
    doc_len = np.array([0, 5, 3, 0, 20, 1, 1, 0])
    for limit in (1, 4, 6, 100):
        chunks = lex._doc_chunks(doc_len, limit)
        assert chunks[0][0] == 0 and chunks[-1][1] == doc_len.size
        assert all(a < b for a, b in chunks)
        assert all(chunks[i][1] == chunks[i + 1][0] for i in range(len(chunks) - 1))
        for a, b in chunks:
            assert b - a == 1 or doc_len[a:b].sum() <= limit


def test_top_k_orders_by_score_then_document_and_skips_zeros():
    scores = np.array([0, 3, 1, 3, 0, 2, 3], dtype=np.float32)
    docs, values, left_out = lex.top_k(scores, 2)
    assert docs.tolist() == [1, 3] and values.tolist() == [3, 3] and left_out == 1
    docs, values, left_out = lex.top_k(scores, 10)
    assert docs.tolist() == [1, 3, 6, 5, 2] and left_out == 0
    docs, values, left_out = lex.top_k(scores, 3)
    assert docs.tolist() == [1, 3, 6] and left_out == 0
    docs, _, _ = lex.top_k(np.zeros(5, dtype=np.float32), 3)
    assert docs.size == 0
    docs, _, _ = lex.top_k(scores, 2, offset=100)
    assert docs.tolist() == [101, 103]


def test_sharded_search_is_exact():
    pids, tokens = _random_corpus(n_docs=400, n_vocab=12, seed=7)  # heavy ties
    index = lex.LexicalIndex.from_postings(lex.postings_from_tokens(pids, tokens), 0.3, 0.6)
    rng = random.Random(2)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in range(60):
            q = index.token_ids([f"w{rng.randrange(14)}" for _ in range(rng.randint(0, 4))])
            k = rng.choice([1, 5, 37, 500])
            want = index.search_ids(q, k)
            for shards in (2, 3):
                got = index.search_ids_sharded(q, k, pool, shards)
                assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
                assert got[2] == want[2]
            assert np.array_equal(index.shard_scores(q, 50, 260), index.scores(q)[50:260])


def test_catalog_row_order_does_not_change_the_index():
    pids, tokens = _random_corpus(seed=11)
    a = lex.postings_from_tokens(pids, tokens)
    order = list(range(len(pids)))
    random.Random(4).shuffle(order)
    b = lex.postings_from_tokens([pids[i] for i in order], [tokens[i] for i in order])
    assert a.product_ids == b.product_ids == sorted(pids)
    assert a.vocab == b.vocab
    for field in ("indptr", "indices", "tf", "doc_len"):
        assert np.array_equal(getattr(a, field), getattr(b, field))


def _synthetic_index(k1=0.9, b=0.4):
    pids = list(DOCS)
    tokens = text.tokenize_many(DOCS.values())
    postings = lex.postings_from_tokens(pids, tokens)
    return postings, lex.LexicalIndex.from_postings(postings, k1, b)


QUERIES = pl.DataFrame(
    {
        "query_id": [5, 1, 9, 3],
        "query": ["red cotton shirt", "wireless mouse black", "the of and", "zzzz qqqq"],
    }
)


def test_retrieve_frame_format_and_tie_order():
    _, index = _synthetic_index()
    frame, stats = lex.retrieve(index, QUERIES, k=500, threads=2)
    assert frame.columns == ["query_id", "product_id", "score", "rank"]
    assert frame.schema["query_id"] == pl.Int64 and frame.schema["product_id"] == pl.String
    assert frame.schema["score"] == pl.Float64 and frame.schema["rank"] == pl.Int32
    assert set(frame["query_id"].unique().to_list()) == {5, 1}  # stopword-only and OOV: no rows
    assert stats["queries"] == 4 and stats["queries_with_no_rows"] == 2
    assert stats["queries_without_vocab_tokens"] == 2 and stats["rows"] == frame.height
    for qid, group in frame.group_by("query_id"):
        group = group.sort("rank")
        assert group["rank"].to_list() == list(range(1, group.height + 1))
        assert (group["score"] > 0).all()
        assert group["score"].diff().drop_nulls().le(0).all()
    red = frame.filter(pl.col("query_id") == 5).sort("rank")
    # The two identical T-shirts tie exactly and come in product_id order.
    assert red["product_id"].head(2).to_list() == ["B000000003", "B000000004"]
    assert red["score"][0] == red["score"][1]
    same, _ = lex.retrieve(index, QUERIES, k=500, threads=1)
    assert same.equals(frame)


def test_retrieve_respects_k_and_reports_cut_ties():
    _, index = _synthetic_index()
    frame, stats = lex.retrieve(index, QUERIES.head(1), k=1)
    assert frame.height == 1 and frame["product_id"][0] == "B000000003"
    assert stats["queries_with_cut_tie_at_k"] == 1 and stats["tied_documents_left_out_at_k"] == 1


def test_bm25s_save_load_round_trip(tmp_path):
    postings, index = _synthetic_index(0.3, 0.6)
    lex.save_bm25s(tmp_path, index.data, postings, 0.3, 0.6)
    (tmp_path / "manifest.json").write_text(json.dumps({"config": "test", "index_id": "x"}))
    loaded = lex.LexicalIndex.load(tmp_path, mmap=True)
    assert isinstance(loaded.data, np.memmap)
    assert loaded.k1 == 0.3 and loaded.b == 0.6
    a, _ = lex.retrieve(index, QUERIES, k=500, threads=1)
    b, _ = lex.retrieve(loaded, QUERIES, k=500, threads=1)
    assert a.equals(b)
    # bm25s's own retrieve returns the same scores (its tie order is its own), but it pads the
    # list with non-matching documents at score 0, which we do not return.
    tokens = text.tokenize("red cotton shirt")
    _, scores = loaded.retriever.retrieve([tokens], k=5, show_progress=False, sorted=True)
    ours = a.filter(pl.col("query_id") == 5).sort("rank")["score"].to_numpy()
    assert ours.size == 4 and (scores[0] == 0).sum() == 1
    theirs = np.sort(scores[0][scores[0] > 0])[::-1].astype(np.float64)
    assert np.array_equal(theirs, ours)


def test_select_rule_breaks_near_ties_with_the_secondary_metric():
    def entry(name, primary, secondary):
        return {"config": name, "clustered": {lex.PRIMARY: primary, lex.SECONDARY: secondary}}

    entries = [entry("a", 0.800, 0.10), entry("b", 0.7995, 0.12), entry("c", 0.79, 0.50)]
    assert lex.select(entries)["config"] == "b"  # within 0.001 of the best, higher DCG
    entries = [entry("a", 0.800, 0.10), entry("b", 0.7985, 0.12)]
    assert lex.select(entries)["config"] == "a"  # outside the tolerance
    entries = [entry("a", 0.8, 0.1), entry("b", 0.8, 0.1)]
    assert lex.select(entries)["config"] == "a"  # exact tie keeps grid order


def test_merge_top_k_counts_left_out_ties_across_shards():
    # Per-shard top 3: shard A cut two more documents tied at 3.0, shard B had only two matches.
    parts = [
        (np.array([1, 2, 3], np.int32), np.array([5, 3, 3], np.float32), 2),
        (np.array([7, 9], np.int32), np.array([4, 3], np.float32), 0),
    ]
    docs, _, left_out = lex._merge_top_k(parts, 3)
    assert docs.tolist() == [1, 7, 2] and left_out == 2 + 2  # 3 and 9 here, two inside shard A
    docs, _, left_out = lex._merge_top_k(parts, 2)
    assert docs.tolist() == [1, 7] and left_out == 0


def test_share_distribution_bins_and_exclusions():
    frame = pl.DataFrame({"pool_recall_e@500": [0.0, 0.1, 0.5, 1.0, 1.0, None]})
    out = lex.share_distribution(frame)
    assert out["n"] == 5 and out["excluded"] == 1
    assert out["bins"]["0"]["queries"] == 1 and out["bins"]["1"]["queries"] == 2
    assert out["bins"]["(0, 0.25)"]["queries"] == 1 and out["bins"]["[0.5, 0.75)"]["queries"] == 1
    assert abs(out["mean"] - 0.52) < 1e-12


def test_tokenizer_fingerprint_is_deterministic():
    fp = lex.tokenizer_fingerprint()
    assert len(fp) == 64 and fp == lex.tokenizer_fingerprint()
    assert all(c in "0123456789abcdef" for c in fp)


def test_config_names():
    assert lex.config_name(0.9, 0.4) == "tbcb_lucene_k1-0.9_b-0.4"
    assert lex.config_name(1.5, 0.75) == "tbcb_lucene_k1-1.5_b-0.75"
    assert len({lex.config_name(k1, b) for k1, b in lex.GRID}) == len(lex.GRID)


# ------------------------------------------------------------------------------ data tests

_POSTINGS = lex.postings_dir() / "manifest.json"
_DEV_RUN = config.runs_dir() / "B" / "dev" / f"{lex.SYSTEM}.parquet"


@pytest.mark.data
@pytest.mark.skipif(
    not _POSTINGS.exists(), reason="postings not built (uv run esci lexical postings)"
)
def test_real_catalog_sample_matches_bm25s_bit_for_bit():
    postings = lex.load_postings(check=False)
    out = lex.parity_check(postings, 0.9, 0.4, n_docs=3_000)
    assert out["data_identical"] and out["indices_identical"] and out["indptr_identical"]


@pytest.mark.data
@pytest.mark.skipif(
    not _POSTINGS.exists(), reason="postings not built (uv run esci lexical postings)"
)
def test_real_documents_hold_their_own_tokens():
    # The build tokenizes the catalog in file order and scatters each part into product_id
    # order; re-tokenize a random sample from the cleaned catalog and compare every stream.
    d = lex.postings_dir()
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    offsets = np.load(d / "offsets.npy", mmap_mode="r")
    flat = np.load(d / "token_ids.npy", mmap_mode="r")
    pids = pl.read_parquet(d / "product_ids.parquet")["product_id"]
    assert pids.is_sorted() and pids.n_unique() == pids.len()
    sample = np.sort(np.random.default_rng(0).choice(pids.len(), 2_000, replace=False))
    wanted = pids.gather(sample)
    fields = list(text.TEMPLATES[lex.TEMPLATE])
    rows = (
        pl.scan_parquet(text.products_clean_path())
        .select("product_id", *fields)
        .filter(pl.col("product_id").is_in(wanted.implode()))
        .collect()
        .sort("product_id")
    )
    assert rows["product_id"].equals(wanted, check_names=False)
    expected = text.tokenize_many(text.doc_texts(rows, lex.TEMPLATE, labels=False).to_list())
    for doc, want in zip(sample.tolist(), expected, strict=True):
        got = [vocab[t] for t in flat[offsets[doc] : offsets[doc + 1]].tolist()]
        assert got == want


@pytest.mark.data
@pytest.mark.skipif(not _DEV_RUN.exists(), reason="B-bm25 dev run not written")
def test_dev_run_file_shape():
    run = pl.read_parquet(_DEV_RUN)
    assert run.columns == ["query_id", "product_id", "score", "rank"]
    shape = run.group_by("query_id").agg(
        pl.len().alias("n"), pl.col("rank").min().alias("lo"), pl.col("rank").max().alias("hi")
    )
    assert (shape["lo"] == 1).all() and (shape["hi"] == shape["n"]).all()
    assert (shape["n"] <= lex.K).all()
    ordered = run.sort("query_id", "rank")
    same_query = ordered["query_id"].diff().fill_null(1) == 0
    score_step = ordered["score"].diff()
    assert not (same_query & (score_step > 0)).any()  # scores never rise down a list
    pid = ordered["product_id"]
    tie = same_query & (score_step == 0)
    assert not (tie & (pid < pid.shift(1))).any()  # equal scores in product_id order
