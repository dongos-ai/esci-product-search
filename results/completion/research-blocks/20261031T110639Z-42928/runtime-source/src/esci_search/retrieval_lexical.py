"""Protocol B stage 1a: bm25s over the full US catalog, top 500 per query.

Agent-written (2026-10-28). The lexical half of the funnel's first stage (plan 2.4). Every US
product (1,215,854) is indexed on text.doc_texts(product_frame, "tbcb", labels=False), that is
title + brand + color + bullets, cut into tokens by text.tokenize, the same analyzer as L1 and
the LTR lexical features. Scores are bm25s's "lucene" variant. k1 and b are tuned on dev by
Protocol B (evaluator.evaluate_retrieval with duplicate-cluster crediting); the chosen index then
retrieves the top 500 for every query of train, dev and test, written as B-bm25 run files.
docs/study/lexical-retrieval.md derives every choice below.

Design:
- Canonical order. Documents are indexed in product_id order and the vocabulary is sorted, so no
  index array depends on the catalog's row order (a banned signal, leakage.py), and "ties broken
  by product_id" is "ties broken by document index".
- Tokenize once, score many times. bm25s scores eagerly: its index stores idf x tf-component per
  (token, document), so every (k1, b) is a new index. The (document, token, tf) postings do not
  depend on k1 or b, so they are built once (build_postings); each configuration recomputes only
  the float32 score array, with bm25s's formula, operation order and dtypes (bm25_scores). The
  tests pin the arrays to bm25s.BM25.index() bit for bit, the build repeats that check on a real
  catalog sample, and the saved index is a plain bm25s index: bm25s.BM25.load(dir, mmap=True)
  serves it.
- Scores are bm25s's: BM25._compute_relevance_from_scores, float32 sums over the query's tokens in
  query order, repeats included and out-of-vocabulary tokens dropped (bm25s.get_tokens_ids).
- Top k (top_k): the k highest scores, ties broken by product_id. Only documents that match at
  least one query token (score > 0) are returned, so a query with fewer than k matching documents
  gets fewer rows and a query with no in-vocabulary token gets none. bm25s's own retrieve()
  breaks ties by argpartition's order, which is not deterministic, so the selection is ours.
- Memory: DONG is shared with GPU jobs. The catalog is tokenized in worker processes one
  parquet row group at a time, the merged token stream lives in a memory-mapped file, the CSC
  build runs over document chunks, and retrieval reads the index through mmap.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from esci_search import config, text

TEMPLATE = "tbcb"
METHOD = "lucene"
K = 500
SYSTEM = "B-bm25"
DTYPE = "float32"  # bm25s.BM25's default score dtype
INT_DTYPE = "int32"  # and its default index dtype
POSTINGS_VERSION = "1"  # bump when the postings layout or the CSC build changes

# The dev grid, fixed before any dev number was computed: the four published defaults or
# reported settings, and points that bracket them. Each pair costs one score-array rebuild and
# one dev retrieval, about a minute.
GRID: tuple[tuple[float, float], ...] = (
    (0.3, 0.6),  # reported for ESCI titles (Tunkelang's bm25s Space, plan Appendix A)
    (0.6, 0.6),
    (0.9, 0.4),  # Anserini / Pyserini default
    (0.9, 0.75),
    (1.2, 0.75),  # Lucene / Elasticsearch default
    (1.5, 0.75),  # bm25s default
    (0.3, 0.3),
    (0.3, 0.9),
)
# Selection rule, fixed with the grid: the highest dev pool_recall_e@500 with cluster crediting;
# configurations within PRIMARY_TOLERANCE of the best count as tied on it, and the highest
# dcg@10_lower (clustered) among them wins; an exact tie on both keeps the earlier grid entry.
PRIMARY = "pool_recall_e@500"
SECONDARY = "dcg@10_lower"
PRIMARY_TOLERANCE = 0.001
K_LIST = (10, 100, 500)
DEFAULT_THREADS = 8
LATENCY_LABEL = "DONG, shared and loaded machine, indicative only"

# Catalog parts per worker task: half a parquet row group (~61k products).
PART_ROWS = 61_000
SUB_BATCH = 10_000  # documents tokenized per tokenize_many call inside a worker
CHUNK_TOKENS = 8_000_000  # tokens per document chunk in the CSC build
CHUNK_ENTRIES = 8_000_000  # postings entries per chunk when computing scores
QUERY_BLOCK = 1_000  # queries per resumable retrieval shard


# ------------------------------------------------------------------------------ paths and keys


def root() -> Path:
    return config.artifacts_dir() / "bm25s"


def postings_dir(template: str = TEMPLATE) -> Path:
    return root() / f"postings-{template}"


def config_name(k1: float, b: float, template: str = TEMPLATE) -> str:
    """Directory name of one configuration, e.g. tbcb_lucene_k1-0.9_b-0.4."""
    return f"{template}_{METHOD}_k1-{k1:g}_b-{b:g}"


def index_dir(k1: float, b: float, template: str = TEMPLATE) -> Path:
    return root() / config_name(k1, b, template)


def tuning_path(template: str = TEMPLATE) -> Path:
    return root() / f"tuning-{template}.json"


def tuning_frames_dir(template: str = TEMPLATE) -> Path:
    return root() / f"tuning-{template}"


def report_path(template: str = TEMPLATE) -> Path:
    return root() / f"report-dev-{template}.json"


def latency_path(template: str = TEMPLATE) -> Path:
    return root() / f"latency-{template}.json"


# Strings that exercise every tokenizer rule; their tokens enter the fingerprint, so a change
# in behavior (a PyStemmer upgrade, say) invalidates the postings even if no source line moved.
_PROBES = (
    "Men's 32oz Stainless-Steel Water Bottle w/o Lid, 2 Pack",
    'Samsung 55" 4K UHD TV (2021) \N{EN DASH} Pok\N{LATIN SMALL LETTER E WITH ACUTE}mon',
    "5'5\" step ladder 10'x10' canopy 8'L x 4'W",
    "energy bar without nuts; gluten-free & dairy free, w/ lid",
    "USB-C charger 65W 3 ft cable, vitamin D3 5000 IU 100 count 2-in-1",
    (
        "&#34;bed swing&#34; <b>bold</b> caf\N{LATIN SMALL LETTER E WITH ACUTE} "
        "na\N{LATIN SMALL LETTER I WITH DIAERESIS}ve zero\N{ZERO WIDTH SPACE}width Men\x92s"
    ),
    "running runners ran easily batteries AA 24-pack 5 lbs 100 grams",
)
# The tokenizer's source: the functions and the module constants they read.
_TOKENIZER_FUNCTIONS = (
    "tokenize",
    "tokenize_many",
    "lexical_normalize",
    "stem",
    "_fold",
    "_stemmer",
)
_TOKENIZER_PATTERNS = (
    "_TOKEN", "_ACCENTS", "_W_OUT", "_W_SLASH", "_INCH_MARK", "_FEET_INCHES", "_FOOT_MARK",
    "_APOSTROPHE", "_LETTER_DIGIT", "_UNIT",
)  # fmt: skip


@functools.cache
def tokenizer_fingerprint() -> str:
    """sha256 over text.tokenize's code, constants, PyStemmer version and outputs on _PROBES.

    tokenize() calls clean_field() first, so text.cleaning_fingerprint() is part of it.
    """
    import importlib.metadata
    import inspect
    import unicodedata

    parts = [
        text.cleaning_fingerprint(),
        text.TOKEN_PATTERN,
        " ".join(sorted(text.STOPWORDS)),
        json.dumps(getattr(text, "_UNIT_SYNONYMS", None), sort_keys=True),
        unicodedata.unidata_version,
        importlib.metadata.version("PyStemmer"),
    ]
    for name in _TOKENIZER_FUNCTIONS:
        fn = getattr(text, name, None)
        parts.append(inspect.getsource(inspect.unwrap(fn)) if fn else f"missing:{name}")
    for name in _TOKENIZER_PATTERNS:
        pattern = getattr(text, name, None)
        parts.append(pattern.pattern if pattern is not None else f"missing:{name}")
    parts.append(json.dumps(text.tokenize_many(_PROBES)))
    return hashlib.sha256("\n\x00".join(parts).encode()).hexdigest()


def code_sha256() -> str:
    """sha256 of this module's source file."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fresh_catalog() -> dict:
    """catalog_cache_status()["key"], refusing a stale cleaned catalog."""
    status = text.catalog_cache_status()
    if not status["fresh"]:
        raise RuntimeError(
            f"the cleaned catalog cache is stale ({status['reason']}): `uv run esci text cache`"
        )
    return status["key"]


def postings_key(template: str = TEMPLATE) -> dict:
    """What the postings depend on. A mismatch with a saved manifest means rebuild."""
    return {
        "template": template,
        "labels": False,
        "fields": list(text.TEMPLATES[template]),
        "tokenizer_sha256": tokenizer_fingerprint(),
        "catalog": _fresh_catalog(),
        "postings_version": POSTINGS_VERSION,
    }


# ------------------------------------------------------------------------------ small helpers


def process_memory() -> dict:
    """This process's current and peak memory in MB.

    Windows: working set (resident pages, shared mmap pages included) and private commit
    (PagefileUsage, the memory this process alone owns). Elsewhere: peak RSS.
    """
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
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

        counters = _Counters()
        counters.cb = ctypes.sizeof(_Counters)
        kernel32 = ctypes.WinDLL("kernel32")
        psapi = ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return {}
        mb = 1 << 20
        return {
            "working_set_mb": round(counters.WorkingSetSize / mb, 1),
            "peak_working_set_mb": round(counters.PeakWorkingSetSize / mb, 1),
            "private_mb": round(counters.PagefileUsage / mb, 1),
            "peak_private_mb": round(counters.PeakPagefileUsage / mb, 1),
        }
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"peak_rss_mb": round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)}


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _save_npy(path: Path, array) -> None:
    import numpy as np

    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.save(f, array, allow_pickle=False)
    tmp.replace(path)


def _say(message: str) -> None:
    print(f"[lexical] {message}", flush=True)


# ------------------------------------------------------------------------------ postings


@dataclass
class Postings:
    """The k1/b-independent half of a bm25s index, in its CSC layout.

    Column t of the (documents x vocabulary) matrix is entries indptr[t]:indptr[t+1]: indices
    holds the documents (ascending), tf the term frequencies. Documents are in product_id order
    (product_ids), tokens in sorted order (vocab), so token t is vocab[t].
    """

    vocab: list[str]
    indptr: object  # int64, n_vocab + 1
    indices: object  # int32, nnz
    tf: object  # uint16 (int32 if a count exceeds 65535), nnz
    doc_len: object  # int64, n_docs: tokens per document, repeats included
    product_ids: list[str]

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    @property
    def n_vocab(self) -> int:
        return len(self.vocab)

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])

    def df(self):
        import numpy as np

        return np.diff(np.asarray(self.indptr))


def _doc_chunks(doc_len, max_tokens: int) -> list[tuple[int, int]]:
    """Consecutive document ranges holding at most max_tokens tokens (at least one document)."""
    import numpy as np

    offsets = np.concatenate([[0], np.cumsum(doc_len, dtype=np.int64)])
    n = len(doc_len)
    out, d0 = [], 0
    while d0 < n:
        d1 = int(np.searchsorted(offsets, offsets[d0] + max_tokens, side="right")) - 1
        d1 = min(max(d1, d0 + 1), n)
        out.append((d0, d1))
        d0 = d1
    return out


def _chunk_pairs(flat_ids, offsets, doc_len, d0: int, d1: int, n_vocab: int):
    """Distinct (document, token) pairs of documents d0..d1-1 with their term frequencies.

    Sorted document-major, tokens ascending within a document.
    """
    import numpy as np

    toks = np.asarray(flat_ids[offsets[d0] : offsets[d1]], dtype=np.int64)
    docs = np.repeat(np.arange(d1 - d0, dtype=np.int64), np.asarray(doc_len[d0:d1]))
    keys, tf = np.unique(docs * n_vocab + toks, return_counts=True)
    return (keys // n_vocab + d0).astype(np.int32), (keys % n_vocab).astype(np.int64), tf


def csc_skeleton(flat_ids, doc_len, n_vocab: int, chunk_tokens: int = CHUNK_TOKENS):
    """(indptr, indices, tf) of the document x token count matrix, in CSC order.

    flat_ids: every document's token ids, concatenated in document order (an in-memory array or
    a memmap; it is read in document chunks). Two passes: the first counts each token's
    documents, which fixes indptr; the second scatters each chunk's pairs into place. Chunks
    arrive in document order and a stable sort by token keeps that order inside each column, so
    every column lists its documents ascending, as scipy's and bm25s's CSC builders do.
    """
    import numpy as np

    doc_len = np.asarray(doc_len, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(doc_len)])
    chunks = _doc_chunks(doc_len, chunk_tokens)
    df = np.zeros(n_vocab, dtype=np.int64)
    max_tf = 0
    for d0, d1 in chunks:
        _, toks, tf = _chunk_pairs(flat_ids, offsets, doc_len, d0, d1, n_vocab)
        df += np.bincount(toks, minlength=n_vocab)
        max_tf = max(max_tf, int(tf.max()) if tf.size else 0)
    indptr = np.zeros(n_vocab + 1, dtype=np.int64)
    np.cumsum(df, out=indptr[1:])
    nnz = int(indptr[-1])
    indices = np.empty(nnz, dtype=np.int32)
    tf_out = np.empty(nnz, dtype=np.uint16 if max_tf <= np.iinfo(np.uint16).max else np.int32)
    heads = indptr[:-1].copy()
    for d0, d1 in chunks:
        docs, toks, tf = _chunk_pairs(flat_ids, offsets, doc_len, d0, d1, n_vocab)
        order = np.argsort(toks, kind="stable")
        toks = toks[order]
        counts = np.bincount(toks, minlength=n_vocab)
        first = np.cumsum(counts) - counts  # where each token's run starts in this chunk
        dest = heads[toks] + (np.arange(toks.size) - first[toks])
        indices[dest] = docs[order]
        tf_out[dest] = tf[order]
        heads += counts
    if not np.array_equal(heads, indptr[1:]):
        raise AssertionError("CSC build: a column was not filled exactly")
    return indptr, indices, tf_out


def postings_from_tokens(
    product_ids: Sequence[str], token_lists: Sequence[Sequence[str]]
) -> Postings:
    """Postings of a small in-memory corpus (tests, the parity check). Same layout as the build."""
    import numpy as np

    if len(product_ids) != len(token_lists):
        raise ValueError("one token list per product")
    if len(set(product_ids)) != len(product_ids):
        raise ValueError("product_ids must be unique")
    order = sorted(range(len(product_ids)), key=lambda i: product_ids[i])
    vocab = sorted({t for toks in token_lists for t in toks})
    tok2id = {t: i for i, t in enumerate(vocab)}
    doc_len = np.array([len(token_lists[i]) for i in order], dtype=np.int64)
    flat = np.fromiter(
        (tok2id[t] for i in order for t in token_lists[i]), dtype=np.int32, count=int(doc_len.sum())
    )
    indptr, indices, tf = csc_skeleton(flat, doc_len, len(vocab))
    return Postings(vocab, indptr, indices, tf, doc_len, [product_ids[i] for i in order])


def load_postings(template: str = TEMPLATE, mmap: bool = True, check: bool = True) -> Postings:
    """The saved postings. check=True refuses postings built from other text or tokenizer code."""
    import numpy as np
    import polars as pl

    d = postings_dir(template)
    manifest_file = d / "manifest.json"
    if not manifest_file.exists():
        raise FileNotFoundError(f"no postings at {d}: run `uv run esci lexical postings`")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if check and manifest.get("key") != postings_key(template):
        raise RuntimeError(f"the postings at {d} are stale: `uv run esci lexical postings`")
    mode = "r" if mmap else None
    return Postings(
        vocab=json.loads((d / "vocab.json").read_text(encoding="utf-8")),
        indptr=np.load(d / "indptr.npy"),
        indices=np.load(d / "indices.npy", mmap_mode=mode),
        tf=np.load(d / "tf.npy", mmap_mode=mode),
        doc_len=np.load(d / "doc_len.npy"),
        product_ids=pl.read_parquet(d / "product_ids.parquet")["product_id"].to_list(),
    )


# ---------------------------------------------------------------- catalog tokenization (build)


def _part_plan(path: Path) -> list[dict]:
    """Worker tasks: each parquet row group in pieces of at most PART_ROWS rows."""
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    tasks, start = [], 0
    for rg in range(meta.num_row_groups):
        rows = meta.row_group(rg).num_rows
        for offset in range(0, rows, PART_ROWS):
            length = min(PART_ROWS, rows - offset)
            tasks.append(
                {"row_group": rg, "offset": offset, "length": length, "row_start": start + offset}
            )
        start += rows
    for i, task in enumerate(tasks):
        task["part"] = i
    return tasks


def _worker_init() -> None:
    # One process per core is the parallelism; keep polars' own pool small in each worker.
    os.environ.setdefault("POLARS_MAX_THREADS", "2")


def _tokenize_part(task: dict) -> dict:
    """Tokenize one slice of the cleaned catalog in a worker process; save it as an .npz part.

    The part holds the slice's product ids, its tokens as ids into a local vocabulary (first
    occurrence order) and each document's length. Token strings never accumulate: each sub-batch
    is mapped to ids as soon as it is cut.
    """
    import numpy as np
    import polars as pl
    import pyarrow.parquet as pq

    started = time.perf_counter()
    fields = list(text.TEMPLATES[task["template"]])
    table = pq.ParquetFile(task["path"]).read_row_group(
        task["row_group"], columns=["product_id", *fields]
    )
    frame = pl.from_arrow(table).slice(task["offset"], task["length"])
    del table
    docs = text.doc_texts(frame, task["template"], labels=False)
    vocab: dict[str, int] = {}
    lengths = np.empty(frame.height, dtype=np.int32)
    pieces = []
    for s in range(0, frame.height, SUB_BATCH):
        token_lists = text.tokenize_many(docs.slice(s, SUB_BATCH).to_list())
        lengths[s : s + len(token_lists)] = [len(t) for t in token_lists]
        pieces.append(
            np.array(
                [vocab.setdefault(t, len(vocab)) for toks in token_lists for t in toks],
                dtype=np.int32,
            )
        )
    ids = np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int32)
    words = "\n".join(vocab).encode("utf-8")
    pids = "\n".join(frame["product_id"].to_list()).encode("ascii")
    out = Path(task["out"])
    tmp = out.with_name(out.name + ".part.npz")
    np.savez(
        tmp,
        ids=ids,
        lengths=lengths,
        vocab=np.frombuffer(words, dtype=np.uint8),
        product_ids=np.frombuffer(pids, dtype=np.uint8),
    )
    tmp.replace(out)
    return {
        "part": task["part"],
        "docs": int(frame.height),
        "tokens": int(ids.size),
        "local_vocab": len(vocab),
        "seconds": round(time.perf_counter() - started, 2),
        "pid": os.getpid(),
        "memory": process_memory(),
    }


def _load_part(path: Path) -> dict:
    import numpy as np

    with np.load(path) as z:
        words = z["vocab"].tobytes().decode("utf-8")
        pids = z["product_ids"].tobytes().decode("ascii")
        return {
            "ids": z["ids"],
            "lengths": z["lengths"],
            "vocab": words.split("\n") if words else [],
            "product_ids": pids.split("\n") if pids else [],
        }


def build_postings(
    template: str = TEMPLATE, workers: int = 6, budget=None, force: bool = False
) -> bool:
    """Tokenize the cleaned catalog and save its postings under ESCI_DATA/artifacts/bm25s.

    Resumable: each worker task saves one part, and a rerun skips finished parts. Returns True
    when the postings are complete (DONE), False when the budget ran out first (PARTIAL).
    """
    import numpy as np
    import polars as pl

    key = postings_key(template)
    d = postings_dir(template)
    manifest_file = d / "manifest.json"
    current = manifest_file.exists() and not force
    if current and json.loads(manifest_file.read_text(encoding="utf-8")).get("key") == key:
        _say(f"postings {d.name} are current")
        return True
    parts_dir = d / "parts"
    key_file = parts_dir / "key.json"
    if parts_dir.exists() and (
        force or not key_file.exists() or json.loads(key_file.read_text(encoding="utf-8")) != key
    ):
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    _write_json(key_file, key)
    if manifest_file.exists():
        manifest_file.unlink()  # the old postings are about to be replaced

    source = text.products_clean_path()
    tasks = _part_plan(source)
    for task in tasks:
        task.update(
            template=template, path=str(source), out=str(parts_dir / f"part-{task['part']:03d}.npz")
        )
    pending = [t for t in tasks if not Path(t["out"]).exists()]
    log_file = parts_dir / "log.json"
    log = json.loads(log_file.read_text(encoding="utf-8")) if log_file.exists() else []
    started = time.perf_counter()
    if pending:
        _say(f"tokenizing {len(pending)} of {len(tasks)} catalog parts with {workers} workers")
        log += _run_parts(pending, workers, budget)
        _write_json(log_file, log)
    missing = [t for t in tasks if not Path(t["out"]).exists()]
    if missing:
        _say(f"{len(tasks) - len(missing)} of {len(tasks)} parts done; rerun to continue")
        return False
    if budget is not None and budget.remaining_s() < 240:
        _say("all parts done; the merge needs about 3 minutes, rerun to merge")
        return False

    # Merge: one sorted vocabulary, documents in product_id order.
    merge_started = time.perf_counter()
    file_ids = pl.read_parquet(source, columns=["product_id"])["product_id"]
    if file_ids.is_duplicated().any():
        raise ValueError("product_id is not unique in the cleaned catalog")
    order = file_ids.arg_sort().to_numpy()  # doc index -> file row
    doc_of_row = np.empty(len(order), dtype=np.int64)
    doc_of_row[order] = np.arange(len(order))
    vocabs, lengths_by_row = [], np.empty(len(order), dtype=np.int64)
    for task in tasks:
        part = _load_part(Path(task["out"]))
        lo, n = task["row_start"], task["length"]
        if part["product_ids"] != file_ids.slice(lo, n).to_list():
            raise RuntimeError(f"part {task['part']} does not match the catalog's rows; rebuild")
        lengths_by_row[lo : lo + n] = part["lengths"]
        vocabs.append(pl.Series("tok", part["vocab"], dtype=pl.String))
    vocab_series = pl.concat(vocabs).unique().sort()
    del vocabs
    n_vocab = vocab_series.len()
    global_ids = pl.DataFrame({"tok": vocab_series, "gid": np.arange(n_vocab, dtype=np.int32)})
    doc_len = np.empty(len(order), dtype=np.int64)
    doc_len[doc_of_row] = lengths_by_row
    offsets = np.concatenate([[0], np.cumsum(doc_len)])
    total = int(offsets[-1])
    flat_file = d / "token_ids.npy"
    flat = np.lib.format.open_memmap(
        flat_file.with_name("token_ids.part.npy"), mode="w+", dtype=np.int32, shape=(total,)
    )
    for task in tasks:
        part = _load_part(Path(task["out"]))
        local = pl.DataFrame({"tok": pl.Series(part["vocab"], dtype=pl.String)})
        to_global = local.join(global_ids, on="tok", how="left", maintain_order="left")[
            "gid"
        ].to_numpy()
        lengths = part["lengths"].astype(np.int64)
        docs = doc_of_row[task["row_start"] : task["row_start"] + task["length"]]
        part_starts = np.concatenate([[0], np.cumsum(lengths)])[:-1]
        within = np.arange(int(lengths.sum()), dtype=np.int64) - np.repeat(part_starts, lengths)
        flat[np.repeat(offsets[docs], lengths) + within] = to_global[part["ids"]]
    flat.flush()
    del flat
    flat_file.with_name("token_ids.part.npy").replace(flat_file)
    flat = np.load(flat_file, mmap_mode="r")
    merge_seconds = time.perf_counter() - merge_started

    csc_started = time.perf_counter()
    indptr, indices, tf = csc_skeleton(flat, doc_len, n_vocab)
    csc_seconds = time.perf_counter() - csc_started
    product_ids = file_ids.gather(order)
    _save_npy(d / "indptr.npy", indptr)
    _save_npy(d / "indices.npy", indices)
    _save_npy(d / "tf.npy", tf)
    _save_npy(d / "doc_len.npy", doc_len)
    _save_npy(d / "offsets.npy", offsets)
    pl.DataFrame({"product_id": product_ids}).write_parquet(d / "product_ids.parquet")
    (d / "vocab.json").write_text(
        json.dumps(vocab_series.to_list(), ensure_ascii=False), encoding="utf-8"
    )
    df = np.diff(indptr)
    manifest = {
        "key": key,
        "template_fields": list(text.TEMPLATES[template]),
        "doc_text": f"text.doc_texts(product_frame, {template!r}, labels=False)",
        "analyzer": "text.tokenize (clean_field, lexical_normalize, [^\\W_]+, bm25s English stopwords, Snowball English stems)",
        "doc_order": "product_id ascending",
        "vocab_order": "sorted (UTF-8 byte order)",
        "counts": {
            "documents": len(doc_len),
            "empty_documents": int((doc_len == 0).sum()),
            "tokens": total,
            "avg_doc_len": float(doc_len.mean()),
            "vocab": int(n_vocab),
            "nnz": int(indptr[-1]),
            "max_df": int(df.max()),
            "tokens_with_df_1": int((df == 1).sum()),
            "tf_dtype": str(tf.dtype),
            "max_tf": int(tf.max()),
        },
        "seconds": {
            "tokenize_wall_this_call": round(merge_started - started, 1),
            "tokenize_cpu_sum": round(sum(e["seconds"] for e in log), 1),
            "merge": round(merge_seconds, 1),
            "csc": round(csc_seconds, 1),
        },
        "workers": workers,
        "worker_peak_private_mb": max(
            (e["memory"].get("peak_private_mb", 0) for e in log), default=None
        ),
        "memory": process_memory(),
        "code_sha256": code_sha256(),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(manifest_file, manifest)
    shutil.rmtree(parts_dir)
    _say(
        f"postings: {manifest['counts']['documents']:,} documents, {total:,} tokens, "
        f"{n_vocab:,} terms, {manifest['counts']['nnz']:,} entries"
    )
    return True


def _run_parts(pending: list[dict], workers: int, budget) -> list[dict]:
    """Run tokenization tasks, inline or in a process pool, until done or the budget expires."""
    log = []
    if workers <= 1:
        for task in pending:
            if budget is not None and budget.expired():
                break
            log.append(_tokenize_part(task))
            _say(f"part {task['part']} done ({log[-1]['seconds']}s)")
        return log
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

    queue = list(pending)
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
        running = set()
        while queue or running:
            while (
                queue and len(running) < workers and not (budget is not None and budget.expired())
            ):
                running.add(pool.submit(_tokenize_part, queue.pop(0)))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                entry = future.result()
                log.append(entry)
                _say(
                    f"part {entry['part']} done: {entry['docs']:,} docs, {entry['tokens']:,} "
                    f"tokens, {entry['seconds']}s, worker peak private "
                    f"{entry['memory'].get('peak_private_mb')} MB"
                )
    return log


# ------------------------------------------------------------------------------ bm25s scores


def idf_lucene(df, n_docs: int):
    """bm25s's _score_idf_lucene for every token, log(1 + (N - df + 0.5) / (df + 0.5)), computed
    in Python floats and stored as float32, as bm25s's _build_idf_array does."""
    import numpy as np

    n = int(n_docs)
    values = [math.log(1 + (n - d + 0.5) / (d + 0.5)) for d in np.asarray(df).tolist()]
    return np.array(values, dtype=np.float64).astype(np.float32)


def bm25_scores(postings: Postings, k1: float, b: float, idf=None, chunk: int = CHUNK_ENTRIES):
    """The float32 data array bm25s.BM25(k1, b, method="lucene").index() would store.

    bm25s computes, per document, tfc = tf / (k1 * ((1 - b) + b * l_d / l_avg) + tf) in float64
    (tf float32, l_d an int, l_avg = np.array(lengths).mean()), multiplies by the float32 idf in
    float64, and stores the product as float32. The same operations in the same order on numpy
    float64 arrays give the same bits; tests/test_retrieval_lexical.py holds them to it.
    """
    import numpy as np

    doc_len = np.asarray(postings.doc_len, dtype=np.int64)
    avg = doc_len.mean()  # np.float64, as bm25s's avg_doc_len
    norm = k1 * ((1 - b) + b * doc_len.astype(np.float64) / avg)  # per document
    df = postings.df()
    if idf is None:
        idf = idf_lucene(df, postings.n_docs)
    indptr = np.asarray(postings.indptr)
    data = np.empty(postings.nnz, dtype=np.float32)
    t0 = 0
    while t0 < postings.n_vocab:
        # Token ranges of about `chunk` entries (a single longer posting list is its own range).
        t1 = int(np.searchsorted(indptr, indptr[t0] + chunk, side="right")) - 1
        t1 = min(max(t1, t0 + 1), postings.n_vocab)
        s, e = int(indptr[t0]), int(indptr[t1])
        tf = np.asarray(postings.tf[s:e]).astype(np.float64)
        docs = np.asarray(postings.indices[s:e])
        tfc = tf / (norm[docs] + tf)
        token_idf = np.repeat(idf[t0:t1], df[t0:t1]).astype(np.float64)
        data[s:e] = (token_idf * tfc).astype(np.float32)
        t0 = t1
    return data


# ------------------------------------------------------------------------------ retrieval


def top_k(scores, k: int = K, offset: int = 0):
    """(documents, scores, left_out) for the k best documents with score > 0.

    Order: score descending, then document index ascending, which is product_id order. left_out
    counts documents tied with the k-th score that did not fit: the cut through a tie group.
    """
    import numpy as np

    nz = np.flatnonzero(scores > 0)
    v = scores[nz]
    left_out = 0
    if v.size > k:
        kth = np.partition(v, v.size - k)[v.size - k]
        above = np.flatnonzero(v > kth)
        tied = np.flatnonzero(v == kth)
        left_out = int(tied.size - (k - above.size))
        keep = np.concatenate([above, tied[: k - above.size]])
        nz, v = nz[keep], v[keep]
    order = np.lexsort((nz, -v))
    return (nz[order] + offset).astype(np.int32), v[order], left_out


def _merge_top_k(parts: list[tuple], k: int):
    """Combine per-shard top_k results into the global top k (same order and tie rule)."""
    import numpy as np

    docs = np.concatenate([p[0] for p in parts])
    scores = np.concatenate([p[1] for p in parts])
    order = np.lexsort((docs, -scores))
    left_out = 0
    if docs.size > k:
        kth = scores[order[k - 1]]
        left_out = int((scores[order[k:]] == kth).sum())
        order = order[:k]
    # Ties cut inside a shard (left_out of each shard) at the global k-th score still count.
    if docs.size >= k:
        kth = scores[order[-1]]
        left_out += sum(p[2] for p in parts if p[1].size and p[1][-1] == kth)
    return docs[order], scores[order], left_out


class LexicalIndex:
    """A bm25s index (data, indices, indptr in CSC layout) plus the product ids of its rows."""

    def __init__(self, data, indices, indptr, vocab, product_ids, k1: float, b: float, meta=None):
        import numpy as np
        import polars as pl

        self.data, self.indices, self.indptr = data, indices, np.asarray(indptr)
        self.tok2id = vocab if isinstance(vocab, dict) else {t: i for i, t in enumerate(vocab)}
        self.product_ids = pl.Series("product_id", product_ids, dtype=pl.String)
        self.num_docs = self.product_ids.len()
        self.k1, self.b = k1, b
        self.meta = meta or {}
        self.retriever = None  # the bm25s.BM25 object when loaded from disk

    @classmethod
    def from_postings(cls, postings: Postings, k1: float, b: float, idf=None) -> LexicalIndex:
        data = bm25_scores(postings, k1, b, idf=idf)
        return cls(
            data, postings.indices, postings.indptr, postings.vocab, postings.product_ids, k1, b
        )

    @classmethod
    def load(cls, directory: Path, mmap: bool = True) -> LexicalIndex:
        """Load a saved index with bm25s.BM25.load (mmap=True keeps the arrays on disk)."""
        import bm25s
        import polars as pl

        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        retriever = bm25s.BM25.load(directory, mmap=mmap, load_vocab=True)
        product_ids = pl.read_parquet(directory / "product_ids.parquet")["product_id"]
        if retriever.scores["num_docs"] != product_ids.len():
            raise RuntimeError(f"{directory}: index rows and product ids disagree")
        index = cls(
            retriever.scores["data"],
            retriever.scores["indices"],
            retriever.scores["indptr"],
            retriever.vocab_dict,
            product_ids,
            retriever.k1,
            retriever.b,
            meta=manifest,
        )
        index.retriever = retriever
        return index

    def token_ids(self, tokens: Iterable[str]):
        """Ids of the in-vocabulary tokens, in query order with repeats (bm25s.get_tokens_ids)."""
        import numpy as np

        ids = [self.tok2id[t] for t in tokens if t in self.tok2id]
        return np.asarray(ids, dtype=np.int32)

    def scores(self, ids):
        """bm25s's score of every document for one query (float32, length num_docs)."""
        import bm25s
        import numpy as np

        return bm25s.BM25._compute_relevance_from_scores(
            data=self.data,
            indptr=self.indptr,
            indices=self.indices,
            num_docs=self.num_docs,
            query_tokens_ids=np.asarray(ids, dtype=np.int32),
            dtype=np.dtype(DTYPE),
        )

    def shard_scores(self, ids, lo: int, hi: int):
        """scores(ids)[lo:hi], computed from the slice of each posting list in [lo, hi).

        Each document still sums its tokens in query order, so the bits match scores().
        """
        import numpy as np

        out = np.zeros(hi - lo, dtype=np.dtype(DTYPE))
        for t in np.asarray(ids).tolist():
            s, e = int(self.indptr[t]), int(self.indptr[t + 1])
            column = self.indices[s:e]
            a = s + int(np.searchsorted(column, lo))
            z = s + int(np.searchsorted(column, hi))
            if z > a:
                np.add.at(out, np.asarray(self.indices[a:z]) - lo, self.data[a:z])
        return out

    def search_ids(self, ids, k: int = K):
        """top_k over bm25s's scores: (documents, scores, left_out)."""
        return top_k(self.scores(ids), k)

    def search_ids_sharded(self, ids, k: int, pool, shards: int):
        """search_ids with the documents split into `shards` ranges scored in parallel on `pool`.

        Exact: a document in the global top k is in its own shard's top k under the same order.
        """
        bounds = [round(i * self.num_docs / shards) for i in range(shards + 1)]

        def one(i):
            lo, hi = bounds[i], bounds[i + 1]
            return top_k(self.shard_scores(ids, lo, hi), k, offset=lo)

        return _merge_top_k(list(pool.map(one, range(shards))), k)


def query_table(split: str):
    """Distinct (query_id, query, query_norm) of a split, sorted by query_id. No labels."""
    from esci_search import runs

    return (
        runs.candidates(split).select("query_id", "query", "query_norm").unique().sort("query_id")
    )


def retrieve(index: LexicalIndex, queries, k: int = K, threads: int = DEFAULT_THREADS):
    """Top-k rows for every query: (frame, stats).

    frame: query_id, product_id, score (float32 widened to Float64), rank (1-based), in query
    and rank order. stats: queries, rows, queries with no in-vocabulary token (no rows), queries
    with fewer than k matching documents, and queries whose k-th score's tie group was cut.
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import polars as pl

    qids = queries["query_id"].to_list()
    ids = [index.token_ids(t) for t in text.tokenize_many(queries["query"].to_list())]
    if threads > 1:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            results = list(pool.map(lambda q: index.search_ids(q, k), ids))
    else:
        results = [index.search_ids(q, k) for q in ids]
    counts = np.array([r[0].size for r in results], dtype=np.int64)
    docs = np.concatenate([r[0] for r in results]) if results else np.empty(0, np.int32)
    scores = np.concatenate([r[1] for r in results]) if results else np.empty(0, np.float32)
    ranks = (
        np.concatenate([np.arange(1, c + 1, dtype=np.int32) for c in counts])
        if results
        else np.empty(0, np.int32)
    )
    frame = pl.DataFrame(
        {
            "query_id": pl.Series("query_id", np.repeat(np.asarray(qids, dtype=np.int64), counts)),
            "product_id": index.product_ids.gather(pl.Series(docs.astype(np.int64))),
            "score": pl.Series("score", scores.astype(np.float64)),
            "rank": pl.Series("rank", ranks, dtype=pl.Int32),
        }
    )
    stats = {
        "queries": len(qids),
        "rows": int(counts.sum()),
        "queries_without_vocab_tokens": int(sum(1 for q in ids if q.size == 0)),
        "queries_with_no_rows": int((counts == 0).sum()),
        "queries_under_k": int((counts < k).sum()),
        "queries_with_cut_tie_at_k": int(sum(1 for r in results if r[2] > 0)),
        "tied_documents_left_out_at_k": int(sum(r[2] for r in results)),
        "rows_per_query": _quantiles(counts),
    }
    return frame, stats


def _quantiles(x) -> dict:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {}
    q = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {
        "mean": float(x.mean()),
        **{name: float(v) for name, v in zip(("min", "p10", "p25", "p50", "p75", "p90", "max"), q)},
    }


# ------------------------------------------------------------------------------ evaluation


def load_clusters():
    """(product_id, cluster_id) for products in content-duplicate clusters of two or more.

    Products not listed are their own cluster, which is how evaluate_retrieval treats them.
    """
    import polars as pl

    path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    return (
        pl.read_parquet(path, columns=["product_id", "cluster_id", "cluster_size"])
        .filter(pl.col("cluster_size") > 1)
        .select("product_id", "cluster_id")
    )


def evaluate_dev(run, qrels, clusters=None):
    """evaluator.evaluate_retrieval on linear_corrected gains, K_LIST cutoffs, tie-aware."""
    from esci_search import evaluator

    return evaluator.evaluate_retrieval(
        run,
        qrels,
        gains=evaluator.GAINS["linear_corrected"],
        k_list=K_LIST,
        clusters=clusters,
        dcg_k=10,
    )


def share_distribution(per_query, column: str = "pool_recall_e@500") -> dict:
    """Distribution over queries of one per-query share (null where undefined, i.e. no judged E)."""
    import numpy as np

    x = per_query[column].drop_nulls().to_numpy().astype(np.float64)
    out = {"column": column, "n": int(x.size), "excluded": int(per_query.height - x.size)}
    if x.size == 0:
        return out
    bins = {
        "0": x == 0,
        "(0, 0.25)": (x > 0) & (x < 0.25),
        "[0.25, 0.5)": (x >= 0.25) & (x < 0.5),
        "[0.5, 0.75)": (x >= 0.5) & (x < 0.75),
        "[0.75, 1)": (x >= 0.75) & (x < 1),
        "1": x == 1,
    }
    out["mean"] = float(x.mean())
    out["quantiles"] = _quantiles(x)
    out["bins"] = {
        name: {"queries": int(m.sum()), "share": float(m.mean())} for name, m in bins.items()
    }
    return out


def select(entries: list[dict]) -> dict:
    """The selection rule (module constants): best clustered PRIMARY, ties within
    PRIMARY_TOLERANCE broken by clustered SECONDARY, exact ties by grid order."""
    best = max(e["clustered"][PRIMARY] for e in entries)
    near = [e for e in entries if e["clustered"][PRIMARY] >= best - PRIMARY_TOLERANCE]
    return max(near, key=lambda e: e["clustered"][SECONDARY])  # max keeps the first of equals


# ------------------------------------------------------------------------------ tuning


def _tuning_record(template: str, postings_manifest: dict) -> dict:
    path = tuning_path(template)
    fresh = {
        "template": template,
        "method": METHOD,
        "k": K,
        "grid": [list(p) for p in GRID],
        "rule": (
            f"highest dev {PRIMARY} with cluster crediting; configurations within "
            f"{PRIMARY_TOLERANCE} of the best are tied on it and the highest {SECONDARY} "
            "(clustered) among them wins; exact ties keep the earlier grid entry"
        ),
        "postings_key": postings_manifest["key"],
        "entries": [],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record.get("postings_key") == postings_manifest["key"]
            and record.get("grid") == fresh["grid"]
        ):
            return record
        _say(f"{path.name} was made from other postings or another grid; starting over")
    return fresh


def tune(
    template: str = TEMPLATE, threads: int = DEFAULT_THREADS, budget=None
) -> tuple[bool, dict]:
    """Dev Protocol B for every GRID pair; resumable per pair. Returns (done, record)."""
    from esci_search import evaluator, runs

    postings = load_postings(template)
    postings_manifest = json.loads(
        (postings_dir(template) / "manifest.json").read_text(encoding="utf-8")
    )
    record = _tuning_record(template, postings_manifest)
    done_names = {e["config"] for e in record["entries"]}
    todo = [(k1, b) for k1, b in GRID if config_name(k1, b, template) not in done_names]
    frames_dir = tuning_frames_dir(template)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if todo:
        queries = query_table("dev")
        qrels = runs.labels("dev")
        clusters = load_clusters()
        idf = idf_lucene(postings.df(), postings.n_docs)
        index = LexicalIndex(
            None, postings.indices, postings.indptr, postings.vocab, postings.product_ids, 0.0, 0.0
        )
        for k1, b in todo:
            if budget is not None and budget.expired():
                break
            name = config_name(k1, b, template)
            t0 = time.perf_counter()
            index.data, index.k1, index.b = bm25_scores(postings, k1, b, idf=idf), k1, b
            t1 = time.perf_counter()
            run, stats = retrieve(index, queries, threads=threads)
            t2 = time.perf_counter()
            plain = evaluate_dev(run, qrels)
            clustered = evaluate_dev(run, qrels, clusters=clusters)
            t3 = time.perf_counter()
            plain.write_parquet(frames_dir / f"{name}.plain.parquet")
            clustered.write_parquet(frames_dir / f"{name}.clustered.parquet")
            entry = {
                "config": name,
                "k1": k1,
                "b": b,
                "clustered": evaluator.aggregate(clustered),
                "plain": evaluator.aggregate(plain),
                "retrieval": stats,
                "seconds": {
                    "scores": round(t1 - t0, 2),
                    "retrieve": round(t2 - t1, 2),
                    "evaluate": round(t3 - t2, 2),
                    "total": round(t3 - t0, 2),
                },
                "threads": threads,
                "memory": process_memory(),
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            record["entries"].append(entry)
            _write_json(tuning_path(template), record)
            c = entry["clustered"]
            _say(
                f"{name}: {PRIMARY} {c[PRIMARY]:.4f}, {SECONDARY} {c[SECONDARY]:.4f}, "
                f"pool_recall_e@100 {c['pool_recall_e@100']:.4f} ({entry['seconds']['total']}s)"
            )
            index.data = None
    done = len(record["entries"]) == len(GRID)
    if done and "selected" not in record:
        chosen = select(record["entries"])
        record["selected"] = {"config": chosen["config"], "k1": chosen["k1"], "b": chosen["b"]}
        record["comparisons"] = _compare(record, template)
        record["selected_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _write_json(tuning_path(template), record)
        _say(f"selected {chosen['config']}")
    return done, record


def _compare(record: dict, template: str) -> list[dict]:
    """Paired cluster bootstrap (stats.cluster_paired_bootstrap) of the selected configuration
    against every other one, on PRIMARY and SECONDARY with cluster crediting. Descriptive: it
    shows how separated the grid is, it is not a gate."""
    import polars as pl

    from esci_search import stats

    queries = query_table("dev").select("query_id", "query_norm")
    chosen = record["selected"]["config"]
    frames = {
        e["config"]: pl.read_parquet(
            tuning_frames_dir(template) / f"{e['config']}.clustered.parquet"
        )
        for e in record["entries"]
    }
    out = []
    for name, frame in frames.items():
        if name == chosen:
            continue
        row = {"a": chosen, "b": name}
        for metric in (PRIMARY, SECONDARY):
            pair = (
                frames[chosen]
                .select("query_id", pl.col(metric).alias("a"))
                .join(frame.select("query_id", pl.col(metric).alias("b")), on="query_id")
                .join(queries, on="query_id", how="left")
                .drop_nulls(["a", "b"])
            )
            res = stats.cluster_paired_bootstrap(
                pair["a"].to_numpy(), pair["b"].to_numpy(), pair["query_norm"].to_numpy()
            )
            row[metric] = {
                "diff": res.diff, "ci_low": res.ci_low, "ci_high": res.ci_high,
                "p_value": res.p_value, "n": res.n,
            }  # fmt: skip
        out.append(row)
    return out


def selected_config(template: str = TEMPLATE) -> tuple[float, float]:
    path = tuning_path(template)
    if not path.exists():
        raise FileNotFoundError("no tuning record: run `uv run esci lexical tune` first")
    record = json.loads(path.read_text(encoding="utf-8"))
    if "selected" not in record:
        raise RuntimeError("tuning is not finished: rerun `uv run esci lexical tune`")
    return record["selected"]["k1"], record["selected"]["b"]


# ------------------------------------------------------------------------------ build and save


def parity_check(
    postings: Postings, k1: float, b: float, n_docs: int = 20_000, template: str = TEMPLATE
) -> dict:
    """Build a sub-corpus (the first n_docs documents) both ways and compare the arrays.

    Ours: csc_skeleton + bm25_scores. Theirs: bm25s.BM25(k1, b, method="lucene").index() on the
    same token ids. Equal means bit-identical data, indices and indptr.
    """
    import bm25s
    import numpy as np

    d = postings_dir(template)
    offsets = np.load(d / "offsets.npy", mmap_mode="r")
    flat = np.load(d / "token_ids.npy", mmap_mode="r")
    n_docs = min(n_docs, postings.n_docs)
    toks = np.asarray(flat[: offsets[n_docs]])
    used, compact = np.unique(toks, return_inverse=True)
    doc_len = np.asarray(postings.doc_len[:n_docs], dtype=np.int64)
    ours = Postings(
        vocab=[postings.vocab[t] for t in used.tolist()],
        indptr=None, indices=None, tf=None, doc_len=doc_len,
        product_ids=postings.product_ids[:n_docs],
    )  # fmt: skip
    ours.indptr, ours.indices, ours.tf = csc_skeleton(compact.astype(np.int32), doc_len, used.size)
    data = bm25_scores(ours, k1, b)
    bounds = np.concatenate([[0], np.cumsum(doc_len)])
    ids = [compact[bounds[i] : bounds[i + 1]].tolist() for i in range(n_docs)]
    vocab = {t: i for i, t in enumerate(ours.vocab)}
    theirs = bm25s.BM25(k1=k1, b=b, method=METHOD)
    theirs.index(
        bm25s.tokenization.Tokenized(ids=ids, vocab=vocab),
        create_empty_token=False,
        show_progress=False,
    )
    s = theirs.scores
    return {
        "documents": n_docs,
        "vocab": int(used.size),
        "nnz": int(ours.nnz),
        "data_identical": bool(np.array_equal(s["data"], data) and s["data"].dtype == data.dtype),
        "indices_identical": bool(
            np.array_equal(s["indices"], ours.indices) and s["indices"].dtype == ours.indices.dtype
        ),
        "indptr_identical": bool(
            np.array_equal(s["indptr"], ours.indptr) and s["indptr"].dtype == ours.indptr.dtype
        ),
        "bm25s_version": bm25s.__version__,
    }


def save_bm25s(directory: Path, data, postings: Postings, k1: float, b: float) -> None:
    """Write data + postings as a bm25s index (bm25s.BM25.save) and product_ids.parquet.

    The bm25s object carries exactly what index() would have set: the scores dict, the vocab
    (token -> column) and no non-occurrence array (lucene has none).
    """
    import bm25s
    import numpy as np
    import polars as pl

    retriever = bm25s.BM25(k1=k1, b=b, method=METHOD, dtype=DTYPE, int_dtype=INT_DTYPE)
    retriever.scores = {
        "data": data,
        "indices": postings.indices,
        "indptr": np.asarray(postings.indptr),
        "num_docs": postings.n_docs,
    }
    retriever.vocab_dict = {t: i for i, t in enumerate(postings.vocab)}
    retriever.unique_token_ids_set = set(retriever.vocab_dict.values())
    retriever.nonoccurrence_array = None
    retriever.save(directory, show_progress=False)
    pl.DataFrame(
        {"product_id": list(postings.product_ids)}, schema={"product_id": pl.String}
    ).write_parquet(Path(directory) / "product_ids.parquet")


def build_index(k1: float, b: float, template: str = TEMPLATE, parity_docs: int = 20_000) -> Path:
    """Save the bm25s index of one configuration under ESCI_DATA/artifacts/bm25s/<config>/.

    Written with bm25s.BM25.save (data/indices/indptr .npy, vocab and params JSON, loadable with
    mmap=True), plus product_ids.parquet (row i is document i) and manifest.json. Built in a
    .part directory and renamed into place.
    """
    import bm25s
    import numpy as np

    started = time.perf_counter()
    postings = load_postings(template)
    postings_manifest = json.loads(
        (postings_dir(template) / "manifest.json").read_text(encoding="utf-8")
    )
    data = bm25_scores(postings, k1, b)
    if not (data > 0).all():
        raise AssertionError("a stored bm25 score is not positive")
    score_seconds = time.perf_counter() - started
    parity = parity_check(postings, k1, b, parity_docs, template) if parity_docs else None
    if parity and not (
        parity["data_identical"] and parity["indices_identical"] and parity["indptr_identical"]
    ):
        raise AssertionError(f"bm25s parity failed: {parity}")
    final = index_dir(k1, b, template)
    tmp = final.with_name(final.name + ".part")
    if tmp.exists():
        shutil.rmtree(tmp)
    save_bm25s(tmp, data, postings, k1, b)
    files = {p.name: _sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file()}
    index_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    manifest = {
        "system": SYSTEM,
        "config": config_name(k1, b, template),
        "index_id": index_id,
        "k1": k1,
        "b": b,
        "method": METHOD,
        "idf": "lucene: log(1 + (N - df + 0.5) / (df + 0.5))",
        "template": template,
        "labels": False,
        "fields": list(text.TEMPLATES[template]),
        "tokenizer_sha256": postings_manifest["key"]["tokenizer_sha256"],
        "cleaning_sha256": postings_manifest["key"]["catalog"]["cleaning_sha256"],
        "catalog_source_sha256": postings_manifest["key"]["catalog"]["source_sha256"],
        "postings_version": POSTINGS_VERSION,
        "counts": postings_manifest["counts"],
        "dtype": DTYPE,
        "int_dtype": INT_DTYPE,
        "bm25s_version": bm25s.__version__,
        "numpy_version": np.__version__,
        "code_sha256": code_sha256(),
        "files_sha256": files,
        "bm25s_parity": parity,
        "seconds": {
            "scores": round(score_seconds, 1),
            "total": round(time.perf_counter() - started, 1),
        },
        "memory": process_memory(),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load": "bm25s.BM25.load(dir, mmap=True); row i of the matrix is product_ids.parquet row i",
    }
    _write_json(tmp / "manifest.json", manifest)
    if final.exists():
        shutil.rmtree(final)
    tmp.replace(final)
    return final


# ------------------------------------------------------------------------------ run files


def _shards_dir(index: LexicalIndex, split: str) -> Path:
    return root() / "shards" / index.meta["config"] / split


def write_runs(
    splits: Sequence[str],
    template: str = TEMPLATE,
    threads: int = DEFAULT_THREADS,
    budget=None,
    force: bool = False,
) -> bool:
    """B-bm25 run files for each split from the selected index; resumable per query block."""
    import polars as pl

    from esci_search import runs

    k1, b = selected_config(template)
    directory = index_dir(k1, b, template)
    if not (directory / "manifest.json").exists():
        raise FileNotFoundError(f"no index at {directory}: run `uv run esci lexical build`")
    index = LexicalIndex.load(directory, mmap=True)
    index_id = index.meta["index_id"]
    all_done = True
    for split in splits:
        sidecar = runs.run_path("B", split, SYSTEM).with_suffix(".json")
        if not force and sidecar.exists():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            if meta.get("config", {}).get("index_id") == index_id:
                _say(f"{split}: {SYSTEM} is current")
                continue
        shards = _shards_dir(index, split)
        key_file = shards / "key.json"
        if shards.exists() and (
            not key_file.exists()
            or json.loads(key_file.read_text(encoding="utf-8")).get("index_id") != index_id
        ):
            shutil.rmtree(shards)
        shards.mkdir(parents=True, exist_ok=True)
        _write_json(key_file, {"index_id": index_id})
        queries = query_table(split)
        blocks = [
            (s, min(s + QUERY_BLOCK, queries.height)) for s in range(0, queries.height, QUERY_BLOCK)
        ]
        started = time.perf_counter()
        for i, (s, e) in enumerate(blocks):
            out = shards / f"block-{i:04d}.parquet"
            if out.exists():
                continue
            if budget is not None and budget.expired():
                break
            t0 = time.perf_counter()
            frame, stats = retrieve(index, queries.slice(s, e - s), threads=threads)
            stats["seconds"] = round(time.perf_counter() - t0, 2)
            frame.write_parquet(out.with_name(out.name + ".part"))
            out.with_name(out.name + ".part").replace(out)
            _write_json(out.with_suffix(".json"), stats)
        finished = [shards / f"block-{i:04d}.parquet" for i in range(len(blocks))]
        if not all(p.exists() for p in finished):
            _say(f"{split}: {sum(p.exists() for p in finished)} of {len(blocks)} query blocks done")
            all_done = False
            break
        frame = pl.concat([pl.read_parquet(p) for p in finished])
        block_stats = [
            json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in finished
        ]
        stats = _sum_stats(block_stats, frame)
        meta = {
            "rung": "B-1a",
            "description": (
                f"bm25s {METHOD} (k1={k1:g}, b={b:g}) over all {index.num_docs:,} US products, "
                f"text.doc_texts({template!r}, labels=False) cut by text.tokenize; top {K} per "
                "query, ties broken by product_id; only documents matching at least one query "
                "token are returned. Protocol B stage 1a. k1 and b were tuned on dev."
            ),
            "seed": None,
            "model_ids": None,
            "config": {
                "index_id": index_id,
                "index_dir": str(directory),
                "config": index.meta["config"],
                "k1": k1,
                "b": b,
                "method": METHOD,
                "template": template,
                "labels": False,
                "k": K,
                "tie_break": "product_id ascending",
                "only_matching": True,
                "tokenizer_sha256": index.meta["tokenizer_sha256"],
                "cleaning_sha256": index.meta["cleaning_sha256"],
                "code_sha256": code_sha256(),
                "bm25s_version": index.meta["bm25s_version"],
                "threads": threads,
                "stats": stats,
                "retrieve_seconds_sum": round(sum(s.get("seconds", 0) for s in block_stats), 1),
                "memory": process_memory(),
            },
        }
        path = runs.write_run(frame, protocol="B", split=split, system=SYSTEM, meta=meta)
        shutil.rmtree(shards)
        _say(
            f"{split}: wrote {path.name} ({frame.height:,} rows, {stats['queries']:,} queries, "
            f"{time.perf_counter() - started:.0f}s this call)"
        )
    return all_done


def _sum_stats(block_stats: list[dict], frame) -> dict:
    import numpy as np

    keys = (
        "queries", "rows", "queries_without_vocab_tokens", "queries_with_no_rows", "queries_under_k",
        "queries_with_cut_tie_at_k", "tied_documents_left_out_at_k",
    )  # fmt: skip
    out = {k: int(sum(s[k] for s in block_stats)) for k in keys}
    counts = frame.group_by("query_id").len()["len"].to_numpy()
    zeros = out["queries_with_no_rows"]
    out["rows_per_query"] = _quantiles(
        np.concatenate([counts, np.zeros(zeros, dtype=counts.dtype)])
    )
    if out["rows"] != frame.height or frame["query_id"].n_unique() + zeros != out["queries"]:
        raise AssertionError("run blocks do not add up")
    return out


# ------------------------------------------------------------------------------ dev report


_TABLE_METRICS = (
    "pool_recall_e@100", "pool_recall_e@500", "pool_recall_es@100", "pool_recall_es@500",
    "judged@10", "dcg@10_lower", "dcg@10_upper", "ndcg@10_lower", "ndcg@10_upper",
    "pool_recall_e@10", "pool_recall_es@10", "tied@10",
)  # fmt: skip


def dev_report(template: str = TEMPLATE) -> dict:
    """The dev Protocol B table from the B-bm25 dev run file, with and without cluster crediting:
    means with cluster-bootstrap 95% CIs (stats.cluster_bootstrap_mean, B = 10,000, seed 0,
    resampling normalized queries), and the distribution over queries of the share of judged E
    products retrieved (@100 and @500)."""
    from esci_search import evaluator, runs, stats

    started = time.perf_counter()
    run = runs.read_run("B", "dev", SYSTEM)
    sidecar = json.loads(
        runs.run_path("B", "dev", SYSTEM).with_suffix(".json").read_text(encoding="utf-8")
    )
    qrels = runs.labels("dev")
    norms = query_table("dev").select("query_id", "query_norm")
    out = {
        "system": SYSTEM,
        "split": "dev",
        "gains": "linear_corrected (E 1, S 0.1, C 0.01, I 0)",
        "run_sha256": sidecar["sha256"],
        "index_id": sidecar["config"]["index_id"],
        "k1": sidecar["config"]["k1"],
        "b": sidecar["config"]["b"],
        "retrieval": sidecar["config"]["stats"],
    }
    for mode, clusters in (("plain", None), ("clustered", load_clusters())):
        per_query = evaluate_dev(run, qrels, clusters=clusters)
        agg = evaluator.aggregate(per_query)
        frame = per_query.join(norms, on="query_id", how="left")
        table = {}
        for metric in _TABLE_METRICS:
            rows = frame.select(metric, "query_norm").drop_nulls(metric)
            ci = stats.cluster_bootstrap_mean(
                rows[metric].to_numpy(), rows["query_norm"].to_numpy()
            )
            table[metric] = {
                "mean": agg[metric], "ci_low": ci.ci_low, "ci_high": ci.ci_high,
                "n": rows.height, "excluded": per_query.height - rows.height,
            }  # fmt: skip
        out[mode] = {
            "n": agg["n"],
            "n_zero_idcg": agg.get("n_zero_idcg"),
            "n_no_results": agg.get("n_no_results"),
            "table": table,
            "share_of_judged_e_retrieved": {
                "@100": share_distribution(per_query, "pool_recall_e@100"),
                "@500": share_distribution(per_query, "pool_recall_e@500"),
            },
            "share_of_judged_es_retrieved": {
                "@500": share_distribution(per_query, "pool_recall_es@500")
            },
        }
    out["seconds"] = round(time.perf_counter() - started, 1)
    out["memory"] = process_memory()
    out["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(report_path(template), out)
    return out


# ------------------------------------------------------------------------------ latency


def latency(
    template: str = TEMPLATE,
    n_queries: int = 500,
    threads: Sequence[int] = (1, 2),
    repeats: int = 2,
    k: int = K,
) -> dict:
    """Single-query top-k latency on the loaded index (mmap, warm), p50/p95 over dev queries.

    The queries are a seed-0 sample of dev. Each setting runs one untimed pass to warm the page
    cache and the code paths, then `repeats` timed passes, interleaved across settings so a
    burst of load on the shared machine hits all of them. threads=t scores one query with its
    documents split into t shards on a t-thread pool (search_ids_sharded); t=1 is the plain
    path that wrote the run files. Query tokenization is timed apart. bm25s.BM25.retrieve (its
    own top-k, n_threads=0) is timed as a reference.
    """
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    k1, b = selected_config(template)
    load_started = time.perf_counter()
    index = LexicalIndex.load(index_dir(k1, b, template), mmap=True)
    load_seconds = time.perf_counter() - load_started
    dev = query_table("dev")
    pick = np.sort(
        np.random.default_rng(0).choice(dev.height, size=min(n_queries, dev.height), replace=False)
    )
    queries = dev[pick]["query"].to_list()

    def ms(t0: int) -> float:
        return (time.perf_counter_ns() - t0) / 1e6

    tokenize_ms, token_lists = [], []
    for q in queries:
        t0 = time.perf_counter_ns()
        token_lists.append(text.tokenize(q))
        tokenize_ms.append(ms(t0))
    ids = [index.token_ids(t) for t in token_lists]
    pools = {t: ThreadPoolExecutor(max_workers=t) for t in threads if t > 1}

    # Each timed call starts from the query's tokens: vocabulary lookup, scoring and top k.
    def run_setting(t: int) -> list[float]:
        out = []
        for toks in token_lists:
            t0 = time.perf_counter_ns()
            q = index.token_ids(toks)
            if t == 1:
                index.search_ids(q, k)
            else:
                index.search_ids_sharded(q, k, pools[t], t)
            out.append(ms(t0))
        return out

    def run_bm25s() -> list[float]:
        out = []
        for toks in token_lists:
            t0 = time.perf_counter_ns()
            index.retriever.retrieve(
                [toks], k=k, n_threads=0, show_progress=False, backend_selection="numpy",
                sorted=True,
            )  # fmt: skip
            out.append(ms(t0))
        return out

    # Exactness of the sharded path on these queries, before timing it.
    for t, pool in pools.items():
        for q in ids:
            a, sa, _ = index.search_ids(q, k)
            c, sc, _ = index.search_ids_sharded(q, k, pool, t)
            if not (np.array_equal(a, c) and np.array_equal(sa, sc)):
                raise AssertionError(f"sharded top-k differs from the plain path at {t} threads")
    settings = {f"threads={t}": (lambda t=t: run_setting(t)) for t in threads}
    settings["bm25s.retrieve (n_threads=0)"] = run_bm25s
    for fn in settings.values():  # warm-up pass, untimed
        fn()
    timed = {name: [] for name in settings}
    for _ in range(repeats):
        for name, fn in settings.items():
            timed[name].append(fn())
    for pool in pools.values():
        pool.shutdown()

    def summary(samples: list[float]) -> dict:
        x = np.asarray(samples)
        p50, p95, p99 = np.quantile(x, [0.5, 0.95, 0.99])
        return {
            "n": int(x.size),
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "mean_ms": float(x.mean()),
            "max_ms": float(x.max()),
        }

    out = {
        "label": LATENCY_LABEL,
        "config": config_name(k1, b, template),
        "index_id": index.meta["index_id"],
        "k": k,
        "queries": len(queries),
        "query_sample": "dev, numpy default_rng(0).choice without replacement",
        "mmap": True,
        "warm": "one untimed pass per setting before timing",
        "load_seconds": round(load_seconds, 2),
        "timed_passes": repeats,
        "tokenize_query": summary(tokenize_ms),
        "settings": {
            name: {
                "passes": [summary(p) for p in passes],
                "pooled": summary([x for p in passes for x in p]),
            }
            for name, passes in timed.items()
        },
        "threads_note": (
            "threads=t splits the documents into t ranges scored on a t-thread pool and merges "
            "the per-range top k (exact). numpy's add.at, partition and sort run single-threaded "
            "in each; no CPU affinity was set, so the OS placed the threads."
        ),
        "cpu_count": os.cpu_count(),
        "memory": process_memory(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(latency_path(template), out)
    return out
