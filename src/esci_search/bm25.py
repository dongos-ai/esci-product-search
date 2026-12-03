"""L1, tuned BM25: a hand-written BM25F scorer over each query's judged candidates.

Agent-written (2026-10-28). Rung L1 of the plan (sections 2.3 and 2.8, week 2): Lucene IDF from
the whole US catalog, per-field weights and length normalization, k1, b and the weights
grid-searched on dev. Family 1 compares the served model with this rung, so it is tuned as hard as
a lexical scorer reasonably can be, on dev only.

Pieces, in the order the CLI runs them (`uv run esci bm25 ...`):

- **index**: every US product's five fields tokenized once with text.tokenize (the shared lexical
  tokenizer), kept as one sparse term-count matrix per field plus the field lengths, the
  document frequencies (a term counted once per product over all five fields) and the per-field
  average lengths. It lives under ESCI_DATA/artifacts/bm25/ in a directory named by a fingerprint
  of the cleaned catalog, the tokenizer code and this module's index code, so changing any of
  them builds a new index instead of silently reusing a stale one.
- **the scorer** (score, field_features): BM25F, which sums each field's length-normalized term
  frequency with the field's weight and saturates once (Robertson, Zaragoza and Taylor, 2004):

      tf~(t, d)   = sum_f w_f * tf_f(t, d) / (1 - b_f + b_f * len_f(d) / avglen_f)
      score(q, d) = sum over query terms t of qtf(t) * idf(t) * tf~ / (k1 + tf~)
      idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))           (Lucene; bm25s "lucene")

  qtf(t) is how often t occurs in the tokenized query: a repeated query term counts once per
  occurrence, exactly as in bm25s (its scorer adds the term's column once per query token) and
  in a Lucene BooleanQuery with a repeated clause. There is no (k1 + 1) factor, as in Lucene since
  8.0 and bm25s's "lucene" method: it multiplies every score by the same constant. b is shared
  within a field family: "short" (title, brand, color) and "long" (bullets, description).
- **tune**: an exhaustive grid on dev, objective full-list nDCG with corrected gains, computed by
  evaluator.evaluate_frame for every configuration.
- **runs**: L1-bm25-untuned and L1-bm25-tuned on train, dev and test (Protocol A).
- **report**: dev and train metrics with cluster-bootstrap CIs (stats.py), into results/bm25.json.
- **parity**: with one field, the concatenated token lists of title, brand and color, the scorer
  reproduces bm25s's retrieve scores over the full catalog (tests/test_bm25.py runs it too).

docs/study/bm25.md derives every choice and lists the questions it has to survive.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import shutil
import time
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import TYPE_CHECKING

from esci_search import config

if TYPE_CHECKING:
    import numpy as np

FIELDS = ("title", "brand", "color", "bullets", "description")
# One length normalization b per family: the short product-name fields and the long text fields.
FAMILIES = {
    "title": "short",
    "brand": "short",
    "color": "short",
    "bullets": "long",
    "description": "long",
}
N_US_PRODUCTS = 1_215_854
INDEX_FORMAT = "1"
SHARDS_PER_ROW_GROUP = 2  # 10 row groups of ~121,600 products -> 20 shards of ~60,800
DEFAULT_WORKERS = 6
RUNG = "L1"
SYSTEMS = {"untuned": "L1-bm25-untuned", "tuned": "L1-bm25-tuned"}
PARITY_FIELDS = ("title", "brand", "color")

# The dev grid (plan 2.3: k1, b and field weights). The title weight is fixed at 1: BM25F scores
# are invariant to scaling every weight and k1 together, so one weight is the unit.
GRID: dict[str, tuple[float, ...]] = {
    "k1": (0.3, 0.6, 0.9, 1.2, 1.5, 2.0),
    "b_short": (0.0, 0.25, 0.5, 0.75, 1.0),
    "b_long": (0.0, 0.25, 0.5, 0.75, 1.0),
    "w_brand": (0.0, 0.5, 1.0, 2.0),
    "w_color": (0.0, 0.5, 1.0),
    "w_bullets": (0.0, 0.1, 0.25, 0.5),
    "w_description": (0.0, 0.05, 0.1, 0.25),
}
GRID_BATCH = 120
OBJECTIVE = "ndcg"  # full-list nDCG, linear_corrected gains
GRID_METRICS = ("ndcg", "ndcg@10", "dcg@10", "exact_p@4", "irrelevant@4")
REPORT_METRICS = ("ndcg", "ndcg@10", "irrelevant@4", "exact_p@4")
LOWER_IS_BETTER = frozenset({"irrelevant@4"})

# Strings that exercise each lexical rule; their tokens enter the tokenizer fingerprint, so a
# change in a helper the source hash does not list still changes the fingerprint.
_TOKENIZER_PROBES = (
    "Men's 32oz Water Bottle w/o BPA, 5'5\" tall; 6' cable",
    "Pokémon cards 2-in-1, 100 grams & 3 lbs (2 pack)",
    "&amp;quot;Bold&amp;quot; <b>Size</b>: 10'x10' tent w/ lid",
    "USB-C charger 65W for iPhone 15 Pro Max",
    "energy bar without nuts, gluten-free, not for kids",
)


# ------------------------------------------------------------------------------- parameters


@dataclass(frozen=True)
class Params:
    """One BM25F configuration: k1, b per field family, and a weight per field."""

    k1: float
    b_short: float
    b_long: float
    w_title: float = 1.0
    w_brand: float = 1.0
    w_color: float = 1.0
    w_bullets: float = 1.0
    w_description: float = 0.0

    def __post_init__(self):
        values = {f.name: getattr(self, f.name) for f in dataclass_fields(self)}
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values.values()):
            raise ValueError(f"BM25 parameters must be finite numbers: {values}")
        if self.k1 <= 0:
            raise ValueError(f"k1 must be > 0 (k1 = 0 makes tf~ / (k1 + tf~) 0/0): {self.k1}")
        if not (0 <= self.b_short <= 1 and 0 <= self.b_long <= 1):
            raise ValueError(f"b must lie in [0, 1]: {self.b_short}, {self.b_long}")
        weights = self.weights()
        if any(w < 0 for w in weights.values()) or not any(w > 0 for w in weights.values()):
            raise ValueError(f"weights must be >= 0 with at least one > 0: {weights}")

    def weights(self) -> dict[str, float]:
        return {f: float(getattr(self, f"w_{f}")) for f in FIELDS}

    def bs(self) -> dict[str, float]:
        return {f: float(self.b_short if FAMILIES[f] == "short" else self.b_long) for f in FIELDS}

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict) -> Params:
        return cls(**{f.name: float(d[f.name]) for f in dataclass_fields(cls)})


# Lucene's defaults (k1 1.2, b 0.75) over the Protocol B index's fields (plan 2.4, stage 1a:
# title, brand, color, bullets) with equal weights and no description: what you get without tuning.
UNTUNED = Params(k1=1.2, b_short=0.75, b_long=0.75, w_brand=1.0, w_color=1.0, w_bullets=1.0)


def grid_points() -> int:
    """Points in the full cross product of GRID."""
    return math.prod(len(v) for v in GRID.values())


def grid_configs() -> list[Params]:
    """Every distinct configuration of GRID, in a fixed order.

    When bullets and description both weigh 0, no long field is scored and b_long changes
    nothing, so those points collapse to one copy with b_long = b_short. 28,800 grid points give
    27,360 distinct scorers; the 5,760 with b_long = b_short are the plan's shared-b grid.
    """
    out: list[Params] = []
    seen: set[Params] = set()
    for k1, b_s, b_l, w_b, w_c, w_bu, w_d in itertools.product(*GRID.values()):
        if w_bu == 0 and w_d == 0:
            b_l = b_s
        p = Params(k1, b_s, b_l, 1.0, w_b, w_c, w_bu, w_d)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


# ------------------------------------------------------------------------------- utilities


def _sha256_text(*parts: str) -> str:
    return hashlib.sha256("\n\x00".join(parts).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _source(obj) -> str:
    import inspect

    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return f"<no source for {obj!r}>"


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _peak_mb() -> float | None:
    from esci_search.audit import peak_memory_mb

    peak = peak_memory_mb()
    return None if peak is None else round(peak, 1)


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@contextmanager
def _worker_env():
    """Children inherit these at spawn: one polars and BLAS thread each, so W workers use W CPUs."""
    keys = {"POLARS_MAX_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _pool_map(fn, tasks: list, workers: int, budget=None, on_result=None, initializer=None,
              initargs=()) -> bool:
    """Run fn over tasks in `workers` spawned processes, at most `workers` in flight.

    on_result(task, result) runs in this process as each task finishes. No new task starts after
    the budget expires; the ones in flight finish. Returns True when every task ran. With
    workers <= 1 everything runs here, in order.
    """
    if workers <= 1 or len(tasks) <= 1:
        if initializer is not None:
            initializer(*initargs)
        for task in tasks:
            if budget is not None and budget.expired():
                return False
            result = fn(task)
            if on_result is not None:
                on_result(task, result)
        return True

    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    pending = list(tasks)
    inflight: list = []
    with _worker_env(), ctx.Pool(workers, initializer=initializer, initargs=initargs) as pool:
        while pending or inflight:
            while pending and len(inflight) < workers and not (budget and budget.expired()):
                task = pending.pop(0)
                inflight.append((task, pool.apply_async(fn, (task,))))
            if not inflight:
                break
            finished = [item for item in inflight if item[1].ready()]
            if not finished:
                inflight[0][1].wait(0.2)
                continue
            for item in finished:
                inflight.remove(item)
                result = item[1].get()  # re-raises a worker's exception here
                if on_result is not None:
                    on_result(item[0], result)
    return not pending


# ------------------------------------------------------------------------------ fingerprints


def tokenizer_fingerprint() -> str:
    """A hash of everything text.tokenize does after cleaning: its source and its helpers', the
    rule patterns and tables, the stopwords, the Snowball version, the Unicode version, and the
    tokens of a few probe strings. text.cleaning_fingerprint() covers the cleaning before it."""
    import importlib.metadata
    import unicodedata

    from esci_search import text

    try:
        stemmer = importlib.metadata.version("PyStemmer")
    except importlib.metadata.PackageNotFoundError:
        stemmer = "unknown"
    parts = [
        f"PyStemmer {stemmer}",
        f"unicode {unicodedata.unidata_version}",
        f"TOKEN_PATTERN {text.TOKEN_PATTERN}",
        "STOPWORDS " + " ".join(sorted(text.STOPWORDS)),
    ]
    for name in ("tokenize", "tokenize_many", "lexical_normalize", "_fold", "stem", "_stemmer"):
        obj = getattr(text, name, None)
        parts.append(_source(obj) if obj is not None else f"<missing {name}>")
    for name in (
        "_TOKEN", "_ACCENTS", "_W_OUT", "_W_SLASH", "_INCH_MARK", "_FEET_INCHES", "_FOOT_MARK",
        "_APOSTROPHE", "_LETTER_DIGIT", "_UNIT", "_NUMBER_WORDS", "_UNIT_SYNONYMS",
    ):  # fmt: skip
        obj = getattr(text, name, None)
        if hasattr(obj, "pattern"):
            value = obj.pattern
        elif isinstance(obj, dict):
            value = json.dumps(obj, sort_keys=True)
        else:
            value = repr(obj)
        parts.append(f"{name}={value}")
    parts.append(json.dumps(text.tokenize_many(list(_TOKENIZER_PROBES))))
    return _sha256_text(*parts)


def index_code_sha256() -> str:
    """A hash of the code that turns cleaned text into the index (the code_sha256 of its key)."""
    parts = [
        f"format {INDEX_FORMAT}",
        "fields " + ",".join(FIELDS),
        *(_source(f) for f in (_shard_plan, _read_shard, _tokenize_block, _merge_blocks)),
    ]
    return _sha256_text(*parts)


def index_key() -> dict:
    """What the index depends on: the cleaned catalog's key (source and cleaning hashes), the
    tokenizer fingerprint and the index code. Its sha256 names the index directory."""
    from esci_search import text

    catalog = text.catalog_cache_status()
    return {
        "catalog": catalog["key"],  # source_sha256 and cleaning_sha256 (text.cleaning_fingerprint)
        "tokenizer_sha256": tokenizer_fingerprint(),
        "code_sha256": index_code_sha256(),
        "fields": list(FIELDS),
        "format": INDEX_FORMAT,
    }


def _key_sha(key: dict) -> str:
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


def bm25_dir() -> Path:
    return config.artifacts_dir() / "bm25"


def index_dir(fingerprint: str) -> Path:
    return bm25_dir() / f"index-{fingerprint[:16]}"


def index_status() -> dict:
    """{"ready", "fingerprint", "dir", "key", "meta"} for the index the current code would build."""
    key = index_key()
    fingerprint = _key_sha(key)
    directory = index_dir(fingerprint)
    meta = None
    try:
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    ready = bool(meta) and meta.get("fingerprint") == fingerprint
    return {"ready": ready, "fingerprint": fingerprint, "dir": directory, "key": key, "meta": meta}


# ---------------------------------------------------------------------------- the index build


def _shard_plan(path: Path) -> list[dict]:
    """Shards of the cleaned catalog: each parquet row group cut into SHARDS_PER_ROW_GROUP pieces,
    in file order, so the concatenated shards are the catalog in its row order."""
    import pyarrow.parquet as pq

    meta = pq.ParquetFile(path).metadata
    plan, offset = [], 0
    for group in range(meta.num_row_groups):
        rows = meta.row_group(group).num_rows
        cuts = [round(rows * i / SHARDS_PER_ROW_GROUP) for i in range(SHARDS_PER_ROW_GROUP + 1)]
        for start, stop in zip(cuts, cuts[1:]):
            if stop > start:
                plan.append(
                    {
                        "shard": len(plan),
                        "row_group": group,
                        "start": start,
                        "stop": stop,
                        "first_row": offset + start,
                    }
                )
        offset += rows
    return plan


def _read_shard(path: str, task: dict, fields: Sequence[str]) -> tuple[list[str], dict]:
    """(product_ids, {field: values}) for one shard, read from its row group only."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path).read_row_group(task["row_group"], columns=["product_id", *fields])
    table = table.slice(task["start"], task["stop"] - task["start"])
    ids = table.column("product_id").to_pylist()
    columns = {f: [v or "" for v in table.column(f).to_pylist()] for f in fields}
    return ids, columns


def _tokenize_block(product_ids: Sequence[str], columns: dict[str, Sequence[str | None]]) -> dict:
    """Tokenize one block of products into the index's per-block form.

    Returns the block's vocabulary, sorted; per field the CSR of (local term id, count) per
    product with term ids ascending within each product, plus the field lengths in tokens; and
    the block's document frequencies over all fields (a term counted once per product).
    """
    import numpy as np

    from esci_search import text

    n = len(product_ids)
    tokens = {f: text.tokenize_many(columns[f]) for f in FIELDS}
    vocab = sorted({t for f in FIELDS for doc in tokens[f] for t in doc})
    local = {t: i for i, t in enumerate(vocab)}
    width = max(len(vocab), 1)
    block: dict = {"product_ids": list(product_ids), "vocab": vocab}
    keys_by_field = []
    for f in FIELDS:
        docs = tokens[f]
        lengths = np.fromiter(map(len, docs), dtype=np.int64, count=n)
        ids = np.fromiter(
            (local[t] for doc in docs for t in doc), dtype=np.int64, count=int(lengths.sum())
        )
        keys = np.repeat(np.arange(n, dtype=np.int64), lengths) * width + ids
        keys, counts = np.unique(keys, return_counts=True)  # sorted by product, then term
        rows = keys // width
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=n), out=indptr[1:])
        block[f"{f}_indptr"] = indptr
        block[f"{f}_indices"] = (keys - rows * width).astype(np.int32)
        block[f"{f}_data"] = counts.astype(np.int64)
        block[f"{f}_lengths"] = lengths.astype(np.int32)
        keys_by_field.append(keys)
    present = np.unique(np.concatenate(keys_by_field))  # (product, term) in any field, once
    block["df"] = np.bincount(present % width, minlength=len(vocab)).astype(np.int64)
    return block


def _merge_blocks(vocabs: Sequence[Sequence[str]], block_of: Callable[[int], dict]) -> dict:
    """Merge tokenized blocks, in order, into one index: global vocabulary, df and CSR per field.

    The global vocabulary is sorted like every block's, so the local-to-global map is increasing
    and each product's term ids stay sorted. Term ids, df and every array are therefore the same
    whatever order the catalog rows come in, except for the rows themselves.
    """
    import numpy as np

    vocab = sorted(set().union(*vocabs))
    position = {t: i for i, t in enumerate(vocab)}
    df = np.zeros(len(vocab), dtype=np.int64)
    product_ids: list[str] = []
    parts = {f: {"indptr": [], "indices": [], "data": [], "lengths": []} for f in FIELDS}
    offsets = dict.fromkeys(FIELDS, 0)
    for i in range(len(vocabs)):
        block = block_of(i)
        local = block["vocab"]
        remap = np.fromiter((position[t] for t in local), dtype=np.int64, count=len(local))
        df[remap] += block["df"]  # remap is one-to-one, so no index repeats
        product_ids.extend(block["product_ids"])
        for f in FIELDS:
            indptr = block[f"{f}_indptr"]
            parts[f]["indptr"].append(indptr[1:] + offsets[f])
            offsets[f] += int(indptr[-1])
            parts[f]["indices"].append(remap[block[f"{f}_indices"]].astype(np.int32))
            parts[f]["data"].append(block[f"{f}_data"])
            parts[f]["lengths"].append(block[f"{f}_lengths"])
        del block
    merged: dict = {"vocab": vocab, "df": df, "product_ids": product_ids}
    for f in FIELDS:
        nnz = offsets[f]
        index_dtype = np.int32 if nnz < 2**31 - 1 else np.int64
        indptr = np.concatenate([np.zeros(1, dtype=np.int64), *parts[f]["indptr"]])
        data = np.concatenate(parts[f]["data"]) if parts[f]["data"] else np.zeros(0, np.int64)
        top = int(data.max()) if data.size else 0
        merged[f"{f}_indptr"] = indptr.astype(index_dtype)
        merged[f"{f}_indices"] = np.concatenate(parts[f]["indices"]).astype(np.int32, copy=False)
        merged[f"{f}_data"] = data.astype(np.uint16 if top <= np.iinfo(np.uint16).max else np.uint32)
        merged[f"{f}_lengths"] = np.concatenate(parts[f]["lengths"]).astype(np.int32, copy=False)
        parts[f].clear()
    return merged


def _shard_paths(directory: Path, shard: int) -> dict[str, Path]:
    stem = f"shard-{shard:03d}"
    return {
        "arrays": directory / f"{stem}.npz",
        "vocab": directory / f"{stem}.vocab.txt",
        "ids": directory / f"{stem}.ids.txt",
        "done": directory / f"{stem}.json",
    }


def _build_shard(task: dict) -> dict:
    """Worker: tokenize one shard and write it. The .json is written last and marks it done."""
    import numpy as np

    from esci_search.audit import peak_memory_mb

    started = time.perf_counter()
    ids, columns = _read_shard(task["path"], task, FIELDS)
    block = _tokenize_block(ids, columns)
    paths = _shard_paths(Path(task["out"]), task["shard"])
    _atomic_write_text(paths["vocab"], "\n".join(block["vocab"]))
    _atomic_write_text(paths["ids"], "\n".join(block["product_ids"]))
    arrays = {k: v for k, v in block.items() if k not in ("vocab", "product_ids")}
    tmp = paths["arrays"].with_name(paths["arrays"].name + ".part.npz")
    np.savez(tmp, **arrays)
    tmp.replace(paths["arrays"])
    info = {
        **task,
        "products": len(ids),
        "vocab": len(block["vocab"]),
        "seconds": round(time.perf_counter() - started, 2),
        "worker_peak_mb": peak_memory_mb(),
        "pid": os.getpid(),
    }
    _atomic_write_text(paths["done"], json.dumps(info))
    return info


def _read_lines(path: Path) -> list[str]:
    content = path.read_text(encoding="utf-8")
    return content.split("\n") if content else []


def build_index(
    *, workers: int = DEFAULT_WORKERS, budget=None, force: bool = False, log=print
) -> bool:
    """Build the catalog index if the current one is missing or stale. True when it is ready.

    Resumable: shards already written are skipped. Each shard is ~60,800 products and about a
    minute of one CPU; the merge needs every shard and runs only with budget left.
    """
    import numpy as np

    from esci_search import text

    started = time.perf_counter()
    status = index_status()
    final = status["dir"]
    if status["ready"] and not force:
        log(f"bm25: index {final.name} is current")
        return True
    catalog = text.catalog_cache_status()
    if not catalog["fresh"]:
        raise RuntimeError(
            f"the cleaned catalog cache is stale ({catalog['reason']}): `uv run esci text cache`"
        )
    source = text.products_clean_path()
    shards = final.with_name(final.name + ".shards")
    if force and final.exists():
        shutil.rmtree(final)
    shards.mkdir(parents=True, exist_ok=True)
    plan = _shard_plan(source)
    plan_text = json.dumps({"key": status["key"], "plan": plan}, sort_keys=True)
    plan_path = shards / "plan.json"
    if not plan_path.exists() or plan_path.read_text(encoding="utf-8") != plan_text:
        for old in shards.glob("shard-*"):
            old.unlink()
        _atomic_write_text(plan_path, plan_text)
    todo = [
        {**task, "path": str(source), "out": str(shards)}
        for task in plan
        if not _shard_paths(shards, task["shard"])["done"].exists()
    ]
    log(f"bm25: index {final.name}: {len(plan) - len(todo)}/{len(plan)} shards cached, "
        f"tokenizing {len(todo)} with {workers} workers")

    def finished(task, info):
        log(f"bm25:   shard {info['shard']:>2} ({info['products']:,} products, "
            f"vocab {info['vocab']:,}) in {info['seconds']:.0f}s")

    if not _pool_map(_build_shard, todo, workers, budget, finished):
        return False
    if budget is not None and budget.expired():
        return False

    # Merge, unless the catalog changed while the shards were being written.
    if text.catalog_cache_status()["key"] != status["key"]["catalog"]:
        raise RuntimeError("the cleaned catalog changed during the build; rerun `esci bm25 index`")
    merge_started = time.perf_counter()
    vocabs = [_read_lines(_shard_paths(shards, t["shard"])["vocab"]) for t in plan]

    def block_of(i: int) -> dict:
        paths = _shard_paths(shards, plan[i]["shard"])
        with np.load(paths["arrays"]) as arrays:
            block = {k: arrays[k] for k in arrays.files}
        block["vocab"] = vocabs[i]
        block["product_ids"] = _read_lines(paths["ids"])
        return block

    merged = _merge_blocks(vocabs, block_of)
    vocabs = None
    shard_info = [
        json.loads(_shard_paths(shards, t["shard"])["done"].read_text(encoding="utf-8"))
        for t in plan
    ]
    expected = text.product_frame(columns=["product_id"])["product_id"].to_list()
    if merged["product_ids"] != expected:
        raise RuntimeError("the merged shards are not the cleaned catalog in its row order")
    del expected
    meta = _write_index(final, merged, status, started, merge_started, shard_info, workers)
    shutil.rmtree(shards, ignore_errors=True)
    log(f"bm25: index {final.name}: {meta['n_docs']:,} products, vocabulary "
        f"{meta['vocab_size']:,}, nnz {sum(meta['nnz'].values()):,}, in {meta['build_seconds']}s")
    return True


def _write_index(final: Path, merged: dict, status: dict, started: float, merge_started: float,
                 shard_info: list[dict], workers: int) -> dict:
    """Write the merged index; meta.json goes last and marks the directory ready."""
    import numpy as np
    import polars as pl

    final.mkdir(parents=True, exist_ok=True)
    (final / "meta.json").unlink(missing_ok=True)
    n = len(merged["product_ids"])
    lengths = {f: merged[f"{f}_lengths"] for f in FIELDS}
    products = pl.DataFrame(
        {
            "product_id": merged["product_ids"],
            **{f"len_{f}": pl.Series(lengths[f], dtype=pl.Int32) for f in FIELDS},
        }
    )
    vocab = pl.DataFrame({"token": merged["vocab"], "df": pl.Series(merged["df"], dtype=pl.Int64)})
    for name, frame in (("products", products), ("vocab", vocab)):
        tmp = final / f"{name}.parquet.part"
        frame.write_parquet(tmp, compression="zstd")
        tmp.replace(final / f"{name}.parquet")
    for f in FIELDS:
        for part in ("indptr", "indices", "data"):
            tmp = final / f"{f}.{part}.part.npy"
            np.save(tmp, merged[f"{f}_{part}"])
            tmp.replace(final / f"{f}.{part}.npy")
    nnz = {f: int(merged[f"{f}_indptr"][-1]) for f in FIELDS}
    meta = {
        "fingerprint": status["fingerprint"],
        "key": status["key"],
        "n_docs": n,
        "vocab_size": len(merged["vocab"]),
        "avglen": {f: float(lengths[f].sum(dtype=np.int64)) / n if n else 0.0 for f in FIELDS},
        "total_tokens": {f: int(lengths[f].sum(dtype=np.int64)) for f in FIELDS},
        "empty_fields": {f: int((lengths[f] == 0).sum()) for f in FIELDS},
        "nnz": nnz,
        "max_tf": {f: int(merged[f"{f}_data"].max()) if nnz[f] else 0 for f in FIELDS},
        "data_dtype": {f: str(merged[f"{f}_data"].dtype) for f in FIELDS},
        "df_definition": "products containing the term in any of the five fields, counted once",
        "idf": "ln(1 + (N - df + 0.5) / (df + 0.5)), N = n_docs (Lucene; bm25s 'lucene')",
        "workers": workers,
        "shard_seconds_total": round(sum(s["seconds"] for s in shard_info), 1),
        "worker_peak_mb_max": max((s.get("worker_peak_mb") or 0) for s in shard_info),
        "merge_seconds": round(time.perf_counter() - merge_started, 1),
        "build_seconds": round(time.perf_counter() - started, 1),
        "merge_peak_mb": _peak_mb(),
        "built_utc": _utc(),
        "provenance": "agent-written (2026-10-28); `uv run esci bm25 index`",
    }
    if n != N_US_PRODUCTS:
        meta["warning"] = f"expected {N_US_PRODUCTS:,} US products, found {n:,}"
    _atomic_write_text(final / "meta.json", json.dumps(meta, indent=2))
    return meta


# --------------------------------------------------------------------------- the index in memory


class CatalogIndex:
    """Term counts per field for every product, the lengths, df over the index's fields, and N.

    tf[f] is a scipy csr_array (n_docs x vocabulary) of counts with sorted term ids per row;
    lengths[f] the field's token count per product; df[t] the number of products whose fields
    (all of self.fields) contain t at least once. Rows follow `products` (product_id, row).
    """

    def __init__(self, products, vocab, df, tf: dict, lengths: dict, fields: Sequence[str],
                 fingerprint: str | None = None, meta: dict | None = None):
        import numpy as np
        import polars as pl

        self.products = products  # polars: product_id, row
        self.vocab = vocab  # polars: token, term_id
        self.df = np.asarray(df, dtype=np.int64)
        self.tf = tf
        self.lengths = lengths
        self.fields = tuple(fields)
        self.fingerprint = fingerprint
        self.meta = meta or {}
        if self.products.height != len(next(iter(lengths.values()))):
            raise ValueError("products and lengths disagree")
        if self.vocab.height != self.df.size:
            raise ValueError("vocabulary and df disagree")
        assert self.products["row"].dtype == pl.Int64

    @property
    def n_docs(self) -> int:
        return self.products.height

    def avglen(self, field: str) -> float:
        """Mean length over all n_docs products, empty fields included (bm25s's avgdl)."""
        import numpy as np

        return float(self.lengths[field].sum(dtype=np.int64)) / self.n_docs if self.n_docs else 0.0

    def idf(self, df) -> np.ndarray:
        import numpy as np

        df = np.asarray(df, dtype=np.float64)
        return np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def merged(self, fields: Sequence[str], name: str | None = None) -> CatalogIndex:
        """One field whose tokens are the concatenation of `fields`, with df over those fields.

        This is "BM25 over a concatenated document": its tf and length are sums, so length
        normalization acts on the whole concatenation, not per field (that is BM25F's job).
        """
        import numpy as np

        name = name or "_".join(fields)
        total = None
        for f in fields:
            part = self.tf[f].astype(np.int32)
            total = part if total is None else total + part
        total.sort_indices()
        lengths = sum(self.lengths[f].astype(np.int64) for f in fields).astype(np.int32)
        df = np.bincount(total.indices, minlength=self.vocab.height)
        return CatalogIndex(self.products, self.vocab, df, {name: total}, {name: lengths}, (name,),
                            self.fingerprint, {"merged_from": list(fields)})


def _csr(data, indices, indptr, shape):
    from scipy import sparse

    matrix = sparse.csr_array((data, indices, indptr), shape=shape)
    if not matrix.has_sorted_indices:
        matrix.sort_indices()
    return matrix


def load_index() -> CatalogIndex:
    """The current catalog index, memory-mapped. Raises if it is missing or stale."""
    import numpy as np
    import polars as pl

    status = index_status()
    if not status["ready"]:
        raise RuntimeError(
            f"no current BM25 index at {status['dir']}: run `uv run esci bm25 index`"
        )
    d = status["dir"]
    meta = status["meta"]
    products = pl.read_parquet(d / "products.parquet").with_row_index("row").with_columns(
        pl.col("row").cast(pl.Int64)
    )
    vocab = pl.read_parquet(d / "vocab.parquet").with_row_index("term_id").with_columns(
        pl.col("term_id").cast(pl.Int64)
    )
    shape = (products.height, vocab.height)
    tf = {
        f: _csr(*(np.load(d / f"{f}.{p}.npy", mmap_mode="r") for p in ("data", "indices", "indptr")),
                shape)
        for f in FIELDS
    }
    lengths = {f: products[f"len_{f}"].to_numpy() for f in FIELDS}
    return CatalogIndex(
        products.select("product_id", "row"),
        vocab.select("token", "term_id"),
        vocab["df"].to_numpy(),
        tf,
        lengths,
        FIELDS,
        status["fingerprint"],
        meta,
    )


def index_from_frame(products, block_size: int = 50_000) -> CatalogIndex:
    """An in-memory index of a small catalog (product_id plus the five cleaned fields), built by
    the same block and merge code as the full index. For tests and perturbation checks."""
    import polars as pl

    ids = products["product_id"].cast(pl.String).to_list()
    columns = {f: products[f].fill_null("").to_list() for f in FIELDS}
    blocks = [
        _tokenize_block(ids[i : i + block_size], {f: columns[f][i : i + block_size] for f in FIELDS})
        for i in range(0, max(len(ids), 1), block_size)
    ]
    merged = _merge_blocks([b["vocab"] for b in blocks], blocks.__getitem__)
    return _index_from_merged(merged)


def _index_from_merged(merged: dict) -> CatalogIndex:
    import polars as pl

    n = len(merged["product_ids"])
    shape = (n, len(merged["vocab"]))
    products = pl.DataFrame({"product_id": pl.Series(merged["product_ids"], dtype=pl.String)})
    products = products.with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    vocab = pl.DataFrame({"token": pl.Series(merged["vocab"], dtype=pl.String)})
    vocab = vocab.with_row_index("term_id").with_columns(pl.col("term_id").cast(pl.Int64))
    tf = {
        f: _csr(merged[f"{f}_data"], merged[f"{f}_indices"], merged[f"{f}_indptr"], shape)
        for f in FIELDS
    }
    lengths = {f: merged[f"{f}_lengths"] for f in FIELDS}
    return CatalogIndex(products.select("product_id", "row"), vocab.select("token", "term_id"),
                        merged["df"], tf, lengths, FIELDS)


# ------------------------------------------------------------------------- pair statistics


@dataclass
class PairStats:
    """Everything a configuration needs to score a set of (query, product) pairs.

    Pairs keep the caller's order. An entry is one (pair, query term) where the term is in the
    vocabulary; entries are sorted by pair, then term id, so each pair's score is summed in the
    same order wherever the pair sits in the input (scores are bit-identical under reordering).
    """

    query_id: np.ndarray  # (P,) int64
    product_id: list[str]  # (P,)
    entry_pair: np.ndarray  # (E,) int64
    entry_term: np.ndarray  # (E,) int64
    entry_qtf: np.ndarray  # (E,) float64: occurrences of the term in the tokenized query
    entry_idf: np.ndarray  # (E,) float64
    tf: dict  # field -> (E,) float64
    length: dict  # field -> (P,) float64
    avglen: dict  # field -> float
    n_query_terms: np.ndarray  # (P,) distinct query terms, out-of-vocabulary ones included
    n_query_tokens: np.ndarray  # (P,) query tokens with repeats
    fields: tuple

    @property
    def n_pairs(self) -> int:
        return len(self.product_id)

    def save(self, path: Path) -> None:
        import numpy as np

        arrays = {
            "query_id": self.query_id,
            "entry_pair": self.entry_pair,
            "entry_term": self.entry_term,
            "entry_qtf": self.entry_qtf,
            "entry_idf": self.entry_idf,
            "n_query_terms": self.n_query_terms,
            "n_query_tokens": self.n_query_tokens,
            **{f"tf_{f}": self.tf[f] for f in self.fields},
            **{f"length_{f}": self.length[f] for f in self.fields},
        }
        np.savez(path.with_suffix(".npz"), **arrays)
        _atomic_write_text(
            path.with_suffix(".json"),
            json.dumps({"fields": list(self.fields), "avglen": self.avglen,
                        "product_id": self.product_id}),
        )

    @classmethod
    def load(cls, path: Path) -> PairStats:
        import numpy as np

        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        fields = tuple(info["fields"])
        with np.load(path.with_suffix(".npz")) as a:
            return cls(
                query_id=a["query_id"],
                product_id=info["product_id"],
                entry_pair=a["entry_pair"],
                entry_term=a["entry_term"],
                entry_qtf=a["entry_qtf"],
                entry_idf=a["entry_idf"],
                tf={f: a[f"tf_{f}"] for f in fields},
                length={f: a[f"length_{f}"] for f in fields},
                avglen=info["avglen"],
                n_query_terms=a["n_query_terms"],
                n_query_tokens=a["n_query_tokens"],
                fields=fields,
            )


def query_terms(queries, index: CatalogIndex):
    """Per query (query_id, query): its distinct tokens with counts, joined to the vocabulary.

    Returns (terms: query_id, term_id, qtf, sorted by query then term; per_query: query_id,
    n_query_terms, n_query_tokens). Tokens outside the vocabulary match no product, so they get
    no term row, but they still count in n_query_terms.
    """
    import polars as pl

    from esci_search import text

    qids = queries["query_id"].to_list()
    tokens = text.tokenize_many(queries["query"].to_list())
    rows_q, rows_t, rows_c = [], [], []
    for qid, toks in zip(qids, tokens):
        for tok, count in Counter(toks).items():
            rows_q.append(qid)
            rows_t.append(tok)
            rows_c.append(count)
    per_query = pl.DataFrame(
        {
            "query_id": pl.Series(qids, dtype=pl.Int64),
            "n_query_terms": pl.Series([len(set(t)) for t in tokens], dtype=pl.Int64),
            "n_query_tokens": pl.Series([len(t) for t in tokens], dtype=pl.Int64),
        }
    )
    terms = pl.DataFrame(
        {
            "query_id": pl.Series(rows_q, dtype=pl.Int64),
            "token": pl.Series(rows_t, dtype=pl.String),
            "qtf": pl.Series(rows_c, dtype=pl.Int64),
        }
    )
    terms = (
        terms.join(index.vocab, on="token", how="inner")
        .select("query_id", "term_id", "qtf")
        .sort("query_id", "term_id")
    )
    return terms, per_query


def _query_table():
    """(query_id, query) for every ESCI US Task-1 query, train, dev and test (no labels)."""
    import polars as pl

    from esci_search import runs

    return pl.concat(
        [runs.candidates(s).select("query_id", "query").unique() for s in runs.SPLITS]
    ).unique()


def pair_stats(index: CatalogIndex, pairs) -> PairStats:
    """Term statistics of (query_id, product_id) pairs, with the query text in a "query" column
    (looked up by query_id among the ESCI queries when the column is absent)."""
    import numpy as np
    import polars as pl

    if "query" not in pairs.columns:
        pairs = pairs.select("query_id", "product_id").join(
            _query_table(), on="query_id", how="left", maintain_order="left"
        )
    pairs = pairs.select(
        pl.col("query_id").cast(pl.Int64), pl.col("product_id").cast(pl.String),
        pl.col("query").cast(pl.String),
    )
    if pairs.null_count().sum_horizontal().item():
        raise ValueError("pairs have nulls (a query_id without query text, or a missing id)")
    queries = pairs.select("query_id", "query").unique(maintain_order=True)
    if queries["query_id"].is_duplicated().any():
        raise ValueError("a query_id appears with two different query strings")
    terms, per_query = query_terms(queries, index)

    rows = (
        pairs.with_row_index("pair")
        .with_columns(pl.col("pair").cast(pl.Int64))
        .join(index.products, on="product_id", how="left", maintain_order="left")
        .join(per_query, on="query_id", how="left", maintain_order="left")
    )
    missing = rows.filter(pl.col("row").is_null())
    if missing.height:
        raise ValueError(
            f"{missing.height} pairs name products outside the catalog index, e.g. "
            f"{missing['product_id'].head(3).to_list()}"
        )
    entries = (
        rows.select("pair", "query_id", "row")
        .join(terms, on="query_id", how="inner")
        .sort("pair", "term_id")
    )
    # Owned copies: polars hands out read-only views, which scipy's fancy indexing refuses.
    entry_pair = np.array(entries["pair"].to_numpy(), dtype=np.int64)
    entry_term = np.array(entries["term_id"].to_numpy(), dtype=np.int64)
    entry_row = np.array(entries["row"].to_numpy(), dtype=np.int64)
    row = np.array(rows["row"].to_numpy(), dtype=np.int64)
    tf = {}
    for f in index.fields:
        if entry_pair.size:
            tf[f] = np.asarray(index.tf[f][entry_row, entry_term], dtype=np.float64)
        else:
            tf[f] = np.zeros(0, dtype=np.float64)
    return PairStats(
        query_id=rows["query_id"].to_numpy(),
        product_id=rows["product_id"].to_list(),
        entry_pair=entry_pair,
        entry_term=entry_term,
        entry_qtf=entries["qtf"].to_numpy().astype(np.float64),
        entry_idf=index.idf(index.df[entry_term]),
        tf=tf,
        length={f: index.lengths[f][row].astype(np.float64) for f in index.fields},
        avglen={f: index.avglen(f) for f in index.fields},
        n_query_terms=rows["n_query_terms"].to_numpy(),
        n_query_tokens=rows["n_query_tokens"].to_numpy(),
        fields=index.fields,
    )


# ------------------------------------------------------------------------------- the scorer


def _normalized_tf(stats: PairStats, field: str, b: float) -> np.ndarray:
    """tf_f / (1 - b + b * len_f / avglen_f) per entry; 0 where the term is absent from the field
    (so an empty field with b = 1 gives 0, not 0/0)."""
    import numpy as np

    tf = stats.tf[field]
    out = np.zeros(tf.shape, dtype=np.float64)
    avglen = stats.avglen[field]
    if avglen == 0 or tf.size == 0:  # the field is empty in every product
        return out
    norm = (1.0 - b) + b * (stats.length[field] / avglen)
    np.divide(tf, norm[stats.entry_pair], out=out, where=tf > 0)
    return out


def _saturate_and_sum(stats: PairStats, tf_tilde: np.ndarray, k1: float) -> np.ndarray:
    import numpy as np

    contrib = stats.entry_qtf * stats.entry_idf * (tf_tilde / (k1 + tf_tilde))
    return np.bincount(stats.entry_pair, weights=contrib, minlength=stats.n_pairs)


def bm25f_scores(stats: PairStats, weights: dict, bs: dict, k1: float) -> np.ndarray:
    """BM25F per pair: weighted sum of length-normalized tf over fields, saturated once."""
    import numpy as np

    tf_tilde = np.zeros(stats.entry_pair.shape, dtype=np.float64)
    for f in stats.fields:
        w = float(weights.get(f, 0.0))
        if w == 0.0:
            continue
        part = _normalized_tf(stats, f, float(bs[f]))
        tf_tilde += part if w == 1.0 else w * part
    return _saturate_and_sum(stats, tf_tilde, float(k1))


def score(stats: PairStats, params: Params) -> np.ndarray:
    """The L1 score of every pair in `stats` under `params` (float64; 0 where nothing matches)."""
    if set(stats.fields) != set(FIELDS):
        raise ValueError(f"score() needs the five-field statistics, got {stats.fields}")
    return bm25f_scores(stats, params.weights(), params.bs(), params.k1)


FEATURE_COLUMNS = (
    "bm25f_all_tuned",
    *(f"bm25_{f}" for f in FIELDS),
    *(f"match_overlap_{f}" for f in FIELDS),
    "match_overlap_all",
    "match_coverage_title",
    "match_coverage_all",
    "len_query_tokens",
    *(f"len_{f}_tokens" for f in FIELDS),
)


def field_features(pairs, params: Params | None = None, index: CatalogIndex | None = None,
                   chunk_size: int = 1_000_000):
    """Lexical LTR features for arbitrary (query_id, product_id) pairs, judged or not.

    pairs: query_id, product_id and optionally query (else looked up by query_id among the
    ESCI queries). Returns query_id, product_id and FEATURE_COLUMNS, in the input's row order:
      bm25f_all_tuned           the L1 score (BM25F, tuned parameters)
      bm25_{field}              single-field BM25 with the tuned k1 and that field's b, weight 1
      match_overlap_{field|all} distinct query terms present in the field (in any field)
      match_coverage_{title|all} those counts over the distinct query terms (0 for a query
                                 without tokens); out-of-vocabulary terms count as unmatched
      len_query_tokens          query tokens, repeats included
      len_{field}_tokens        the product field's length in tokens
    Every name passes leakage.check_feature_columns. Processed chunk_size pairs at a time.
    """
    import numpy as np
    import polars as pl

    params = params or tuned_params()
    index = index or load_index()
    keys = pairs.select(pl.col("query_id").cast(pl.Int64), pl.col("product_id").cast(pl.String))
    if "query" in pairs.columns:
        keys = keys.with_columns(pairs["query"].cast(pl.String))
    else:
        keys = keys.join(_query_table(), on="query_id", how="left", maintain_order="left")
    out = []
    weights, bs = params.weights(), params.bs()
    for start in range(0, keys.height, chunk_size):
        chunk = keys.slice(start, chunk_size)
        stats = pair_stats(index, chunk)
        n = stats.n_pairs
        cols: dict = {"query_id": stats.query_id, "product_id": stats.product_id}
        cols["bm25f_all_tuned"] = bm25f_scores(stats, weights, bs, params.k1)
        matched_any = np.zeros(stats.entry_pair.shape, dtype=bool)
        overlap = {}
        for f in FIELDS:
            single = _normalized_tf(stats, f, bs[f])
            cols[f"bm25_{f}"] = _saturate_and_sum(stats, single, params.k1)
            present = stats.tf[f] > 0
            matched_any |= present
            overlap[f] = np.bincount(stats.entry_pair, weights=present.astype(np.float64),
                                     minlength=n)
        for f in FIELDS:
            cols[f"match_overlap_{f}"] = overlap[f].astype(np.int32)
        any_count = np.bincount(stats.entry_pair, weights=matched_any.astype(np.float64),
                                minlength=n)
        cols["match_overlap_all"] = any_count.astype(np.int32)
        terms = stats.n_query_terms.astype(np.float64)
        cols["match_coverage_title"] = np.divide(
            overlap["title"], terms, out=np.zeros(n), where=terms > 0
        )
        cols["match_coverage_all"] = np.divide(any_count, terms, out=np.zeros(n), where=terms > 0)
        cols["len_query_tokens"] = stats.n_query_tokens.astype(np.int32)
        for f in FIELDS:
            cols[f"len_{f}_tokens"] = stats.length[f].astype(np.int32)
        out.append(pl.DataFrame(cols))
    if not out:
        return pl.DataFrame(
            schema={"query_id": pl.Int64, "product_id": pl.String,
                    **dict.fromkeys(FEATURE_COLUMNS, pl.Float64)}
        )
    return pl.concat(out)


# ------------------------------------------------------------------------------- tuning on dev


def results_json_path() -> Path:
    return config.results_dir() / "bm25.json"


def grid_table_path() -> Path:
    return config.results_dir() / "bm25_grid_dev.parquet"


def _update_results(section: str, value) -> None:
    path = results_json_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data.setdefault("provenance", "agent-written (2026-10-28); `uv run esci bm25 ...`")
    data[section] = value
    data["updated_utc"] = _utc()
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(path, json.dumps(data, indent=2) + "\n")


def read_results() -> dict:
    try:
        return json.loads(results_json_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def tuned_params() -> Params:
    """The dev-selected configuration recorded by `esci bm25 tune`."""
    tuned = read_results().get("tuned")
    if not tuned:
        raise RuntimeError("no tuned BM25 configuration yet: run `uv run esci bm25 tune`")
    return Params.from_dict(tuned["params"])


def _grid_key(index_fingerprint: str) -> dict:
    from esci_search import evaluator

    return {
        "index": index_fingerprint,
        "grid": {k: list(v) for k, v in GRID.items()},
        "kernel": _sha256_text(*(_source(f) for f in (
            pair_stats, query_terms, _normalized_tf, _saturate_and_sum, bm25f_scores))),
        "evaluator_sha256": _sha256_file(Path(evaluator.__file__)),
        "objective": OBJECTIVE,
        "gains": "linear_corrected",
        "metrics": list(GRID_METRICS),
        "batch": GRID_BATCH,
    }


_GRID_STATE: dict = {}


def _grid_init(directory: str) -> None:
    """Worker initializer: load the dev statistics, the run keys and the qrels once."""
    import polars as pl

    d = Path(directory)
    _GRID_STATE["stats"] = PairStats.load(d / "dev_stats")
    _GRID_STATE["keys"] = pl.read_parquet(d / "dev_keys.parquet")
    _GRID_STATE["qrels"] = pl.read_parquet(d / "dev_qrels.parquet")


def _grid_batch(task: dict) -> list[dict]:
    """Worker: evaluate a batch of configurations on dev with evaluator.evaluate_frame."""
    import polars as pl

    from esci_search import evaluator
    from esci_search.audit import peak_memory_mb

    stats, keys, qrels = _GRID_STATE["stats"], _GRID_STATE["keys"], _GRID_STATE["qrels"]
    rows = []
    for config_id, values in task["configs"]:
        params = Params.from_dict(values)
        scores = score(stats, params)
        run = keys.with_columns(pl.Series("score", scores))
        agg = evaluator.aggregate(evaluator.evaluate_frame(run, qrels))
        rows.append(
            {"config_id": config_id, **params.as_dict(), **{m: agg[m] for m in GRID_METRICS}}
        )
    rows[-1]["_worker_peak_mb"] = peak_memory_mb()
    return rows


def tune(*, workers: int = DEFAULT_WORKERS, budget=None, force: bool = False, log=print) -> bool:
    """Evaluate every grid configuration on dev and record the best. True when the grid is done.

    Resumable: batches of GRID_BATCH configurations are written as they finish, and a rerun skips
    them. The tuned configuration is the highest dev full-list nDCG (linear_corrected), ties
    broken by nDCG@10, then by grid order.
    """
    import polars as pl

    from esci_search import runs

    started = time.perf_counter()
    index = load_index()
    key = _grid_key(index.fingerprint)
    directory = bm25_dir() / f"grid-{_key_sha(key)[:16]}"
    if force and directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(directory / "key.json", json.dumps(key, indent=2))
    configs = grid_configs()
    batches = [
        {"batch": i, "configs": [(cid, configs[cid].as_dict())
                                 for cid in range(start, min(start + GRID_BATCH, len(configs)))]}
        for i, start in enumerate(range(0, len(configs), GRID_BATCH))
    ]
    if not (directory / "dev_stats.json").exists():
        cands = runs.candidates("dev")
        stats_started = time.perf_counter()
        stats = pair_stats(index, cands.select("query_id", "product_id", "query"))
        keys = pl.DataFrame({"query_id": stats.query_id, "product_id": stats.product_id})
        keys.write_parquet(directory / "dev_keys.parquet")
        runs.labels("dev").write_parquet(directory / "dev_qrels.parquet")
        stats.save(directory / "dev_stats")
        log(f"bm25: dev statistics for {stats.n_pairs:,} pairs, {stats.entry_pair.size:,} "
            f"(pair, term) entries in {time.perf_counter() - stats_started:.1f}s")
    del index

    def batch_path(i: int) -> Path:
        return directory / f"batch-{i:04d}.parquet"

    todo = [b for b in batches if not batch_path(b["batch"]).exists()]
    log(f"bm25: grid {directory.name}: {len(configs):,} configurations ({grid_points():,} grid "
        f"points), {len(batches) - len(todo)}/{len(batches)} batches cached, {workers} workers")
    peaks: list[float] = []
    done_count = [len(batches) - len(todo)]

    def finished(task, rows):
        peak = rows[-1].pop("_worker_peak_mb", None)
        if peak:
            peaks.append(peak)
        tmp = batch_path(task["batch"]).with_suffix(".parquet.part")
        pl.DataFrame(rows).write_parquet(tmp)
        tmp.replace(batch_path(task["batch"]))
        done_count[0] += 1
        if done_count[0] % 20 == 0 or done_count[0] == len(batches):
            log(f"bm25:   {done_count[0]}/{len(batches)} batches")

    complete = _pool_map(_grid_batch, todo, workers, budget, finished,
                         initializer=_grid_init, initargs=(str(directory),))
    seconds = round(time.perf_counter() - started, 1)
    timing = _load_json(directory / "timing.json")
    timing["seconds"] = round(timing.get("seconds", 0.0) + seconds, 1)
    timing["worker_peak_mb_max"] = max([timing.get("worker_peak_mb_max") or 0, *peaks])
    timing["parent_peak_mb"] = max(timing.get("parent_peak_mb") or 0, _peak_mb() or 0)
    timing["workers"] = workers
    _atomic_write_text(directory / "timing.json", json.dumps(timing))
    if not complete:
        return False
    grid = pl.concat([pl.read_parquet(batch_path(b["batch"])) for b in batches])
    if grid.height != len(configs) or grid["config_id"].n_unique() != len(configs):
        raise RuntimeError(f"grid has {grid.height} rows for {len(configs)} configurations")
    _record_grid(grid, key, timing, log)
    return True


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _record_grid(grid, key: dict, timing: dict, log) -> None:
    """Rank the grid, write results/bm25_grid_dev.parquet and the tuned configuration."""
    import polars as pl

    names = [f.name for f in dataclass_fields(Params)]
    grid = (
        grid.with_columns((pl.col("b_short") == pl.col("b_long")).alias("shared_b"))
        .sort(["ndcg", "ndcg@10", "config_id"], descending=[True, True, False])
        .with_row_index("rank", offset=1)
        .select("rank", "config_id", *names, "shared_b", *GRID_METRICS)
    )
    tmp = grid_table_path().with_suffix(".parquet.part")
    grid_table_path().parent.mkdir(parents=True, exist_ok=True)
    grid.write_parquet(tmp)
    tmp.replace(grid_table_path())

    def row(r: dict) -> dict:
        return {"rank": r["rank"], "config_id": r["config_id"],
                "params": {k: r[k] for k in names}, **{m: r[m] for m in GRID_METRICS}}

    rows = grid.to_dicts()
    best = rows[0]
    shared = grid.filter(pl.col("shared_b")).to_dicts()[0]
    no_long = grid.filter((pl.col("w_bullets") == 0) & (pl.col("w_description") == 0))
    summary = {
        "objective": "mean dev full-list nDCG, linear_corrected gains, evaluator.evaluate_frame",
        "selection": "highest objective; ties by nDCG@10, then grid order",
        "n_grid_points": grid_points(),
        "n_configs": grid.height,
        "n_shared_b_configs": int(grid["shared_b"].sum()),
        "grid": {k: list(v) for k, v in GRID.items()},
        "n_dev_queries": 4068,
        "ndcg_range": {
            "min": float(grid["ndcg"].min()),
            "median": float(grid["ndcg"].median()),
            "max": float(grid["ndcg"].max()),
        },
        "top10": [row(r) for r in rows[:10]],
        "best_shared_b": row(shared),
        "best_without_long_fields": row(no_long.to_dicts()[0]),
        "key": key,
        "timing": timing,
    }
    _update_results("grid", summary)
    _update_results("tuned", {"system": SYSTEMS["tuned"], **row(best)})
    log(f"bm25: tuned {Params.from_dict(best)} -> dev nDCG {best['ndcg']:.4f}, "
        f"nDCG@10 {best['ndcg@10']:.4f}; best shared-b rank {shared['rank']} "
        f"({shared['ndcg']:.4f})")


# ------------------------------------------------------------------------------- run files


def _run_meta(name: str, params: Params, index: CatalogIndex) -> dict:
    meta = index.meta
    common = {
        "params": params.as_dict(),
        "fields": list(FIELDS),
        "families": FAMILIES,
        "formula": "BM25F: tf~ = sum_f w_f tf_f / (1 - b_f + b_f len_f / avglen_f); "
                   "score = sum_t qtf(t) idf(t) tf~ / (k1 + tf~)",
        "idf": "lucene: ln(1 + (N - df + 0.5) / (df + 0.5))",
        "query_terms": "text.tokenize; a repeated query term counts once per occurrence (bm25s)",
        "index": {
            "fingerprint": index.fingerprint,
            "n_docs": index.n_docs,
            "avglen": {f: index.avglen(f) for f in FIELDS},
            "vocab_size": meta.get("vocab_size"),
            "df": "products containing the term in any of the five fields, counted once",
            "key": meta.get("key"),
        },
    }
    if name == "tuned":
        grid = read_results().get("grid", {})
        common["selection"] = {
            "objective": grid.get("objective"),
            "n_configs": grid.get("n_configs"),
            "n_grid_points": grid.get("n_grid_points"),
            "grid_key": grid.get("key"),
        }
        description = (
            "Tuned BM25F over title, brand, color, bullets and description (judged candidates). "
            f"Parameters selected on dev from {grid.get('n_configs', '?')} configurations by "
            "full-list nDCG with corrected gains. Lucene IDF over the 1,215,854 US products."
        )
    else:
        description = (
            "Untuned BM25F: Lucene defaults k1 = 1.2, b = 0.75, weight 1 on title, brand, color "
            "and bullets, description off. Lucene IDF over the 1,215,854 US products."
        )
    return {"rung": RUNG, "description": description, "seed": None, "model_ids": [],
            "config": common}


def write_runs(splits: Sequence[str] = ("train", "dev", "test"), *, force: bool = False,
               log=print) -> list[Path]:
    """Write L1-bm25-untuned and L1-bm25-tuned for each split (Protocol A). A split whose run
    already carries the same configuration and index is skipped unless force."""
    import numpy as np
    import polars as pl

    from esci_search import runs

    index = load_index()
    systems = {"untuned": UNTUNED, "tuned": tuned_params()}
    written = []
    for split in splits:
        metas = {name: _run_meta(name, p, index) for name, p in systems.items()}
        current = {
            name: _sidecar_config(split, SYSTEMS[name]) == json.loads(json.dumps(metas[name]["config"]))
            for name in systems
        }
        if not force and all(current.values()):
            log(f"bm25: {split}: run files are current")
            continue
        started = time.perf_counter()
        cands = runs.candidates(split)
        stats = pair_stats(index, cands.select("query_id", "product_id", "query"))
        for name, params in systems.items():
            if current[name] and not force:
                continue
            scores = score(stats, params)
            frame = pl.DataFrame(
                {"query_id": stats.query_id, "product_id": stats.product_id, "score": scores}
            )
            path = runs.write_run(frame, protocol="A", split=split, system=SYSTEMS[name],
                                  meta=metas[name])
            written.append(path)
            zero = float((scores == 0).mean())
            log(f"bm25: {split}: {SYSTEMS[name]} {frame.height:,} rows, "
                f"{zero:.1%} score 0 (no query term matched), "
                f"{np.unique(scores).size:,} distinct scores")
        log(f"bm25: {split}: {stats.n_pairs:,} pairs in {time.perf_counter() - started:.1f}s")
    return written


def _sidecar_config(split: str, system: str) -> dict | None:
    from esci_search import runs

    path = runs.run_path("A", split, system).with_suffix(".json")
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("config")
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------ evaluation


def _per_query(run, qrels, gains: str = "linear_corrected"):
    from esci_search import evaluator

    return evaluator.evaluate_frame(run, qrels, gains=evaluator.GAINS[gains], cutoffs=(4, 10))


def report(*, splits: Sequence[str] = ("dev", "train"), log=print) -> dict:
    """Metrics of the untuned and tuned run files, with cluster-bootstrap CIs, into
    results/bm25.json. L0 is a constant-score run: the tie-aware evaluator scores it as the
    expected value over uniformly random orderings, i.e. random in closed form.

    Dev is where the configuration was chosen, so its tuned number is optimistic (the best of
    many); train never touched the tuning, so its tuned - untuned difference is an honest check.
    """
    import numpy as np
    import polars as pl

    from esci_search import runs, stats

    started = time.perf_counter()
    out: dict = {"gains": "linear_corrected", "clusters": "query_norm",
                 "bootstrap": {"B": stats.B_DEFAULT, "seed": stats.SEED_DEFAULT}}
    for split in splits:
        qrels = runs.labels(split)
        cands = runs.candidates(split)
        norm = cands.select("query_id", "query_norm").unique().sort("query_id")
        systems = {
            "L0-random (constant score)": cands.select("query_id", "product_id").with_columns(
                pl.lit(0.0).alias("score")
            ),
            SYSTEMS["untuned"]: runs.read_run("A", split, SYSTEMS["untuned"]),
            SYSTEMS["tuned"]: runs.read_run("A", split, SYSTEMS["tuned"]),
        }
        per_query = {}
        swapped = {}
        for name, run in systems.items():
            pq = _per_query(run, qrels)
            if not (pq["query_id"] == norm["query_id"]).all():
                raise RuntimeError("per-query rows and query_norm rows are not aligned")
            per_query[name] = pq
            swapped[name] = float(_per_query(run, qrels, "linear_swapped")["ndcg"].mean())
        clusters = norm["query_norm"].to_numpy()
        section: dict = {"n_queries": norm.height, "n_clusters": int(norm["query_norm"].n_unique()),
                         "systems": {}, "paired": {}}
        for name, pq in per_query.items():
            entry = {}
            for m in REPORT_METRICS:
                x = pq[m].to_numpy()
                keep = ~np.isnan(x)
                ci = stats.cluster_bootstrap_mean(x[keep], clusters[keep])
                entry[m] = {"mean": ci.mean, "ci95": [ci.ci_low, ci.ci_high], "n": int(keep.sum())}
            entry["ndcg_linear_swapped"] = swapped[name]
            section["systems"][name] = entry
        comparisons = (
            (SYSTEMS["tuned"], SYSTEMS["untuned"]),
            (SYSTEMS["tuned"], "L0-random (constant score)"),
            (SYSTEMS["untuned"], "L0-random (constant score)"),
        )
        for a, b in comparisons:
            label = f"{a} minus {b}"
            section["paired"][label] = {}
            for m in REPORT_METRICS:
                xa, xb = per_query[a][m].to_numpy(), per_query[b][m].to_numpy()
                keep = ~(np.isnan(xa) | np.isnan(xb))
                r = stats.cluster_paired_bootstrap(xa[keep], xb[keep], clusters[keep])
                section["paired"][label][m] = {
                    "diff": r.diff, "ci95": [r.ci_low, r.ci_high], "p_value": r.p_value,
                    "sd_d": r.sd_d, "n": r.n, "n_clusters": r.n_clusters,
                    "better": ("lower" if m in LOWER_IS_BETTER else "higher"),
                }
        out[split] = section
        t = section["systems"]
        log(f"bm25: {split} (n = {norm.height:,}): nDCG untuned "
            f"{t[SYSTEMS['untuned']]['ndcg']['mean']:.4f}, tuned "
            f"{t[SYSTEMS['tuned']]['ndcg']['mean']:.4f}, random "
            f"{t['L0-random (constant score)']['ndcg']['mean']:.4f}")
    out["context_dev"] = _context_rows(log)
    out["seconds"] = round(time.perf_counter() - started, 1)
    out["peak_mb"] = _peak_mb()
    _update_results("evaluation", out)
    return out


def _context_rows(log) -> dict:
    """Dev means of other rungs' run files, when present: descriptive context for the ladder."""
    from esci_search import runs

    rows = {}
    qrels = runs.labels("dev")
    for system in ("L2-minilm-l12-zs", "L2-bge-small-zs"):
        if not runs.run_exists("A", "dev", system):
            continue
        pq = _per_query(runs.read_run("A", "dev", system), qrels)
        rows[system] = {m: float(pq[m].mean()) for m in REPORT_METRICS}
    return rows


# ------------------------------------------------------------------------------- bm25s parity


def _tokenize_rows(task: dict) -> tuple[int, list[list[str]]]:
    """Worker: the concatenated token lists of task["fields"] for one shard's products."""
    from esci_search import text

    ids, columns = _read_shard(task["path"], task, task["fields"])
    per_field = [text.tokenize_many(columns[f]) for f in task["fields"]]
    docs = [list(itertools.chain.from_iterable(parts)) for parts in zip(*per_field)] if per_field else [[] for _ in ids]
    return task["shard"], docs


def tokenize_catalog(fields: Sequence[str], workers: int = DEFAULT_WORKERS) -> list[list[str]]:
    """Fresh text.tokenize token lists of every product, fields concatenated in order, in catalog
    row order (the index's rows). Independent of the cached index: the parity test's documents."""
    from esci_search import text

    source = text.products_clean_path()
    if not text.catalog_cache_status()["fresh"]:
        raise RuntimeError("the cleaned catalog cache is stale: `uv run esci text cache`")
    plan = [{**t, "path": str(source), "fields": list(fields)} for t in _shard_plan(source)]
    parts: dict[int, list[list[str]]] = {}
    _pool_map(_tokenize_rows, plan, workers, on_result=lambda task, r: parts.__setitem__(*r))
    return [doc for t in plan for doc in parts[t["shard"]]]


def parity_check(*, n_queries: int = 100, k: int = 100, k1: float = 1.2, b: float = 0.75,
                 fields: Sequence[str] = PARITY_FIELDS, dtypes: Sequence[str] = ("float64",),
                 workers: int = DEFAULT_WORKERS, seed: int = 0, index: CatalogIndex | None = None,
                 log=print) -> dict:
    """The plan's unit test: one field (the concatenated tokens of `fields`), equal weights.

    bm25s (method "lucene", the same k1 and b) indexes the full catalog from token lists made
    afresh by text.tokenize, so its vocabulary, df, N and average length are computed
    independently of the cached index. For n_queries dev queries (a seeded sample) the scorer
    must reproduce (a) the scores of bm25s.retrieve's top k and (b) bm25s.get_scores at every
    judged candidate. One bm25s index per dtype: float64 is the exact comparison; float32,
    bm25s's default, stores each score in 24 bits. Returns the errors and the facts behind them.
    """
    import bm25s
    import numpy as np
    import polars as pl

    from esci_search import runs, text

    started = time.perf_counter()
    index = index or load_index()
    merged = index.merged(fields)
    field = merged.fields[0]
    t0 = time.perf_counter()
    docs = tokenize_catalog(fields, workers)
    tokenize_seconds = time.perf_counter() - t0
    if len(docs) != merged.n_docs:
        raise RuntimeError(f"{len(docs)} documents for {merged.n_docs} indexed products")
    lengths = np.fromiter(map(len, docs), dtype=np.int64, count=len(docs))

    dev = runs.candidates("dev")
    qids = np.sort(dev["query_id"].unique().to_numpy())
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(qids, size=min(n_queries, qids.size), replace=False))
    queries = (
        dev.filter(pl.col("query_id").is_in(chosen.tolist()))
        .select("query_id", "query").unique().sort("query_id")
    )
    q_tokens = text.tokenize_many(queries["query"].to_list())
    product_ids = merged.products["product_id"]
    row_of = dict(zip(product_ids.to_list(), range(merged.n_docs)))
    judged_keys = dev.filter(pl.col("query_id").is_in(chosen.tolist())).select(
        "query_id", "product_id"
    ).sort("query_id", "product_id")

    def ours(frame):
        st = pair_stats(merged, frame.join(queries, on="query_id", how="left",
                                           maintain_order="left"))
        return bm25f_scores(st, {field: 1.0}, {field: b}, k1)

    terms = sorted({t for toks in q_tokens for t in toks})
    our_df = dict(zip(merged.vocab["token"].to_list(), merged.df.tolist()))
    out: dict = {
        "fields": list(fields), "k1": k1, "b": b, "method": "lucene",
        "bm25s_version": bm25s.__version__, "n_queries": queries.height, "seed": seed, "k": k,
        "n_docs": merged.n_docs,
        "avgdl": {"fresh_tokens": float(lengths.sum()) / len(lengths), "index": merged.avglen(field)},
        "lengths_equal": bool(np.array_equal(lengths, merged.lengths[field])),
        "query_terms": len(terms),
        "queries_with_repeated_terms": sum(len(t) != len(set(t)) for t in q_tokens),
        "queries_without_tokens": sum(not t for t in q_tokens),
        "tokenize_seconds": round(tokenize_seconds, 1),
        "by_dtype": {},
    }
    for dtype in dtypes:
        t0 = time.perf_counter()
        retriever = bm25s.BM25(k1=k1, b=b, method="lucene", dtype=dtype)
        retriever.index(docs, show_progress=False)
        index_seconds = time.perf_counter() - t0
        result = retriever.retrieve(q_tokens, k=k, show_progress=False, n_threads=0)
        top_rows, judged_scores = [], []
        for i, qid in enumerate(queries["query_id"].to_list()):
            for doc, s in zip(result.documents[i].tolist(), result.scores[i].tolist()):
                top_rows.append((qid, product_ids[int(doc)], float(s)))
            full = retriever.get_scores(q_tokens[i]) if q_tokens[i] else np.zeros(merged.n_docs)
            pids = judged_keys.filter(pl.col("query_id") == qid)["product_id"].to_list()
            judged_scores.extend(float(full[row_of[p]]) for p in pids)
        frames = {
            "topk": pl.DataFrame(top_rows, schema={"query_id": pl.Int64, "product_id": pl.String,
                                                   "bm25s": pl.Float64}, orient="row"),
            "judged": judged_keys.with_columns(pl.Series("bm25s", judged_scores)),
        }
        entry: dict = {"bm25s_index_seconds": round(index_seconds, 1)}
        for name, frame in frames.items():
            mine = ours(frame)
            theirs = frame["bm25s"].to_numpy()
            err = np.abs(mine - theirs)
            entry[name] = {
                "pairs": frame.height,
                "nonzero_pairs": int((theirs > 0).sum()),
                "max_abs_err": float(err.max()) if err.size else 0.0,
                "max_rel_err": float((err / np.maximum(np.abs(theirs), 1e-12)).max())
                if err.size else 0.0,
                "max_score": float(theirs.max()) if theirs.size else 0.0,
            }
        # The statistics behind the scores, compared directly: df of every query term.
        indptr = retriever.scores["indptr"]
        vocab = retriever.vocab_dict
        entry["query_term_df_mismatches"] = [
            t for t in terms
            if (int(indptr[vocab[t] + 1] - indptr[vocab[t]]) if t in vocab else 0)
            != our_df.get(t, 0)
        ][:20]
        entry["n_docs_bm25s"] = int(retriever.scores["num_docs"])
        entry["max_abs_err"] = max(entry["topk"]["max_abs_err"], entry["judged"]["max_abs_err"])
        out["by_dtype"][dtype] = entry
        log(f"bm25: parity ({dtype}) over {queries.height} dev queries: max |ours - bm25s| = "
            f"{entry['max_abs_err']:.3e} ({entry['topk']['pairs']:,} top-{k} pairs, "
            f"{entry['judged']['pairs']:,} judged pairs)")
        del retriever
    out["max_abs_err"] = out["by_dtype"][dtypes[0]]["max_abs_err"]
    out["seconds"] = round(time.perf_counter() - started, 1)
    out["peak_mb"] = _peak_mb()
    return out
