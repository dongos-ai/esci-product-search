"""Zero-shot rungs: pretrained models score the judged candidates with no ESCI training at all.

Agent-written (2026-10-28). L2 is the bi-encoder rung. The query and the raw product title are
embedded separately, and each candidate's score is the cosine of the two fp32 embeddings. It
reproduces SQID's SBERT_text anchor (Al Ghossein et al., SIGIR eCom'24: all-MiniLM-L12-v2 on
query + title, 0.8292 on the US test with corrected gains) and adds bge-small-en-v1.5, the
encoder the dense retriever builds on. docs/study/zeroshot.md explains every choice.

Each distinct model input is encoded once per split, and each distinct (query input, title input)
pair is scored once and gathered back to its rows. A model input is the token-id sequence the
model actually sees, so titles that differ only in case, spacing or accents count as one input.
Identical inputs under one query therefore tie exactly, which is what a tie-aware metric should
see, since the model cannot tell them apart. Embeddings are fp32 (no TF32) and cosines are
computed and stored in float64: bf16/fp16 outputs would manufacture ties the model did not make.

Embeddings are cached in shards so a job cut short by --max-minutes resumes. A shard is reused
only for the same strings under the same encoder settings (cache_salt), and the sidecar counts
the shards that came from disk. A forced rewrite (--force) records its progress in force.json,
so repeating the same forced command continues it instead of starting over.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Hashable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from esci_search import config, gpu, jobs, runs

if TYPE_CHECKING:
    import numpy as np
    import polars as pl

QUERY_FIELD = "query"  # raw query text, as SQID used it (not query_norm)
TEXT_FIELD = "product_title"  # raw title, not a cleaned template: this rung reproduces a number
SHARD_SIZE = 16_384  # strings per cached embedding shard; the time budget is checked between shards
DEFAULT_BATCH_SIZE = 256

# linear_corrected (E 1, S 0.1, C 0.01, I 0), used here only by the rank-correlation sanity check.
# A rank correlation sees only the order E > S > C > I, so the values themselves do not matter.
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}

Encoder = Callable[[list[str]], "np.ndarray | None"]
InputKey = Callable[[list[str]], list[Hashable]]  # strings with equal keys are one model input


class GpuUnavailable(RuntimeError):
    """gpu.lock refused: another job or session holds the GPU. Report it; don't loop on it."""


@dataclass(frozen=True)
class BiEncoder:
    """A pretrained bi-encoder pinned to one Hugging Face commit.

    test_exposure says whether the model's training data has been checked to exclude the ESCI
    US Task-1 test. The plan labels a model whose data hasn't been checked "possibly
    test-contaminated" (search-portfolio-plan.md, section 2.3), and any test claim carries it.
    """

    key: str
    model_id: str
    revision: str
    query_prefix: str = ""
    doc_prefix: str = ""
    anchor: str = "no published anchor"
    test_exposure: str = "not checked: label it possibly test-contaminated in any test claim"

    @property
    def system(self) -> str:
        return f"L2-{self.key}-zs"

    def description(self) -> str:
        """The run sidecar's description, built from the spec so it can't drift from the recipe."""

        def side(prefix: str, field: str) -> str:
            return f"{json.dumps(prefix)} + raw {field}" if prefix else f"raw {field}"

        return (
            f"Zero-shot bi-encoder {self.model_id}@{self.revision[:12]}. Query input: "
            f"{side(self.query_prefix, QUERY_FIELD)}. Title input: "
            f"{side(self.doc_prefix, TEXT_FIELD)}. Score: cosine of fp32 embeddings, in float64. "
            f"Anchor: {self.anchor}. ESCI test exposure: {self.test_exposure}."
        )

    def recipe(self) -> dict:
        """Everything that defines this rung's scores. A run file with a different recipe is stale."""
        return {
            "model_id": self.model_id,
            "revision": self.revision,
            "query_field": QUERY_FIELD,
            "query_prefix": self.query_prefix,
            "text_field": TEXT_FIELD,
            "doc_prefix": self.doc_prefix,
            "missing_text": "null title -> empty string",
            "truncation": "the model's own max_seq_length",
            "dedupe": "one embedding per distinct token-id sequence (model.preprocess)",
            "normalization": "L2 (cosine)",
            "score": "cosine of fp32 embeddings, computed in float64",
            "dtype": "float32",
            "matmul_precision": "highest",
        }


BIENCODERS = {
    spec.key: spec
    for spec in (
        # SQID's SBERT_text anchor. The model was trained without instructions, so no prefixes.
        BiEncoder(
            "minilm-l12",
            "sentence-transformers/all-MiniLM-L12-v2",
            "a50ef00143b4d5391434df20ae11632588ac25be",
            anchor="SQID SBERT_text: 0.8292 full-list nDCG on the US test, corrected gains",
            test_exposure=(
                "none possible: the weights date from 2021-08-30, before ESCI's 2022 release, "
                "and the model card's training-data list has no ESCI"
            ),
        ),
        # BGE v1.5's documented instruction for short-query retrieval goes on queries only.
        BiEncoder(
            "bge-small",
            "BAAI/bge-small-en-v1.5",
            "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            query_prefix="Represent this sentence for searching relevant passages: ",
            test_exposure=(
                "cannot be ruled out, so possibly test-contaminated: released 2023-09-12, after "
                "ESCI and its test labels went public in 2022, and its English training data is "
                "undisclosed (about 200M pairs, no datasets named)"
            ),
        ),
    )
}


# ------------------------------------------------------------------------------ scoring path


def candidate_texts(split: str) -> pl.DataFrame:
    """The split's judged (query_id, product_id) rows with the raw query and title (null -> "")."""
    import polars as pl

    cands = runs.candidates(split).select("query_id", "product_id", QUERY_FIELD)
    titles = (
        pl.scan_parquet(config.prepared_dir() / "us_products.parquet")
        .select("product_id", TEXT_FIELD)
        .join(cands.select("product_id").unique().lazy(), on="product_id", how="semi")
        .collect()
    )
    return cands.join(titles, on="product_id", how="left").select(
        "query_id",
        "product_id",
        pl.col(QUERY_FIELD).fill_null("").alias("query"),
        pl.col(TEXT_FIELD).fill_null("").alias("title"),
    )


def model_inputs(
    texts: list[str], input_key: InputKey | None = None
) -> tuple[list[str], np.ndarray, int]:
    """One representative string per distinct model input, and each text's index into them.

    Without input_key a distinct input is a distinct string. With it, strings whose keys are equal
    (for a real model, the same token ids after truncation) are one input. Each representative is
    the smallest string of its group, and representatives come in sorted order, so the result
    depends only on the set of texts, never on their order. Also returns the distinct-string count.
    """
    import numpy as np

    distinct = sorted(set(texts))
    keys = distinct if input_key is None else input_key(distinct)
    if len(keys) != len(distinct):
        raise ValueError(f"input_key returned {len(keys)} keys for {len(distinct)} strings")
    group_of_key: dict = {}
    representatives: list[str] = []
    group = np.empty(len(distinct), dtype=np.int64)
    for i, (text, key) in enumerate(zip(distinct, keys)):
        g = group_of_key.get(key)
        if g is None:
            g = group_of_key[key] = len(representatives)
            representatives.append(text)
        group[i] = g
    position = {t: i for i, t in enumerate(distinct)}
    codes = group[np.fromiter((position[t] for t in texts), dtype=np.int64, count=len(texts))]
    return representatives, codes, len(distinct)


def _row_norms(x: np.ndarray, chunk: int = 1 << 16) -> np.ndarray:
    import numpy as np

    if len(x) == 0:
        return np.zeros(0)
    return np.concatenate(
        [
            np.linalg.norm(x[s : s + chunk].astype(np.float64), axis=1)
            for s in range(0, len(x), chunk)
        ]
    )


def cosine_pairs(
    q_emb: np.ndarray, d_emb: np.ndarray, qi: np.ndarray, di: np.ndarray, chunk: int = 1 << 16
) -> np.ndarray:
    """cos(q_emb[qi[k]], d_emb[di[k]]) for every k, in float64 from the given vectors."""
    import numpy as np

    q_norm, d_norm = _row_norms(q_emb), _row_norms(d_emb)
    out = np.empty(len(qi), dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    for s in range(0, len(qi), chunk):
        q, d = qi[s : s + chunk], di[s : s + chunk]
        dots = np.einsum("ij,ij->i", q_emb[q].astype(np.float64), d_emb[d].astype(np.float64))
        out[s : s + chunk] = dots / np.maximum(q_norm[q] * d_norm[d], tiny)
    return out


def score_candidates(
    frame: pl.DataFrame,
    encode_queries: Encoder,
    encode_docs: Encoder,
    *,
    query_prefix: str = "",
    doc_prefix: str = "",
    input_key: InputKey | None = None,
) -> tuple[pl.DataFrame, dict] | None:
    """Cosine scores for the (query_id, product_id) rows of frame (which also has query, title).

    Each encoder maps a list of strings to a 2-D array with one row per string, or returns None
    when its time budget ran out (then this returns None too). Every distinct model input (see
    model_inputs) is encoded once, and every distinct (query input, title input) pair is scored
    once and gathered back to its rows, so no row order is assumed anywhere and identical inputs
    get bit-identical scores. Returns (query_id, product_id, score) and stats.
    """
    import numpy as np
    import polars as pl

    queries = [query_prefix + q for q in frame["query"].fill_null("").to_list()]
    titles = [doc_prefix + t for t in frame["title"].fill_null("").to_list()]
    q_inputs, q_code, n_q_strings = model_inputs(queries, input_key)
    d_inputs, d_code, n_d_strings = model_inputs(titles, input_key)

    q_emb = encode_queries(q_inputs)
    if q_emb is None:
        return None
    d_emb = encode_docs(d_inputs)
    if d_emb is None:
        return None
    for name, emb, n in (("query", q_emb, len(q_inputs)), ("doc", d_emb, len(d_inputs))):
        if emb.ndim != 2 or emb.shape[0] != n:
            raise ValueError(f"{name} encoder returned shape {emb.shape} for {n} strings")

    pair = q_code * len(d_inputs) + d_code
    pairs, inverse = np.unique(pair, return_inverse=True)
    pair_q, pair_d = np.divmod(pairs, len(d_inputs))
    scores = cosine_pairs(q_emb, d_emb, pair_q, pair_d)[inverse.reshape(-1)]

    out = frame.select("query_id", "product_id").with_columns(
        pl.Series("score", scores, dtype=pl.Float64)
    )
    ties = (
        out.with_columns(pl.Series("doc_input", d_code), pl.Series("doc_string", titles))
        .group_by("query_id", "score")
        .agg(
            pl.len().alias("n"),
            pl.col("doc_input").n_unique().alias("inputs"),
            pl.col("doc_string").n_unique().alias("strings"),
        )
        .filter(pl.col("n") > 1)
    )
    stats = {
        "n_rows": frame.height,
        "n_query_strings": n_q_strings,
        "n_query_inputs": len(q_inputs),
        "n_doc_strings": n_d_strings,
        "n_doc_inputs": len(d_inputs),
        "n_scored_pairs": len(pairs),
        "embedding_dim": int(d_emb.shape[1]),
        # Within-query ties: rows of one query with exactly equal scores.
        "tied_groups": ties.height,
        "tied_rows": int(ties["n"].sum()) if ties.height else 0,
        "tied_groups_with_different_strings": ties.filter(pl.col("strings") > 1).height,
        "tied_groups_with_different_inputs": ties.filter(pl.col("inputs") > 1).height,
    }
    return out, stats


# --------------------------------------------------------------------- resumable encoding


def _fingerprint(salt: str, texts: list[str]) -> str:
    h = hashlib.sha256(salt.encode())
    for t in texts:
        h.update(b"\x00" + t.encode())
    return h.hexdigest()[:16]


def cache_salt(spec: BiEncoder, facts: dict, device: dict, batch_size: int) -> str:
    """sha256 of everything besides the strings that can change an embedding's bits.

    That is the recipe, the loaded model's facts (library versions, attention kernel, float32
    matmul precision, max_seq_length), the device and the batch size: batch composition alone
    moves fp32 embeddings in the last bits. Every shard's file name is fingerprinted with this
    salt, so a run resumed under any other setting re-encodes instead of mixing shards.
    """
    settings = {
        "recipe": spec.recipe(),
        "model": facts,
        "device": device,
        "batch_size": batch_size,
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def encode_sharded(
    texts: list[str],
    encode: Encoder,
    cache_dir: Path,
    kind: str,
    salt: str,
    budget: jobs.Budget | None = None,
    shard_size: int | None = None,
    log: Callable[[str], None] = print,
    tally: dict[str, int] | None = None,
) -> np.ndarray | None:
    """fp32 embeddings of texts, encoded shard by shard and cached under cache_dir.

    A shard's file name carries a fingerprint of salt + its exact strings, so a cached shard is
    reused only for the same strings under the same encoder settings (see cache_salt). Returns
    None when the budget expires before the last shard; the next call resumes from the shards
    already on disk. tally, if given, gets the number of shards ("shards") and how many of them
    came from disk ("cached").
    """
    import numpy as np

    tally = {} if tally is None else tally
    tally.update(shards=0, cached=0)
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    shard_size = shard_size or SHARD_SIZE
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_shards = -(-len(texts) // shard_size)
    parts = []
    for i in range(n_shards):
        chunk = texts[i * shard_size : (i + 1) * shard_size]
        path = cache_dir / f"{kind}-{i:04d}-{_fingerprint(salt, chunk)}.npy"
        if path.exists():
            emb = np.load(path)
            tally["cached"] += 1
            log(f"  {kind} shard {i + 1}/{n_shards}: {len(chunk):,} strings from the cache")
        else:
            if budget is not None and budget.expired():
                return None
            start = time.monotonic()
            emb = np.ascontiguousarray(encode(chunk), dtype=np.float32)
            tmp = path.with_name(path.name + ".part")
            with open(tmp, "wb") as f:  # np.save(path) would append ".npy" to the .part name
                np.save(f, emb)
            tmp.replace(path)
            took = time.monotonic() - start
            log(f"  {kind} shard {i + 1}/{n_shards}: {len(chunk):,} strings in {took:.1f}s")
        if emb.shape[0] != len(chunk):
            raise ValueError(f"{path.name}: {emb.shape[0]} rows for {len(chunk)} strings")
        tally["shards"] += 1
        parts.append(emb)
    return np.concatenate(parts)


def _model_dir(spec: BiEncoder) -> Path:
    return config.artifacts_dir() / "zeroshot" / f"{spec.key}@{spec.revision[:12]}"


def _cache_dir(spec: BiEncoder, split: str) -> Path:
    return _model_dir(spec) / split


def _clear_cache(cache_dir: Path) -> None:
    """Remove this command's own embedding shards once the run file they fed is written."""
    for path in cache_dir.glob("*.npy*"):
        path.unlink(missing_ok=True)
    try:
        cache_dir.rmdir()
    except OSError:
        pass  # something else is in there: leave it


# ------------------------------------------------------------------------------- the model


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_biencoder(spec: BiEncoder, device: str):
    """The pinned SentenceTransformer in fp32 eval mode, from the local HF cache when present."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_float32_matmul_precision("highest")  # plain fp32 matmuls: no TF32 rounding
    kwargs = {"revision": spec.revision, "device": device}
    try:
        model = SentenceTransformer(spec.model_id, local_files_only=True, **kwargs)
    except (OSError, ValueError):  # not cached yet: fetch exactly the pinned commit
        model = SentenceTransformer(spec.model_id, **kwargs)
    model = model.float().eval()
    dtypes = {p.dtype for p in model.parameters()}
    if dtypes != {torch.float32}:
        raise RuntimeError(f"{spec.model_id} parameters are {dtypes}, expected float32 only")
    return model


def describe_model(model) -> dict:
    """The facts about a loaded model that decide its embeddings, for the run sidecar."""
    import sentence_transformers
    import torch
    import transformers

    get_dim = (
        getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    )
    hf_config = getattr(getattr(model[0], "auto_model", None), "config", None)
    return {
        "modules": [type(m).__name__ for m in model],
        "pooling": next((m.pooling_mode for m in model if hasattr(m, "pooling_mode")), None),
        "max_seq_length": model.max_seq_length,
        "embedding_dim": get_dim(),
        "attention": getattr(hf_config, "_attn_implementation", None),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__,
        },
    }


def device_facts(device: str) -> dict:
    """The device facts that can change fp32 numerics: its kind and name, and CPU thread count."""
    import platform

    import torch

    kind = device.split(":")[0]
    if kind == "cuda":
        return {"kind": kind, "name": torch.cuda.get_device_name(device)}
    name = platform.processor() or platform.machine()
    return {"kind": kind, "name": name, "torch_threads": torch.get_num_threads()}


def make_encoder(model, batch_size: int = DEFAULT_BATCH_SIZE) -> Encoder:
    """list[str] -> (n, dim) float32 embeddings, as the model outputs them."""
    import numpy as np

    def encode(texts: list[str]) -> np.ndarray:
        emb = model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(emb, dtype=np.float32)

    return encode


def make_input_key(model, chunk: int = 8192) -> InputKey:
    """list[str] -> the token ids and token types the model sees for each string, as bytes.

    It runs the model's own preprocess step, the one encode() runs on every batch, so the key
    includes its lowercasing, accent stripping and truncation at max_seq_length. Two strings with
    equal keys are the same model input, and the scoring path gives them one embedding.
    """
    import numpy as np

    preprocess = getattr(model, "preprocess", None) or model.tokenize  # tokenize: ST < 6

    def keys(texts: list[str]) -> list[bytes]:
        out: list[bytes] = []
        for s in range(0, len(texts), chunk):
            features = preprocess(texts[s : s + chunk])
            ids = features["input_ids"].numpy()
            mask = features["attention_mask"].numpy().astype(bool)
            types = features.get("token_type_ids")
            types = np.zeros_like(ids) if types is None else types.numpy()
            for row_ids, row_types, row_mask in zip(ids, types, mask):
                # 4 bytes per id then 1 per type: the length fixes the split, no separator needed
                out.append(
                    row_ids[row_mask].astype(np.int32).tobytes()
                    + row_types[row_mask].astype(np.int8).tobytes()
                )
        return out

    return keys


# ------------------------------------------------------------------------------- run files


def is_current(spec: BiEncoder, split: str) -> bool:
    """True when the split's run file exists and was written with this exact recipe."""
    path = runs.run_path("A", split, spec.system)
    sidecar = path.with_suffix(".json")
    if not (path.exists() and sidecar.exists()):
        return False
    written = json.loads(sidecar.read_text(encoding="utf-8")).get("config", {}).get("recipe")
    return written == spec.recipe()


def score_split(
    spec: BiEncoder,
    split: str,
    encode: Encoder,
    salt: str,
    *,
    budget: jobs.Budget | None = None,
    input_key: InputKey | None = None,
    log: Callable[[str], None] = print,
) -> tuple[pl.DataFrame, dict, dict] | None:
    """(query_id, product_id, score) for one split, plus stats and timings; None if out of time.

    Embeddings go through the shard cache, keyed by salt (pass cache_salt(...) for the encoder
    behind encode), so a call cut short by the budget resumes where it stopped. The stats count
    the shards that came from the cache. Nothing is written to the runs directory here. Pass
    input_key=make_input_key(model) to encode once per distinct token sequence rather than once
    per distinct string.
    """
    start = time.monotonic()
    frame = candidate_texts(split)
    cache = _cache_dir(spec, split)
    seconds: dict[str, float] = {}
    shard_stats: dict[str, int] = {}

    def sharded(kind: str) -> Encoder:
        def run(texts: list[str]):
            t0 = time.monotonic()
            tally: dict[str, int] = {}
            out = encode_sharded(
                texts, encode, cache, kind, salt, budget=budget, log=log, tally=tally
            )
            seconds[f"{kind}_encode"] = round(time.monotonic() - t0, 2)
            shard_stats[f"n_{kind}_shards"] = tally["shards"]
            shard_stats[f"n_cached_{kind}_shards"] = tally["cached"]
            return out

        return run

    n_queries = frame["query_id"].n_unique()
    log(f"[zeroshot] {spec.system} {split}: {frame.height:,} rows, {n_queries:,} queries")
    keyed = None
    if input_key is not None:

        def keyed(texts: list[str]) -> list[Hashable]:
            t0 = time.monotonic()
            keys = input_key(texts)
            seconds["tokenize"] = round(seconds.get("tokenize", 0.0) + time.monotonic() - t0, 2)
            return keys

    result = score_candidates(
        frame,
        sharded("query"),
        sharded("doc"),
        query_prefix=spec.query_prefix,
        doc_prefix=spec.doc_prefix,
        input_key=keyed,
    )
    if result is None:
        log(f"[zeroshot] {spec.system} {split}: time budget spent; cached shards resume next run")
        return None
    scores, stats = result
    seconds["split_total"] = round(time.monotonic() - start, 2)
    return scores, {**stats, **shard_stats}, seconds


def _write_split(
    spec: BiEncoder,
    split: str,
    encode: Encoder,
    *,
    facts: dict,
    device: str,
    device_info: dict,
    batch_size: int,
    salt: str,
    budget: jobs.Budget,
    input_key: InputKey | None,
    keep_embeddings: bool,
    log: Callable[[str], None],
) -> bool:
    result = score_split(spec, split, encode, salt, budget=budget, input_key=input_key, log=log)
    if result is None:
        return False
    scores, stats, seconds = result
    meta = {
        "rung": "L2",
        "description": spec.description(),
        "model_ids": [spec.model_id],
        "model_revisions": {spec.model_id: spec.revision},
        "seed": None,  # deterministic inference, nothing sampled
        "config": {
            "recipe": spec.recipe(),
            "model": facts,
            "device": device,
            "device_facts": device_info,
            "batch_size": batch_size,
            "cache_salt": salt,
            "test_exposure": spec.test_exposure,
            "stats": stats,
            "seconds": seconds,
        },
    }
    path = runs.write_run(scores, protocol="A", split=split, system=spec.system, meta=meta)
    if not keep_embeddings:
        _clear_cache(_cache_dir(spec, split))
    n_cached = stats["n_cached_query_shards"] + stats["n_cached_doc_shards"]
    log(
        f"[zeroshot] {spec.system} {split}: wrote {path.name} in {seconds['split_total']:.1f}s "
        f"({stats['n_query_inputs']:,} query inputs; {stats['n_doc_strings']:,} title strings = "
        f"{stats['n_doc_inputs']:,} title inputs; {stats['tied_groups']} within-query tied groups, "
        f"{stats['tied_groups_with_different_strings']} of them with different title strings, "
        f"{stats['tied_groups_with_different_inputs']} with different model inputs; {n_cached} of "
        f"{stats['n_query_shards'] + stats['n_doc_shards']} embedding shards from the cache)"
    )
    return True


def _force_marker(spec: BiEncoder) -> Path:
    return _model_dir(spec) / "force.json"


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _read_force_marker(spec: BiEncoder) -> dict | None:
    try:
        state = json.loads(_force_marker(spec).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    ok = isinstance(state, dict) and isinstance(state.get("rewritten"), list)
    return state if ok else None


def _forced_job(
    spec: BiEncoder, splits: list[str], *, device: str, batch_size: int, log: Callable[[str], None]
) -> dict:
    """The forced rewrite this call belongs to, as recorded in force.json.

    Repeating the same forced command (same recipe, splits, device and batch size) after PARTIAL
    continues the job, so the splits it already rewrote are not rewritten again. Any other forced
    command starts a new job, which replaces force.json once it rewrites its first split (so a
    call that rewrites nothing, such as one the GPU lock refuses, leaves an earlier job intact).
    run_biencoder deletes force.json when the job is DONE.
    """
    job = {
        "recipe": spec.recipe(),
        "splits": sorted(splits),
        "device": device,
        "batch_size": batch_size,
    }
    state = _read_force_marker(spec)
    if state is not None and state.get("job") == job:
        log(
            f"[zeroshot] {spec.system}: continuing the forced rewrite started "
            f"{state.get('started_utc')}; already rewritten: {', '.join(state['rewritten']) or '-'}"
        )
        return state
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {"job": job, "started_utc": started, "rewritten": []}


def _end_forced_job(spec: BiEncoder, forced: dict) -> None:
    state = _read_force_marker(spec)
    if state is not None and state.get("job") == forced["job"]:
        _force_marker(spec).unlink(missing_ok=True)


def run_biencoder(
    spec: BiEncoder,
    splits: list[str],
    *,
    device: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    budget: jobs.Budget | None = None,
    force: bool = False,
    keep_embeddings: bool = False,
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> bool:
    """Write the Protocol A run file of spec for each split. True once every split is written.

    A split is skipped when its run file carries the current recipe, unless force is set. A
    forced job keeps its progress in force.json: run again with the same arguments after PARTIAL
    and it rewrites only the splits it has not rewritten yet (see _forced_job).
    """
    budget = budget or jobs.Budget(None)
    forced = None
    if force:
        device = device or default_device()
        forced = _forced_job(spec, splits, device=device, batch_size=batch_size, log=log)
    todo = []
    for split in splits:
        if not is_current(spec, split):
            todo.append(split)
        elif forced is None:
            log(f"[zeroshot] {spec.system} {split}: run file is current, skipped")
        elif split in forced["rewritten"]:
            log(f"[zeroshot] {spec.system} {split}: already rewritten by this forced job, skipped")
        else:
            todo.append(split)
    if not todo:
        if forced is not None:
            _end_forced_job(spec, forced)
        return True

    device = device or default_device()
    with ExitStack() as stack:
        if device.startswith("cuda"):
            wait = min(30.0, max(budget.remaining_s() / 60, 0.1))
            job = f"zeroshot biencoders {spec.key} [{','.join(todo)}]"
            try:  # about 1.5 min per split on the 5070 Ti, model load included (measured)
                lock = gpu.lock(job, wait_minutes=wait, expected_minutes=1.5 * len(todo) + 1)
                stack.enter_context(lock)
            except RuntimeError as e:  # busy, another session's hold, or the memory preflight
                raise GpuUnavailable(str(e)) from None
        start = time.monotonic()
        model = load_biencoder(spec, device)
        facts = describe_model(model)
        device_info = device_facts(device)
        salt = cache_salt(spec, facts, device_info, batch_size)
        log(
            f"[zeroshot] loaded {spec.model_id}@{spec.revision[:12]} on {device} "
            f"({device_info['name']}) in {time.monotonic() - start:.1f}s (pooling "
            f"{facts['pooling']}, max_seq_length {facts['max_seq_length']}, dim "
            f"{facts['embedding_dim']}, cache salt {salt[:12]})"
        )
        encode = make_encoder(model, batch_size)
        input_key = make_input_key(model)
        for split in todo:
            if budget.expired():
                return False
            done = _write_split(
                spec,
                split,
                encode,
                facts=facts,
                device=device,
                device_info=device_info,
                batch_size=batch_size,
                salt=salt,
                budget=budget,
                input_key=input_key,
                keep_embeddings=keep_embeddings,
                log=log,
            )
            if not done:
                return False
            if forced is not None:
                forced["rewritten"].append(split)
                _write_json(_force_marker(spec), forced)
    if forced is not None:
        _end_forced_job(spec, forced)
    return True


# ---------------------------------------------------------------------------- sanity check


def within_query_spearman(run: pl.DataFrame, labels: pl.DataFrame) -> dict:
    """Mean over queries of Spearman's rho between score and gain: a check needing no evaluator.

    Ties take average ranks. A query whose gains (or scores) are all equal has no defined rho; it
    is counted in n_undefined and left out of the mean. This is a sanity check on a run file, not
    a reported metric: evaluator.py owns those.
    """
    import polars as pl

    joined = run.select("query_id", "product_id", "score").join(
        labels, on=["query_id", "product_id"], how="inner"
    )
    if not joined.height == run.height == labels.height:
        raise ValueError(
            f"run ({run.height} rows) and labels ({labels.height}) cover different candidates"
        )
    per_query = (
        joined.with_columns(
            pl.col("esci_label").replace_strict(GAINS, return_dtype=pl.Float64).alias("gain")
        )
        .with_columns(
            pl.col("score").rank("average").over("query_id").alias("r_score"),
            pl.col("gain").rank("average").over("query_id").alias("r_gain"),
        )
        .group_by("query_id")
        .agg(
            pl.corr("r_score", "r_gain").alias("rho"),
            pl.col("gain").n_unique().alias("n_gains"),
            pl.col("score").n_unique().alias("n_scores"),
        )
    )
    defined = per_query.filter((pl.col("n_gains") > 1) & (pl.col("n_scores") > 1))
    rho = defined["rho"]
    n = defined.height
    return {
        "mean_rho": float(rho.mean()) if n else float("nan"),
        "se": float(rho.std() / n**0.5) if n > 1 else float("nan"),
        "median_rho": float(rho.median()) if n else float("nan"),
        "share_positive": float((rho > 0).mean()) if n else float("nan"),
        "n_queries": n,
        "n_undefined": per_query.height - n,
    }


def sanity_check(system: str, split: str) -> dict:
    """within_query_spearman of a written Protocol A run file against train or dev labels."""
    return within_query_spearman(runs.read_run("A", split, system), runs.labels(split))
