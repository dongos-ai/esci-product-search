"""Catalog dense retrieval and deterministic reciprocal-rank fusion.

Agent-written (2026-10-28).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

from esci_search import config, text

ENCODER_ID = "BAAI/bge-small-en-v1.5"
ENCODER_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DIMENSION = 384
TEMPLATE = "tbc"
K = 500
SYSTEM_DENSE = "B-dense"
SYSTEM_HYBRID = "B-hybrid-rrf"
SCHEMA_VERSION = 1


def root() -> Path:
    return config.artifacts_dir() / "dense" / "bge-small-v1.5-tbc"


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _index_identity(recipe_id: str, index_sha256: str) -> str:
    return _identity({"recipe_id": recipe_id, "index_sha256": index_sha256})


def _json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    part.replace(path)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_file(directory: Path, record: dict) -> Path:
    name = record["file"]
    if Path(name).name != name:
        raise ValueError("manifest file names must stay inside the artifact directory")
    path = directory / name
    if not path.is_file() or _sha(path) != record["sha256"]:
        raise ValueError(f"checksum mismatch: {path}")
    return path


def _threads(threads: int) -> int:
    if not isinstance(threads, int) or not 1 <= threads <= 2:
        raise ValueError("threads must be 1 or 2 (the serving CPU proxy)")
    return threads


def _offline_threads(threads: int | None, serving_threads: int) -> int:
    if threads is None:
        return _threads(serving_threads)
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError("offline_threads must be between 1 and 8")
    return threads


def _normalized(vectors, *, dimension: int | None = None):
    import numpy as np

    array = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if array.ndim != 2 or (dimension is not None and array.shape[1] != dimension):
        raise ValueError(f"embedding dimension must be {dimension}; got {array.shape}")
    if array.shape[1] == 0 or not np.isfinite(array).all():
        raise ValueError("embeddings must have finite values and nonzero dimension")
    norm = np.sqrt(np.sum(array.astype(np.float64) ** 2, axis=1))
    if (norm <= 0).any():
        raise ValueError("zero embeddings have no cosine similarity")
    array /= norm[:, None].astype(np.float32)
    return array


class BGEEncoder:
    """Lazy pinned fp32 encoder. Every CUDA load/forward/unload holds the shared GPU lock."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        threads: int = 2,
        offline_threads: int | None = None,
        batch_size: int = 32,
        local_files_only: bool = False,
    ):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda; automatic CUDA selection is disabled")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device, self.threads = device, _offline_threads(offline_threads, threads)
        self.offline_threads = offline_threads
        self.batch_size, self.local_files_only = batch_size, local_files_only
        self.model = None
        self._session_depth = 0

    @contextmanager
    def session(self):
        """Keep a bulk job's model resident under one lock; nested encode calls reuse it."""
        if self._session_depth:
            self._session_depth += 1
            try:
                yield self
            finally:
                self._session_depth -= 1
            return
        from esci_search import gpu

        guard = (
            gpu.lock("dense BGE embedding", wait_minutes=0)
            if self.device == "cuda"
            else nullcontext()
        )
        with guard:
            import torch
            from sentence_transformers import SentenceTransformer
            from threadpoolctl import threadpool_limits

            torch.set_num_threads(self.threads)
            torch.set_float32_matmul_precision("highest")
            with threadpool_limits(limits=self.threads):
                if self.model is None:
                    self.model = SentenceTransformer(
                        ENCODER_ID,
                        revision=ENCODER_REVISION,
                        device="cpu",
                        trust_remote_code=False,
                        local_files_only=self.local_files_only,
                    )
                    self.model.max_seq_length = 512
                    self.model.eval()
                self.model.to(self.device)
                self._session_depth = 1
                try:
                    yield self
                finally:
                    self._session_depth = 0
                    if self.device == "cuda":
                        self.model.to("cpu")
                        torch.cuda.empty_cache()

    def encode(self, values: Sequence[str], *, queries: bool = False):
        import numpy as np

        if not values:
            return np.empty((0, DIMENSION), dtype=np.float32)
        with self.session():
            import torch

            strings = [QUERY_PREFIX + text.clean_field(v) if queries else v for v in values]
            with torch.inference_mode():
                result = self.model.encode(
                    strings,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    precision="float32",
                )
        return _normalized(result, dimension=DIMENSION)


def weighted_rrf(
    rankings: Sequence[Sequence[tuple[str, float]]],
    weights=None,
    *,
    rrf_k: float = 60,
    k: int = K,
    clusters: Mapping | None = None,
):
    """Sum weight/(rrf_k + unique 1-based rank); deterministic product-id tie breaking.

    Input order supplies ranks, raw scores are ignored. Each product contributes at most once
    per retriever. Catalog duplicate clusters are suppressed AFTER product-level fusion, keeping
    the highest fused member; no judgments or query-specific cluster representatives are used.
    """
    if k < 1 or not math.isfinite(rrf_k) or rrf_k < 0:
        raise ValueError("k must be positive and rrf_k finite and nonnegative")
    weights = [1.0] * len(rankings) if weights is None else list(weights)
    if len(weights) != len(rankings) or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("one finite nonnegative weight is required per ranking")
    if weights and not any(weights):
        raise ValueError("at least one retrieval weight must be positive")
    totals: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        seen = set()
        for product_id, _ in ranking:
            if product_id in seen:
                continue
            seen.add(product_id)
            if weight:
                totals[product_id] = totals.get(product_id, 0.0) + weight / (rrf_k + len(seen))
    result, seen_clusters = [], set()
    for product_id, score in sorted(totals.items(), key=lambda row: (-row[1], row[0])):
        # Namespaced singleton keys cannot collide with a real cluster id.
        group = (
            ("cluster", clusters[product_id])
            if clusters and product_id in clusters
            else ("id", product_id)
        )
        if group in seen_clusters:
            continue
        seen_clusters.add(group)
        result.append((product_id, score))
        if len(result) == k:
            break
    return result


def _catalog_identity() -> dict:
    status = text.catalog_cache_status()
    if not status["fresh"]:
        raise ValueError(f"catalog cache is stale ({status['reason']}): run esci text cache")
    return {**status["key"], "catalog_sha256": _sha(text.products_clean_path())}


def _versions() -> dict:
    return {
        name: importlib.metadata.version(name)
        for name in ("sentence-transformers", "transformers", "torch", "numpy")
    }


def _encoder_contract(value: dict) -> dict:
    """An explicit learned-encoder contract binds consumed checkpoint/tokenizer file bytes."""
    from esci_search.dense_query import OPTIONAL, REQUIRED

    if (
        set(value) != {"format", "encoder_id", "encoder_revision", "source_identity", "files"}
        or value.get("format") != "esci-trained-bge-v1"
        or not value.get("encoder_id", "").startswith("esci/")
    ):
        raise ValueError("unsupported learned encoder contract")
    for digest in (value["encoder_revision"], value["source_identity"]):
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("learned encoder identity must be a SHA256")
    files = value["files"]
    if not set(REQUIRED) <= set(files) <= set(REQUIRED) | set(OPTIONAL):
        raise ValueError("learned encoder contract has unsupported source files")
    for record in files.values():
        if (
            set(record) != {"sha256", "bytes"}
            or type(record["bytes"]) is not int
            or record["bytes"] < 1
            or not isinstance(record["sha256"], str)
            or len(record["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in record["sha256"])
        ):
            raise ValueError("invalid learned encoder source record")
    if _identity(files) != value["source_identity"]:
        raise ValueError("learned encoder source identity mismatch")
    return value


def _check_encoder_key(key, expected_encoder=None):
    if expected_encoder is None:
        if key.get("encoder_contract") is not None or (
            key.get("encoder_id"),
            key.get("encoder_revision"),
            key.get("dimension"),
        ) != (ENCODER_ID, ENCODER_REVISION, DIMENSION):
            raise ValueError(
                "encoder cache identity mismatch; learned indexes require expected_encoder"
            )
    else:
        expected = _encoder_contract(expected_encoder)
        if (
            key.get("encoder_contract") != expected
            or key.get("encoder_id") != expected["encoder_id"]
            or key.get("encoder_revision") != expected["encoder_revision"]
            or key.get("dimension") != DIMENSION
        ):
            raise ValueError("learned encoder cache identity mismatch")


def _check_query_encoder(index, encoder):
    contract = index.meta.get("key", {}).get("encoder_contract")
    if contract and (
        encoder is None
        or (
            getattr(encoder, "encoder_contract", None) != contract
            and getattr(encoder, "source_identity", None) != contract["source_identity"]
        )
    ):
        raise ValueError("learned index requires its matching local query encoder")


def _embedding_key(
    catalog_key: dict,
    *,
    template: str,
    encoder,
    batch_size: int,
    shard_size: int,
    product_ids: list[str],
    expected_encoder: dict | None = None,
) -> dict:
    result = {
        "version": SCHEMA_VERSION,
        "encoder_id": ENCODER_ID,
        "encoder_revision": ENCODER_REVISION,
        "dimension": DIMENSION,
        "query_prefix": QUERY_PREFIX,
        "template": template,
        "labels": True,
        "fields": list(text.TEMPLATES[template]),
        "max_length": 512,
        "normalization": "L2",
        "dtype": "float32",
        "batch_size": batch_size,
        "shard_size": shard_size,
        "device": getattr(encoder, "device", "injected"),
        "encoder_backend": f"{type(encoder).__module__}.{type(encoder).__qualname__}",
        "libraries": _versions(),
        "product_ids_sha256": _identity(product_ids),
        "rows": len(product_ids),
        **catalog_key,
    }
    if expected_encoder is not None:
        contract = _encoder_contract(expected_encoder)
        if getattr(encoder, "encoder_contract", None) != contract:
            raise ValueError("expected_encoder differs from the actual embedding encoder")
        result.update(
            encoder_id=contract["encoder_id"],
            encoder_revision=contract["encoder_revision"],
            encoder_contract=contract,
        )
    elif getattr(encoder, "encoder_contract", None) is not None:
        raise ValueError("learned embedding encoders require explicit expected_encoder")
    return result


def build_embeddings(
    *,
    directory: Path | None = None,
    products=None,
    catalog_sha256: str | None = None,
    encoder=None,
    template: str = TEMPLATE,
    shard_size: int = 2048,
    batch_size: int = 32,
    device: str = "cpu",
    threads: int = 2,
    offline_threads: int | None = None,
    length_buckets: bool = False,
    budget=None,
    expected_encoder: dict | None = None,
) -> bool:
    """Persist canonical full-catalog fp32 shards, atomically checkpointing each shard.

    Explicit products/catalog_sha256 support external catalog snapshots and synthetic tests.
    A different recipe refuses to mix old shards: choose a new directory to rebuild.
    """
    import numpy as np
    import polars as pl

    _offline_threads(offline_threads, threads)
    if template not in text.TEMPLATES or min(shard_size, batch_size) < 1:
        raise ValueError("known template and positive shard_size/batch_size are required")
    directory = root() if directory is None else Path(directory)
    encoder = encoder or BGEEncoder(
        device=device, threads=threads, batch_size=batch_size, offline_threads=offline_threads
    )
    if products is None:
        catalog_key = _catalog_identity()
        products = text.product_frame(columns=text.TEMPLATES[template])
    else:
        if not catalog_sha256:
            raise ValueError("an explicit catalog_sha256 is required with explicit products")
        catalog_key = {
            "catalog_sha256": catalog_sha256,
            "cleaning_sha256": text.cleaning_fingerprint(),
        }
    products = products.sort("product_id")
    ids = products["product_id"].to_list()
    if not ids or any(not isinstance(p, str) or not p for p in ids) or len(set(ids)) != len(ids):
        raise ValueError("catalog product ids must be nonempty, unique strings")
    key = _embedding_key(
        catalog_key,
        template=template,
        encoder=encoder,
        batch_size=batch_size,
        shard_size=shard_size,
        product_ids=ids,
        expected_encoder=expected_encoder,
    )
    if offline_threads is not None:
        key["offline_threads"] = offline_threads
    if length_buckets:
        key["batch_order"] = "length-descending-within-shard"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "embeddings.json"
    if path.exists():
        manifest = _read(path)
        if manifest["key"] != key:
            raise ValueError("embedding cache identity mismatch; use a new directory")
        _check_file(directory, manifest["product_ids"])
        for shard in manifest["shards"]:
            _check_file(directory, shard)
    else:
        ids_path = directory / "product_ids.parquet"
        part = ids_path.with_suffix(".parquet.part")
        pl.DataFrame({"product_id": ids}).write_parquet(part)
        part.replace(ids_path)
        manifest = {
            "key": key,
            "completed_rows": 0,
            "complete": False,
            "shards": [],
            "product_ids": {"file": ids_path.name, "sha256": _sha(ids_path)},
        }
        _json(path, manifest)
    if manifest["completed_rows"] == len(ids):
        return True
    if budget is not None and budget.expired():
        return False
    session = encoder.session() if isinstance(encoder, BGEEncoder) else nullcontext()
    with session:
        for start in range(manifest["completed_rows"], len(ids), shard_size):
            if budget is not None and budget.expired():
                return False
            stop = min(start + shard_size, len(ids))
            values = text.doc_texts(
                products.slice(start, stop - start), template, labels=True
            ).to_list()
            order = (
                np.argsort([-len(value) for value in values], kind="stable")
                if length_buckets
                else None
            )
            if order is not None:
                values = [values[i] for i in order]
            # Budgets are checked between small encoder batches, and only complete shards commit.
            batches = []
            for lo in range(0, len(values), batch_size):
                if lo and budget is not None and budget.expired():
                    return False
                result = _normalized(
                    encoder.encode(values[lo : lo + batch_size], queries=False), dimension=DIMENSION
                )
                if result.shape[0] != len(values[lo : lo + batch_size]):
                    raise ValueError("encoder returned the wrong number of rows")
                batches.append(result)
            target = directory / f"embeddings-{start:09d}-{stop:09d}.npy"
            part = target.with_name(target.name + ".part")
            matrix = np.concatenate(batches)
            if order is not None:
                matrix = matrix[np.argsort(order)]
            with part.open("wb") as stream:
                np.save(stream, matrix, allow_pickle=False)
            part.replace(target)
            manifest["shards"].append(
                {"file": target.name, "start": start, "stop": stop, "sha256": _sha(target)}
            )
            manifest["completed_rows"] = stop
            manifest["complete"] = stop == len(ids)
            _json(path, manifest)
    return True


def _validate_embedding_manifest(directory: Path, *, expected_encoder: dict | None = None) -> dict:
    import numpy as np
    import polars as pl

    manifest = _read(directory / "embeddings.json")
    if not manifest.get("complete"):
        raise ValueError("embedding shards are incomplete; resume hybrid build")
    key = manifest["key"]
    _check_encoder_key(key, expected_encoder)
    ids = pl.read_parquet(_check_file(directory, manifest["product_ids"]))["product_id"].to_list()
    if _identity(ids) != key["product_ids_sha256"] or len(ids) != key["rows"]:
        raise ValueError("product mapping identity mismatch")
    offset = 0
    for shard in manifest["shards"]:
        array = np.load(_check_file(directory, shard), mmap_mode="r", allow_pickle=False)
        if shard["start"] != offset or array.shape != (shard["stop"] - offset, DIMENSION):
            raise ValueError("embedding shard ranges/shapes disagree")
        offset = shard["stop"]
    if offset != key["rows"] or manifest["completed_rows"] != offset:
        raise ValueError("embedding row coverage is incomplete")
    return manifest


class DenseIndex:
    """CPU FAISS HNSW32 inner-product index over unit vectors, with an immutable id mapping."""

    def __init__(self, index, product_ids: Sequence[str], *, meta=None, threads: int = 2):
        import faiss
        import numpy as np

        faiss.omp_set_num_threads(_threads(threads))
        self.index, self.product_ids = index, np.asarray(product_ids, dtype=str)
        self.meta = meta or {}
        self.threads = threads
        self._text_encoder = None
        self.num_docs = len(self.product_ids)
        if self.num_docs != index.ntotal or len(set(self.product_ids.tolist())) != self.num_docs:
            raise ValueError("index and unique product mapping disagree")

    @classmethod
    def from_vectors(
        cls,
        product_ids: Sequence[str],
        vectors,
        *,
        threads: int = 2,
        ef_construction: int = 200,
        ef_search: int = 500,
    ):
        import faiss
        import numpy as np

        normalized = _normalized(vectors)
        if len(set(product_ids)) != len(product_ids):
            raise ValueError("product ids must be unique")
        if len(product_ids) != len(normalized):
            raise ValueError("one product id is required per vector")
        order = np.argsort(np.asarray(product_ids, dtype=str), kind="stable")
        faiss.omp_set_num_threads(_threads(threads))
        index = faiss.IndexHNSWFlat(normalized.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction, index.hnsw.efSearch = ef_construction, ef_search
        index.add(normalized[order])
        return cls(index, np.asarray(product_ids)[order], threads=threads)

    @classmethod
    def load(
        cls,
        directory: Path | None = None,
        *,
        threads: int = 2,
        validate_catalog: bool = True,
        expected_encoder: dict | None = None,
    ):
        import faiss
        import polars as pl

        directory = root() if directory is None else Path(directory)
        manifest = _read(directory / "manifest.json")
        key = manifest["key"]
        recipe_id = _identity({"key": key, "hnsw": manifest["hnsw"]})
        if manifest.get("recipe_id") != recipe_id or manifest.get("index_id") != _index_identity(
            recipe_id, manifest["index"]["sha256"]
        ):
            raise ValueError("index manifest identity mismatch")
        _check_encoder_key(key, expected_encoder)
        if key.get("template") not in text.TEMPLATES:
            raise ValueError("unknown catalog template in index identity")
        if validate_catalog:
            if any(key.get(k) != v for k, v in _catalog_identity().items()):
                raise ValueError("catalog cache identity mismatch")
            backend = (
                f"{BGEEncoder.__module__}.{BGEEncoder.__qualname__}"
                if expected_encoder is None
                else "esci_search.retriever_finetune.FinetunedBGEEncoder"
            )
            if key.get("encoder_backend") != backend:
                raise ValueError("index was built with an injected encoder")
        ids = pl.read_parquet(_check_file(directory, manifest["product_ids"]))[
            "product_id"
        ].to_list()
        if _identity(ids) != key["product_ids_sha256"]:
            raise ValueError("product mapping identity mismatch")
        index = faiss.read_index(str(_check_file(directory, manifest["index"])))
        if index.d != DIMENSION or index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("index dimension/metric disagrees with encoder")
        index.hnsw.efSearch = manifest["hnsw"]["ef_search"]
        return cls(index, ids, meta=manifest, threads=threads)

    def search(self, queries, k: int = K):
        import faiss
        import numpy as np

        if not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        vectors = _normalized(queries, dimension=self.index.d)
        count = min(k, self.num_docs)
        if not len(vectors) or not count:
            return np.empty((len(vectors), 0), dtype=str), np.empty((len(vectors), 0), np.float32)
        faiss.omp_set_num_threads(self.threads)
        # Raise search breadth to at least the requested candidate count.
        self.index.hnsw.efSearch = max(self.index.hnsw.efSearch, count)
        scores, positions = self.index.search(vectors, count)
        if (positions < 0).any():
            raise ValueError("ANN returned an incomplete neighborhood")
        ids = self.product_ids[positions]
        order = np.lexsort((ids, -scores), axis=1)
        return np.take_along_axis(ids, order, axis=1), np.take_along_axis(scores, order, axis=1)

    def search_text(self, query: str, k: int = K, *, encoder=None):
        _check_query_encoder(self, encoder)
        clean = text.clean_field(query)
        if not clean:
            return []
        if encoder is None:
            if self._text_encoder is None:
                self._text_encoder = BGEEncoder(threads=self.threads)
            encoder = self._text_encoder
        ids, scores = self.search(encoder.encode([clean], queries=True), k=k)
        return [(str(p), float(s)) for p, s in zip(ids[0], scores[0], strict=True)]


def parity_probe(index: DenseIndex, queries, *, k: int = 100) -> dict:
    """Measure ANN/exact top-k overlap and same-item score error on identical fp32 vectors.

    This measures approximation; it does not claim ANN/exact equality or semantic relevance.
    Exact ties at the cutoff are credited if their score equals the exact kth score (1e-6).
    """
    import faiss
    import numpy as np

    vectors = _normalized(queries, dimension=index.index.d)
    count = min(k, index.num_docs)
    if not len(vectors) or count < 1:
        raise ValueError("parity probe needs nonempty queries/index and positive k")
    exact = faiss.IndexFlatIP(index.index.d)
    # Chunk reconstruction bounds peak memory even for the full catalog.
    for start in range(0, index.num_docs, 8192):
        exact.add(index.index.reconstruct_n(start, min(8192, index.num_docs - start)))
    exact_scores, _ = exact.search(vectors, count)
    index.search(vectors, count)
    _, positions = index.index.search(vectors, count)
    errors, credits = [], []
    for i, rows in enumerate(positions):
        matched_vectors = index.index.reconstruct_batch(rows.astype(np.int64))
        same_item_scores = matched_vectors @ vectors[i]
        # ANN scores and reconstructed-dot scores are in ANN order, unlike sorted public output.
        ann_scores, _ = index.index.search(vectors[i : i + 1], count)
        errors.extend(np.abs(same_item_scores - ann_scores[0]).tolist())
        credits.append(float(np.mean(same_item_scores >= exact_scores[i, -1] - 1e-6)))
    return {
        "queries": len(vectors),
        "k": count,
        "recall_at_k": float(np.mean(credits)),
        "recall_per_query": credits,
        "max_score_error": float(max(errors, default=0)),
        "tie_credit_tolerance": 1e-6,
        "exact": "IndexFlatIP over identical fp32 vectors",
    }


def calibrate_ann(
    index: DenseIndex,
    queries,
    *,
    encoder=None,
    ef_values: Sequence[int] = (500, 750, 1000, 1500, 2000),
    k: int = K,
    target_recall: float = 0.95,
    output: Path | None = None,
) -> dict:
    """Dev-query HNSW/exact calibration, with ANN-only warm latency on the two-thread proxy.

    Select the smallest tested efSearch meeting mean tie-credited recall >= .95. The query
    strings/ids are recorded by digest; no judgments enter this procedure. Search latency
    excludes encoder, HTTP, queueing and cold load, and establishes no end-to-end SLA.
    """
    import time

    import numpy as np
    from threadpoolctl import threadpool_limits

    if (
        not 0 < target_recall <= 1
        or not ef_values
        or any(type(e) is not int or e < k for e in ef_values)
    ):
        raise ValueError("target recall must be in (0,1] and efSearch must be at least k")
    if not queries.height or queries["query_id"].n_unique() != queries.height:
        raise ValueError("calibration requires nonempty unique query ids")
    _check_query_encoder(index, encoder)
    encoder = encoder or BGEEncoder(threads=index.threads, local_files_only=True)
    vectors = encoder.encode(queries["query"].to_list(), queries=True)
    settings = []
    with threadpool_limits(limits=index.threads):
        for ef_search in sorted(set(ef_values)):
            index.index.hnsw.efSearch = ef_search
            probe = parity_probe(index, vectors, k=k)
            times = []
            for vector in vectors:
                start = time.perf_counter()
                index.search(vector.reshape(1, -1), k=k)
                times.append((time.perf_counter() - start) * 1000)
            settings.append(
                {
                    "ef_search": ef_search,
                    **probe,
                    "search_p50_ms": float(np.percentile(times, 50)),
                    "search_p95_ms": float(np.percentile(times, 95)),
                    "search_p99_ms": float(np.percentile(times, 99)),
                }
            )
    passing = [entry for entry in settings if entry["recall_at_k"] >= target_recall]
    chosen = passing[0] if passing else max(settings, key=lambda entry: entry["recall_at_k"])
    index.index.hnsw.efSearch = chosen["ef_search"]
    record = {
        "split": "dev query text only",
        "queries": queries.height,
        "k": min(k, index.num_docs),
        "query_sha256": _identity(queries.select("query_id", "query").sort("query_id").rows()),
        "index_id": index.meta.get("index_id"),
        "encoder_id": index.meta.get("key", {}).get("encoder_id", ENCODER_ID),
        "encoder_revision": index.meta.get("key", {}).get("encoder_revision", ENCODER_REVISION),
        "query_prefix": QUERY_PREFIX,
        "target_recall": target_recall,
        "recall_gate_passed": bool(passing),
        "selected_ef_search": chosen["ef_search"],
        "settings": settings,
        "threads": index.threads,
        "latency_scope": "warm in-process ANN search only; encoder, HTTP and queueing excluded",
        "machine": "shared DONG; two-thread proxy, affinity not enforced",
    }
    if output is not None:
        _json(Path(output), record)
    return record


def build_index(
    directory: Path | None = None,
    *,
    threads: int = 2,
    offline_threads: int | None = None,
    budget=None,
    ef_construction: int = 200,
    ef_search: int = 500,
    probe_queries: int = 64,
    expected_encoder: dict | None = None,
) -> bool:
    """Resume HNSW32 additions from a checksum-verified checkpoint; publish only when complete."""
    import faiss
    import numpy as np
    import polars as pl

    build_threads = _offline_threads(offline_threads, threads)
    if min(ef_construction, ef_search, probe_queries) < 1:
        raise ValueError("HNSW breadth and probe_queries must be positive")
    directory = root() if directory is None else Path(directory)
    embeddings = _validate_embedding_manifest(directory, expected_encoder=expected_encoder)
    key = embeddings["key"]
    hnsw = {
        "m": 32,
        "ef_construction": ef_construction,
        "ef_search": ef_search,
        "metric": "inner_product",
        "faiss_version": faiss.__version__,
        "build_threads": build_threads,
    }
    identity = _identity({"key": key, "hnsw": hnsw})
    final = directory / "manifest.json"
    if final.exists():
        saved = _read(final)
        if saved.get("recipe_id") != identity:
            raise ValueError("index cache identity mismatch; use a new directory")
        if saved.get("index_id") != _index_identity(identity, saved["index"]["sha256"]):
            raise ValueError("index content identity mismatch")
        _check_file(directory, saved["index"])
        return True
    checkpoint = directory / "index-progress.json"
    faiss.omp_set_num_threads(build_threads)
    if checkpoint.exists():
        progress = _read(checkpoint)
        if progress["index_id"] != identity:
            raise ValueError("HNSW checkpoint identity mismatch")
        index = faiss.read_index(str(_check_file(directory, progress["index"])))
        if index.ntotal != progress["rows"]:
            raise ValueError("HNSW checkpoint row count mismatch")
    else:
        index = faiss.IndexHNSWFlat(DIMENSION, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = ef_construction
        progress = {"index_id": identity, "rows": 0}

    def save_checkpoint():
        nonlocal progress
        if progress["rows"] == index.ntotal:
            return
        target = directory / f"hnsw-checkpoint-{index.ntotal:09d}.faiss"
        part = target.with_name(target.name + ".part")
        faiss.write_index(index, str(part))
        part.replace(target)
        old = progress.get("index", {}).get("file")
        progress = {
            "index_id": identity,
            "rows": index.ntotal,
            "index": {"file": target.name, "sha256": _sha(target)},
        }
        _json(checkpoint, progress)
        if old and old != target.name:
            (directory / old).unlink(missing_ok=True)

    for shard in embeddings["shards"]:
        if shard["stop"] <= index.ntotal:
            continue
        if budget is not None and budget.expired():
            save_checkpoint()
            return False
        if shard["start"] != index.ntotal:
            raise ValueError("HNSW checkpoint does not align with embedding shards")
        array = np.load(directory / shard["file"], mmap_mode="r", allow_pickle=False)
        index.add(array)
        # Avoid quadratic full-index disk writes for thousands of small embedding shards.
        # Versioned checkpoints leave the last journal valid if the process dies mid-write.
        if index.ntotal - progress["rows"] >= 32_768:
            save_checkpoint()
    if budget is not None and budget.expired():
        save_checkpoint()
        return False
    ids = pl.read_parquet(directory / embeddings["product_ids"]["file"])["product_id"].to_list()
    index.hnsw.efSearch = ef_search
    wrapper = DenseIndex(index, ids, threads=threads)
    rng = np.random.default_rng(0)
    rows = rng.choice(index.ntotal, min(probe_queries, index.ntotal), replace=False)
    parity = parity_probe(
        wrapper, index.reconstruct_batch(rows.astype(np.int64)), k=min(100, index.ntotal)
    )
    index.hnsw.efSearch = ef_search
    target = directory / "index.faiss"
    part = target.with_name(target.name + ".part")
    faiss.write_index(index, str(part))
    part.replace(target)
    index_sha256 = _sha(target)
    _json(
        final,
        {
            "key": key,
            "recipe_id": identity,
            "index_id": _index_identity(identity, index_sha256),
            "hnsw": hnsw,
            "parity": parity,
            "product_ids": embeddings["product_ids"],
            "index": {"file": target.name, "sha256": index_sha256},
        },
    )
    if progress.get("index"):
        (directory / progress["index"]["file"]).unlink(missing_ok=True)
    checkpoint.unlink(missing_ok=True)
    return True


class HybridRetriever:
    """Reusable serving path: catalog lexical+dense candidates, RRF and optional content dedup."""

    def __init__(
        self,
        lexical,
        dense: DenseIndex,
        *,
        encoder=None,
        weights=(1.0, 1.0),
        rrf_k: float = 60,
        candidate_k: int = K,
        clusters: Mapping | None = None,
    ):
        # Validate fusion settings before the first expensive query.
        weighted_rrf([[], []], weights=weights, rrf_k=rrf_k, k=candidate_k)
        self.lexical, self.dense = lexical, dense
        _check_query_encoder(dense, encoder)
        self.encoder = encoder or BGEEncoder(threads=dense.threads)
        self.weights, self.rrf_k, self.candidate_k = tuple(weights), rrf_k, candidate_k
        self.clusters = clusters

    @classmethod
    def load(
        cls,
        directory: Path | None = None,
        *,
        lexical_directory: Path | None = None,
        threads: int = 2,
        deduplicate: bool = False,
        expected_encoder: dict | None = None,
        **kwargs,
    ):
        from esci_search import retrieval_lexical as lex

        if lexical_directory is None:
            lexical_directory = lex.index_dir(*lex.selected_config())
        lexical = lex.LexicalIndex.load(lexical_directory, mmap=True)
        ann = DenseIndex.load(directory, threads=threads, expected_encoder=expected_encoder)
        clusters = None
        if deduplicate:
            clusters = dict(lex.load_clusters().iter_rows())
        return cls(lexical, ann, clusters=clusters, **kwargs)

    def search(self, query: str, k: int = K):
        clean = text.clean_field(query)
        if not clean:
            return []
        if k < 1 or k > self.candidate_k:
            raise ValueError("k must be positive and no larger than candidate_k")
        positions, scores, _ = self.lexical.search_ids(
            self.lexical.token_ids(text.tokenize(clean)), self.candidate_k
        )
        lexical = [
            (self.lexical.product_ids[int(p)], float(s))
            for p, s in zip(positions, scores, strict=True)
        ]
        dense = self.dense.search_text(clean, self.candidate_k, encoder=self.encoder)
        return weighted_rrf(
            [lexical, dense], weights=self.weights, rrf_k=self.rrf_k, k=k, clusters=self.clusters
        )


def _run_frame(rows):
    import polars as pl

    return pl.DataFrame(
        rows,
        schema={
            "query_id": pl.Int64,
            "product_id": pl.String,
            "score": pl.Float64,
            "rank": pl.Int32,
        },
        orient="row",
    )


def fuse_frames(
    frames: Sequence,
    weights=None,
    *,
    rrf_k: float = 60,
    k: int = K,
    clusters: Mapping | None = None,
):
    """Fuse saved Protocol B ranks without re-encoding queries or consulting judgments."""
    import polars as pl

    weighted_rrf([[] for _ in frames], weights=weights, rrf_k=rrf_k, k=k)
    rankings = []
    query_ids = set()
    for frame in frames:
        if {"query_id", "product_id", "score", "rank"} - set(frame.columns):
            raise ValueError("fusion requires Protocol B query/product/score/rank columns")
        if frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
            raise ValueError("fusion runs contain nulls")
        if frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item():
            raise ValueError("fusion run contains duplicate products")
        shape = frame.group_by("query_id").agg(
            pl.len().alias("n"),
            pl.col("rank").n_unique().alias("distinct"),
            pl.col("rank").min().alias("lo"),
            pl.col("rank").max().alias("hi"),
        )
        if shape.filter(
            (pl.col("lo") != 1)
            | (pl.col("hi") != pl.col("n"))
            | (pl.col("distinct") != pl.col("n"))
        ).height:
            raise ValueError("fusion ranks must be exactly 1..n within each query")
        grouped = {}
        for key, part in (
            frame.sort("query_id", "rank").partition_by("query_id", as_dict=True).items()
        ):
            qid = int(key[0])
            grouped[qid] = list(part.select("product_id", "score").iter_rows())
            query_ids.add(qid)
        rankings.append(grouped)
    rows = []
    for query_id in sorted(query_ids):
        fused = weighted_rrf(
            [ranking.get(query_id, []) for ranking in rankings],
            weights=weights,
            rrf_k=rrf_k,
            k=k,
            clusters=clusters,
        )
        rows.extend(
            (query_id, product_id, score, rank) for rank, (product_id, score) in enumerate(fused, 1)
        )
    return _run_frame(rows)


def _verified_run(split: str, system: str):
    from esci_search import runs

    path = runs.run_path("B", split, system)
    metadata = _read(path.with_suffix(".json"))
    if _sha(path) != metadata["sha256"]:
        raise ValueError(f"run checksum mismatch: {path}")
    return runs.read_run("B", split, system), metadata


def tune_fusion(*, output: Path | None = None, B: int = 10_000, budget=None) -> dict:
    """The prospectively declared ten-config dev grid; descriptive selection, no test read.

    Ratios .25,.5,1,2,4 times catalog dedup off/on, RRF60. Select highest clustered
    DCG@10 lower, then clustered Exact pool recall@200, then earlier enumeration order.
    Every trial and the selected dev run is persisted through runs.write_run.
    """
    from esci_search import evaluator, reporting, runs
    from esci_search import retrieval_lexical as lex

    if B < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    output = config.results_dir() / "hybrid_full_dev.json" if output is None else Path(output)
    lexical_run, lexical_meta = _verified_run("dev", lex.SYSTEM)
    semantic_run, semantic_meta = _verified_run("dev", SYSTEM_DENSE)
    cluster_path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    clusters = lex.load_clusters()
    cluster_map = dict(clusters.iter_rows())
    qrels = runs.labels("dev")
    source = {
        "lexical_sha256": lexical_meta["sha256"],
        "dense_sha256": semantic_meta["sha256"],
        "clusters_sha256": _sha(cluster_path),
        "code_sha256": _sha(Path(__file__)),
        "rrf_k": 60,
        "k": K,
        "ratios": [0.25, 0.5, 1.0, 2.0, 4.0],
        "B": B,
        "qrels_sha256": _identity(qrels.sort("query_id", "product_id").rows()),
        "dense_ef_search": semantic_meta.get("config", {}).get("dense_ef_search", 500),
        "dense_index_id": semantic_meta.get("config", {}).get("dense_index_id"),
    }
    grid = [(dedup, ratio) for dedup in (False, True) for ratio in source["ratios"]]
    progress = output.with_name(output.stem + "-progress.json")
    record = _read(progress) if progress.exists() else {}
    if record.get("source") != source:
        record = {
            "source": source,
            "entries": [],
            "done": False,
            "trial_count": len(grid),
            "split": "dev",
            "gain_table": "linear_corrected",
            "selection_rule": "max clustered DCG@10_lower, then pool_recall_e@200, then earlier grid",
            "inference": "descriptive selection-affected dev comparisons; no held-out claim",
        }

    def evaluate(frame, grouping):
        return evaluator.evaluate_retrieval(
            frame,
            qrels,
            gains=evaluator.GAINS["linear_corrected"],
            k_list=(100, 200, 500),
            clusters=grouping,
            dcg_k=10,
        )

    for number, (deduplicate, ratio) in enumerate(grid):
        if number < len(record["entries"]):
            _, metadata = _verified_run("dev", record["entries"][number]["system"])
            if metadata["sha256"] != record["entries"][number]["sha256"]:
                raise ValueError("fusion trial changed since its metrics were recorded")
            continue
        if budget is not None and budget.expired():
            return record
        system = f"B-hybrid-rrf-w{ratio:g}-" + ("dedup" if deduplicate else "keep")
        frame = fuse_frames(
            [lexical_run, semantic_run],
            weights=(1.0, ratio),
            k=K,
            clusters=cluster_map if deduplicate else None,
        )
        trial = {
            "system": system,
            "weights": [1.0, ratio],
            "rrf_k": 60,
            "candidate_k": K,
            "k": K,
            "fuse_k": 200,
            "deduplicate": deduplicate,
            "template": TEMPLATE,
            "ef_search": source["dense_ef_search"],
        }
        runs.write_run(
            frame,
            protocol="B",
            split="dev",
            system=system,
            meta={
                "rung": "B-1c",
                "seed": 0,
                "dev_configs": len(grid),
                "description": "exploratory dev RRF grid; catalog-content dedup only, no judged-ID preference",
                "config": {**trial, "source": source},
            },
        )
        trial["sha256"] = _read(runs.run_path("B", "dev", system).with_suffix(".json"))["sha256"]
        trial["plain"] = evaluator.aggregate(evaluate(frame, None))
        trial["clustered"] = evaluator.aggregate(evaluate(frame, clusters))
        record["entries"].append(trial)
        _json(progress, record)
    selected = max(
        record["entries"],
        key=lambda row: (row["clustered"]["dcg@10_lower"], row["clustered"]["pool_recall_e@200"]),
    )
    chosen, _ = _verified_run("dev", selected["system"])
    record["selected"] = selected
    query_ids = evaluate(chosen, None)["query_id"]
    query_frame = (
        lex.query_table("dev")
        .join(query_ids.to_frame(), on="query_id", how="inner")
        .sort("query_id")
    )
    if query_frame["query_id"].to_list() != query_ids.to_list():
        raise ValueError("normalized-query bootstrap clusters are not aligned with dev metrics")
    query_clusters = query_frame["query_norm"].to_numpy()
    comparisons = {}
    record["baselines"] = {}
    for name, grouping in [("plain", None), ("clustered", clusters)]:
        selected_metrics = evaluate(chosen, grouping)
        baseline_metrics = evaluate(lexical_run, grouping)
        record["baselines"][name] = {
            "bm25": evaluator.aggregate(baseline_metrics),
            "dense": evaluator.aggregate(evaluate(semantic_run, grouping)),
        }
        comparisons[name] = {
            metric: reporting.paired(
                selected_metrics[metric].to_numpy(),
                baseline_metrics[metric].to_numpy(),
                query_clusters,
                B=B,
                seed=0,
            )
            for metric in ("dcg@10_lower", "dcg@10_upper", "pool_recall_e@200", "pool_recall_e@500")
        }
    record["vs_bm25"] = comparisons
    record["both_bounds_improve"] = all(
        comparisons["clustered"][metric]["diff"] > 0 for metric in ("dcg@10_lower", "dcg@10_upper")
    )
    record["done"] = True
    runs.write_run(
        chosen,
        protocol="B",
        split="dev",
        system=SYSTEM_HYBRID,
        meta={
            "rung": "B-1c",
            "seed": 0,
            "dev_configs": len(grid),
            "description": "dev-selected weighted RRF; possible BGE test contamination; no test labels read",
            "config": {**selected, "source": source, "selection_split": "dev"},
        },
    )
    _json(progress, record)
    _json(output, record)
    return record


def fuse_selected_runs(
    splits: Sequence[str], selection: dict, *, budget=None, query_block: int = 128
) -> bool:
    """Apply frozen fusion in bounded query blocks, with checksummed resumable shards.

    Only one small candidate block becomes Python tuples at a time. The final compact run
    frame is materialized for the central writer; no judgments are read by this operation.
    """
    import polars as pl

    from esci_search import retrieval_lexical as lex
    from esci_search import runs

    if not selection.get("done") or selection.get("split") != "dev" or query_block < 1:
        raise ValueError("fusion selection must be a completed dev record")
    selected = selection["selected"]
    if (
        _sha(config.artifacts_dir() / "catalog" / "dup_clusters.parquet")
        != selection["source"]["clusters_sha256"]
    ):
        raise ValueError("catalog duplicate clusters changed since dev fusion selection")
    grouping = dict(lex.load_clusters().iter_rows()) if selected["deduplicate"] else None
    for split in splits:
        if split not in runs.SPLITS:
            raise ValueError("unknown split")
        if budget is not None and budget.expired():
            return False
        paths = [runs.run_path("B", split, system) for system in (lex.SYSTEM, SYSTEM_DENSE)]
        metas = [_read(path.with_suffix(".json")) for path in paths]
        for path, meta in zip(paths, metas, strict=True):
            if _sha(path) != meta["sha256"]:
                raise ValueError(f"run checksum mismatch: {path}")
        lexical_meta, semantic_meta = metas
        if semantic_meta.get("config", {}).get("dense_ef_search", 500) != selected["ef_search"]:
            raise ValueError("dense search breadth differs from the dev-selected configuration")
        if (
            selection["source"].get("dense_index_id") is not None
            and semantic_meta.get("config", {}).get("dense_index_id")
            != selection["source"]["dense_index_id"]
        ):
            raise ValueError("dense index differs from the dev-selected configuration")
        recipe = {
            "selected": selected,
            "lexical_sha256": lexical_meta["sha256"],
            "dense_sha256": semantic_meta["sha256"],
            "query_block": query_block,
            "clusters_sha256": selection["source"]["clusters_sha256"],
        }
        recipe_id = _identity(recipe)
        target = runs.run_path("B", split, SYSTEM_HYBRID)
        if target.exists() and target.with_suffix(".json").exists():
            prior = _read(target.with_suffix(".json"))
            if prior.get("config", {}).get("fusion_recipe_id") == recipe_id:
                if _sha(target) != prior["sha256"]:
                    raise ValueError(f"run checksum mismatch: {target}")
                continue
        shards = root() / "fusion" / split / recipe_id
        shards.mkdir(parents=True, exist_ok=True)
        _json(shards / "key.json", recipe)
        query_ids = (
            pl.concat([pl.scan_parquet(path).select("query_id") for path in paths])
            .unique()
            .sort("query_id")
            .collect()["query_id"]
            .to_list()
        )
        parts = []
        for lo in range(0, len(query_ids), query_block):
            part = shards / f"block-{lo:07d}.parquet"
            part_meta = part.with_suffix(".json")
            if part_meta.exists():
                _check_file(shards, _read(part_meta))
                parts.append(part)
                continue
            if budget is not None and budget.expired():
                return False
            block_ids = query_ids[lo : lo + query_block]
            condition = (pl.col("query_id") >= block_ids[0]) & (pl.col("query_id") <= block_ids[-1])
            inputs = [pl.scan_parquet(path).filter(condition).collect() for path in paths]
            block = fuse_frames(
                inputs,
                weights=selected["weights"],
                rrf_k=selected["rrf_k"],
                k=selected["k"],
                clusters=grouping,
            )
            temporary = part.with_name(part.name + ".part")
            block.write_parquet(temporary)
            temporary.replace(part)
            _json(
                part_meta,
                {
                    "file": part.name,
                    "sha256": _sha(part),
                    "queries": len(block_ids),
                    "rows": block.height,
                },
            )
            parts.append(part)
            if (lo // query_block + 1) % 8 == 0:
                print(
                    f"[hybrid] {split}: fused {min(lo + query_block, len(query_ids))}/{len(query_ids)} queries",
                    flush=True,
                )
        frame = pl.concat([pl.read_parquet(part) for part in parts]) if parts else _run_frame([])
        runs.write_run(
            frame,
            protocol="B",
            split=split,
            system=SYSTEM_HYBRID,
            meta={
                "rung": "B-1c",
                "seed": 0,
                "dev_configs": selection["trial_count"],
                "description": "frozen dev-selected RRF applied without judgments",
                "config": {
                    **selected,
                    "selection_split": "dev",
                    "lexical_sha256": lexical_meta["sha256"],
                    "dense_sha256": semantic_meta["sha256"],
                    "clusters_sha256": selection["source"]["clusters_sha256"],
                    "fusion_recipe_id": recipe_id,
                    "query_block": query_block,
                },
            },
        )
    return True


def write_runs(
    splits: Sequence[str],
    *,
    retriever=None,
    directory: Path | None = None,
    threads: int = 2,
    weights=(1.0, 1.0),
    rrf_k: float = 60,
    candidate_k: int = K,
    ef_search: int | None = None,
    k: int = K,
    deduplicate: bool = False,
    mode: str = "hybrid",
    budget=None,
    query_block: int = 32,
    queries_by_split: Mapping | None = None,
) -> bool:
    """Resumable B-dense or B-hybrid-rrf catalog runs. Only query text enters retrieval.

    Query blocks have checksums and a complete recipe key. Final files always go through
    runs.write_run. Existing matching final runs are verified, then skipped on repeated calls.
    """
    import polars as pl

    from esci_search import retrieval_lexical as lex
    from esci_search import runs

    if mode not in ("hybrid", "dense") or query_block < 1 or k < 1 or candidate_k < k:
        raise ValueError("valid mode, positive block/k, and candidate_k >= k are required")
    if not splits or any(s not in runs.SPLITS for s in splits):
        raise ValueError("splits must be train, dev or test")
    retriever = retriever or HybridRetriever.load(
        directory,
        threads=threads,
        weights=weights,
        rrf_k=rrf_k,
        candidate_k=candidate_k,
        deduplicate=deduplicate,
    )
    if ef_search is not None:
        if type(ef_search) is not int or ef_search < max(k, candidate_k):
            raise ValueError("ef_search must be an integer at least candidate_k")
        retriever.dense.index.hnsw.efSearch = ef_search
    system = SYSTEM_HYBRID if mode == "hybrid" else SYSTEM_DENSE
    cluster_id = _identity(sorted(retriever.clusters.items())) if retriever.clusters else None
    for split in splits:
        queries = (
            queries_by_split[split] if queries_by_split is not None else lex.query_table(split)
        )
        queries = queries.select("query_id", "query").sort("query_id")
        if (
            queries["query_id"].n_unique() != queries.height
            or queries.null_count().sum_horizontal().item()
        ):
            raise ValueError("query ids must be unique and queries nonnull")
        recipe = {
            "dense_index_id": retriever.dense.meta.get("index_id"),
            "dense_ef_search": int(retriever.dense.index.hnsw.efSearch)
            if hasattr(retriever.dense, "index")
            else None,
            "lexical_index_id": retriever.lexical.meta.get("index_id"),
            "weights": list(retriever.weights),
            "rrf_k": retriever.rrf_k,
            "candidate_k": retriever.candidate_k,
            "k": k,
            "mode": mode,
            "duplicate_clusters_sha256": cluster_id,
            "query_sha256": _identity(queries.rows()),
            "query_block": query_block,
            "code_sha256": _sha(Path(__file__)),
        }
        recipe_id = _identity(recipe)
        target = runs.run_path("B", split, system)
        sidecar = target.with_suffix(".json")
        if sidecar.exists() and target.exists():
            prior = _read(sidecar)
            if prior.get("config", {}).get("recipe_id") == recipe_id:
                if _sha(target) != prior["sha256"]:
                    raise ValueError(f"run checksum mismatch: {target}")
                continue
        shards = (
            (root() if directory is None else Path(directory))
            / "retrieval"
            / mode
            / split
            / recipe_id
        )
        shards.mkdir(parents=True, exist_ok=True)
        _json(shards / "key.json", recipe)
        records = []
        for start in range(0, queries.height, query_block):
            path = shards / f"queries-{start:07d}.parquet"
            record_path = path.with_suffix(".json")
            if record_path.exists():
                record = _read(record_path)
                _check_file(shards, record)
                records.append(record)
                continue
            if budget is not None and budget.expired():
                return False
            rows = []
            block = queries.slice(start, query_block)
            for query_id, query in block.iter_rows():
                if budget is not None and budget.expired():
                    return False
                ranked = (
                    retriever.search(query, k=k)
                    if mode == "hybrid"
                    else retriever.dense.search_text(query, k=k, encoder=retriever.encoder)
                )
                rows.extend(
                    (query_id, product_id, score, rank)
                    for rank, (product_id, score) in enumerate(ranked, 1)
                )
            part = path.with_name(path.name + ".part")
            _run_frame(rows).write_parquet(part)
            part.replace(path)
            record = {
                "file": path.name,
                "sha256": _sha(path),
                "queries": block.height,
                "rows": len(rows),
            }
            _json(record_path, record)
            records.append(record)
        frame = (
            pl.concat([pl.read_parquet(shards / record["file"]) for record in records])
            if records
            else _run_frame([])
        )
        runs.write_run(
            frame,
            protocol="B",
            split=split,
            system=system,
            meta={
                "rung": "B-1b" if mode == "dense" else "B-1c",
                "seed": 0,
                "description": (
                    "Full-catalog cosine HNSW32 retrieval"
                    if mode == "dense"
                    else "Full-catalog BM25 + dense weighted reciprocal-rank fusion"
                )
                + "; BGE possibly test-contaminated; no test judgments read.",
                "model_ids": [f"{ENCODER_ID}@{ENCODER_REVISION}"],
                "config": {
                    **recipe,
                    "recipe_id": recipe_id,
                    "query_count": queries.height,
                    "queries_without_rows": queries.height - frame["query_id"].n_unique(),
                },
            },
        )
    return True


def dev_report(
    *, systems: Sequence[str] = (SYSTEM_DENSE, SYSTEM_HYBRID), output: Path | None = None
) -> dict:
    """Dev-only pooled-judgment recall/DCG bounds, using the project's corrected evaluator."""
    from esci_search import retrieval_lexical as lex
    from esci_search import runs

    qrels = runs.labels("dev")
    cluster_path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
    clusters = lex.load_clusters() if cluster_path.exists() else None
    report = {
        "split": "dev",
        "gain_table": "linear_corrected",
        "n_queries": qrels["query_id"].n_unique(),
        "catalog_relevance": "incompletely judged; unjudged are unknown, not irrelevant",
        "systems": {},
    }
    for system in systems:
        frame = runs.read_run("B", "dev", system)
        modes = {}
        for name, grouping in [("plain", None), ("clustered", clusters)]:
            if name == "clustered" and clusters is None:
                continue
            per_query = lex.evaluate_dev(frame, qrels, grouping)
            modes[name] = {
                "n_queries": per_query.height,
                "mean": {
                    column: float(per_query[column].drop_nulls().mean())
                    for column in per_query.columns
                    if column != "query_id"
                    and per_query[column].dtype.is_numeric()
                    and per_query[column].drop_nulls().len()
                },
            }
        report["systems"][system] = modes
    path = config.results_dir() / "hybrid_dev.json" if output is None else Path(output)
    _json(path, report)
    return report
