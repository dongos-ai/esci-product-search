"""Train-A contrastive retriever experiments with explicit false-negative guards.

Agent-written (2026-10-30). The zero-shot retriever, graph and runs remain immutable.
Mined unjudged products are contrastive assumptions, never human-I labels. Known E/S
clusters are excluded from explicit negatives and from other rows' in-batch negatives.
"""

from __future__ import annotations

import json
import math
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from esci_search import config, jobs, runs, text
from esci_search.retrieval_dense import QUERY_PREFIX, BGEEncoder, _identity, _json, _sha

ARMS = ("in-batch", "labeled-i", "mined")
MAX_NEGATIVES = 2
RELATIVE_MARGIN = 0.05


def _source_fingerprint(objects):
    import inspect

    return _identity([inspect.getsource(obj) for obj in objects])


def make_examples(
    judgments,
    rankings,
    clusters,
    *,
    arm: str,
    relative_margin=RELATIVE_MARGIN,
    forbidden_by_query=None,
):
    """Select the same E positives in each arm; only normalized-query fold0 is eligible.

    The I arm adds at most two human-I products. The mined arm selects the hardest
    eligible union of human-I and rank101..500 products. Only mined products use the
    signed relative-margin threshold pos - abs(pos)*margin. All E/S clusters are forbidden.
    """
    if arm not in ARMS or not 0 <= relative_margin < 1:
        raise ValueError("unsupported negative arm or relative margin")
    required = {"query_id", "query", "query_norm", "product_id", "esci_label", "similarity", "role"}
    if required - set(judgments.columns):
        raise ValueError("training judgments are missing required fields")
    if any(role != "train" for role in judgments["role"].unique()):
        raise ValueError("retriever mining accepts train labels only")
    by_query, norms, rank_by_query = {}, {}, {}
    cluster = lambda pid: clusters.get(pid, pid)
    for row in judgments.iter_rows(named=True):
        if row["esci_label"] not in {"E", "S", "C", "I"}:
            raise ValueError("unknown ESCI label")
        if not math.isfinite(row["similarity"]):
            raise ValueError("non-finite positive/negative similarity")
        norm = row["query_norm"]
        if runs.fold_of(norm) != 0:
            continue
        if row["query_id"] in norms and norms[row["query_id"]] != norm:
            raise ValueError("query identifier has inconsistent normalized text")
        norms[row["query_id"]] = norm
        by_query.setdefault(norm, []).append(row)
    for row in rankings.iter_rows(named=True):
        if row["query_id"] not in norms:
            continue
        if not math.isfinite(row["similarity"]):
            raise ValueError("non-finite mined similarity")
        rank_by_query.setdefault(norms[row["query_id"]], []).append(row)
    examples = []
    for norm in sorted(by_query):
        rows = by_query[norm]
        forbidden = {cluster(r["product_id"]) for r in rows if r["esci_label"] in {"E", "S"}}
        forbidden.update((forbidden_by_query or {}).get(norm, ()))
        labels = {}
        for row in rows:
            labels.setdefault(row["product_id"], set()).add(row["esci_label"])
        positives = sorted(
            (r for r in rows if r["esci_label"] == "E"),
            key=lambda r: (r["query_id"], r["product_id"]),
        )
        for positive in positives:
            available = {}
            if arm != "in-batch":
                for row in rows:
                    pid = row["product_id"]
                    if row["esci_label"] == "I" and cluster(pid) not in forbidden:
                        available[pid] = (float(row["similarity"]), "human-I")
            if arm == "mined":
                threshold = positive["similarity"] - abs(positive["similarity"]) * relative_margin
                for row in rank_by_query.get(norm, []):
                    pid = row["product_id"]
                    if (
                        101 <= row["rank"] <= 500
                        and row["similarity"] <= threshold
                        and cluster(pid) not in forbidden
                        and pid not in available
                    ):
                        known = labels.get(pid, set())
                        origin = (
                            "human-I"
                            if known == {"I"}
                            else (
                                "mined-human-C; contrastive assumption"
                                if "C" in known
                                else "mined-unjudged; contrastive assumption"
                            )
                        )
                        available[pid] = (float(row["similarity"]), origin)
            selected, selected_clusters = [], set()
            for pid in sorted(available, key=lambda p: (-available[p][0], p)):
                if cluster(pid) in selected_clusters:
                    continue
                selected.append(pid)
                selected_clusters.add(cluster(pid))
                if len(selected) == MAX_NEGATIVES:
                    break
            examples.append(
                {
                    "query_id": positive["query_id"],
                    "query": positive["query"],
                    "query_norm": norm,
                    "positive_id": positive["product_id"],
                    "positive_similarity": float(positive["similarity"]),
                    "negative_ids": selected,
                    "negative_origins": [available[p][1] for p in selected],
                    "negative_similarities": [available[p][0] for p in selected],
                    "forbidden_clusters": sorted(forbidden),
                }
            )
    return examples


def safety_batches(rows, *, batch_size: int, seed: int, epoch: int = 0):
    """NO_DUPLICATES plus query-specific known E/S cluster exclusion in both directions.

    Every row appears exactly once. Conflicting rows wait in a deterministic queue and
    eventually form smaller batches; examples are never dropped or silently repeated.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("positive integer batch size required")
    pending = deque(np.random.default_rng(seed + epoch).permutation(len(rows)).tolist())
    while pending:
        batch, texts, documents, forbidden, queries = [], set(), set(), set(), set()
        attempts = len(pending)
        while pending and attempts and len(batch) < batch_size:
            index = pending.popleft()
            attempts -= 1
            row = rows[index]
            if (
                row["query_norm"] in queries
                or not set(row["text_keys"]).isdisjoint(texts)
                or not set(row["doc_clusters"]).isdisjoint(forbidden)
                or not set(row["forbidden_clusters"]).isdisjoint(documents)
            ):
                pending.append(index)
                continue
            batch.append(index)
            queries.add(row["query_norm"])
            texts.update(row["text_keys"])
            documents.update(row["doc_clusters"])
            forbidden.update(row["forbidden_clusters"])
        if not batch:
            raise ValueError("could not construct a safe contrastive batch")
        yield batch


class CatalogVectors:
    """Gather only requested fp32 embedding rows; never load a FAISS graph or copy the catalog."""

    def __init__(self, product_ids, shards, directory):
        self.ids = np.asarray(product_ids, dtype=str)
        if len(self.ids) and np.any(self.ids[1:] <= self.ids[:-1]):
            raise ValueError("catalog vector IDs must be unique and sorted")
        self.directory = Path(directory)
        self.shards = list(shards)
        offset = 0
        for shard in self.shards:
            if shard["start"] != offset or shard["stop"] <= offset:
                raise ValueError("catalog vector shard coverage is invalid")
            offset = shard["stop"]
        if offset != len(self.ids):
            raise ValueError("catalog vector shard coverage differs from product IDs")

    def take(self, product_ids):
        requested = np.asarray(product_ids, dtype=str)
        positions = np.searchsorted(self.ids, requested)
        if np.any(positions >= len(self.ids)) or np.any(self.ids[positions] != requested):
            raise ValueError("unknown product in catalog vector lookup")
        result = np.empty((len(requested), 384), dtype=np.float32)
        for shard in self.shards:
            selected = (positions >= shard["start"]) & (positions < shard["stop"])
            if not selected.any():
                continue
            array = np.load(self.directory / shard["file"], mmap_mode="r", allow_pickle=False)
            if array.dtype != np.float32 or array.shape != (shard["stop"] - shard["start"], 384):
                raise ValueError("catalog vector shard dtype or dimension mismatch")
            result[selected] = array[positions[selected] - shard["start"]]
            del array
        return result


def root():
    return config.artifacts_dir() / "retriever-finetuned" / "train-a-v3-token-safe"


def training_clusters(catalog, clusters, *, tokenizer=None):
    """Union catalog duplicates and identical max512 token IDs without reading labels.

    Render and hash 8192 documents at a time. A tokenizer-free string path exists for synthetic
    fixtures only; the real preparation always supplies the verified pinned tokenizer.
    """
    import hashlib

    parent, first = {}, {}

    def node(pid):
        return "catalog:" + clusters[pid] if pid in clusters else "product:" + pid

    def find(value):
        trail = []
        while value in parent and parent[value] != value:
            trail.append(value)
            value = parent[value]
        for previous in trail:
            parent[previous] = value
        return value

    for start in range(0, catalog.height, 8192):
        block = catalog.slice(start, 8192)
        values = [text.clean_field(v) for v in text.doc_texts(block, "tbc", labels=True)]
        if tokenizer is not None:
            tokens = tokenizer(
                values,
                add_special_tokens=True,
                padding=False,
                truncation=True,
                max_length=512,
                return_attention_mask=False,
                return_token_type_ids=False,
            )["input_ids"]
            digests = [
                hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).digest() for ids in tokens
            ]
        else:
            digests = [hashlib.sha256(value.encode()).digest() for value in values]
        for pid, value in zip(block["product_id"], digests, strict=True):
            digest = value
            current = node(pid)
            if digest in first:
                a, b = find(first[digest]), find(current)
                if a != b:
                    lower, upper = sorted((a, b))
                    parent[upper] = lower
                    parent.setdefault(lower, lower)
            else:
                first[digest] = current
    result = {}
    for pid in catalog["product_id"]:
        current = node(pid)
        if pid in clusters or current in parent:
            result[pid] = find(current)
    return result


def prepare_frames(
    directory,
    judgments,
    rankings,
    catalog,
    vectors,
    encoder,
    clusters,
    *,
    source,
    query_shard_size=100,
    budget=None,
    tokenizer=None,
):
    """Checkpoint training tuples after each small query block; caller verifies source artifacts.

    Only compact rank/label tables and the raw cleaned tbc fields remain resident. Documents
    are rendered for one query block, and no full text-pool concatenation is performed.
    """
    import polars as pl

    if type(query_shard_size) is not int or query_shard_size < 1:
        raise ValueError("positive query shard size required")
    clusters = training_clusters(catalog, clusters, tokenizer=tokenizer)
    if any(role != "train" for role in judgments["role"].unique()):
        raise ValueError("retriever preparation accepts train labels only")
    judgments = judgments.filter(
        pl.col("query_norm").map_elements(lambda q: runs.fold_of(q) == 0, return_dtype=pl.Boolean)
    ).sort("query_id", "product_id")
    queries = judgments.select("query_id", "query", "query_norm").unique().sort("query_id")
    if queries["query_id"].n_unique() != queries.height:
        raise ValueError("ambiguous training query identity")
    forbidden_by_query = {}
    for norm, pid in (
        judgments.filter(pl.col("esci_label").is_in(["E", "S"]))
        .select("query_norm", "product_id")
        .iter_rows()
    ):
        forbidden_by_query.setdefault(norm, set()).add(clusters.get(pid, pid))
    key = {
        "format": "esci-retriever-train-a-v1",
        "source": source,
        "query_ids": queries["query_id"].to_list(),
        "query_shard_size": query_shard_size,
        "query_prefix": QUERY_PREFIX,
        "template": "tbc",
        "labels": True,
        "relative_margin": RELATIVE_MARGIN,
        "rank_range_inclusive": [101, 500],
        "max_explicit_negatives": MAX_NEGATIVES,
        "arms": list(ARMS),
        "fold": 0,
        "fold_salt": runs.FOLD_SALT,
        "code_sha256": _source_fingerprint(
            [make_examples, prepare_frames, prepare, CatalogVectors, training_clusters]
        ),
        "duplicate_policy": "catalog components + actual max512 token IDs"
        if tokenizer is not None
        else "synthetic catalog components + cleaned tbc strings",
    }
    identity = _identity(key)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "progress.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {
            "identity": identity,
            "contract": key,
            "complete": False,
            "blocks": {},
        }
    )
    if state["identity"] != identity:
        raise ValueError("retriever preparation identity mismatch")
    for block in state["blocks"].values():
        for record in block.values():
            if _sha(directory / record["file"]) != record["sha256"]:
                raise ValueError("retriever training shard checksum mismatch")
    for start in range(0, queries.height, query_shard_size):
        if str(start) in state["blocks"]:
            continue
        if budget is not None and budget.expired():
            return {**state, "complete": False}
        block = queries.slice(start, query_shard_size)
        qids = block["query_id"].implode()
        labeled = judgments.filter(pl.col("query_id").is_in(qids))
        ranked = rankings.filter(pl.col("query_id").is_in(qids))
        query_vectors = encoder.encode(block["query"].to_list(), queries=True)
        query_position = {qid: n for n, qid in enumerate(block["query_id"])}
        document_vectors = vectors.take(labeled["product_id"].to_list())
        scores = np.einsum(
            "ij,ij->i",
            query_vectors[[query_position[qid] for qid in labeled["query_id"]]],
            document_vectors,
        )
        labeled = labeled.with_columns(pl.Series("similarity", scores, dtype=pl.Float64))
        examples = {
            arm: make_examples(
                labeled, ranked, clusters, arm=arm, forbidden_by_query=forbidden_by_query
            )
            for arm in ARMS
        }
        needed = {
            pid
            for rows in examples.values()
            for r in rows
            for pid in [r["positive_id"], *r["negative_ids"]]
        }
        products = catalog.filter(pl.col("product_id").is_in(sorted(needed)))
        documents = dict(
            zip(products["product_id"], text.doc_texts(products, "tbc", labels=True), strict=True)
        )
        if set(documents) != needed:
            raise ValueError("training product missing from cleaned catalog")
        records = {}
        for arm, rows in examples.items():
            for row in rows:
                row["anchor"] = QUERY_PREFIX + text.clean_field(row["query"])
                row["positive"] = documents[row["positive_id"]]
                row["negative_docs"] = [documents[p] for p in row["negative_ids"]]
                row["doc_clusters"] = [
                    clusters.get(p, p) for p in [row["positive_id"], *row["negative_ids"]]
                ]
            schema = {
                "query_id": pl.Int64,
                "query": pl.String,
                "query_norm": pl.String,
                "positive_id": pl.String,
                "positive_similarity": pl.Float64,
                "negative_ids": pl.List(pl.String),
                "negative_origins": pl.List(pl.String),
                "negative_similarities": pl.List(pl.Float64),
                "forbidden_clusters": pl.List(pl.String),
                "anchor": pl.String,
                "positive": pl.String,
                "negative_docs": pl.List(pl.String),
                "doc_clusters": pl.List(pl.String),
            }
            frame = pl.DataFrame(rows, schema=schema).sort("query_id", "positive_id")
            target = directory / arm / f"queries-{start:06d}.parquet"
            target.parent.mkdir(exist_ok=True)
            temporary = target.with_suffix(".parquet.part")
            frame.write_parquet(temporary, compression="zstd")
            temporary.replace(target)
            records[arm] = {
                "file": target.relative_to(directory).as_posix(),
                "sha256": _sha(target),
                "rows": frame.height,
                "negative_counts": {
                    str(n): frame.filter(pl.col("negative_ids").list.len() == n).height
                    for n in (0, 1, 2)
                },
            }
        state["blocks"][str(start)] = records
        _json(state_path, state)
    arms = {}
    for arm in ARMS:
        shards = [
            state["blocks"][str(start)][arm] for start in range(0, queries.height, query_shard_size)
        ]
        arms[arm] = {
            "shards": shards,
            "n_examples": sum(r["rows"] for r in shards),
            "negative_counts": {
                str(n): sum(r["negative_counts"][str(n)] for r in shards) for n in (0, 1, 2)
            },
        }
    final = {
        "identity": identity,
        "contract": key,
        "complete": True,
        "n_queries": queries.height,
        "arms": arms,
    }
    _json(directory / "manifest.json", final)
    return final


def prepare(directory=None, *, max_minutes=8, query_shard_size=100):
    """Mine solely from verified zero-shot train runs and existing fp32 catalog embeddings."""
    import polars as pl

    from esci_search import dense_query
    from esci_search import retrieval_dense as dense
    from esci_search import retrieval_lexical as lex

    budget = jobs.Budget(max_minutes)
    directory = root() if directory is None else Path(directory)
    embedding = dense._validate_embedding_manifest(dense.root())
    source_path = runs.run_path("B", "train", dense.SYSTEM_DENSE)
    source_run = json.loads(source_path.with_suffix(".json").read_text())
    if _sha(source_path) != source_run["sha256"]:
        raise ValueError("zero-shot dense train run checksum mismatch")
    catalog_key = dense._catalog_identity()
    if any(embedding["key"].get(k) != v for k, v in catalog_key.items()):
        raise ValueError("catalog snapshot differs from zero-shot embeddings")
    package = config.models_dir() / "query-encoder" / "bge-small-v1.5-local-fp32"
    source_record = json.loads((dense.root() / "encoder-source.json").read_text())
    encoder = dense_query.LocalBGEEncoder(
        package, expected_source_identity=source_record["files_identity"]
    )
    labels = (
        runs.candidates("train")
        .select("query_id", "product_id", "query", "query_norm")
        .join(
            runs.labels("train").select("query_id", "product_id", "esci_label"),
            on=["query_id", "product_id"],
            validate="1:1",
        )
        .with_columns(pl.lit("train").alias("role"))
    )
    ids = pl.read_parquet(dense.root() / embedding["product_ids"]["file"])["product_id"].to_list()
    vectors = CatalogVectors(ids, embedding["shards"], dense.root())
    ranking = pl.read_parquet(
        source_path, columns=["query_id", "product_id", "rank", "score"]
    ).rename({"score": "similarity"})
    clusters = dict(lex.load_clusters().iter_rows())
    source = {
        "train_dev_sha256": _sha(config.prepared_dir() / "us_train_dev.parquet"),
        "dense_run_sha256": source_run["sha256"],
        "dense_run_recipe": source_run["config"]["recipe_id"],
        "embedding_manifest_sha256": _sha(dense.root() / "embeddings.json"),
        "query_package_identity": encoder.metadata["identity"],
        "encoder_source_identity": encoder.source_identity,
        "clusters_sha256": _sha(config.artifacts_dir() / "catalog" / "dup_clusters.parquet"),
        "catalog": catalog_key,
        "query_encoder_batch_size": encoder.batch_size,
        "query_encoder_code_sha256": _source_fingerprint(
            [dense.BGEEncoder, dense._normalized, dense_query.LocalBGEEncoder]
        ),
    }
    return prepare_frames(
        directory,
        labels,
        ranking,
        text.product_frame(columns=text.TEMPLATES["tbc"]),
        vectors,
        encoder,
        clusters,
        source=source,
        query_shard_size=query_shard_size,
        budget=budget,
        tokenizer=encoder.model.tokenizer,
    )


def training_datasets(directory, arm):
    """One matched positive order; every arm shares safety constraints from all three arms.

    Uses a tiny torch Dataset rather than requiring HF datasets/accelerate. Only text is
    returned to the manual tokenizer. IDs and known labels affect batching, never the encoder.
    """
    import polars as pl
    from sentence_transformers.base.sampler import NoDuplicatesBatchSampler
    from torch.utils.data import Dataset

    if arm not in ARMS:
        raise ValueError("unsupported retriever negative arm")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        not manifest.get("complete")
        or manifest["contract"].get("format") != "esci-retriever-train-a-v1"
        or _identity(manifest["contract"]) != manifest["identity"]
    ):
        raise ValueError("retriever training pool is incomplete or has an invalid identity")
    aligned, chosen, safety = None, None, None
    for current_arm in ARMS:
        parts = []
        for record in manifest["arms"][current_arm]["shards"]:
            target = directory / record["file"]
            if (
                not target.resolve().is_relative_to(directory.resolve())
                or _sha(target) != record["sha256"]
            ):
                raise ValueError("retriever training shard checksum mismatch")
            frame = pl.read_parquet(target)
            if frame.height != record["rows"]:
                raise ValueError("retriever training shard row count mismatch")
            parts.append(frame)
        frame = pl.concat(parts).sort("query_id", "positive_id") if parts else pl.DataFrame()
        if frame.height != manifest["arms"][current_arm]["n_examples"] or not frame.height:
            raise ValueError("retriever arm has no examples or an invalid row count")
        keys = frame.select("query_id", "positive_id", "query_norm", "anchor", "positive").rows()
        if aligned is None:
            aligned = keys
            safety = [
                {
                    "query_norm": r[2],
                    "text_keys": set(),
                    "doc_clusters": set(),
                    "forbidden_clusters": set(),
                }
                for r in keys
            ]
        elif aligned != keys:
            raise ValueError("negative arms do not contain exactly matched positive examples")
        for meta, row in zip(safety, frame.iter_rows(named=True), strict=True):
            if len(row["negative_docs"]) > MAX_NEGATIVES or row["positive"] in row["negative_docs"]:
                raise ValueError("invalid or duplicate explicit negative training document")
            meta["text_keys"].update([row["anchor"], row["positive"], *row["negative_docs"]])
            meta["doc_clusters"].update(row["doc_clusters"])
            meta["forbidden_clusters"].update(row["forbidden_clusters"])
        if current_arm == arm:
            chosen = frame.select("anchor", "positive", "negative_docs").to_dicts()
        del frame, parts, keys

    class TextDataset(Dataset):
        @property
        def column_names(self):
            return ["anchor", "positive", "negative_docs"]

        def __len__(self):
            return len(chosen)

        def __getitem__(self, index):
            return chosen[index]

    class QuerySafeNoDuplicatesBatchSampler(NoDuplicatesBatchSampler):
        def __init__(
            self,
            dataset,
            batch_size,
            drop_last,
            valid_label_columns=None,
            generator=None,
            seed=0,
            **kwargs,
        ):
            super().__init__(dataset, batch_size, drop_last, valid_label_columns, generator, seed)
            self._safe_batches = {}

        def _batches(self):
            if self.epoch not in self._safe_batches:
                batches = list(
                    safety_batches(
                        safety, batch_size=self.batch_size, seed=self.seed or 0, epoch=self.epoch
                    )
                )
                self._safe_batches = {
                    self.epoch: [
                        b for b in batches if not self.drop_last or len(b) == self.batch_size
                    ]
                }
            return self._safe_batches[self.epoch]

        def __iter__(self):
            return iter(self._batches())

        def __len__(self):
            return len(self._batches())

    return {"matched-positives": TextDataset()}, QuerySafeNoDuplicatesBatchSampler, manifest


def train_one(
    arm,
    seed,
    *,
    prepared_directory=None,
    output=None,
    encoder_package=None,
    device="cuda",
    epochs=1,
    batch_size=64,
    mini_batch_size=16,
    learning_rate=2e-5,
    max_minutes=8,
    profile_steps=None,
):
    """Atomic manual AdamW/CachedMNRL checkpoints, bf16 CUDA only under the shared lock.

    Anchors and positives have B rows; actual explicit negatives are flattened to N rows.
    There are no filler strings or dropped positives. A separate profile namespace cannot
    become a deployable full fit. Checkpoints restore model/optimizer/scheduler/RNG/cursor.
    """
    import gc
    import random
    import time

    import torch
    from sentence_transformers.sentence_transformer.losses import CachedMultipleNegativesRankingLoss
    from transformers import get_linear_schedule_with_warmup, set_seed

    from esci_search import dense_query, gpu

    if arm not in ARMS or seed not in (1, 2, 3) or device not in ("cpu", "cuda"):
        raise ValueError("registered arm/seed and CPU or CUDA device required")
    if (
        type(epochs) is not int
        or epochs < 1
        or min(batch_size, mini_batch_size, learning_rate) <= 0
        or (profile_steps is not None and (type(profile_steps) is not int or profile_steps < 1))
    ):
        raise ValueError("positive training recipe values required")
    prepared_directory = root() if prepared_directory is None else Path(prepared_directory)
    encoder_package = (
        config.models_dir() / "query-encoder" / "bge-small-v1.5-local-fp32"
        if encoder_package is None
        else Path(encoder_package)
    )
    output = (
        config.models_dir()
        / "retriever-finetuned"
        / (f"profile-{arm}-s{seed}" if profile_steps is not None else f"{arm}-s{seed}")
        if output is None
        else Path(output)
    )
    budget = jobs.Budget(max_minutes)
    datasets, sampler, prepared = training_datasets(prepared_directory, arm)
    dataset = next(iter(datasets.values()))
    batcher = sampler(dataset, batch_size=batch_size, drop_last=False, seed=seed)
    batches = []
    for epoch in range(epochs):
        batcher.set_epoch(epoch)
        batches.extend(list(batcher))
    package = dense_query.validate_local_package(
        encoder_package,
        expected_source_identity=prepared["contract"]["source"]["encoder_source_identity"],
    )
    recipe = {
        "format": "esci-retriever-training-v1",
        "arm": arm,
        "seed": seed,
        "pool_identity": prepared["identity"],
        "training_artifacts_identity": _identity(prepared["arms"]),
        "encoder_package_identity": package["identity"],
        "loss": "CachedMultipleNegativesRankingLoss",
        "scale": 20.0,
        "sampler": "NO_DUPLICATES + mutual known-E/S cluster exclusion",
        "batch_schedule_sha256": _identity(batches),
        "full_positive_batches": len(batches),
        "matched_positive_examples": len(dataset),
        "explicit_negative_batch": "flattened actual N; no fillers",
        "epochs": epochs,
        "batch_size": batch_size,
        "mini_batch_size": mini_batch_size,
        "learning_rate": learning_rate,
        "max_length": 512,
        "warmup_ratio": 0.1,
        "optimizer": "torch.optim.AdamW",
        "betas": [0.9, 0.999],
        "epsilon": 1e-8,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "fused_optimizer": device == "cuda",
        "device": device,
        "bf16": device == "cuda",
        "float32_matmul_precision": "highest",
        "threads": 2,
        "profile_steps": profile_steps,
        "code_sha256": _source_fingerprint([train_one, training_datasets, safety_batches]),
        "libraries": dense_query._versions(),
    }
    fingerprint = _identity(recipe)
    output.mkdir(parents=True, exist_ok=True)
    progress_path = output / "training.json"
    prior = {
        "fingerprint": fingerprint,
        "recipe": recipe,
        "status": "partial",
        "optimizer_step_seconds": [],
        "losses": [],
        "global_step": 0,
    }
    if progress_path.exists():
        prior = json.loads(progress_path.read_text())
        if prior["fingerprint"] != fingerprint:
            raise ValueError("retriever checkpoint recipe identity mismatch")
        if prior["status"] in ("complete", "profile-complete"):
            if _identity(prior["model_files"]) != prior["checkpoint_identity"]:
                raise ValueError("trained retriever model identity mismatch")
            for relative, sha in prior["model_files"].items():
                if _sha(output / "model" / relative) != sha:
                    raise ValueError("trained retriever model checksum mismatch")
            return prior
    else:
        _json(progress_path, prior)
    if budget.expired():
        return prior
    total_steps = min(profile_steps, len(batches)) if profile_steps else len(batches)
    manager = (
        gpu.lock(
            f"retriever {arm} s{seed}", wait_minutes=0, expected_minutes=min(60, max_minutes or 8)
        )
        if device == "cuda"
        else nullcontext()
    )
    started = time.perf_counter()
    with manager:
        model = wrapper = loss_fn = optimizer = scheduler = None
        try:
            set_seed(seed)
            torch.set_num_threads(2)
            torch.set_float32_matmul_precision("highest")
            wrapper = dense_query.LocalBGEEncoder(
                encoder_package, threads=2, expected_source_identity=package["source_identity"]
            )
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model = wrapper.model.to(device)
            model.train()
            loss_fn = CachedMultipleNegativesRankingLoss(
                model, scale=20.0, mini_batch_size=mini_batch_size
            )
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=0.01,
                betas=(0.9, 0.999),
                eps=1e-8,
                fused=device == "cuda",
            )
            scheduler = get_linear_schedule_with_warmup(
                optimizer, int(0.1 * total_steps), total_steps
            )
            step = prior["global_step"]
            losses = list(prior["losses"])
            timings = list(prior["optimizer_step_seconds"])
            if step:
                record = prior.get("checkpoint")
                if not record or _sha(output / record["file"]) != record["sha256"]:
                    raise ValueError("retriever resume checkpoint checksum mismatch")
                checkpoint = torch.load(
                    output / record["file"], map_location="cpu", weights_only=False
                )
                if checkpoint["fingerprint"] != fingerprint or checkpoint["step"] != step:
                    raise ValueError("retriever resume cursor identity mismatch")
                model.load_state_dict(checkpoint["model"])
                optimizer.load_state_dict(checkpoint["optimizer"])
                scheduler.load_state_dict(checkpoint["scheduler"])
                torch.set_rng_state(checkpoint["cpu_rng"])
                if device == "cuda":
                    torch.cuda.set_rng_state(checkpoint["cuda_rng"])
                random.setstate(checkpoint["python_rng"])
                np.random.set_state(checkpoint["numpy_rng"])
                del checkpoint
            optimizer.zero_grad(set_to_none=True)

            def save_checkpoint():
                nonlocal prior
                target = output / f"checkpoint-{step:07d}.pt"
                temporary = target.with_suffix(".pt.part")
                torch.save(
                    {
                        "fingerprint": fingerprint,
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "cpu_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                        "python_rng": random.getstate(),
                        "numpy_rng": np.random.get_state(),
                    },
                    temporary,
                )
                temporary.replace(target)
                old = prior.get("checkpoint")
                prior = {
                    **prior,
                    "global_step": step,
                    "losses": losses,
                    "optimizer_step_seconds": timings,
                    "checkpoint": {"file": target.name, "sha256": _sha(target)},
                    "status": "partial",
                }
                _json(progress_path, prior)
                if old and old["file"] != target.name:
                    old_path = output / old["file"]
                    if old_path.resolve().is_relative_to(
                        output.resolve()
                    ) and old_path.name.startswith("checkpoint-"):
                        old_path.unlink(missing_ok=True)
                print(
                    f"[retriever] {arm} s{seed}: {step}/{total_steps} steps; latest loss {losses[-1]:.6f}",
                    flush=True,
                )

            while step < total_steps:
                if budget.expired():
                    break
                rows = [dataset[i] for i in batches[step]]
                strings = [[r["anchor"] for r in rows], [r["positive"] for r in rows]]
                negatives = [v for r in rows for v in r["negative_docs"]]
                if negatives:
                    strings.append(negatives)
                if device == "cuda":
                    torch.cuda.synchronize()
                tick = time.perf_counter()
                features = [
                    {
                        k: v.to(device) if hasattr(v, "to") else v
                        for k, v in model.tokenize(values).items()
                    }
                    for values in strings
                ]
                # CachedMNRL's backward hook recomputes forwards, so keep autocast around both calls.
                with torch.autocast(
                    device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"
                ):
                    value = loss_fn(features, torch.empty(0, device=device))
                    value.backward()
                if not torch.isfinite(value):
                    raise ValueError("non-finite CachedMNRL loss")
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise ValueError("non-finite CachedMNRL gradients")
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if device == "cuda":
                    torch.cuda.synchronize()
                timings.append(time.perf_counter() - tick)
                losses.append(float(value.detach().cpu()))
                step += 1
                expired = budget.expired()
                if step % 100 == 0 or expired:
                    save_checkpoint()
                if expired:
                    break
            if step < total_steps and step > prior["global_step"]:
                save_checkpoint()
            result = {
                **prior,
                "global_step": step,
                "planned_steps": total_steps,
                "losses": losses,
                "optimizer_step_seconds": timings,
                "last_wall_seconds": time.perf_counter() - started,
                "status": ("profile-complete" if profile_steps else "complete")
                if step == total_steps
                else "partial",
            }
            if device == "cuda":
                result["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated()
                result["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved()
            if step == total_steps:
                model.save(str(output / "model"), safe_serialization=True, create_model_card=False)
                # Transformers5 saves tokenizer.json but may omit the unchanged legacy vocabulary.
                # Preserve its actual original bytes before computing the completed checkpoint identity.
                if not (output / "model" / "vocab.txt").exists():
                    import shutil

                    shutil.copy2(
                        encoder_package / "model" / "vocab.txt", output / "model" / "vocab.txt"
                    )
                result["model_files"] = {
                    p.relative_to(output / "model").as_posix(): _sha(p)
                    for p in (output / "model").rglob("*")
                    if p.is_file()
                }
                result["checkpoint_identity"] = _identity(result["model_files"])
            elif step and not result.get("checkpoint"):
                raise RuntimeError("budget stopped training without a resumable checkpoint")
            _json(progress_path, result)
        finally:
            try:
                if model is not None:
                    model.to("cpu")
            finally:
                model = wrapper = loss_fn = optimizer = scheduler = None
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
    return result


def trained_checkpoint(directory):
    """Only a completed full fit is eligible for re-embedding or a serving package."""
    directory = Path(directory)
    meta = json.loads((directory / "training.json").read_text())
    if (
        meta.get("recipe", {}).get("profile_steps") is not None
        or meta.get("status") == "profile-complete"
    ):
        raise ValueError("a profile checkpoint cannot be deployed or used as a full fit")
    if meta.get("status") != "complete" or _identity(meta["recipe"]) != meta.get("fingerprint"):
        raise ValueError("retriever training is incomplete or has an invalid identity")
    if _identity(meta["model_files"]) != meta.get("checkpoint_identity"):
        raise ValueError("trained retriever checkpoint identity mismatch")
    for relative, sha in meta["model_files"].items():
        path = directory / "model" / relative
        if not path.resolve().is_relative_to((directory / "model").resolve()) or _sha(path) != sha:
            raise ValueError("trained retriever checkpoint checksum mismatch")
    return directory / "model", meta


def encoder_contract_from_package(directory):
    from esci_search import dense_query
    from esci_search.retrieval_dense import _encoder_contract

    directory = Path(directory)
    manifest = dense_query.validate_local_package(directory)
    files = {
        relative.removeprefix("model/"): {
            "sha256": sha,
            "bytes": (directory / relative).stat().st_size,
        }
        for relative, sha in manifest["files"].items()
    }
    return _encoder_contract(
        {
            "format": "esci-trained-bge-v1",
            "encoder_id": manifest["model_id"],
            "encoder_revision": manifest["revision"],
            "source_identity": manifest["source_identity"],
            "files": files,
        }
    )


def export_encoder(directory, output=None):
    """Only completed full fits can publish a local model/tokenizer package for v2."""
    from esci_search import dense_query

    directory = Path(directory)
    model, trained = trained_checkpoint(directory)
    output = directory / "query-encoder" if output is None else Path(output)
    recipe = trained["recipe"]
    metadata = dense_query.package_local_encoder(
        output,
        snapshot=model,
        model_id=f"esci/train-a-bge-small/{recipe['arm']}-s{recipe['seed']}",
        revision=trained["checkpoint_identity"],
    )
    return {
        "directory": str(output),
        "package_identity": metadata["identity"],
        "encoder_contract": encoder_contract_from_package(output),
        "training_fingerprint": trained["fingerprint"],
    }


class FinetunedBGEEncoder(BGEEncoder):
    """Same fp32 BGE math with a hash-verified learned local source; CUDA remains lock-protected."""

    def __init__(self, directory, *, device="cpu", threads=2, batch_size=32, offline_threads=None):
        from esci_search import dense_query

        self.encoder_contract = encoder_contract_from_package(directory)
        local = dense_query.LocalBGEEncoder(
            directory,
            threads=threads,
            batch_size=batch_size,
            expected_source_identity=self.encoder_contract["source_identity"],
        )
        super().__init__(
            device=device,
            threads=threads,
            batch_size=batch_size,
            offline_threads=offline_threads,
            local_files_only=True,
        )
        self.model = local.model
        self.metadata = local.metadata
        self.source_identity = local.source_identity
        self.cache_identity = {
            **local.cache_identity,
            "encoder_contract": self.encoder_contract,
            "device": device,
            "offline_threads": offline_threads,
        }


def trained_dense_directory(training_directory):
    _, trained = trained_checkpoint(training_directory)
    recipe = trained["recipe"]
    return (
        config.artifacts_dir()
        / "dense"
        / f"trained-{recipe['arm']}-s{recipe['seed']}-{trained['checkpoint_identity'][:16]}"
    )


def embed_trained(
    training_directory, *, device="cpu", max_minutes=8, batch_size=256, shard_size=8192
):
    from esci_search import retrieval_dense as dense

    budget = jobs.Budget(max_minutes)
    exported = export_encoder(training_directory)
    encoder = FinetunedBGEEncoder(
        exported["directory"], device=device, batch_size=batch_size, threads=2
    )
    directory = trained_dense_directory(training_directory)
    done = dense.build_embeddings(
        directory=directory,
        encoder=encoder,
        expected_encoder=exported["encoder_contract"],
        template="tbc",
        batch_size=batch_size,
        shard_size=shard_size,
        budget=budget,
    )
    if done:
        _json(
            directory / "encoder-source.json",
            {
                "files_identity": encoder.source_identity,
                "encoder_contract": encoder.encoder_contract,
                "query_package_identity": encoder.metadata["identity"],
                "query_package": str(exported["directory"]),
            },
        )
    return done


def index_trained(training_directory, *, max_minutes=8, offline_threads=8, ef_search=500):
    from esci_search import retrieval_dense as dense

    exported = export_encoder(training_directory)
    directory = trained_dense_directory(training_directory)
    source_path = directory / "encoder-source.json"
    source = json.loads(source_path.read_text())
    if (
        source.get("files_identity") != exported["encoder_contract"]["source_identity"]
        or source.get("encoder_contract") != exported["encoder_contract"]
        or source.get("query_package_identity") != exported["package_identity"]
    ):
        raise ValueError("learned index encoder-source package identity mismatch")
    done = dense.build_index(
        directory,
        expected_encoder=exported["encoder_contract"],
        threads=2,
        offline_threads=offline_threads,
        ef_search=ef_search,
        budget=jobs.Budget(max_minutes),
    )
    if done:
        manifest = json.loads((directory / "manifest.json").read_text())
        _json(source_path, {**source, "index_id": manifest["index_id"]})
    return done
