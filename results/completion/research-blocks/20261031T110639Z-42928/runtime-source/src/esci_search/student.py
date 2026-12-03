"""MiniLM-L6 student, matched label twin and immutable CPU exports.

Agent-written (2026-10-28). Explicit recipes include scalar query-level KL plus gain-label BCE
and original within-query MarginMSE, using cross-fitted targets for every distilled pair.
Missing teachers never silently change the experiment: choose variant='label' explicitly.
See docs/study/student.md and docs/fragments/lab-student-full.md for recipes and evidence.

OnnxScorer uses tokenizers and ONNX Runtime, and never imports torch or transformers. Every
export asset is checksummed. A cached pretrained export is marked as a baseline, never a
trained/distilled student. No training, quantization quality or latency claim follows from export.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from esci_search import config

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MAX_LEN = 64
TEMPLATE = "tbc"
SEEDS = (1, 2, 3)
VARIANTS = ("distilled", "label")
OBJECTIVES = ("kl-bce", "margin-mse", "gain-mse", "binary-bce", "class-ce")
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
OPSET = 17
DEPLOYMENT_LENGTHS = (32, 64, 128)


class MismatchError(ValueError):
    """An artifact's content or identity disagrees with its recorded provenance."""


def ranking_scores(logits, *, score_kind="raw_scalar") -> np.ndarray:
    """Only four-class target ablations use float64 expected gain; scalar arms stay raw."""
    raw = np.asarray(logits)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("one finite logit vector per pair required")
    if score_kind == "raw_scalar" and raw.shape[1] == 1:
        return raw[:, 0].astype(np.float64)
    if score_kind == "expected_gain" and raw.shape[1] == 4:
        shifted = raw.astype(np.float64) - raw.max(axis=1, keepdims=True).astype(np.float64)
        p = np.exp(shifted)
        return (p / p.sum(axis=1, keepdims=True)) @ np.array([1.0, 0.1, 0.01, 0.0])
    raise ValueError("score kind and classifier output shape disagree")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def _threads(threads: int) -> None:
    if threads not in (1, 2):
        raise ValueError("threads must be 1 or 2 for this two-vCPU serving contract")
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def distillation_loss(
    student_logits,
    label_gains,
    groups,
    teacher_scores=None,
    *,
    temperature: float = 2.0,
    alpha: float = 0.7,
):
    """alpha*T²*mean_query KL(teacher/T || student/T) + (1-alpha)*BCE(labels).

    Scores are scalar logits, labels are E/S/C/I gains in [0,1]. KL is over candidates of each
    normalized query, never over unrelated examples in a batch. A singleton's KL is zero.
    alpha=0 is the explicit matched label-only objective; otherwise a teacher is mandatory.
    """
    import torch
    import torch.nn.functional as F

    if not math.isfinite(temperature) or temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError("temperature must be positive and alpha must be in [0,1]")
    scores, labels = student_logits.float().reshape(-1), label_gains.float().reshape(-1)
    group_ids = list(groups)
    if not len(scores) or len(scores) != len(labels) or len(group_ids) != len(scores):
        raise ValueError("one score, label and query group per nonempty row")
    if not torch.isfinite(scores).all() or not torch.isfinite(labels).all():
        raise ValueError("loss inputs must be finite")
    if ((labels < 0) | (labels > 1)).any():
        raise ValueError("label gains must be in [0,1]")
    label_loss = F.binary_cross_entropy_with_logits(scores, labels)
    if alpha == 0:
        return label_loss
    if teacher_scores is None:
        raise ValueError(
            "distillation requires cross-fitted teacher scores; choose label explicitly"
        )
    teacher = torch.as_tensor(teacher_scores, device=scores.device).detach().float().reshape(-1)
    if teacher.shape != scores.shape or not torch.isfinite(teacher).all():
        raise ValueError("one finite teacher score per row")
    by_group = {}
    for i, group in enumerate(group_ids):
        by_group.setdefault(group, []).append(i)
    terms = []
    for indices in by_group.values():
        idx = torch.tensor(indices, dtype=torch.long, device=scores.device)
        terms.append(
            F.kl_div(
                F.log_softmax(scores[idx] / temperature, dim=0),
                F.softmax(teacher[idx] / temperature, dim=0),
                reduction="sum",
            )
            * temperature**2
        )
    return alpha * torch.stack(terms).mean() + (1 - alpha) * label_loss


def query_batches(
    query_norms: Sequence[str], *, batch_size: int = 32, seed: int = 1, epochs: int = 1
) -> list[np.ndarray]:
    """Shuffle whole normalized-query groups each epoch; each row appears exactly once.

    batch_size is a soft pair cap: a larger query stays intact so KL always sees its complete
    candidate list. Data preparation guarantees normalized query strings are already canonical.
    """
    if batch_size < 1 or epochs < 1 or seed not in SEEDS:
        raise ValueError("positive batch size/epochs and seed 1,2,3 required")
    grouped = {}
    for i, query in enumerate(query_norms):
        if not isinstance(query, str):
            raise TypeError("query_norm must be a string")
        grouped.setdefault(query, []).append(i)
    groups = list(grouped.values())
    rng = np.random.default_rng(seed)
    batches = []
    # A fixed group count per batch makes epoch boundaries independent of shuffle order.
    # Use one whole query per batch when groups differ in size; this also makes label/KD arms
    # exactly matched. Combine only if every group's size is the same.
    count = (
        max(1, batch_size // len(groups[0])) if groups and len({len(g) for g in groups}) == 1 else 1
    )
    for _ in range(epochs):
        order = rng.permutation(len(groups))
        for start in range(0, len(order), count):
            rows = [i for group in order[start : start + count] for i in groups[group]]
            batches.append(np.asarray(rows, dtype=np.int64))
    return batches


def margin_mse_loss(student_logits, targets, groups, *, weights=None):
    """Mean squared within-query pair-margin error; teacher targets are always detached.

    For the matched label arm, targets are human gains with explicitly assumed unjudged gain0.
    Pair weight is min(row weights), so one assumed label cannot inherit full human weight.
    For the distilled arm every cross-fit teacher target has weight1, including unjudged pairs.
    Singleton queries contribute no pair error and keep a zero differentiable loss.
    """
    import torch

    scores = student_logits.float().reshape(-1)
    target = torch.as_tensor(targets, device=scores.device).detach().float().reshape(-1)
    weight = (
        torch.ones_like(scores)
        if weights is None
        else torch.as_tensor(weights, device=scores.device).float().reshape(-1)
    )
    if len(groups) != len(scores) or target.shape != scores.shape or weight.shape != scores.shape:
        raise ValueError("one score, target, group and weight per row")
    if not len(scores) or not torch.isfinite(scores).all() or not torch.isfinite(target).all():
        raise ValueError("finite nonempty MarginMSE inputs required")
    if not torch.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("positive finite MarginMSE weights required")
    grouped = {}
    for i, group in enumerate(groups):
        grouped.setdefault(group, []).append(i)
    numerator, denominator = scores.sum() * 0, scores.new_tensor(0.0)
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        idx = torch.tensor(indices, dtype=torch.long, device=scores.device)
        a, b = torch.triu_indices(len(idx), len(idx), offset=1, device=scores.device)
        errors = ((scores[idx[a]] - scores[idx[b]]) - (target[idx[a]] - target[idx[b]])).square()
        pair_weight = torch.minimum(weight[idx[a]], weight[idx[b]])
        numerator = numerator + (errors * pair_weight).sum()
        denominator = denominator + pair_weight.sum()
    return numerator / denominator.clamp_min(1e-12)


def label_objective_loss(logits, gains, objective, *, weights=None):
    """Explicit target ablations; weights mark assumed negatives rather than human labels."""
    import torch
    import torch.nn.functional as F

    gains = torch.as_tensor(gains, device=logits.device).float().reshape(-1)
    weight = (
        torch.ones_like(gains)
        if weights is None
        else torch.as_tensor(weights, device=logits.device).float()
    )
    if not len(gains) or not torch.isfinite(gains).all() or not torch.isfinite(logits).all():
        raise ValueError("finite nonempty target-ablation inputs required")
    if weight.shape != gains.shape or not torch.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("positive finite per-row label weights required")
    if objective == "class-ce":
        values = torch.tensor([1.0, 0.1, 0.01, 0.0], device=logits.device)
        distance = (gains[:, None] - values[None, :]).abs()
        if (distance.min(dim=1).values > 1e-6).any() or logits.shape != (len(gains), 4):
            raise ValueError("four ESCI-class logits and corrected label gains required")
        losses = F.cross_entropy(logits.float(), distance.argmin(dim=1), reduction="none")
    elif objective == "gain-mse":
        losses = (logits.float().reshape(-1) - gains).square()
    elif objective == "binary-bce":
        losses = F.binary_cross_entropy_with_logits(
            logits.float().reshape(-1), (gains == 1).float(), reduction="none"
        )
    else:
        raise ValueError("unknown label target objective")
    return (losses * weight).sum() / weight.sum()


def assemble_augmented_pool(judged, retrieved, products, *, top_k=200, unjudged_weight=0.1):
    """Union complete judged train pairs with frozen retrieved top-K, keeping label provenance.

    `judged` is train only and has query/query_norm/label_gain; `products` supplies both tbc doc
    and tbcb teacher_doc. Retrieval rank decides membership only and is never a model feature.
    Unknown retrieval queries, duplicate keys, absent products and incomplete query pools fail.
    """
    import polars as pl

    if top_k < 1 or not 0 < unjudged_weight <= 1:
        raise ValueError("positive top_k and unjudged weight in (0,1] required")
    keys = ["query_id", "product_id"]
    if retrieved.select(pl.struct(keys).is_duplicated().any()).item():
        raise ValueError("retrieval pool has duplicate query/product keys")
    if (
        not retrieved["rank"].dtype.is_integer()
        or retrieved["rank"].null_count()
        or (retrieved["rank"] <= 0).any()
        or retrieved.select(pl.struct("query_id", "rank").is_duplicated().any()).item()
    ):
        raise ValueError("retrieval ranks must be positive unique integers per query")
    groups = retrieved.group_by("query_id").agg(
        pl.len().alias("n"), pl.col("rank").min().alias("first"), pl.col("rank").max().alias("last")
    )
    if groups.filter((pl.col("first") != 1) | (pl.col("last") != pl.col("n"))).height:
        raise ValueError("retrieval ranks must be consecutive from one per query")
    query_info = judged.select("query_id", "query", "query_norm").unique()
    if query_info["query_id"].n_unique() != query_info.height:
        raise ValueError("train query ID maps to multiple query strings")
    if retrieved.join(query_info, on="query_id", how="anti").height:
        raise ValueError("retrieval pool contains a non-train query")
    chosen = retrieved.filter(pl.col("rank") <= top_k).select(keys)
    # Lexical OOV queries can legitimately return nothing. The judged union retains them,
    # and prepare_pool records their count instead of changing the matched training query set.
    union = pl.concat([judged.select(keys), chosen]).unique().join(query_info, on="query_id")
    labels = judged.select(*keys, "label_gain").with_columns(pl.lit("human").alias("label_origin"))
    pool = union.join(labels, on=keys, how="left").with_columns(
        pl.col("label_gain").fill_null(0.0),
        pl.col("label_origin").fill_null("assumed_irrelevant"),
        pl.when(pl.col("label_origin").is_null())
        .then(unjudged_weight)
        .otherwise(1.0)
        .alias("label_weight"),
    )
    if products["product_id"].n_unique() != products.height:
        raise ValueError("product text table contains duplicate IDs")
    pool = pool.join(
        products.select("product_id", "doc", "teacher_doc"), on="product_id", how="left"
    )
    if pool["doc"].null_count() or pool["teacher_doc"].null_count():
        raise ValueError("retrieved product is missing from the cleaned catalog")
    return pool.sort(keys)


def validate_augmented_teacher(frame, targets, summaries: dict) -> dict:
    """Every augmented pair, including unjudged items, must have an out-of-fold teacher."""
    import polars as pl

    from esci_search import leakage, runs, teacher

    keys = ["query_id", "product_id"]
    if targets.select(pl.struct(keys).is_duplicated().any()).item():
        raise MismatchError("augmented teacher has duplicate candidate keys")
    joined = frame.select(*keys, "query_norm").join(targets, on=keys, how="left")
    if targets.height != frame.height or joined["teacher_score"].null_count():
        raise MismatchError("augmented teacher candidate coverage mismatch")
    if not np.isfinite(joined["teacher_score"].to_numpy()).all():
        raise MismatchError("augmented teacher scores are not finite")
    expected = [1 - runs.fold_of(q) for q in joined["query_norm"]]
    if joined["trained_fold"].to_list() != expected:
        raise MismatchError("augmented pair was scored by its own training fold, not cross-fitted")
    qnorms = set(frame["query_norm"].to_list())
    proofs = {}
    for fold in (0, 1):
        trained_on = sorted(q for q in qnorms if runs.fold_of(q) == fold)
        scored = sorted(q for q in qnorms if runs.fold_of(q) == 1 - fold)
        if summaries[f"f{fold}"].get("data", {}).get(
            "train_queries_sha256"
        ) != teacher.queries_sha256(trained_on):
            raise MismatchError("augmented teacher training query identity mismatch")
        proofs[f"f{fold}"] = leakage.assert_cross_fitted(scored, trained_on)
    return {"shared": 0, "halves": proofs, "pairs": frame.height}


def prepare_pool(
    system: str,
    directory: str | Path,
    *,
    top_k=200,
    unjudged_weight=0.1,
    query_shard_size=100,
    max_minutes=None,
) -> dict:
    """Freeze a query-sharded Protocol-B train union, with bounded document hydration.

    Completed query shards resume by checksum. Only a complete, checksummed parquet/manifest
    is atomically published at directory; a partial build lives at directory.building.
    Never opens test labels. Semantic contract hashes are identical to the eager builder.
    """
    import polars as pl
    import pyarrow.parquet as pq

    from esci_search import jobs, runs, teacher, text

    if type(query_shard_size) is not int or query_shard_size < 1:
        raise ValueError("query_shard_size must be a positive integer")
    if top_k < 1 or not math.isfinite(unjudged_weight) or not 0 < unjudged_weight <= 1:
        raise ValueError("positive top_k and unjudged weight in (0,1] required")
    budget = jobs.Budget(max_minutes)
    directory = Path(directory)
    path = runs.run_path("B", "train", system)
    source_sha = _sha256(path)
    source_meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if source_meta.get("sha256") != source_sha:
        raise MismatchError("augmentation source run checksum mismatch")
    # Projection/filter pushdown avoids loading score columns and below-cutoff rows.
    retrieved = (
        pl.scan_parquet(path)
        .filter(pl.col("rank") <= top_k)
        .select("query_id", "product_id", "rank")
        .collect(engine="streaming")
    )
    keys = ["query_id", "product_id"]
    judged = (
        runs.candidates("train")
        .select(*keys, "query", "query_norm")
        .join(runs.labels("train").select(*keys, "esci_label"), on=keys, how="left", validate="1:1")
    )
    if judged["esci_label"].null_count():
        raise ValueError("candidates missing train labels")
    judged = (
        judged.with_columns(
            pl.col("esci_label").replace_strict(GAINS, return_dtype=pl.Float32).alias("label_gain")
        )
        .drop("esci_label")
        .sort(keys)
    )
    query_info = judged.select("query_id", "query", "query_norm").unique().sort("query_id")
    if not query_info.height or query_info["query_id"].n_unique() != query_info.height:
        raise ValueError("nonempty, unambiguous train query IDs required")
    if retrieved.join(query_info.select("query_id"), on="query_id", how="anti").height:
        raise ValueError("retrieval pool contains a non-train query")
    catalog_status = text.catalog_cache_status()
    if not catalog_status["fresh"]:
        raise RuntimeError("cleaned catalog cache is stale: run esci text cache")
    catalog_path = text.products_clean_path()
    preparation = {
        "system": system,
        "source_sha256": source_sha,
        "top_k": top_k,
        "unjudged_weight": unjudged_weight,
        "query_shard_size": query_shard_size,
        "judged_sha256": hashlib.sha256(judged.write_csv().encode()).hexdigest(),
        "catalog_sha256": _sha256(catalog_path),
        "catalog_key": catalog_status["key"],
        "builder_code_sha256": _sha256(Path(__file__)),
    }
    preparation_identity = _digest(preparation)
    manifest_path = directory / "pool.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            saved.get("preparation_identity") != preparation_identity
            or saved.get("format") != "esci-student-pool-v1"
            or saved.get("split") != "train"
            or _digest(saved["contract"]) != saved["identity"]
        ):
            raise MismatchError("immutable augmented pool has another input/builder identity")
        if (
            _sha256(directory / "pairs.parquet") != saved["pairs_sha256"]
            or pq.ParquetFile(directory / "pairs.parquet").metadata.num_rows != saved["n_pairs"]
        ):
            raise MismatchError("immutable augmented pool checksum/row count mismatch")
        return saved
    if directory.exists() and any(directory.iterdir()):
        raise MismatchError("augmented pool directory is nonempty without a complete manifest")
    build = directory.with_name(directory.name + ".building")
    progress = build / "progress.json"
    state = (
        json.loads(progress.read_text(encoding="utf-8"))
        if progress.exists()
        else {"identity": preparation_identity, "preparation": preparation, "shards": {}}
    )
    if state["identity"] != preparation_identity:
        raise MismatchError("partial augmented pool has another source/recipe identity")
    query_ids = query_info["query_id"].to_list()
    expected_names = {
        f"{i:06d}.parquet" for i in range(math.ceil(len(query_ids) / query_shard_size))
    }
    if set(state["shards"]) - expected_names:
        raise MismatchError("partial augmented pool has unexpected query shard records")
    catalog = None
    shard_paths = []
    for i, start in enumerate(range(0, len(query_ids), query_shard_size)):
        shard_path = build / "shards" / f"{i:06d}.parquet"
        record = state["shards"].get(shard_path.name)
        if record is not None:
            if not shard_path.is_file() or _sha256(shard_path) != record["sha256"]:
                raise MismatchError("augmented pool query shard checksum mismatch")
        else:
            if budget.expired():
                return {
                    "status": "partial",
                    "preparation_identity": preparation_identity,
                    "completed_shards": len(state["shards"]),
                    "n_queries": len(query_ids),
                }
            if catalog is None:
                # Hold raw cleaned fields once, never full-catalog tbc AND tbcb documents.
                catalog = pl.read_parquet(
                    catalog_path, columns=["product_id", *text.TEMPLATES["tbcb"]]
                )
                if catalog["product_id"].n_unique() != catalog.height:
                    raise ValueError("product text table contains duplicate IDs")
            selected = query_ids[start : start + query_shard_size]
            human = judged.filter(pl.col("query_id").is_in(selected))
            candidates = retrieved.filter(pl.col("query_id").is_in(selected))
            wanted = pl.concat(
                [human.select("product_id"), candidates.select("product_id")]
            ).unique()
            products = catalog.join(wanted, on="product_id", how="semi").select(
                "product_id",
                text.doc_text_expr("tbc").alias("doc"),
                text.doc_text_expr("tbcb").alias("teacher_doc"),
            )
            block = assemble_augmented_pool(
                human, candidates, products, top_k=top_k, unjudged_weight=unjudged_weight
            )
            shard_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = shard_path.with_suffix(".parquet.part")
            block.write_parquet(temporary, compression="zstd")
            os.replace(temporary, shard_path)
            state["shards"][shard_path.name] = {
                "sha256": _sha256(shard_path),
                "n_pairs": block.height,
                "n_unjudged_assumed": block.filter(
                    pl.col("label_origin") == "assumed_irrelevant"
                ).height,
            }
            _json(progress, state)
        shard_paths.append(shard_path)
    del catalog
    if budget.expired():
        return {
            "status": "partial",
            "preparation_identity": preparation_identity,
            "completed_shards": len(state["shards"]),
            "n_queries": len(query_ids),
        }
    # Append ordered row groups and exact old-format hashes, reading one query shard at a time.
    text_hash, rows_hash = hashlib.sha256(), hashlib.sha256()
    temporary = build / "pairs.parquet.part"
    writer = None
    try:
        for i, shard_path in enumerate(shard_paths):
            if budget.expired():
                return {
                    "status": "partial",
                    "preparation_identity": preparation_identity,
                    "completed_shards": len(state["shards"]),
                    "n_queries": len(query_ids),
                }
            block = pl.read_parquet(shard_path)
            for query, doc in zip(block["query"], block["teacher_doc"], strict=True):
                text_hash.update(query.encode())
                text_hash.update(b"\x00")
                text_hash.update(doc.encode())
                text_hash.update(b"\x01")
            rows_hash.update(
                block.select(*keys, "label_gain", "label_weight")
                .write_csv(include_header=i == 0)
                .encode()
            )
            arrow = block.to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(temporary, arrow.schema, compression="zstd")
            writer.write_table(arrow)
    finally:
        if writer is not None:
            writer.close()
    os.replace(temporary, build / "pairs.parquet")
    records = [state["shards"][p.name] for p in shard_paths]
    n_pairs = sum(r["n_pairs"] for r in records)
    if pq.ParquetFile(build / "pairs.parquet").metadata.num_rows != n_pairs:
        raise MismatchError("assembled augmented pool row count differs from verified shards")
    if _sha256(path) != source_sha or _sha256(catalog_path) != preparation["catalog_sha256"]:
        raise MismatchError("augmentation source/catalog changed during pool construction")
    contract = {
        "system": system,
        "source_sha256": source_sha,
        "top_k": top_k,
        "definition": "all judged train pairs UNION frozen retrieved top-K per train query",
        "unjudged_label_assumption": {
            "gain": 0.0,
            "weight": unjudged_weight,
            "origin": "assumed_irrelevant; not a human judgment",
        },
        "query_sha256": teacher.queries_sha256(query_info["query_norm"]),
        "texts_sha256": text_hash.hexdigest(),
        "rows_sha256": rows_hash.hexdigest(),
    }
    manifest = {
        "format": "esci-student-pool-v1",
        "split": "train",
        "identity": _digest(contract),
        "contract": contract,
        "pairs_sha256": _sha256(build / "pairs.parquet"),
        "n_pairs": n_pairs,
        "n_queries": len(query_ids),
        "n_unjudged_assumed": sum(r["n_unjudged_assumed"] for r in records),
        "n_queries_without_retrieved_candidates": query_info.select("query_id")
        .join(retrieved.select("query_id").unique(), on="query_id", how="anti")
        .height,
        "preparation_identity": preparation_identity,
        "preparation": preparation,
    }
    _json(build / "pool.json", manifest)
    # Query shards/progress remain as auditable resume evidence inside the completed pool.
    if directory.exists():
        directory.rmdir()  # only the verified-empty destination above is permitted
    os.replace(build, directory)
    return manifest


def load_pool(directory: str | Path, *, columns=None):
    import polars as pl

    directory = Path(directory)
    metadata = json.loads((directory / "pool.json").read_text(encoding="utf-8"))
    if metadata.get("format") != "esci-student-pool-v1" or metadata.get("split") != "train":
        raise MismatchError("unsupported or non-train augmented candidate pool")
    if _sha256(directory / "pairs.parquet") != metadata.get("pairs_sha256"):
        raise MismatchError("augmented pool parquet checksum mismatch")
    if columns is not None and not columns:
        raise ValueError("pool projection requires at least one column")
    frame = pl.read_parquet(directory / "pairs.parquet", columns=columns)
    if frame.height != metadata["n_pairs"] or _digest(metadata["contract"]) != metadata["identity"]:
        raise MismatchError("augmented pool manifest identity/row count mismatch")
    return frame, metadata


def _pool_teacher_blocks(path, trained_fold, shard_size, heldout_norms, *, arrow_batch_size=8192):
    """Exactly the eager half.filter/slice order across arbitrary Parquet batch boundaries."""
    import polars as pl
    import pyarrow.parquet as pq

    from esci_search import runs

    if trained_fold not in (0, 1) or any(runs.fold_of(q) == trained_fold for q in heldout_norms):
        raise ValueError("streamed teacher inputs must exclude the model's trained query fold")

    pending = None
    columns = ["query_id", "product_id", "query", "query_norm", "teacher_doc"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=arrow_batch_size, columns=columns):
        block = pl.from_arrow(batch).filter(pl.col("query_norm").is_in(heldout_norms))
        if not block.height:
            continue
        pending = block if pending is None else pl.concat([pending, block])
        while pending.height >= shard_size:
            yield pending.head(shard_size)
            pending = pending.slice(shard_size)
    if pending is not None and pending.height:
        yield pending


def _check_train_pool_queries(frame, metadata):
    from esci_search import leakage, runs, teacher

    current = runs.candidates("train")["query_norm"].unique().to_list()
    leakage.assert_train_only(
        frame["query_norm"].unique().to_list(),
        train_queries=current,
        what="student augmentation pool",
    )
    digest = teacher.queries_sha256(current)
    if (
        metadata["contract"]["query_sha256"] != digest
        or teacher.queries_sha256(frame["query_norm"]) != digest
    ):
        raise MismatchError(
            "augmentation pool does not preserve the complete current train query set"
        )


def pool_target_contract(pool_meta, summaries, checkpoints, *, epochs, shard_size):
    """Writer/reader recompute this: weights alone do not pin their scoring procedure."""
    from esci_search import teacher

    return {
        "pool": pool_meta["identity"],
        "pool_sha256": pool_meta["pairs_sha256"],
        "checkpoints": checkpoints,
        "epochs": epochs,
        "shard_size": shard_size,
        "max_lengths": {v: s["recipe"]["max_length"] for v, s in summaries.items()},
        "teacher_fingerprints": {v: s["fingerprint"] for v, s in summaries.items()},
        "teacher_code_sha256": teacher.code_sha256(),
        "student_scoring_code_sha256": _sha256(Path(__file__)),
        "score": "fp32 four-class logits, float64 expected gain",
        "float32_matmul_precision": "highest",
    }


def score_pool(
    directory: str | Path,
    *,
    epochs=1,
    device="cpu",
    threads=2,
    max_minutes=None,
    shard_size=512,
    log: Callable = print,
) -> bool:
    """Resumable fold-teacher scoring of ALL augmented pairs, including unjudged items.

    This is the only augmentation target writer. Each shard records the excluded query fold,
    checkpoint hash, source pool and score recipe. A full teacher is never an accepted source.
    """
    import polars as pl

    from esci_search import gpu, jobs, runs, teacher

    _threads(threads)
    if device not in ("cpu", "cuda") or shard_size < 1:
        raise ValueError("valid device and positive shard size required")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    frame, pool_meta = load_pool(directory, columns=["query_id", "product_id", "query_norm"])
    _check_train_pool_queries(frame, pool_meta)
    pool_path = Path(directory) / "pairs.parquet"

    def check_source():
        if _sha256(pool_path) != pool_meta["pairs_sha256"]:
            raise MismatchError("augmented pool changed during teacher scoring")

    directory = Path(directory) / f"teacher-e{epochs}"
    summaries, identities = {}, {}
    for fold in (0, 1):
        summary, _, sha = teacher.trained(f"f{fold}", epochs)
        summaries[f"f{fold}"] = summary
        identities[f"f{fold}"] = sha
    query_norms = frame["query_norm"].unique().to_list()
    # Verify exact fold training sets even before model loading/any GPU acquisition.
    for fold in (0, 1):
        trained_on = sorted({q for q in query_norms if runs.fold_of(q) == fold})
        if (
            teacher.queries_sha256(trained_on)
            != summaries[f"f{fold}"]["data"]["train_queries_sha256"]
        ):
            raise MismatchError("pool teacher did not train on exactly the claimed query fold")
    contract = pool_target_contract(
        pool_meta, summaries, identities, epochs=epochs, shard_size=shard_size
    )
    identity = _digest(contract)
    meta_path = directory / "targets.json"
    if meta_path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved.get("identity") != identity:
            raise MismatchError("augmentation target cache belongs to another pool/teacher/recipe")
        augmented_targets(Path(directory).parent, frame, epochs=epochs)
        return True
    parts, profiles = [], {}
    for fold in (0, 1):
        heldout = [q for q in query_norms if runs.fold_of(q) != fold]
        half_n = frame.filter(pl.col("query_norm").is_in(heldout)).height
        half_dir = directory / f"f{fold}"
        progress = half_dir / "progress.json"
        state = (
            json.loads(progress.read_text(encoding="utf-8"))
            if progress.exists()
            else {"identity": identity, "shards": {}, "measurements": {}}
        )
        if state["identity"] != identity:
            raise MismatchError("partial augmented teacher shards have another identity")
        model = tokenizer = None
        expected_names = {f"{start:08d}.parquet" for start in range(0, half_n, shard_size)}
        if set(state["shards"]) - expected_names or set(state["measurements"]) != set(
            state["shards"]
        ):
            raise MismatchError("partial teacher shard/profiling coverage mismatch")
        with contextlib.ExitStack() as manager:
            for i, block in enumerate(_pool_teacher_blocks(pool_path, fold, shard_size, heldout)):
                start = i * shard_size
                path = half_dir / f"{start:08d}.parquet"
                digest = state["shards"].get(path.name)
                if digest is not None:
                    if not path.is_file() or _sha256(path) != digest:
                        raise MismatchError("augmented teacher score shard checksum mismatch")
                    parts.append(pl.read_parquet(path))
                    continue
                if budget.expired():
                    check_source()
                    return False
                if model is None:
                    import torch

                    if device == "cuda":
                        manager.enter_context(
                            gpu.lock(
                                f"L7 augmented pseudo-labels f{fold}",
                                wait_minutes=0,
                                expected_minutes=min(60.0, budget.remaining_s() / 60),
                            )
                        )
                    torch.set_num_threads(threads)
                    torch.set_float32_matmul_precision("highest")
                    model, tokenizer = teacher.load_teacher(
                        f"f{fold}", epochs=epochs, device=device
                    )
                if device == "cuda":
                    torch.cuda.synchronize()
                measured_start = time.perf_counter()
                result = teacher.score_pairs(
                    model, tokenizer, block["query"].to_list(), block["teacher_doc"].to_list()
                )
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - measured_start
                state["measurements"][path.name] = {
                    "wall_seconds": elapsed,
                    "n_pairs": block.height,
                    "n_distinct_inputs": result.n_distinct_inputs,
                    "n_truncated": int(result.truncated.sum()),
                    "truncation_fraction": float(result.truncated.mean()),
                    "device": device,
                    "threads": threads,
                }
                table = block.select("query_id", "product_id").with_columns(
                    pl.lit(fold).cast(pl.Int64).alias("trained_fold"),
                    pl.Series("teacher_score", result.score, dtype=pl.Float64),
                    *[
                        pl.Series(f"logit_{c.lower()}", result.logits[:, i], dtype=pl.Float32)
                        for i, c in enumerate(teacher.CLASSES)
                    ],
                )
                half_dir.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".parquet.part")
                table.write_parquet(temporary, compression="zstd")
                os.replace(temporary, path)
                state["shards"][path.name] = _sha256(path)
                _json(progress, state)
                log(
                    f"[student] pool f{fold} {start + block.height}/{half_n}: "
                    f"{block.height} pairs, {result.n_distinct_inputs} distinct, "
                    f"{elapsed:.3f}s, {result.n_distinct_inputs / elapsed:.2f} distinct/s, "
                    f"{result.truncated.mean():.2%} truncated"
                )
                parts.append(table)
        del model, tokenizer
        if set(state["shards"]) != expected_names:
            raise MismatchError("streamed teacher half does not match expected shard coverage")
        records = list(state["measurements"].values())
        pairs = sum(r["n_pairs"] for r in records)
        if pairs != half_n:
            raise MismatchError("teacher execution profile row count differs from heldout half")
        distinct = sum(r["n_distinct_inputs"] for r in records)
        seconds = sum(r["wall_seconds"] for r in records)
        profiles[f"f{fold}"] = {
            "n_pairs": pairs,
            "n_distinct_inputs": distinct,
            "distinct_count_scope": "sum of within-shard distinct inputs; cross-shard duplicates may recur",
            "wall_seconds": seconds,
            "pairs_per_second": pairs / seconds if seconds else None,
            "distinct_inputs_per_second": distinct / seconds if seconds else None,
            "truncation_fraction": sum(r["n_truncated"] for r in records) / pairs if pairs else 0.0,
            "scope": "teacher.score_pairs warm call including encoding, deduplication, collation, transfers and forward; excludes model load and shard serialization",
        }
    table = pl.concat(parts).sort("query_id", "product_id")
    proof = validate_augmented_teacher(frame, table, summaries)
    check_source()
    target_path = directory / "targets.parquet"
    temporary = target_path.with_suffix(".parquet.part")
    table.write_parquet(temporary, compression="zstd")
    os.replace(temporary, target_path)
    _json(
        meta_path,
        {
            "format": "esci-student-pseudo-labels-v1",
            "identity": identity,
            "contract": contract,
            "target_sha256": _sha256(target_path),
            "proof": proof,
            "execution_profiles": profiles,
            "teacher_fingerprints": {v: s["fingerprint"] for v, s in summaries.items()},
        },
    )
    return True


def augmented_targets(directory: str | Path, frame, *, epochs=1):
    import polars as pl

    from esci_search import teacher

    target_dir = Path(directory) / f"teacher-e{epochs}"
    metadata = json.loads((target_dir / "targets.json").read_text(encoding="utf-8"))
    _, pool_meta = load_pool(directory, columns=["query_id"])
    if (
        metadata.get("format") != "esci-student-pseudo-labels-v1"
        or metadata["contract"]["pool"] != pool_meta["identity"]
    ):
        raise MismatchError("pseudo-label source pool identity mismatch")
    if (
        metadata["contract"]["pool_sha256"] != pool_meta["pairs_sha256"]
        or _digest(metadata["contract"]) != metadata["identity"]
    ):
        raise MismatchError("pseudo-label provenance manifest identity mismatch")
    path = target_dir / "targets.parquet"
    if _sha256(path) != metadata["target_sha256"]:
        raise MismatchError("pseudo-label target checksum mismatch")
    summaries, identities = {}, {}
    for fold in (0, 1):
        summary, _, sha = teacher.trained(f"f{fold}", epochs)
        if metadata["contract"]["checkpoints"][f"f{fold}"] != sha:
            raise MismatchError("pseudo-label teacher checkpoint changed")
        summaries[f"f{fold}"] = summary
        identities[f"f{fold}"] = sha
    current = pool_target_contract(
        pool_meta,
        summaries,
        identities,
        epochs=epochs,
        shard_size=metadata["contract"]["shard_size"],
    )
    if current != metadata["contract"]:
        raise MismatchError(
            "pseudo-label provenance scoring code, teacher fingerprint or recipe changed"
        )
    table = pl.read_parquet(path)
    validate_augmented_teacher(frame, table, summaries)
    aligned = (
        frame.select("query_id", "product_id")
        .with_row_index("_order")
        .join(
            table.select("query_id", "product_id", "teacher_score"),
            on=["query_id", "product_id"],
            how="left",
        )
        .sort("_order")
    )
    return aligned["teacher_score"].to_numpy(), metadata


def trace_runtime_identity():
    """Pin upstream source and installed dependency versions without importing torch."""
    import importlib.metadata
    import platform

    source_names = (
        "student.py",
        "serving.py",
        "text.py",
        "ltr.py",
        "retrieval_lexical.py",
        "retrieval_dense.py",
        "dense_query.py",
    )
    sources = {name: _sha256(Path(__file__).parent / name) for name in source_names}
    versions = {}
    for name in (
        "numpy",
        "polars",
        "bm25s",
        "PyStemmer",
        "lightgbm",
        "faiss-cpu",
        "onnxruntime",
        "tokenizers",
        "torch",
        "transformers",
        "sentence-transformers",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"sources_sha256": sources, "versions": versions, "python": platform.python_version()}


def freeze_serving_trace(
    bundle: str | Path,
    directory: str | Path,
    *,
    max_minutes=None,
    max_queries: int | None = None,
    k: int | None = None,
) -> bool:
    """Freeze exact pre-CE candidate IDs/docs/order from the deployed engine, dev-only.

    max_queries creates an explicitly marked pilot trace; it cannot be mistaken for full dev.
    k overrides are labeled deployment operating-point ablations and never refit any model.
    """
    import polars as pl

    from esci_search import jobs, runs, serving

    _threads(2)
    budget = jobs.Budget(max_minutes)
    bundle, directory = Path(bundle), Path(directory)
    source_sha = _sha256(bundle / "manifest.json")
    queries = (
        runs.candidates("dev").select("query_id", "query", "query_norm").unique().sort("query_id")
    )
    total_queries = queries.height
    if max_queries is not None:
        if max_queries < 1:
            raise ValueError("max_queries must be positive")
        queries = queries.head(max_queries)
    contract = {
        "bundle_manifest_sha256": source_sha,
        "bundle_path": str(bundle.resolve()),
        "split": "dev",
        "query_sha256": _digest(queries.to_dicts()),
        "query_ids": queries["query_id"].to_list(),
        "k_override": k,
        "n_queries": queries.height,
        "full_dev_queries": total_queries,
        "scope": "full-dev" if queries.height == total_queries else "pilot-only",
        "runtime_identity": trace_runtime_identity(),
    }
    identity = _digest(contract)
    manifest_path = directory / "trace.json"
    if manifest_path.exists():
        _, previous = load_serving_trace(directory)
        if previous["identity"] != identity:
            raise MismatchError("immutable serving trace has another bundle/query/operating point")
        return True
    progress_path = directory / "progress.json"
    state = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if progress_path.exists()
        else {"identity": identity, "shards": {}}
    )
    if state["identity"] != identity:
        raise MismatchError("partial serving trace has another bundle/query/operating point")
    if budget.expired():
        return False
    engine = serving.load_engine(bundle)
    contract["bundle_id"] = engine.bundle_id
    # Bundle ID is derived from the already pinned manifest; it is metadata, not another key.
    parts, empty_queries = [], []
    for i, (qid, query, norm) in enumerate(queries.iter_rows()):
        path = directory / "shards" / f"{i:06d}.parquet"
        digest = state["shards"].get(path.name)
        if digest:
            if not path.is_file() or _sha256(path) != digest:
                raise MismatchError("serving candidate trace shard checksum mismatch")
            table = pl.read_parquet(path)
        else:
            if budget.expired():
                return False
            candidates = engine.rerank_candidates(query, k=k)
            table = pl.DataFrame(
                {
                    "query_id": pl.Series([qid] * len(candidates), dtype=pl.Int64),
                    "query_norm": pl.Series([norm] * len(candidates), dtype=pl.String),
                    "query": pl.Series([row["query"] for row in candidates], dtype=pl.String),
                    "product_id": pl.Series(
                        [row["product_id"] for row in candidates], dtype=pl.String
                    ),
                    "doc": pl.Series([row["doc"] for row in candidates], dtype=pl.String),
                    "rank": pl.Series(range(1, len(candidates) + 1), dtype=pl.Int32),
                    "upstream_score": pl.Series(
                        [row["score"] for row in candidates], dtype=pl.Float64
                    ),
                }
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".parquet.part")
            table.write_parquet(temporary, compression="zstd")
            os.replace(temporary, path)
            state["shards"][path.name] = _sha256(path)
            _json(progress_path, state)
        if table.is_empty():
            empty_queries.append(qid)
        parts.append(table)
    frame = pl.concat(parts)
    path = directory / "pairs.parquet"
    temporary = path.with_suffix(".parquet.part")
    frame.write_parquet(temporary, compression="zstd")
    os.replace(temporary, path)
    _json(
        manifest_path,
        {
            "format": "esci-serving-trace-v1",
            "identity": identity,
            "contract": {k: v for k, v in contract.items() if k != "bundle_id"},
            "bundle_id": engine.bundle_id,
            "pairs_sha256": _sha256(path),
            "n_pairs": frame.height,
            "empty_queries": empty_queries,
            "batching": "one query's exact engine pre-CE ordered candidates per batch",
        },
    )
    return True


def load_serving_trace(directory: str | Path):
    import polars as pl

    directory = Path(directory)
    metadata = json.loads((directory / "trace.json").read_text(encoding="utf-8"))
    if metadata.get("format") != "esci-serving-trace-v1" or metadata["contract"]["split"] != "dev":
        raise MismatchError("only checked dev serving traces are accepted")
    if metadata["contract"].get("runtime_identity") != trace_runtime_identity():
        raise MismatchError(
            "serving trace upstream code/runtime identity changed or was not recorded"
        )
    if (
        _digest(metadata["contract"]) != metadata["identity"]
        or _sha256(directory / "pairs.parquet") != metadata["pairs_sha256"]
    ):
        raise MismatchError("serving trace identity or parquet checksum mismatch")
    frame = pl.read_parquet(directory / "pairs.parquet").sort("query_id", "rank")
    keys = ["query_id", "product_id"]
    if (
        frame.height != metadata["n_pairs"]
        or frame.select(pl.struct(keys).is_duplicated().any()).item()
    ):
        raise MismatchError("serving trace row count or candidate key mismatch")
    for group in frame.partition_by("query_id", maintain_order=True):
        if group["rank"].to_list() != list(range(1, group.height + 1)):
            raise MismatchError("serving trace order/ranks are not consecutive")
    return frame, metadata


def quantization_gate(
    trace_dir: str | Path,
    export_dir: str | Path,
    output: str | Path,
    *,
    raw_dcg_margin: float,
    margin: float | None = None,
    B=10_000,
    max_minutes=None,
    threads=2,
) -> bool:
    """Resumable actual-serving-batch fp32/int8 comparison, dev only; explicit margin required."""
    import polars as pl

    from esci_search import jobs, runs

    if not math.isfinite(raw_dcg_margin) or raw_dcg_margin <= 0:
        raise ValueError("positive finite raw DCG equivalence margin required")
    if margin is not None and (not math.isfinite(margin) or margin <= 0):
        raise ValueError("positive finite proxy nDCG margin required when supplied")

    budget = jobs.Budget(max_minutes)
    frame, trace = load_serving_trace(trace_dir)
    if frame.is_empty():
        raise ValueError("quantization trace returned no candidates")
    fp32, int8 = (
        OnnxScorer(export_dir, quantized=False, threads=threads),
        OnnxScorer(export_dir, quantized=True, threads=threads),
    )
    identity = _digest(
        {
            "trace": trace["identity"],
            "pairs": trace["pairs_sha256"],
            "fp32": fp32.model_sha256,
            "int8": int8.model_sha256,
            "max_length": fp32.metadata["max_length"],
            "threads": threads,
        }
    )
    parts = []
    for group in frame.partition_by("query_id", maintain_order=True):
        qid = int(group["query_id"][0])
        block_scores = {}
        for precision, scorer in (("fp32", fp32), ("int8", int8)):

            def compute(rows, group=group, scorer=scorer):
                if len(rows) != group.height:
                    raise ValueError(
                        "serving batch must never be split for quantization comparison"
                    )
                return scorer.score_pairs(
                    group["query"].to_list(), group["doc"].to_list(), batch_size=group.height
                )

            done, values = cached_scores(
                Path(trace_dir) / "quantization-cache" / identity[:20] / f"{qid}-{precision}",
                identity,
                group.height,
                compute,
                shard_size=group.height,
                budget=budget,
            )
            if not done:
                return False
            block_scores[f"score_{precision}"] = values
        parts.append(
            group.with_columns(*[pl.Series(name, values) for name, values in block_scores.items()])
        )
    scored = pl.concat(parts)
    queries = (
        runs.candidates("dev")
        .select("query_id", "query_norm")
        .unique()
        .filter(pl.col("query_id").is_in(trace["contract"]["query_ids"]))
    )
    report = quantization_metrics(
        scored,
        runs.labels("dev"),
        margin=margin,
        raw_dcg_margin=raw_dcg_margin,
        B=B,
        queries=queries,
    )
    report.update(
        trace_identity=trace["identity"],
        trace_scope=trace["contract"]["scope"],
        empty_queries=len(trace["empty_queries"]),
        model_provenance=fp32.metadata["provenance"],
        fp32_sha256=fp32.model_sha256,
        int8_sha256=int8.model_sha256,
        max_length=fp32.metadata["max_length"],
        interpretation="dev exploratory gate unless this margin/model/candidate procedure was registered prospectively",
    )
    _json(Path(output), report)
    return True


def shared_unknown_dcg_bounds(scored, qrels, *, k=10, queries=None):
    """Sharp DCG(int8)-DCG(fp32) bounds with ONE shared grade per unknown product.

    Each exposure coefficient is obtained from evaluator.expected_dcg on basis gains. Thus
    this diagnostic shares the evaluator's discounts/tie handling, including ties crossing K.
    Unknown product grades independently range [0,1], but a product has the SAME grade in both
    rankings. Endpoint-per-ranking DCG bounds do not provide this coupled difference bound.
    """
    import polars as pl

    from esci_search import evaluator

    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("positive integer DCG cutoff required")
    keys = ["query_id", "product_id"]
    if (
        scored.select(pl.struct(keys).is_duplicated().any()).item()
        or qrels.select(pl.struct(keys).is_duplicated().any()).item()
    ):
        raise ValueError("duplicate candidate or judgment keys")
    if not np.isfinite(scored.select("score_fp32", "score_int8").to_numpy()).all():
        raise ValueError("finite paired scores required")
    gains = evaluator.GAINS["linear_corrected"]
    if any(label not in gains for label in qrels["esci_label"]):
        raise ValueError("unknown human relevance grade")
    labels = {
        (row["query_id"], row["product_id"]): gains[row["esci_label"]]
        for row in qrels.iter_rows(named=True)
    }
    scope = (
        scored.select("query_id", "query_norm").unique()
        if queries is None
        else queries.select("query_id", "query_norm").unique()
    )
    records = {
        qid: {
            "query_id": qid,
            "query_norm": norm,
            "delta_lower": 0.0,
            "delta_upper": 0.0,
            "known_delta": 0.0,
            "n_unknown": 0,
        }
        for qid, norm in scope.iter_rows()
    }
    for group in scored.partition_by("query_id", maintain_order=True):
        qid = group["query_id"][0]
        n = group.height
        exposure = {}
        for precision in ("fp32", "int8"):
            scores = group[f"score_{precision}"].to_list()
            coefficients = []
            for i in range(n):
                basis = np.zeros(n, dtype=np.float64)
                basis[i] = 1.0
                coefficients.append(evaluator.expected_dcg(scores, basis, k))
            exposure[precision] = np.asarray(coefficients)
        diff = exposure["int8"] - exposure["fp32"]
        known = np.array([(qid, pid) in labels for pid in group["product_id"]])
        base = sum(
            float(d) * labels[(qid, pid)]
            for d, pid, present in zip(diff, group["product_id"], known, strict=True)
            if present
        )
        records[qid].update(
            delta_lower=base + float(np.minimum(diff[~known], 0).sum()),
            delta_upper=base + float(np.maximum(diff[~known], 0).sum()),
            known_delta=base,
            n_unknown=int((~known).sum()),
        )
    return pl.DataFrame(list(records.values())).sort("query_id")


def quantization_metrics(
    scored,
    qrels,
    *,
    margin: float | None = None,
    raw_dcg_margin: float | None = None,
    B=10_000,
    alpha=0.05,
    queries=None,
) -> dict:
    """Paired cluster TOST on both catalog relevance bounds, using frozen actual CE candidates.

    Missing catalog judgments remain unknown. The same complete candidate set is re-ranked
    independently by fp32/int8; no filtering to judged-only inputs changes activation scales.
    Endpoint nDCG-bound TOST is explicitly a proxy. The robust catalog gate uses coupled raw-DCG
    difference bounds and two one-sided tests (an IUT). Protocol-A nDCG TOST remains primary.
    """
    from dataclasses import asdict

    import polars as pl

    from esci_search import evaluator, stats

    keys = ["query_id", "product_id"]
    if scored.select(pl.struct(keys).is_duplicated().any()).item():
        raise ValueError("serving trace has duplicate candidates")
    actual = scored.select("query_id", "query_norm").unique().sort("query_id")
    if actual.height != scored["query_id"].n_unique():
        raise ValueError("one normalized query per serving query ID required")
    qnorm = (
        actual
        if queries is None
        else queries.select("query_id", "query_norm").unique().sort("query_id")
    )
    if (
        qnorm["query_id"].n_unique() != qnorm.height
        or actual.join(qnorm, on=["query_id", "query_norm"], how="anti").height
    ):
        raise ValueError("serving candidate rows disagree with full query scope")
    qrels = qrels.join(qnorm.select("query_id"), on="query_id", how="semi")
    metrics = {}
    for precision in ("fp32", "int8"):
        ranked = (
            scored.select(*keys, pl.col(f"score_{precision}").alias("score"))
            .sort(["query_id", "score", "product_id"], descending=[False, True, False])
            .with_columns(
                pl.int_range(1, pl.len() + 1).over("query_id").cast(pl.Int32).alias("rank")
            )
        )
        metrics[precision] = evaluator.evaluate_retrieval(ranked, qrels, k_list=(10,), dcg_k=10)
    joined = (
        metrics["fp32"]
        .join(metrics["int8"], on="query_id", suffix="_int8")
        .join(qnorm, on="query_id")
        .sort("query_id")
    )
    gates = {}
    if margin is not None:
        for metric in ("ndcg@10_lower", "ndcg@10_upper"):
            a, b = joined[f"{metric}_int8"].to_numpy(), joined[metric].to_numpy()
            gates[metric] = asdict(
                stats.tost(a, b, margin, joined["query_norm"].to_list(), alpha, B=B, seed=0)
            )
    bounds = shared_unknown_dcg_bounds(scored, qrels, k=10, queries=qnorm)
    robust = None
    if raw_dcg_margin is not None:
        lower, upper = bounds["delta_lower"].to_numpy(), bounds["delta_upper"].to_numpy()
        zero = np.zeros(len(lower))
        lo = stats.noninferiority(
            lower, zero, raw_dcg_margin, bounds["query_norm"].to_list(), alpha, B=B, seed=0
        )
        hi = stats.noninferiority(
            -upper, zero, raw_dcg_margin, bounds["query_norm"].to_list(), alpha, B=B, seed=0
        )
        robust = {
            "test": "shared-unknown-delta intersection-union",
            "passed": lo.passed and hi.passed,
            "p_value": max(lo.p_value, hi.p_value),
            "alpha": alpha,
            "margin": raw_dcg_margin,
            "margin_units": "raw DCG@10",
            "mean_delta_lower": float(lower.mean()),
            "mean_delta_upper": float(upper.mean()),
            "lower_confidence_bound": lo.ci_low,
            "upper_confidence_bound": -hi.ci_low,
            "lower_one_sided_test": asdict(lo),
            "negative_upper_one_sided_test": asdict(hi),
        }
    return {
        "split": "dev",
        "gain_table": "linear_corrected",
        "n_queries": joined.height,
        "scope": "actual serving candidate set/order/batching; unknown relevance reported as bounds",
        "margin": margin,
        "proxy_margin_units": "judged-normalized nDCG@10 endpoint proxy",
        "bootstrap_replicates": B,
        "gates": gates,
        "proxy_endpoints_equivalent": all(g["passed"] for g in gates.values()) if gates else None,
        "proxy_warning": "equivalent all-zero/all-Exact endpoints do not establish shared-unknown-label equivalence",
        "robust_catalog_gate": robust,
        "shared_unknown_raw_dcg_bounds": {
            "mean_lower": float(bounds["delta_lower"].mean()),
            "mean_upper": float(bounds["delta_upper"].mean()),
            "k": 10,
        },
        "fp32": evaluator.aggregate(metrics["fp32"]),
        "int8": evaluator.aggregate(metrics["int8"]),
    }


def protocol_a_quantization_gate(
    variant,
    seed,
    export_dir,
    output,
    *,
    experiment="",
    margin,
    B=10_000,
    max_minutes=None,
    batch_size=20,
    score_tag="",
) -> bool:
    """Original full-judged-list dev nDCG TOST, separate from actual-catalog-batch bounds."""
    from dataclasses import asdict

    from esci_search import evaluator, jobs, runs, stats

    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("positive finite equivalence margin required")

    budget = jobs.Budget(max_minutes)
    for quantized in (False, True):
        if not score(
            variant,
            seed,
            splits=("dev",),
            export_dir=Path(export_dir),
            quantized=quantized,
            experiment=experiment,
            batch_size=batch_size,
            score_tag=score_tag,
            max_minutes=None if max_minutes is None else budget.remaining_s() / 60,
        ):
            return False
    manifest = validate_export(export_dir)
    labels = runs.labels("dev")
    metrics = {}
    for quantized in (False, True):
        name = score_system_name(
            variant,
            seed,
            quantized=quantized,
            experiment=experiment,
            export_metadata=manifest,
            batch_size=batch_size,
            score_tag=score_tag,
        )
        metrics[quantized] = evaluator.evaluate_frame(runs.read_run("A", "dev", name), labels).sort(
            "query_id"
        )
    qnorm = runs.candidates("dev").select("query_id", "query_norm").unique().sort("query_id")
    a, b = metrics[True]["ndcg"].to_numpy(), metrics[False]["ndcg"].to_numpy()
    decision = stats.tost(a, b, margin, qnorm["query_norm"].to_list(), B=B, seed=0)
    _json(
        Path(output),
        {
            "scope": f"Protocol A judged lists, query-by-query chunks of {batch_size}; not actual catalog top-K",
            "batch_size": batch_size,
            "max_length": manifest["max_length"],
            "score_tag": score_tag,
            "split": "dev",
            "gain_table": "linear_corrected",
            "n_queries": len(a),
            "model_provenance": manifest["provenance"],
            "margin": margin,
            "bootstrap_replicates": B,
            "gate": asdict(decision),
            "fp32_ndcg": float(b.mean()),
            "int8_ndcg": float(a.mean()),
            "interpretation": "dev exploratory unless margin/procedure registered prospectively",
        },
    )
    return True


def validate_teacher_half(
    candidates, logits, metadata: dict, summary: dict, *, trained_fold: int, checkpoint_sha256: str
) -> dict:
    """Prove exact held-out-fold coverage and training-query identity before consuming logits."""
    import polars as pl

    from esci_search import leakage, runs, teacher

    if trained_fold not in (0, 1):
        raise ValueError("trained_fold must be 0 or 1")
    if (
        metadata.get("checkpoint_sha256") != checkpoint_sha256
        or metadata.get("variant") != f"f{trained_fold}"
        or metadata.get("split") != "train"
    ):
        raise MismatchError("teacher checkpoint, variant or split does not match cross-fit half")
    keys = ["query_id", "product_id"]
    required = keys + [f"logit_{c.lower()}" for c in teacher.CLASSES]
    if any(c not in logits.columns for c in required):
        raise MismatchError("teacher logits are missing required columns")
    if logits.select(pl.struct(keys).is_duplicated().any()).item():
        raise MismatchError("teacher cross-fit half contains duplicate candidate rows")
    # Recompute folds, rather than trusting a cached fold column supplied by a caller.
    cands = candidates.select(*keys, "query_norm").with_columns(
        pl.Series("fold", [runs.fold_of(q) for q in candidates["query_norm"]])
    )
    joined = logits.join(cands, on=keys, how="left")
    if joined["query_norm"].null_count() or (joined["fold"] == trained_fold).any():
        raise MismatchError("teacher cross-fit half scored an unknown row or its own training fold")
    expected = cands.filter(pl.col("fold") == 1 - trained_fold)
    if logits.height != expected.height or expected.join(logits, on=keys, how="anti").height:
        raise MismatchError("teacher cross-fit half candidate coverage is incomplete")
    trained_on = cands.filter(pl.col("fold") == trained_fold)
    if summary.get("data", {}).get("train_queries_sha256") != teacher.queries_sha256(
        trained_on["query_norm"].to_list()
    ):
        raise MismatchError("teacher training query identity does not match its claimed fold")
    arr = logits.select(required[2:]).to_numpy()
    if not np.isfinite(arr).all():
        raise MismatchError("teacher logits contain null or nonfinite values")
    if metadata.get("n_rows") != logits.height:
        raise MismatchError("teacher cross-fit half metadata row count is stale")
    return leakage.assert_cross_fitted(joined.select("query_norm"), trained_on.select("query_norm"))


def teacher_targets(frame, *, epochs: int = 1) -> tuple[np.ndarray, dict]:
    """Read both checked teacher halves, join in student order; never read test labels."""
    import polars as pl

    from esci_search import teacher

    parts, provenance = [], {}
    for fold in (0, 1):
        variant = f"f{fold}"
        summary, _, checkpoint_sha = teacher.trained(variant, epochs)
        path = teacher.logits_path(variant, "train", epochs)
        metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        digest = _sha256(path)
        if metadata.get("parquet_sha256") != digest:
            raise MismatchError(f"teacher half {variant} parquet checksum mismatch")
        logits = pl.read_parquet(path)
        proof = validate_teacher_half(
            frame, logits, metadata, summary, trained_fold=fold, checkpoint_sha256=checkpoint_sha
        )
        parts.append(
            logits.select("query_id", "product_id").with_columns(
                pl.Series(
                    "teacher_score",
                    teacher.expected_gain(
                        logits.select([f"logit_{c.lower()}" for c in teacher.CLASSES]).to_numpy()
                    ),
                )
            )
        )
        provenance[variant] = {
            "checkpoint_sha256": checkpoint_sha,
            "parquet_sha256": digest,
            "train_fingerprint": summary["fingerprint"],
            "proof": proof,
        }
    joined = (
        frame.select("query_id", "product_id")
        .with_row_index("_order")
        .join(pl.concat(parts), on=["query_id", "product_id"], how="left")
        .sort("_order")
    )
    if joined.height != frame.height or joined["teacher_score"].null_count():
        raise MismatchError("cross-fit teacher halves do not cover the student train candidates")
    return joined["teacher_score"].to_numpy(), provenance


def split_pairs(split: str, *, template: str = TEMPLATE):
    """Student tbc texts, labels for train/dev only, deterministic candidate order."""
    import polars as pl

    from esci_search import runs, text

    if split not in ("train", "dev", "test"):
        raise ValueError("unknown split")
    frame = runs.candidates(split).select("query_id", "product_id", "query", "query_norm")
    if split != "test":
        frame = frame.join(runs.labels(split), on=["query_id", "product_id"], how="left")
        if frame["esci_label"].null_count():
            raise ValueError("candidates missing train/dev labels")
        frame = frame.with_columns(
            pl.col("esci_label").replace_strict(GAINS, return_dtype=pl.Float32).alias("label_gain")
        ).drop("esci_label")
    products = text.product_frame(columns=text.TEMPLATES[template]).select(
        "product_id", text.doc_text_expr(template).alias("doc")
    )
    frame = frame.join(products, on="product_id", how="left").sort("query_id", "product_id")
    if frame["doc"].null_count():
        raise ValueError("candidate is absent from the cleaned catalog")
    return frame


def cached_scores(
    cache_dir: Path,
    identity: str,
    n_rows: int,
    compute: Callable,
    *,
    shard_size: int = 2048,
    budget=None,
) -> tuple[bool, np.ndarray | None]:
    """Atomic score shards with content checksums and a refused foreign identity."""
    if n_rows < 0 or shard_size < 1:
        raise ValueError("nonnegative row count and positive shard size required")
    cache_dir = Path(cache_dir)
    meta_path = cache_dir / "cache.json"
    contract = {"identity": identity, "n_rows": n_rows, "shard_size": shard_size}
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if any(metadata.get(k) != v for k, v in contract.items()):
            raise MismatchError("score cache identity, row count or shard size mismatch")
    else:
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise MismatchError("score cache has untracked files without an identity")
        metadata = {**contract, "shards": {}}
        _json(meta_path, metadata)
    parts = []
    for start in range(0, n_rows, shard_size):
        stop = min(n_rows, start + shard_size)
        name = f"{start:08d}.npy"
        path = cache_dir / name
        checksum = metadata["shards"].get(name)
        if checksum:
            if not path.is_file() or _sha256(path) != checksum:
                raise MismatchError(f"score cache checksum mismatch or corrupt shard {name}")
            try:
                values = np.load(path, allow_pickle=False)
            except (ValueError, OSError) as exc:
                raise MismatchError(f"corrupt score cache shard {name}") from exc
        else:
            if budget is not None and budget.expired():
                return False, None
            values = np.asarray(compute(np.arange(start, stop)), dtype=np.float64)
            if values.shape != (stop - start,) or not np.isfinite(values).all():
                raise ValueError("scorer must return one finite scalar per row")
            temp = path.with_name(name + ".part")
            with temp.open("wb") as stream:
                np.save(stream, values, allow_pickle=False)
            os.replace(temp, path)
            metadata["shards"][name] = _sha256(path)
            _json(meta_path, metadata)
        if values.shape != (stop - start,) or not np.isfinite(values).all():
            raise MismatchError(f"corrupt score cache shape or values in {name}")
        parts.append(values)
    return True, np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)


def _resolve_source(source: str | Path) -> Path:
    path = Path(source)
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import hf_hub_download

    # snapshot_download(local_files_only=True) in newer hub versions requires the entire repo
    # (including unrelated Flax/OpenVINO exports) to be cached. Resolve the exact config instead;
    # _source_identity and from_pretrained then require our actual local weights/tokenizer.
    return Path(
        hf_hub_download(
            str(source),
            "config.json",
            revision=MODEL_REVISION if str(source) == MODEL_ID else None,
            local_files_only=True,
        )
    ).parent


def _source_identity(path: Path) -> dict:
    names = (
        "config.json",
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    )
    assets = {name: _sha256(path / name) for name in names if (path / name).is_file()}
    for item in sorted(path.glob("model-*.safetensors")):
        assets[item.name] = _sha256(item)
    if "config.json" not in assets or not any(n.endswith((".safetensors", ".bin")) for n in assets):
        raise ValueError(f"source is missing model config/weights: {path}")
    return {"sha256": _digest(assets), "files": assets}


def model_dir(variant: str, seed: int, *, smoke: bool = False, experiment: str = "") -> Path:
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError("variant must be distilled|label and seed 1|2|3")
    if experiment and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", experiment):
        raise ValueError("experiment must be a lowercase safe name of at most 64 characters")
    suffix = f"-{experiment}" if experiment else ""
    return config.models_dir() / "L7" / f"{variant}-s{seed}{suffix}{'-smoke' if smoke else ''}"


def system_name(variant: str, seed: int, *, quantized: bool = False, experiment: str = "") -> str:
    suffix = f"-{experiment}" if experiment else ""
    return f"L7-{'distilled' if variant == 'distilled' else 'label-twin'}-s{seed}{suffix}{'-int8' if quantized else ''}"


def score_system_name(
    variant: str,
    seed: int,
    *,
    experiment: str = "",
    export_metadata: dict | None = None,
    quantized: bool = False,
    batch_size: int = 20,
    score_tag: str = "",
) -> str:
    """Keep canonical HF64 runs while separating every exported operating point."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if score_tag and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", score_tag):
        raise ValueError("score_tag must be a lowercase safe name of at most 64 characters")
    name = system_name(variant, seed, experiment=experiment)
    if export_metadata is not None:
        name += f"-onnx-l{export_metadata['max_length']}-b{batch_size}-{'int8' if quantized else 'fp32'}"
    else:
        if quantized:
            raise ValueError("int8 scoring requires export metadata")
        if batch_size != 20:
            name += f"-hf-l{MAX_LEN}-b{batch_size}-fp32"
    return name + (f"-{score_tag}" if score_tag else "")


def trained(variant: str, seed: int, *, experiment: str = "") -> tuple[dict, Path]:
    directory = model_dir(variant, seed, experiment=experiment)
    summary = json.loads((directory / "train_summary.json").read_text(encoding="utf-8"))
    final = directory / "final"
    if summary.get("status") != "complete" or summary.get("smoke"):
        raise MismatchError("only completed full student training may be scored/exported as L7")
    if summary.get("source_final") != _source_identity(final):
        raise MismatchError("trained student final weights/tokenizer checksum mismatch")
    return summary, final


def train(
    variant: str,
    seed: int,
    *,
    epochs: int = 1,
    source: str | Path = MODEL_ID,
    batch_size: int = 32,
    lr: float = 2e-5,
    temperature: float = 2.0,
    alpha: float = 0.7,
    teacher_epochs: int = 1,
    objective: str = "kl-bce",
    pool: Path | None = None,
    experiment: str = "",
    template: str = TEMPLATE,
    device: str = "cpu",
    threads: int = 2,
    max_minutes: float | None = None,
    smoke: bool = False,
    max_steps: int | None = None,
    subset_queries: int | None = None,
    save_every: int = 200,
    log: Callable = print,
) -> bool:
    """Resumable matched training. True only after the complete requested experiment finishes.

    Smoke runs live separately and cannot be passed to trained()/scoring. CUDA takes gpu.lock;
    CPU is the explicit default. Optimizer, scheduler, RNG and batch position all resume.
    """
    from esci_search import jobs, text

    execution_started = time.perf_counter()
    execution_started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _threads(threads)
    out = model_dir(variant, seed, smoke=smoke, experiment=experiment)
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if (objective != "kl-bce" or pool is not None or template != TEMPLATE) and not experiment:
        raise ValueError("new objective/augmented pool requires an explicit --experiment name")
    if template not in text.TEMPLATES:
        raise ValueError("unknown shared field template")
    if variant == "distilled" and objective not in ("kl-bce", "margin-mse"):
        raise ValueError("target ablations are explicit label arms; distilled uses KL or MarginMSE")
    if pool is not None and objective == "kl-bce":
        raise ValueError("augmented original experiment uses margin-mse; KL remains judged-only")
    if epochs < 1 or batch_size < 1 or lr <= 0 or not 0 < alpha <= 1 or temperature <= 0:
        raise ValueError("positive training parameters and distilled alpha in (0,1] required")
    if (max_steps is not None or subset_queries is not None) and not smoke:
        raise ValueError("step/query limits require --smoke; partial fits are not completed models")
    if (max_steps is not None and max_steps < 1) or (
        subset_queries is not None and subset_queries < 1
    ):
        raise ValueError("smoke limits must be positive")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    pool_info = None
    if pool is None:
        frame = (
            split_pairs("train")
            if template == TEMPLATE
            else split_pairs("train", template=template)
        )
        targets, teacher_info = (
            teacher_targets(frame, epochs=teacher_epochs)
            if variant == "distilled"
            else (None, None)
        )
    else:
        frame, pool_info = load_pool(
            pool,
            columns=[
                "query_id",
                "product_id",
                "query",
                "query_norm",
                "doc",
                "label_gain",
                "label_weight",
            ],
        )
        _check_train_pool_queries(frame, pool_info)
        targets, teacher_info = (
            augmented_targets(pool, frame, epochs=teacher_epochs)
            if variant == "distilled"
            else (None, None)
        )
        if template != TEMPLATE:
            products = text.product_frame(columns=text.TEMPLATES[template]).select(
                "product_id", text.doc_text_expr(template).alias("doc")
            )
            frame = frame.drop("doc").join(
                products, on="product_id", how="left", maintain_order="left"
            )
    # Check the entire original train pool before reducing smoke rows.
    if smoke:
        selected = sorted(set(frame["query_norm"].to_list()))[: subset_queries or 32]
        import polars as pl

        mask = frame["query_norm"].is_in(selected).to_numpy()
        frame = frame.filter(pl.col("query_norm").is_in(selected))
        if targets is not None:
            targets = targets[mask]
    source_path = _resolve_source(source)
    source_info = _source_identity(source_path)
    if json.loads((source_path / "config.json").read_text())["num_hidden_layers"] != 6:
        raise ValueError("L7 training requires a six-layer MiniLM source")
    queries, docs, groups = (frame[c].to_list() for c in ("query", "doc", "query_norm"))
    batches = query_batches(groups, batch_size=batch_size, seed=seed, epochs=epochs)
    if not batches:
        raise ValueError("student training has no pairs")
    stop_at = min(len(batches), max_steps or len(batches))
    from esci_search import teacher

    recipe = {
        "variant": variant,
        "experiment": experiment,
        "seed": seed,
        "epochs": epochs,
        "source": source_info,
        "batch_size_soft_cap": batch_size,
        "lr": lr,
        "weight_decay": 0.01,
        "temperature": temperature,
        "alpha": alpha if variant == "distilled" else 0,
        "max_length": MAX_LEN,
        "template": template,
        "loss": objective,
        "classifier_initialization": "fresh normal head for all target ablations"
        if objective in ("gain-mse", "binary-bce", "class-ce")
        else "same pretrained scalar head for matched arms",
        "candidate_pool": pool_info or "judged-only; identical train candidates in both arms",
        "teacher": teacher_info,
        "stop_at": stop_at,
        "smoke": smoke,
        "pairs_sha256": hashlib.sha256(
            frame.select("query_id", "product_id", "label_gain").write_csv().encode()
        ).hexdigest(),
        "texts_sha256": teacher.texts_sha256(queries, docs),
        "batch_order_sha256": _digest([b.tolist() for b in batches]),
        "code_sha256": _sha256(Path(__file__)),
    }
    fingerprint = _digest(recipe)
    summary_path = out / "train_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("fingerprint") != fingerprint:
            raise MismatchError(
                "completed student training has another config/data/source identity"
            )
        if summary.get("source_final") != _source_identity(out / "final"):
            raise MismatchError("completed student final model has changed")
        return True
    if budget.expired():
        return False
    manager = contextlib.nullcontext()
    if device == "cuda":
        from esci_search import gpu

        manager = gpu.lock(
            f"L7 train {variant} s{seed}",
            wait_minutes=0,
            expected_minutes=min(60.0, budget.remaining_s() / 60),
        )
    with manager:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )

        torch.set_num_threads(threads)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        tokenizer = AutoTokenizer.from_pretrained(str(source_path), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(source_path),
            num_labels=4 if objective == "class-ce" else 1,
            ignore_mismatched_sizes=objective == "class-ce",
            **(
                {
                    "id2label": dict(enumerate(("E", "S", "C", "I"))),
                    "label2id": {c: i for i, c in enumerate(("E", "S", "C", "I"))},
                }
                if objective == "class-ce"
                else {}
            ),
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        ).to(device)
        if objective in ("gain-mse", "binary-bce", "class-ce"):
            # Avoid comparing a retained MS-MARCO head against a freshly initialized class
            # head when attributing differences to the target representation.
            torch.nn.init.normal_(
                model.classifier.weight, mean=0.0, std=model.config.initializer_range
            )
            if model.classifier.bias is not None:
                torch.nn.init.zeros_(model.classifier.bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * stop_at), stop_at)
        checkpoint = out / "checkpoint.pt"
        state = {"step": 0, "losses": []}
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["fingerprint"] != fingerprint:
                raise MismatchError("student checkpoint has another config/data/source identity")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            torch.set_rng_state(saved["rng"])
            if device == "cuda" and saved.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(saved["cuda_rng"])
            state = saved["state"]

        previous_sessions = list(state.get("execution_sessions", []))
        started_step = state["step"]
        if device == "cuda":
            torch.cuda.synchronize()
        loop_started = time.perf_counter()
        setup_seconds = loop_started - execution_started

        def execution_session():
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - loop_started
            n_pairs = sum(len(b) for b in batches[started_step : state["step"]])
            return {
                "started_utc": execution_started_utc,
                "started_step": started_step,
                "ended_step": state["step"],
                "n_pairs": n_pairs,
                "device": device,
                "threads": threads,
                "setup_wall_seconds": setup_seconds,
                "loop_wall_seconds": elapsed,
                "steps_per_second": (state["step"] - started_step) / elapsed if elapsed else None,
                "pairs_per_second": n_pairs / elapsed if elapsed else None,
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()
                if device == "cuda"
                else None,
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved()
                if device == "cuda"
                else None,
                "scope": "loop includes tokenization, transfers, optimization and intervening checkpoints; setup includes input validation/model/checkpoint loading; final serialization excluded",
            }

        def save():
            state["execution_sessions"] = previous_sessions + [execution_session()]
            out.mkdir(parents=True, exist_ok=True)
            temp = checkpoint.with_suffix(".pt.part")
            torch.save(
                {
                    "fingerprint": fingerprint,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
                    "state": state,
                },
                temp,
            )
            os.replace(temp, checkpoint)
            _json(
                out / "progress.json",
                {
                    "status": "partial",
                    "step": state["step"],
                    "stop_at": stop_at,
                    "fingerprint": fingerprint,
                    "recipe": recipe,
                    "execution_sessions": state["execution_sessions"],
                },
            )

        model.train()
        gains = frame["label_gain"].to_numpy()
        label_weights = (
            frame["label_weight"].to_numpy()
            if "label_weight" in frame.columns
            else np.ones(frame.height)
        )
        while state["step"] < stop_at:
            if budget.expired():
                save()
                return False
            rows = batches[state["step"]]
            tokens = tokenizer(
                [queries[i] for i in rows],
                [docs[i] for i in rows],
                max_length=MAX_LEN,
                truncation="longest_first",
                padding=True,
                return_tensors="pt",
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**tokens).logits
                scores = logits.reshape(-1)
            if objective in ("gain-mse", "binary-bce", "class-ce"):
                loss = label_objective_loss(
                    logits,
                    torch.as_tensor(gains[rows], device=device),
                    objective,
                    weights=label_weights[rows],
                )
            elif objective == "margin-mse":
                loss = margin_mse_loss(
                    scores,
                    torch.as_tensor(
                        gains[rows] if targets is None else targets[rows], device=device
                    ),
                    [groups[i] for i in rows],
                    weights=label_weights[rows] if variant == "label" else None,
                )
            else:
                loss = distillation_loss(
                    scores,
                    torch.as_tensor(gains[rows], device=device),
                    [groups[i] for i in rows],
                    None if targets is None else torch.as_tensor(targets[rows], device=device),
                    temperature=temperature,
                    alpha=alpha if variant == "distilled" else 0,
                )
            if not torch.isfinite(loss):
                raise RuntimeError("student training loss became nonfinite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            state["step"] += 1
            state["losses"].append(float(loss.detach().cpu()))
            if state["step"] % 100 == 0:
                log(
                    f"[student] {variant} s{seed} step {state['step']}/{stop_at}, loss {float(loss):.5f}"
                )
            if save_every and state["step"] % save_every == 0:
                save()
        final = out / "final"
        state["execution_sessions"] = previous_sessions + [execution_session()]
        final.mkdir(parents=True, exist_ok=True)
        model.cpu().save_pretrained(final, safe_serialization=True)
        tokenizer.model_max_length = MAX_LEN
        tokenizer.save_pretrained(final)
        summary = {
            "status": "complete",
            "variant": variant,
            "experiment": experiment,
            "seed": seed,
            "smoke": smoke,
            "fingerprint": fingerprint,
            "recipe": recipe,
            "steps": state["step"],
            "train_pairs": frame.height,
            "train_queries": len(set(groups)),
            "mean_loss": float(np.mean(state["losses"])),
            "source_final": _source_identity(final),
            "execution_sessions": state["execution_sessions"],
            "provenance": "agent-written",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _json(summary_path, summary)
        _json(
            out / "progress.json",
            {
                "status": "complete",
                "fingerprint": fingerprint,
                "step": state["step"],
                "stop_at": stop_at,
                "smoke": smoke,
                "execution_sessions": state["execution_sessions"],
            },
        )
        log(
            f"[student] completed {'SMOKE ONLY ' if smoke else ''}{variant} s{seed}: {state['step']} steps"
        )
        return True


def _session(path: Path, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def quantization_info(path: Path) -> dict:
    """Inspect graph content: dynamic integer ops, int8 matrices, per-channel weight scales."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path), load_external_data=False)
    ops = [node.op_type for node in model.graph.node]
    tensors = {tensor.name: numpy_helper.to_array(tensor) for tensor in model.graph.initializer}
    weights = {name: arr for name, arr in tensors.items() if arr.dtype == np.int8 and arr.ndim == 2}
    scales = {
        name: arr
        for name, arr in tensors.items()
        if name.endswith("_scale")
        and arr.ndim == 1
        and arr.size > 1
        and np.isfinite(arr).all()
        and (arr > 0).all()
    }
    if not weights or not any(
        op in ("MatMulInteger", "DynamicQuantizeMatMul", "QAttention", "QGemm") for op in ops
    ):
        raise ValueError("model has no dynamic int8 quantized weight matrix/operators")
    if not scales:
        raise ValueError("int8 model has no per-channel weight scales")
    used_weights = {name for node in model.graph.node for name in node.input}
    for name, weight in weights.items():
        base = name.removesuffix("_quantized")
        scale = tensors.get(base + "_scale")
        if name not in used_weights or scale is None:
            raise ValueError(f"int8 weight {name} has no connected operator/weight scale")
        if (
            scale.ndim != 1
            or scale.size != weight.shape[1]
            or not np.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError(f"weight {name} has an invalid per-channel scale shape/value")
    return {
        "int8_weight_matrices": len(weights),
        "per_channel_scales": len(scales),
        "dynamic_quantize_nodes": ops.count("DynamicQuantizeLinear"),
        "per_channel": True,
        "weight_type": "QInt8",
        "method": "dynamic",
    }


def validate_export(directory: str | Path) -> dict:
    """Refuse incomplete, tampered, path-escaping or unsupported deployment exports."""
    directory = Path(directory).resolve()
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise MismatchError("export has no complete valid manifest") from exc
    if (
        manifest.get("format") != "esci-student-onnx-v1"
        or manifest.get("max_length") not in DEPLOYMENT_LENGTHS
    ):
        raise MismatchError("unsupported export format or tokenizer maximum length")
    files = manifest.get("files", {})
    if not {"model.fp32.onnx", "model.int8.onnx", "tokenizer.json", "tokenizer_config.json"} <= set(
        files
    ):
        raise MismatchError("export manifest is missing required assets")
    actual = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    if actual != set(files):
        raise MismatchError("export has missing or untracked assets")
    for name, digest in files.items():
        path = (directory / name).resolve()
        if directory not in path.parents or not path.is_file() or _sha256(path) != digest:
            raise MismatchError(f"export asset checksum mismatch: {name}")
    quant = manifest.get("quantization", {})
    if (
        quant.get("method") != "dynamic"
        or quant.get("weight_type") != "QInt8"
        or quant.get("per_channel") is not True
    ):
        raise MismatchError("export does not declare supported dynamic per-channel int8")
    parity = manifest.get("parity")
    error = parity.get("max_abs_error") if isinstance(parity, dict) else None
    if type(error) not in (int, float) or not math.isfinite(error) or not 0 <= error <= 1e-5:
        raise MismatchError("export has no passing fp32 parity evidence")
    return manifest


class OnnxScorer:
    """Validated tokenizer + CPU ORT model; .score_pairs returns raw scalar logits.

    Batch size and order are caller-controlled: dynamic int8 is batch-sensitive. Serving and
    evaluation should pass exactly one query's candidates per batch (default K=20). Instances
    serialize tokenizer mutation at initialization; subsequent calls only encode and infer.
    """

    def __init__(self, export_dir: str | Path, *, quantized: bool = True, threads: int = 2):
        _threads(threads)
        from tokenizers import Tokenizer

        self.directory = Path(export_dir)
        self.metadata = validate_export(self.directory)
        name = "model.int8.onnx" if quantized else "model.fp32.onnx"
        self.model_sha256 = self.metadata["files"][name]
        self.quantized = quantized
        self.tokenizer = Tokenizer.from_file(str(self.directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(
            max_length=self.metadata["max_length"], strategy="longest_first"
        )
        self.tokenizer.enable_padding(
            pad_id=self.metadata["pad_id"], pad_token=self.metadata["pad_token"]
        )
        self.session = _session(self.directory / name, threads)
        self.inputs = [i.name for i in self.session.get_inputs()]

    def score_pairs(
        self, queries: Sequence[str], docs: Sequence[str], *, batch_size: int = 20
    ) -> np.ndarray:
        if len(queries) != len(docs) or batch_size < 1:
            raise ValueError("equal query/doc counts and positive batch size required")
        if any(not isinstance(x, str) for x in (*queries, *docs)):
            raise ValueError("queries and documents must be strings")
        result = []
        for start in range(0, len(queries), batch_size):
            encodings = self.tokenizer.encode_batch(
                list(
                    zip(
                        queries[start : start + batch_size],
                        docs[start : start + batch_size],
                        strict=True,
                    )
                )
            )
            data = {
                "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.asarray([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.asarray([e.type_ids for e in encodings], dtype=np.int64),
            }
            logits = self.session.run(None, {k: data[k] for k in self.inputs})[0]
            scores = ranking_scores(
                logits, score_kind=self.metadata.get("score_kind", "raw_scalar")
            )
            if len(scores) != len(encodings) or not np.isfinite(scores).all():
                raise RuntimeError("ONNX scorer returned invalid logits")
            result.append(scores.astype(np.float64))
        return np.concatenate(result) if result else np.empty(0, dtype=np.float64)


def export_model(
    source: str | Path,
    out: str | Path,
    *,
    trained_student: bool = False,
    threads: int = 2,
    reduce_range: bool = False,
    max_length: int = MAX_LEN,
) -> dict:
    """CPU-only fixed-opset fp32 + optimized, per-channel dynamic QInt8 immutable export.

    Existing nonempty directories are refused unless they are a valid export of this exact
    source and export recipe. Unfinished builds stay under a .building directory for inspection;
    they cannot be loaded or mistaken for successful exports.
    """
    _threads(threads)
    if max_length not in DEPLOYMENT_LENGTHS:
        raise ValueError(f"deployment max_length must be one of {DEPLOYMENT_LENGTHS}")
    source_path, out = _resolve_source(source), Path(out)
    source_info = _source_identity(source_path)
    provenance = {
        "kind": "pretrained_baseline",
        "source": str(source),
        "source_identity": source_info,
    }
    if trained_student:
        summary_path = source_path.parent / "train_summary.json"
        if not summary_path.is_file():
            raise MismatchError("trained_student requires its completed training summary")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            summary.get("status") != "complete"
            or summary.get("smoke")
            or summary.get("source_final") != source_info
        ):
            raise MismatchError("trained_student source is incomplete, smoke-only or has changed")
        provenance.update(
            kind="trained_distilled_student"
            if summary["variant"] == "distilled"
            else "trained_label_twin",
            training_fingerprint=summary["fingerprint"],
            seed=summary["seed"],
        )
    contract = {
        "source": source_info["sha256"],
        "provenance_kind": provenance["kind"],
        "opset": OPSET,
        "max_length": max_length,
        "reduce_range": reduce_range,
        "code_sha256": _sha256(Path(__file__)),
    }
    identity = _digest(contract)
    if out.exists() and any(out.iterdir()):
        existing = validate_export(out)
        if existing.get("export_identity") != identity:
            raise MismatchError(
                "immutable export already exists with another source/recipe identity"
            )
        return existing
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.transformers.fusion_options import FusionOptions
    from onnxruntime.transformers.optimizer import optimize_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            str(source_path),
            dtype=torch.float32,
            attn_implementation="eager",
            local_files_only=True,
        )
        .cpu()
        .eval()
    )
    if model.config.num_labels not in (1, 4):
        raise ValueError("student runtime expects one scalar or four ESCI-class logits per pair")
    score_kind = "expected_gain" if model.config.num_labels == 4 else "raw_scalar"
    if score_kind == "expected_gain" and [model.config.id2label[i] for i in range(4)] != [
        "E",
        "S",
        "C",
        "I",
    ]:
        raise ValueError("four-class export must declare exact E/S/C/I class order")
    if max_length > model.config.max_position_embeddings:
        raise ValueError("deployment token cap exceeds source model position embeddings")
    tokenizer = AutoTokenizer.from_pretrained(str(source_path), local_files_only=True)
    build = out.with_name(out.name + ".building")
    if build.exists() and any(build.iterdir()):
        raise MismatchError(f"unfinished export exists at {build}; choose another output to retry")
    build.mkdir(parents=True, exist_ok=True)
    tokenizer.model_max_length = max_length
    tokenizer.save_pretrained(build)
    tokens = tokenizer(
        ["red shoes", "usb cable"],
        ["red running shoe", "blue cable adapter"],
        padding=True,
        truncation="longest_first",
        max_length=max_length,
        return_tensors="pt",
    )
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in tokens]

    class Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args):
            return self.inner(**dict(zip(names, args, strict=True))).logits

    wrapper = Wrapper(model).eval()
    raw = build / "raw.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            tuple(tokens[n] for n in names),
            str(raw),
            dynamo=False,
            input_names=names,
            output_names=["logits"],
            opset_version=OPSET,
            dynamic_axes={
                **{n: {0: "batch", 1: "sequence"} for n in names},
                "logits": {0: "batch"},
            },
            do_constant_folding=True,
        )
    # ORT optimizer is the actual deployment path, not an unrecorded optional shortcut.
    fusion = FusionOptions("bert")
    # Keep Q/K/V MatMuls visible: fused Attention uses one tensor scale for its packed weight,
    # whereas this export's contract requires per-channel projection weight quantization.
    fusion.enable_attention = False
    optimized = optimize_model(
        str(raw),
        model_type="bert",
        num_heads=model.config.num_attention_heads,
        hidden_size=model.config.hidden_size,
        opt_level=0,
        optimization_options=fusion,
    )
    fp32 = build / "model.fp32.onnx"
    optimized.save_model_to_file(str(fp32), use_external_data_format=False)
    raw.unlink()
    onnx.checker.check_model(str(fp32))
    fp_session = _session(fp32, threads)
    parity_errors = []
    parity_rows = 0
    probes = [
        (["red", "usb"], ["red shoe", "cable adapter"]),
        (["", "red shoes", "red shoes"], ["", "blue cable " * 40, "red shoe"]),
        (["shoe"], ["red " * 400]),
    ]
    for qs, ds in probes:
        batch = tokenizer(
            qs,
            ds,
            padding=True,
            truncation="longest_first",
            max_length=max_length,
            return_tensors="pt",
        )
        with torch.inference_mode():
            ref = model(**batch).logits.numpy()
        got = fp_session.run(
            None, {i.name: batch[i.name].numpy() for i in fp_session.get_inputs()}
        )[0]
        parity_errors.append(float(np.abs(ref - got).max()))
        parity_rows += len(qs)
    maximum = max(parity_errors)
    if not math.isfinite(maximum) or not 0 <= maximum <= 1e-5:
        raise RuntimeError(f"fp32 ONNX parity failed: max absolute error {maximum:g} > 1e-5")
    quant = build / "model.int8.onnx"
    quantize_dynamic(
        str(fp32),
        str(quant),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=reduce_range,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )
    qinfo = {
        **quantization_info(quant),
        "reduce_range": reduce_range,
        "activation_scale": "dynamic per-tensor; scores depend on batch composition",
    }
    onnx.checker.check_model(str(quant))
    qsession = _session(quant, threads)
    qerrors = []
    for qs, ds in probes:
        batch = tokenizer(
            qs,
            ds,
            padding=True,
            truncation="longest_first",
            max_length=max_length,
            return_tensors="np",
        )
        feed = {i.name: batch[i.name] for i in qsession.get_inputs()}
        qresult = qsession.run(None, feed)[0]
        reference = fp_session.run(None, {i.name: batch[i.name] for i in fp_session.get_inputs()})[
            0
        ]
        if not np.isfinite(qresult).all():
            raise RuntimeError("int8 runtime smoke produced nonfinite logits")
        qerrors.append(float(np.abs(qresult - reference).max()))
    manifest = {
        "format": "esci-student-onnx-v1",
        "export_identity": identity,
        "contract": contract,
        "provenance": provenance,
        "max_length": max_length,
        "training_max_length": summary["recipe"]["max_length"] if trained_student else None,
        "deployment_length_ablation": bool(
            trained_student and summary["recipe"]["max_length"] != max_length
        ),
        "template": summary["recipe"]["template"] if trained_student else TEMPLATE,
        "score_kind": score_kind,
        "classes": ["E", "S", "C", "I"] if score_kind == "expected_gain" else None,
        "score": "float64 expected corrected gain from four raw logits"
        if score_kind == "expected_gain"
        else "raw scalar logit; higher is better",
        "layers": model.config.num_hidden_layers,
        "hidden_size": model.config.hidden_size,
        "pad_id": tokenizer.pad_token_id,
        "pad_token": tokenizer.pad_token,
        "opset": OPSET,
        "input_names": [i.name for i in fp_session.get_inputs()],
        "output_name": "logits",
        "quantization": qinfo,
        "parity": {
            "max_abs_error": maximum,
            "atol": 1e-5,
            "probe_rows": parity_rows,
            "split": "synthetic export probes, no ESCI labels",
        },
        "int8_smoke": {"max_abs_logit_error": max(qerrors), "quality_gate": "not evaluated"},
        "threads": threads,
        "optimizer": "onnxruntime.transformers.optimize_model(bert, opt_level=0, enable_attention=False)",
        "quantizer_default_intermediate_type": "FLOAT (fp32; fused custom operators omit value_info)",
        "versions": {"torch": torch.__version__, "onnx": onnx.__version__},
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {
            p.relative_to(build).as_posix(): _sha256(p) for p in build.rglob("*") if p.is_file()
        },
    }
    _json(build / "manifest.json", manifest)
    validate_export(build)
    if out.exists():
        out.rmdir()  # only an empty output directory is accepted above
    os.replace(build, out)
    return manifest


def score(
    variant: str,
    seed: int,
    *,
    splits: Sequence[str] = ("dev",),
    export_dir: Path | None = None,
    quantized: bool = False,
    threads: int = 2,
    batch_size: int = 20,
    max_minutes: float | None = None,
    experiment: str = "",
    score_tag: str = "",
) -> bool:
    """Write full candidate runs from a completed trained student, query-preserving batches.

    fp32 can score directly from PyTorch; int8 requires a validated matching student export.
    Scores are cached one query at a time to preserve serving's dynamic activation scales.
    Test candidates are permitted, test labels are never opened here.
    """
    import polars as pl

    from esci_search import jobs, runs, teacher

    _threads(threads)
    if not splits or any(s not in ("dev", "test") for s in splits):
        raise ValueError(
            "student score supports dev,test; train features require separate cross-fitting"
        )
    summary, final = trained(variant, seed, experiment=experiment)
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    if quantized and export_dir is None:
        raise ValueError("int8 scoring requires --export-dir")
    scorer = None
    if export_dir is not None:
        scorer = OnnxScorer(export_dir, quantized=quantized, threads=threads)
        if scorer.metadata["provenance"].get("training_fingerprint") != summary["fingerprint"]:
            raise MismatchError("export is not the requested trained student checkpoint")
        model_identity = scorer.model_sha256
        score_kind = scorer.metadata.get("score_kind", "raw_scalar")
        inference_length = scorer.metadata["max_length"]
    else:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        model = (
            AutoModelForSequenceClassification.from_pretrained(
                str(final), local_files_only=True, dtype=torch.float32, attn_implementation="eager"
            )
            .cpu()
            .eval()
        )
        tokenizer = AutoTokenizer.from_pretrained(str(final), local_files_only=True)
        model_identity = summary["source_final"]["sha256"]
        score_kind = "expected_gain" if model.config.num_labels == 4 else "raw_scalar"
        inference_length = summary["recipe"]["max_length"]
    system = score_system_name(
        variant,
        seed,
        quantized=quantized,
        experiment=experiment,
        export_metadata=None if scorer is None else scorer.metadata,
        batch_size=batch_size,
        score_tag=score_tag,
    )
    for split in splits:
        template = summary["recipe"]["template"]
        frame = (
            split_pairs(split) if template == TEMPLATE else split_pairs(split, template=template)
        )
        queries, docs = frame["query"].to_list(), frame["doc"].to_list()
        # Cache by whole query. A shard may contain only one query; scorer splits that query at
        # the serving batch_size so int8 metrics match the exact deployed candidate batching.
        groups = frame.partition_by("query_id", maintain_order=True)
        lengths = [g.height for g in groups]
        offsets = np.cumsum([0] + lengths)
        identity = _digest(
            {
                "model": model_identity,
                "training": summary["fingerprint"],
                "texts": teacher.texts_sha256(queries, docs),
                "pairs": teacher.pairs_sha256(frame),
                "quantized": quantized,
                "batch_size": batch_size,
                "threads": threads,
                "code_sha256": _sha256(Path(__file__)),
            }
        )
        cache = config.artifacts_dir() / "student" / "scores" / f"{system}-{split}"
        # cached_scores stores scalar arrays; each complete query is an atomic independently
        # checksummed cache, so budget expiry never manufactures a complete run file.
        all_scores = []
        for i, (start, stop) in enumerate(itertools.pairwise(offsets)):

            def compute(rows, start=int(start), queries=queries, docs=docs):
                idx = rows + start
                qs, ds = [queries[j] for j in idx], [docs[j] for j in idx]
                if scorer is not None:
                    return scorer.score_pairs(qs, ds, batch_size=batch_size)
                pieces = []
                for begin in range(0, len(qs), batch_size):
                    batch = tokenizer(
                        qs[begin : begin + batch_size],
                        ds[begin : begin + batch_size],
                        truncation="longest_first",
                        max_length=MAX_LEN,
                        padding=True,
                        return_tensors="pt",
                    )
                    with torch.inference_mode():
                        raw = model(**batch).logits.numpy()
                        pieces.append(
                            ranking_scores(
                                raw,
                                score_kind="expected_gain"
                                if model.config.num_labels == 4
                                else "raw_scalar",
                            )
                        )
                return np.concatenate(pieces)

            done, values = cached_scores(
                cache / f"q{i:06d}",
                identity,
                int(stop - start),
                compute,
                shard_size=max(1, int(stop - start)),
                budget=budget,
            )
            if not done:
                return False
            all_scores.append(values)
        result = frame.select("query_id", "product_id").with_columns(
            pl.Series("score", np.concatenate(all_scores), dtype=pl.Float64)
        )
        runs.write_run(
            result,
            protocol="A",
            split=split,
            system=system,
            meta={
                "rung": "L7",
                "seed": seed,
                "description": f"{variant} MiniLM-L6, {template}, {inference_length} tokens, {score_kind}",
                "config": {
                    "training": summary["recipe"],
                    "score_identity": identity,
                    "batch_size": batch_size,
                    "batching": "one query at a time, product_id order",
                    "threads": threads,
                    "quantized": quantized,
                },
                "model_ids": {
                    "checkpoint_sha256": model_identity,
                    "training_fingerprint": summary["fingerprint"],
                },
            },
        )
    return True
