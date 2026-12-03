"""Bounded offline catalog reranking with exact one-query serving batches.

Agent-written. The output contains only the CE head, so raw CE logits never mix numerically
with an upstream ranker's tail. Development judgments are evaluated by a separate command;
this writer never reads labels, including while scoring test candidates.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, jobs, reporting, runs, student, text


def runtime_identity():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "host": platform.node(),
        "processor": platform.processor(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("onnxruntime", "tokenizers", "onnx", "numpy", "polars")
        },
    }


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def rerank_catalog(
    *,
    export_dir,
    system,
    input_system,
    split="dev",
    k=20,
    quantized=True,
    threads=2,
    max_minutes=None,
    max_queries=None,
    pilot_seed=0,
    log=print,
):
    if split not in ("dev", "test"):
        raise ValueError("catalog CE scoring accepts dev/test only")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 200:
        raise ValueError("K must be an integer from 1 through 200")
    if not re.fullmatch(r"B-[A-Za-z0-9][A-Za-z0-9_.-]*", system):
        raise ValueError("use a safe Protocol-B system name")
    if max_queries is not None and (split != "dev" or max_queries < 1 or "pilot" not in system):
        raise ValueError("limited query pilots require dev and an explicit pilot system name")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    source = runs.run_path("B", split, input_system)
    pool, source_sha = reporting.read_run_bytes(source)
    meta = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("sha256") != source_sha:
        raise ValueError("upstream run checksum mismatch")
    runs._validate(pool, "B", split)
    ranks = pool.sort("query_id", "rank").group_by("query_id").agg(pl.col("rank"))
    if any(value != list(range(1, len(value) + 1)) for value in ranks["rank"].to_list()):
        raise ValueError("upstream ranks must be positive, unique and contiguous")
    population = runs.candidates(split).select("query_id", "query").unique().sort("query_id")
    if population["query_id"].n_unique() != population.height:
        raise ValueError("query ID has more than one text")
    if pool.join(population.select("query_id"), on="query_id", how="anti").height:
        raise ValueError("upstream run contains unknown queries")
    if max_queries is not None:
        population = population.sample(n=min(max_queries, population.height), seed=pilot_seed).sort(
            "query_id"
        )
    pool = (
        pool.filter(pl.col("rank") <= k)
        .join(population, on="query_id", how="inner")
        .sort("query_id", "rank")
    )
    scorer = student.OnnxScorer(Path(export_dir), quantized=quantized, threads=threads)
    template = scorer.metadata.get("template", "tbc")
    if template not in text.TEMPLATES:
        raise ValueError("unknown exported field template")
    products = text.product_frame(columns=text.TEMPLATES[template]).filter(
        pl.col("product_id").is_in(pool["product_id"].unique().to_list())
    )
    if (
        pool.select("product_id")
        .unique()
        .join(products.select("product_id"), on="product_id", how="anti")
        .height
    ):
        raise ValueError("upstream candidate is missing from the catalog")
    prepared = config.prepared_dir() / (
        "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    )
    contract = {
        "split": split,
        "system": system,
        "upstream": input_system,
        "upstream_sha256": source_sha,
        "query_sha256": runs._sha256(prepared),
        "catalog_sha256": runs._sha256(text.products_clean_path()),
        "model_sha256": scorer.model_sha256,
        "export": scorer.metadata,
        "quantized": quantized,
        "K": k,
        "threads": threads,
        "template": template,
        "max_queries_pilot": max_queries,
        "pilot_seed": pilot_seed if max_queries is not None else None,
        "pilot_query_ids": population["query_id"].to_list() if max_queries is not None else None,
        "code_sha256": runs._sha256(Path(__file__)),
        "student_code_sha256": runs._sha256(Path(student.__file__)),
        "text_code_sha256": runs._sha256(Path(text.__file__)),
        "runtime_identity": runtime_identity(),
        "batching": "one query's exact ordered upstream top-K, padding longest, batch_size=K",
    }
    identity = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    directory = config.artifacts_dir() / "catalog-rerank" / identity[:24]
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "progress.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {"identity": identity, "shards": {}}
    )
    if state["identity"] != identity:
        raise ValueError("catalog CE cache identity mismatch")
    _write(directory / "contract.json", contract)
    parts = []
    timings = []
    empty = 0
    product_map = {row["product_id"]: row for row in products.iter_rows(named=True)}
    groups = {
        int(group["query_id"][0]): group
        for group in pool.partition_by("query_id", maintain_order=True)
    }
    for index, (qid, query) in enumerate(population.iter_rows()):
        group = groups.get(qid)
        if group is None:
            empty += 1
            continue
        path = directory / f"q{qid}.parquet"
        if path.name in state["shards"]:
            record = state["shards"][path.name]
            if not path.is_file() or runs._sha256(path) != record["sha256"]:
                raise ValueError("catalog CE cached shard checksum mismatch")
            values = pl.read_parquet(path)
        else:
            if budget.expired():
                return False
            clean_query = text.clean_field(query.strip())
            docs = [text.doc_text(product_map[pid], template) for pid in group["product_id"]]
            start = time.perf_counter()
            cpu_start = time.process_time()
            scores = np.asarray(
                scorer.score_pairs([clean_query] * group.height, docs, batch_size=k), dtype=float
            )
            elapsed = (time.perf_counter() - start) * 1000
            cpu = (time.process_time() - cpu_start) * 1000
            if scores.shape != (group.height,) or not np.isfinite(scores).all():
                raise ValueError("invalid catalog CE scalar predictions")
            values = (
                group.select("query_id", "product_id")
                .with_columns(pl.Series("score", scores))
                .sort("score", "product_id", descending=[True, False])
                .with_row_index("rank", offset=1)
                .with_columns(pl.col("rank").cast(pl.Int32))
            )
            temporary = path.with_suffix(".parquet.part")
            values.write_parquet(temporary, compression="zstd")
            temporary.replace(path)
            record = {
                "sha256": runs._sha256(path),
                "ce_wall_ms": elapsed,
                "ce_cpu_ms": cpu,
                "n_pairs": group.height,
            }
            state["shards"][path.name] = record
            _write(state_path, state)
        parts.append(values)
        timings.append(record)
        if (index + 1) % 100 == 0:
            log(f"[catalog CE] {system} {index + 1}/{population.height} queries", flush=True)
    result = (
        pl.concat(parts)
        if parts
        else pl.DataFrame(
            schema={
                "query_id": pl.Int64,
                "product_id": pl.String,
                "score": pl.Float64,
                "rank": pl.Int32,
            }
        )
    )
    elapsed_values = [row["ce_wall_ms"] for row in timings]
    timing = {
        "scope": "offline one-query CE batches only; shared CPU, no affinity or HTTP; includes first scored query",
        "queries_with_candidates": len(timings),
        "cpu_ms_per_nonempty_query": sum(row["ce_cpu_ms"] for row in timings)
        / max(len(timings), 1),
    }
    if elapsed_values:
        timing.update(
            p50_ms=float(np.percentile(elapsed_values, 50)),
            p95_ms=float(np.percentile(elapsed_values, 95)),
            p99_ms=float(np.percentile(elapsed_values, 99)),
        )
    metadata = {
        "rung": "L7",
        "config": contract,
        "candidate_run": input_system,
        "query_population": population.height,
        "empty_queries": empty,
        "model_sha256": scorer.model_sha256,
        "model_provenance": scorer.metadata.get("provenance"),
        "batch_composition": "same query only; upstream top-K in rank order",
        "timing": timing,
        "scope": "limited exploratory dev pilot"
        if max_queries is not None
        else "complete dev/test candidate population",
        "unjudged_policy": "not read or assigned labels by this scoring command",
    }
    if max_queries is not None:
        path = directory / "pilot-run.parquet"
        result.write_parquet(path, compression="zstd")
        _write(
            directory / "pilot.json",
            {
                "protocol": "B",
                "split": "dev",
                "system": system,
                "sha256": runs._sha256(path),
                **metadata,
            },
        )
    else:
        path = runs.write_run(result, protocol="B", split=split, system=system, meta=metadata)
    log(f"[catalog CE] wrote {path} ({result.height:,} rows)", flush=True)
    return True
