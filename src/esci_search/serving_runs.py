"""Label-free Protocol-B runs through the immutable bundle's actual one-query serving path.

Agent-written. Full CE heads retain cutoff ties. Numeric per-query caches include checked
empty records; source/runtime drift refuses reuse. Timings describe shared offline execution.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import io
import itertools
import json
import math
import os
import platform
import re
import time
from pathlib import Path

from esci_search import config, jobs, runs


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def runtime_identity():
    from esci_search import student

    identity = student.trace_runtime_identity()
    source = Path(__file__).parent
    identity["sources_sha256"].update(
        {
            name: runs._sha256(source / name)
            for name in (
                "serving_runs.py",
                "query_onnx.py",
                "commands/serving_runs.py",
                "runs.py",
                "jobs.py",
                "config.py",
            )
        }
    )
    identity["versions"]["pyarrow"] = importlib.metadata.version("pyarrow")
    return {
        **identity,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "host": platform.node(),
        "observed_cpu_affinity": _affinity(),
    }


def _schema():
    import polars as pl

    return {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64, "rank": pl.Int32}


def _affinity():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    try:
        import ctypes

        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        if ctypes.windll.kernel32.GetProcessAffinityMask(
            ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)
        ):
            return [i for i in range(mask.value.bit_length()) if mask.value & (1 << i)]
    except (AttributeError, OSError):
        pass
    return None


def _inputs(bundle, split, system, max_queries):
    import numpy as np
    import polars as pl

    from esci_search import serving

    manifest = serving.verify_bundle(bundle)
    path = config.prepared_dir() / (
        "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    )
    source_sha = runs._sha256(path)
    # Push projection into the reader: the legacy dev helper materializes label columns
    # before selecting, so it is deliberately not used by this label-free producer.
    source = pl.scan_parquet(path)
    if split == "dev":
        source = source.filter(pl.col("role") == "dev")
    frame = source.select("query_id", "product_id", "query", "query_norm", "source").collect(
        engine="streaming"
    )
    if frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("prepared candidate inputs contain nulls")
    population = frame.select("query_id", "query", "query_norm").unique().sort("query_id")
    if (
        not population.height
        or population["query_id"].n_unique() != population.height
        or not population["query_id"].dtype.is_integer()
    ):
        raise ValueError("prepared query population must be nonempty with unambiguous integer IDs")
    full_queries = population.height
    if max_queries is not None:
        selected = sorted(
            np.random.default_rng(0)
            .choice(full_queries, min(max_queries, full_queries), replace=False)
            .tolist()
        )
        population = population[selected]
    if runs._sha256(path) != source_sha:
        raise ValueError("prepared candidate inputs changed while loading")
    contract = {
        "format": "esci-exact-serving-run-v1",
        "split": split,
        "system": system,
        "bundle_id": manifest["bundle_id"],
        "bundle_manifest_sha256": runs._sha256(Path(bundle) / "manifest.json"),
        "prepared_candidates_sha256": source_sha,
        "candidate_rows_sha256": hashlib.sha256(
            frame.sort("query_id", "product_id").write_csv().encode()
        ).hexdigest(),
        "query_population_sha256": _digest(population.to_dicts()),
        "query_ids": population["query_id"].to_list(),
        "full_query_population": full_queries,
        "scope": "pilot-only" if max_queries is not None else f"full-{split}",
        "pilot_seed": 0 if max_queries is not None else None,
        "max_queries": max_queries,
        "threads": 2,
        "runtime_identity": runtime_identity(),
        "batching": "one actual engine.rank_for_evaluation(query) call per prepared query",
        "score_scope": "full reranked CE head, or full fused pool when CE is absent",
        "labels_read": False,
    }
    return contract, population, manifest


def _numeric(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _validate_frame(frame, qid):
    if dict(frame.schema) != _schema():
        raise ValueError("cached query frame has the wrong Protocol-B schema")
    runs._validate(frame, "B", "dev")  # B validation does not open candidate or label data.
    if frame.height and frame["query_id"].unique().to_list() != [qid]:
        raise ValueError("cached query frame contains an unknown query ID")
    ordered = frame.sort("rank")
    if ordered["rank"].to_list() != list(range(1, frame.height + 1)):
        raise ValueError("query ranks must be positive, unique and contiguous")
    scores = ordered["score"].to_list()
    if any(a < b for a, b in itertools.pairwise(scores)):
        raise ValueError("query score order disagrees with serving rank")
    if any(not pid for pid in frame["product_id"]):
        raise ValueError("empty product ID in serving query frame")


def _validate_record(record, frame, qid, query, norm, identity, manifest):
    if (
        record.get("query_id") != qid
        or record.get("contract_identity") != identity
        or record.get("query_sha256") != _digest([query, norm])
        or record.get("bundle_id") != manifest["bundle_id"]
    ):
        raise ValueError("query record identity mismatch")
    _validate_frame(frame, qid)
    count = record.get("candidates")
    if type(count) is not int or count < 0 or frame.height > count:
        raise ValueError("invalid query candidate count")
    settings = manifest["settings"]
    expected = min(settings["rerank_k"], count) if settings.get("scorer") else count
    if frame.height != expected or record.get("n_rows") != frame.height:
        raise ValueError("query record does not retain the complete served head")
    if record.get("legitimate_empty") is not (frame.height == 0) or (not frame.height and count):
        raise ValueError("empty query requires a legitimate zero-candidate record")
    timings = record.get("timing_ms")
    if (
        not isinstance(timings, dict)
        or "total" not in timings
        or any(not isinstance(k, str) or not _numeric(v) or v < 0 for k, v in timings.items())
    ):
        raise ValueError("query stage timing record is invalid")
    if any(
        not _numeric(record.get(k)) or record[k] < 0 for k in ("offline_wall_ms", "offline_cpu_ms")
    ):
        raise ValueError("query offline timing record is invalid")
    if not isinstance(record.get("fallbacks"), list) or any(
        not isinstance(x, str) for x in record["fallbacks"]
    ):
        raise ValueError("query fallback record is invalid")


def _read_query(cache, saved, qid, query, norm, identity, manifest):
    import polars as pl

    path = cache / "queries" / f"{qid}.parquet"
    record_path = path.with_suffix(".json")
    if not path.is_file() or not record_path.is_file():
        raise ValueError("query cache checksum mismatch")
    parquet_bytes = path.read_bytes()
    record_bytes = record_path.read_bytes()
    if hashlib.sha256(parquet_bytes).hexdigest() != saved.get("parquet_sha256") or hashlib.sha256(
        record_bytes
    ).hexdigest() != saved.get("record_sha256"):
        raise ValueError("query cache checksum mismatch")
    frame = pl.read_parquet(io.BytesIO(parquet_bytes))
    record = json.loads(record_bytes)
    _validate_record(record, frame, qid, query, norm, identity, manifest)
    return frame, record


def _timing(records):
    import numpy as np

    stages = sorted({k for r in records for k in r["timing_ms"]})
    return {
        "scope": "shared offline in-process one-query serving path; no HTTP, isolation or SLA evidence; first query included; asset verification, engine loading and cache I/O excluded",
        "cpu_affinity_enforced": False,
        "observed_cpu_affinity": _affinity(),
        "thread_pools": 2,
        "n_queries": len(records),
        "offline_wall_ms": sum(r["offline_wall_ms"] for r in records),
        "offline_cpu_ms": sum(r["offline_cpu_ms"] for r in records),
        "stage_wall_ms": {
            k: {
                "sum": sum(r["timing_ms"].get(k, 0) for r in records),
                "p50": float(
                    np.percentile([r["timing_ms"][k] for r in records if k in r["timing_ms"]], 50)
                ),
                "p95": float(
                    np.percentile([r["timing_ms"][k] for r in records if k in r["timing_ms"]], 95)
                ),
            }
            for k in stages
        },
        "stage_cpu_scope": "CPU measured for complete query call; per-stage engine measurements are wall time",
    }


def _lock_path(split, system):
    return config.artifacts_dir() / "serving-runs" / "locks" / f"{split}-{system}.lock"


@contextlib.contextmanager
def _writer_lock(path):
    """OS-released nonblocking lock; concurrent callers cannot publish the same system."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("a serving-run writer is already running for this system") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def write_serving_run(
    *, bundle, split, system, max_minutes=None, max_queries=None, cache_dir=None, log=print
):
    if (
        split not in ("dev", "test")
        or not isinstance(system, str)
        or not re.fullmatch(r"B-[A-Za-z0-9][A-Za-z0-9_.-]{0,126}", system)
    ):
        raise ValueError("dev/test and a safe Protocol-B system name are required")
    with _writer_lock(_lock_path(split, system)):
        return _write_serving_run(
            bundle=bundle,
            split=split,
            system=system,
            max_minutes=max_minutes,
            max_queries=max_queries,
            cache_dir=cache_dir,
            log=log,
        )


def _write_serving_run(
    *, bundle, split, system, max_minutes=None, max_queries=None, cache_dir=None, log=print
):
    if split not in ("dev", "test") or not re.fullmatch(
        r"B-[A-Za-z0-9][A-Za-z0-9_.-]{0,126}", system
    ):
        raise ValueError("dev/test and a safe Protocol-B system name are required")
    if max_queries is not None and (
        type(max_queries) is not int or max_queries < 1 or split != "dev" or "pilot" not in system
    ):
        raise ValueError("pilots require dev, positive max_queries and a pilot system name")
    for name in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import polars as pl
    import pyarrow.parquet as pq

    from esci_search import serving

    if max_minutes is not None and (not _numeric(max_minutes) or max_minutes < 0):
        raise ValueError("max_minutes must be finite and nonnegative")
    budget = jobs.Budget(max_minutes)
    contract, population, manifest = _inputs(bundle, split, system, max_queries)
    identity = _digest(contract)
    cache = (
        Path(cache_dir)
        if cache_dir is not None
        else config.artifacts_dir()
        / "serving-runs"
        / ("pilots" if max_queries is not None else split)
        / system
    )
    progress = cache / "progress.json"
    state = (
        json.loads(progress.read_text(encoding="utf-8"))
        if progress.exists()
        else {"identity": identity, "contract": contract, "queries": {}}
    )
    if state.get("identity") != identity or state.get("contract") != contract:
        raise ValueError("serving-run cache contract/source/runtime identity mismatch")
    expected_ids = {str(q) for q in contract["query_ids"]}
    if set(state["queries"]) - expected_ids:
        raise ValueError("serving-run cache contains unknown query IDs")
    if state.get("published") and set(state["queries"]) != expected_ids:
        raise ValueError("completed run has incomplete query coverage")
    output = (
        cache / "pilot-run.parquet"
        if max_queries is not None
        else runs.run_path("B", split, system)
    )
    sidecar = output.with_suffix(".json")
    if (
        (output.exists() or sidecar.exists())
        and not state.get("published")
        and not state.get("publication_pending")
    ):
        raise ValueError("existing serving output has no matching publication identity")
    records, engine = [], None
    for index, (qid, query, norm) in enumerate(population.iter_rows()):
        key = str(qid)
        if key in state["queries"]:
            _, record = _read_query(
                cache, state["queries"][key], qid, query, norm, identity, manifest
            )
        else:
            if budget.expired():
                return False
            if engine is None:
                engine = serving.load_engine(Path(bundle))
            started, cpu_started = time.perf_counter(), time.process_time()
            response = engine.rank_for_evaluation(query)
            wall, cpu = (
                (time.perf_counter() - started) * 1000,
                (time.process_time() - cpu_started) * 1000,
            )
            ranked = response.get("ranked")
            if not isinstance(ranked, list) or any(
                not isinstance(row, dict)
                or not isinstance(row.get("product_id"), str)
                or not _numeric(row.get("score"))
                for row in ranked
            ):
                raise ValueError("invalid actual serving head scores or product IDs")
            frame = pl.DataFrame(
                {
                    "query_id": [qid] * len(ranked),
                    "product_id": [r["product_id"] for r in ranked],
                    "score": [float(r["score"]) for r in ranked],
                    "rank": list(range(1, len(ranked) + 1)),
                },
                schema=_schema(),
            )
            record = {
                "query_id": qid,
                "query_sha256": _digest([query, norm]),
                "contract_identity": identity,
                "bundle_id": response.get("bundle_id"),
                "n_rows": frame.height,
                "legitimate_empty": not bool(frame.height),
                "timing_ms": response.get("timing_ms"),
                "fallbacks": response.get("fallbacks"),
                "candidates": response.get("candidates"),
                "offline_wall_ms": wall,
                "offline_cpu_ms": cpu,
            }
            _validate_record(record, frame, qid, query, norm, identity, manifest)
            path = cache / "queries" / f"{qid}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".parquet.part")
            frame.write_parquet(temporary, compression="zstd")
            os.replace(temporary, path)
            _write(path.with_suffix(".json"), record)
            state["queries"][key] = {
                "parquet_sha256": runs._sha256(path),
                "record_sha256": runs._sha256(path.with_suffix(".json")),
            }
            _write(progress, state)
        records.append(record)
        if (index + 1) % 100 == 0:
            log(f"[serving-run] {system} {index + 1}/{population.height} queries", flush=True)
    if set(state["queries"]) != expected_ids:
        raise ValueError("serving-run query coverage is incomplete")
    current, _, _ = _inputs(bundle, split, system, max_queries)
    if current != contract:
        raise ValueError("serving inputs/runtime changed during scoring")
    if state.get("published"):
        published = state["published"]
        if (
            not output.is_file()
            or not sidecar.is_file()
            or runs._sha256(output) != published["parquet_sha256"]
            or runs._sha256(sidecar) != published["metadata_sha256"]
        ):
            raise ValueError("published serving output is missing or has a checksum mismatch")
        return True
    pending = state.get("publication_pending")
    if (output.exists() or sidecar.exists()) and (
        not pending
        or (output.exists() and runs._sha256(output) != pending["parquet_sha256"])
        or (
            sidecar.exists()
            and json.loads(sidecar.read_text(encoding="utf-8")) != pending["metadata"]
        )
    ):
        raise ValueError("existing serving output does not match this publication identity")
    if budget.expired():
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".parquet.part")
    writer = None
    try:
        for qid, query, norm in population.iter_rows():
            frame, _ = _read_query(
                cache, state["queries"][str(qid)], qid, query, norm, identity, manifest
            )
            arrow = frame.sort("product_id").to_arrow()
            if writer is None:
                writer = pq.ParquetWriter(temporary, arrow.schema, compression="zstd")
            writer.write_table(arrow)
    finally:
        if writer is not None:
            writer.close()
    n_rows = sum(r["n_rows"] for r in records)
    if pq.ParquetFile(temporary).metadata.num_rows != n_rows:
        raise ValueError("published serving row count differs from checked query records")
    metadata = {
        "protocol": "B",
        "split": split,
        "system": system,
        "format": "esci-exact-serving-run-v1",
        "sha256": runs._sha256(temporary),
        "n_rows": n_rows,
        "n_queries": sum(not r["legitimate_empty"] for r in records),
        "complete": True,
        "query_population": population.height,
        "query_ids": contract["query_ids"],
        "empty_query_ids": [r["query_id"] for r in records if r["legitimate_empty"]],
        "scope": contract["scope"],
        "config": contract,
        "identity": identity,
        "query_records_sha256": _digest(state["queries"]),
        "timing": _timing(records),
        "fallback_queries": sum(bool(r["fallbacks"]) for r in records),
        "labels_read": False,
        "provenance": "agent-written",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    state["publication_pending"] = {"parquet_sha256": metadata["sha256"], "metadata": metadata}
    _write(progress, state)
    os.replace(temporary, output)
    _write(sidecar, metadata)
    state["published"] = {
        "parquet_sha256": metadata["sha256"],
        "metadata_sha256": runs._sha256(sidecar),
    }
    state.pop("publication_pending", None)
    _write(progress, state)
    log(f"[serving-run] wrote {output} ({n_rows:,} rows, {population.height} queries)", flush=True)
    return True
