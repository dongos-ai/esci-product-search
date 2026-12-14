"""Affinity-constrained, resumable loopback HTTP release measurements.

Agent-written (2026-10-30). The child is restricted to one verified SMT pair and a Windows
process commit-memory cap. The load generator runs on other CPUs. This is a local host proxy,
not a cloud SLA: OS/other-process interference and filesystem page-cache state remain external.
Only query indices, outcomes and timings are logged. No sealed labels or GPU are used.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
import hashlib
import http.client
import importlib.metadata
import json
import math
import os
import platform
import random
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

_HANDLES = []


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def parse_windows_cores(data: bytes) -> list[list[int]]:
    """Parse RelationProcessorCore EX records; refuse multi-group or malformed layouts."""
    cores, offset = [], 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError("malformed Windows processor topology")
        relation, size = struct.unpack_from("<II", data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError("malformed Windows processor topology size")
        if relation == 0:
            if size < 48:
                raise ValueError("processor core record is truncated")
            groups = struct.unpack_from("<H", data, offset + 30)[0]
            if groups != 1 or size < 32 + 16 * groups:
                raise ValueError("only single-processor-group hosts are supported")
            mask, group = struct.unpack_from("<QH", data, offset + 32)
            if group != 0 or mask == 0:
                raise ValueError("unsupported processor group or empty core")
            cores.append([i for i in range(64) if mask & (1 << i)])
        offset += size
    if not cores:
        raise ValueError("no processor cores returned")
    return cores


def _kernel():
    if sys.platform != "win32":
        raise OSError("this release harness requires Windows affinity/job APIs")
    from ctypes import wintypes as w

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetCurrentProcess.restype = w.HANDLE
    api.GetProcessAffinityMask.argtypes = [
        w.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    api.GetProcessAffinityMask.restype = w.BOOL
    api.SetProcessAffinityMask.argtypes = [w.HANDLE, ctypes.c_size_t]
    api.SetProcessAffinityMask.restype = w.BOOL
    return api


def affinity() -> list[int]:
    api = _kernel()
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not api.GetProcessAffinityMask(
        api.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(system)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return [i for i in range(64) if process.value & (1 << i)]


def pin(cpus: list[int]) -> list[int]:
    if (
        not cpus
        or len(set(cpus)) != len(cpus)
        or any(not isinstance(c, int) or not 0 <= c < 64 for c in cpus)
    ):
        raise ValueError("invalid CPU affinity")
    api = _kernel()
    if not api.SetProcessAffinityMask(api.GetCurrentProcess(), sum(1 << c for c in cpus)):
        raise ctypes.WinError(ctypes.get_last_error())
    actual = affinity()
    if actual != sorted(cpus):
        raise RuntimeError("CPU affinity readback differs from requested mask")
    return actual


def windows_cores() -> list[list[int]]:
    from ctypes import wintypes as w

    api = _kernel()
    api.GetLogicalProcessorInformationEx.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(w.DWORD),
    ]
    api.GetLogicalProcessorInformationEx.restype = w.BOOL
    length = w.DWORD()
    api.GetLogicalProcessorInformationEx(0, None, ctypes.byref(length))
    if not length.value:
        raise ctypes.WinError(ctypes.get_last_error())
    data = ctypes.create_string_buffer(length.value)
    if not api.GetLogicalProcessorInformationEx(0, data, ctypes.byref(length)):
        raise ctypes.WinError(ctypes.get_last_error())
    return parse_windows_cores(data.raw[: length.value])


def choose_sibling_pair(cores, available) -> list[int]:
    pairs = [core for core in cores if len(core) == 2 and set(core) <= set(available)]
    if not pairs:
        raise ValueError("no verified two-thread SMT sibling pair is available")
    return list(max(pairs, key=tuple))


def cap_memory(gib: int = 16) -> dict:
    """Enforce a Windows Job process commit limit; fail instead of claiming an absent cap."""
    from ctypes import wintypes as w

    api = _kernel()

    class Basic(ctypes.Structure):
        _fields_ = [
            ("process_time", ctypes.c_int64),
            ("job_time", ctypes.c_int64),
            ("flags", w.DWORD),
            ("min_ws", ctypes.c_size_t),
            ("max_ws", ctypes.c_size_t),
            ("active", w.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority", w.DWORD),
            ("scheduling", w.DWORD),
        ]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", ctypes.c_uint64 * 6),
            ("process_memory", ctypes.c_size_t),
            ("job_memory", ctypes.c_size_t),
            ("peak_process", ctypes.c_size_t),
            ("peak_job", ctypes.c_size_t),
        ]

    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    api.CreateJobObjectW.restype = w.HANDLE
    api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    api.SetInformationJobObject.restype = w.BOOL
    api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    api.AssignProcessToJobObject.restype = w.BOOL
    api.QueryInformationJobObject.argtypes = [
        w.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        w.DWORD,
        ctypes.c_void_p,
    ]
    api.QueryInformationJobObject.restype = w.BOOL
    handle = api.CreateJobObjectW(None, None)
    info = Extended()
    info.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.process_memory = gib * 1024**3
    if not handle or not api.SetInformationJobObject(
        handle, 9, ctypes.byref(info), ctypes.sizeof(info)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    if not api.AssignProcessToJobObject(handle, api.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())
    check = Extended()
    if not api.QueryInformationJobObject(
        handle, 9, ctypes.byref(check), ctypes.sizeof(check), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    if check.process_memory != info.process_memory or not check.basic.flags & 0x100:
        raise RuntimeError("Windows process-memory cap readback failed")
    _HANDLES.append(handle)
    return {
        "bytes": check.process_memory,
        "kind": "Windows Job process commit limit",
        "enforced": True,
    }


def memory_usage() -> dict:
    """Report only counters the host can measure. The capped HTTP trial still requires Windows."""
    if sys.platform != "win32":
        import resource

        # getrusage reports bytes on macOS and KiB on Linux.
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024}

    from ctypes import wintypes as w

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", w.DWORD),
            ("page_faults", w.DWORD),
            *[
                (name, ctypes.c_size_t)
                for name in (
                    "peak_ws",
                    "ws",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "pagefile",
                    "peak_pagefile",
                    "private",
                )
            ],
        ]

    data = Counters()
    data.cb = ctypes.sizeof(data)
    api = ctypes.WinDLL("psapi", use_last_error=True)
    api.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
    api.GetProcessMemoryInfo.restype = w.BOOL
    kernel = _kernel()
    if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(data), data.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {
        "working_set_bytes": data.ws,
        "peak_working_set_bytes": data.peak_ws,
        "private_commit_bytes": data.private,
        "peak_commit_bytes": data.peak_pagefile,
    }


def thread_environment(threads=2) -> dict:
    values = {
        key: str(threads)
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "POLARS_MAX_THREADS",
            "NUMBA_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    }
    values["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.update(values)
    return values


def request_json(port: int, method: str, path: str, payload=None, *, timeout=10) -> dict:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.perf_counter()
    try:
        body = None if payload is None else json.dumps(payload)
        connection.request(
            method,
            path,
            body=body,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        response = connection.getresponse()
        raw = response.read()
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {"malformed_response": True}
        return {
            "status": response.status,
            "body": data,
            "http_ms": (time.perf_counter() - started) * 1000,
        }
    except (OSError, http.client.HTTPException, TimeoutError) as error:
        return {
            "status": 0,
            "body": {},
            "http_ms": (time.perf_counter() - started) * 1000,
            "transport_error": type(error).__name__,
        }
    finally:
        connection.close()


def poisson_arrivals(count: int, qps: float, seed=0) -> list[float]:
    if not isinstance(count, int) or count < 1 or not math.isfinite(qps) or qps <= 0:
        raise ValueError("positive count and finite positive QPS required")
    rng, total, values = random.Random(seed), 0.0, []
    for _ in range(count):
        total += rng.expovariate(qps)
        values.append(total)
    return values


def read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        values = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line
        ]
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"corrupt raw evidence: {path}") from error
    indices = [row["index"] for row in values]
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate raw evidence request index")
    return sorted(values, key=lambda row: row["index"])


def validate_resume_evidence(root: Path, definitions) -> None:
    """Require committed request bytes and matching CPU-resource accounting before reuse.

    An interrupted write without a complete checkpoint cannot be accounted for safely;
    refuse it instead of inventing CPU cost or silently replaying a changed request set.
    """
    root = Path(root)
    checkpoint_path = root / "summary.json"
    checkpoint = (
        json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
    )
    saved = checkpoint.get("scenarios", {})
    if not isinstance(saved, dict):
        raise TypeError("malformed loadtest checkpoint scenarios")
    names = {row[0] for row in definitions}
    if set(saved) - names:
        raise ValueError("checkpoint contains scenarios outside the replay protocol")
    for name, _mode, _value, count in definitions:
        raw = root / f"{name}.jsonl"
        resources = root / f"{name}-resources.json"
        rows = read_records(raw)
        if any(
            isinstance(r["index"], bool)
            or not isinstance(r["index"], int)
            or not 0 <= r["index"] < count
            for r in rows
        ):
            raise ValueError("raw request indices do not match scenario count")
        previous = saved.get(name)
        if previous is None:
            if rows or (resources.exists() and json.loads(resources.read_text(encoding="utf-8"))):
                raise ValueError("raw/resource evidence has no committed checkpoint")
            continue
        if not raw.is_file() or sha256(raw) != previous.get("raw_sha256"):
            raise ValueError("raw evidence hash differs from committed checkpoint")
        if not resources.is_file() or sha256(resources) != previous.get("resources_sha256"):
            raise ValueError("resource evidence hash differs from committed checkpoint")
        segments = json.loads(resources.read_text(encoding="utf-8"))
        if not isinstance(segments, list):
            raise TypeError("malformed resource accounting")
        observed = collections.Counter(r.get("run_id") for r in rows)
        accounted = {}
        for segment in segments:
            if (
                not isinstance(segment, dict)
                or not isinstance(segment.get("run_id"), str)
                or segment["run_id"] in accounted
                or isinstance(segment.get("offered"), bool)
                or not isinstance(segment.get("offered"), int)
                or segment["offered"] < 0
            ):
                raise ValueError("malformed resource accounting segment")
            for key in ("cpu_seconds", "wall_seconds"):
                value = segment.get(key)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("invalid resource accounting cost")
            accounted[segment["run_id"]] = segment["offered"]
        if dict(observed) != accounted or len(rows) != previous.get("offered"):
            raise ValueError("request/resource accounting disagrees with committed checkpoint")


def _record(port, queries, index, bundle_id, run_id, due=None):
    before = time.perf_counter()
    result = request_json(
        port, "POST", "/search", {"query": queries[index % len(queries)], "k": 10}
    )
    body = result["body"]
    protocol_valid = result["status"] != 200 or (
        body.get("bundle_id") == bundle_id
        and isinstance(body.get("results"), list)
        and isinstance(body.get("timing_ms"), dict)
    )
    timing = body.get("timing_ms", {}) if result["status"] == 200 else {}
    if not isinstance(timing, dict):
        protocol_valid, timing = False, {}
    if not all(
        isinstance(v, (float, int)) and math.isfinite(v) and v >= 0 for v in timing.values()
    ):
        protocol_valid, timing = False, {}
    end = time.perf_counter()
    return {
        "index": index,
        "query_index": index % len(queries),
        "run_id": run_id,
        "status": result["status"],
        "http_ms": result["http_ms"],
        "scheduled_http_ms": max(
            result["http_ms"], (end - (due if due is not None else before)) * 1000
        ),
        "scheduler_lag_ms": max(0, (before - due) * 1000) if due is not None else 0,
        "timing_ms": timing,
        "protocol_valid": protocol_valid,
        "empty_results": not bool(body.get("results")) if result["status"] == 200 else False,
        "fallbacks": body.get("fallbacks", []),
        "transport_error": result.get("transport_error"),
    }


def run_open_loop(
    port,
    queries,
    *,
    qps,
    count,
    seed,
    raw_path,
    bundle_id,
    run_id,
    deadline=None,
    max_inflight=64,
    log=print,
) -> bool:
    """Fixed-seed Poisson arrivals; late clients and rejections remain explicit outcomes."""
    if not queries or max_inflight < 1:
        raise ValueError("nonempty replay queries and positive max_inflight required")
    arrivals = poisson_arrivals(count, qps, seed)
    raw_path = Path(raw_path)
    old = read_records(raw_path)
    done = {row["index"] for row in old}
    if any(i < 0 or i >= count for i in done):
        raise ValueError("raw request indices do not match scenario count")
    todo = [i for i in range(count) if i not in done]
    if not todo:
        return True
    if deadline is not None and time.perf_counter() >= deadline:
        return False
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    origin = time.perf_counter()  # first arrival includes its exponential waiting time
    if done:
        origin -= arrivals[todo[0] - 1] if todo[0] else 0
    pending = set()
    lock = threading.Lock()

    with raw_path.open("a", encoding="utf-8", buffering=1) as stream:

        def save(future):
            row = future.result()
            with lock:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                done.add(row["index"])

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(64, max_inflight)) as pool:
            for index in todo:
                due = origin + arrivals[index]
                while time.perf_counter() < due:
                    if deadline is not None and time.perf_counter() >= deadline:
                        break
                    time.sleep(max(0, min(0.05, due - time.perf_counter())))
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                pending = {f for f in pending if not f.done()}
                if len(pending) >= max_inflight:
                    row = {
                        "index": index,
                        "query_index": index % len(queries),
                        "run_id": run_id,
                        "status": 0,
                        "transport_error": "client_overflow",
                        "http_ms": 0.0,
                        "scheduled_http_ms": 0.0,
                        "timing_ms": {},
                        "empty_results": False,
                        "fallbacks": [],
                        "protocol_valid": False,
                    }
                    with lock:
                        stream.write(json.dumps(row) + "\n")
                        done.add(index)
                else:
                    future = pool.submit(_record, port, queries, index, bundle_id, run_id, due)
                    future.add_done_callback(save)
                    pending.add(future)
                if index % 100 == 99:
                    log(f"[loadtest] {qps:g} QPS offered {index + 1}/{count}")
    return len(done) == count


def run_closed_loop(
    port, queries, *, count, concurrency, raw_path, bundle_id, run_id, deadline=None
):
    old = read_records(Path(raw_path))
    done = {r["index"] for r in old}
    indices = collections.deque(i for i in range(count) if i not in done)
    lock = threading.Lock()
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(raw_path).open("a", encoding="utf-8", buffering=1) as stream:

        def work():
            while True:
                with lock:
                    if not indices or (deadline is not None and time.perf_counter() >= deadline):
                        return
                    index = indices.popleft()
                row = _record(port, queries, index, bundle_id, run_id)
                with lock:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    done.add(index)

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            list(executor.map(lambda _: work(), range(concurrency)))
    return len(done) == count


def _distribution(values, group_ids, bootstrap=1000) -> dict:
    import numpy as np

    if not values:
        return {"n": 0}
    array = np.asarray(values, dtype=float)
    result = {"n": len(array), **{f"p{p}_ms": float(np.percentile(array, p)) for p in (50, 95, 99)}}
    rng = np.random.default_rng(0)
    groups = [array[np.asarray(group_ids) == g] for g in dict.fromkeys(group_ids)]
    draws = []
    for _ in range(bootstrap):
        pieces = []
        for group in groups:
            block = max(1, int(math.sqrt(len(group))))
            starts = rng.integers(0, len(group), size=math.ceil(len(group) / block))
            idx = (starts[:, None] + np.arange(block)[None, :]) % len(group)
            pieces.append(group[idx.ravel()[: len(group)]])
        draws.append(np.percentile(np.concatenate(pieces), (50, 95, 99)))
    if draws:
        interval = np.percentile(draws, [2.5, 97.5], axis=0)
        for i, p in enumerate((50, 95, 99)):
            result[f"p{p}_ci95_ms"] = interval[:, i].tolist()
    return result


def summarize(records, *, cpu_seconds, wall_seconds, bootstrap=1000) -> dict:
    valid = [r for r in records if r["status"] == 200 and r.get("protocol_valid", True)]
    statuses = collections.Counter(str(r["status"]) for r in records)
    result = {
        "offered": len(records),
        "successes": len(valid),
        "statuses": dict(statuses),
        "semantic_errors": sum(
            r["status"] == 200 and not r.get("protocol_valid", True) for r in records
        ),
        "transport_errors": dict(
            collections.Counter(r["transport_error"] for r in records if r.get("transport_error"))
        ),
        "empty_results": sum(r.get("empty_results", False) for r in valid),
        "fallback_requests": sum(bool(r.get("fallbacks")) for r in valid),
        "wall_seconds": wall_seconds,
        "server_cpu_seconds": cpu_seconds,
        "successful_qps": len(valid) / wall_seconds if wall_seconds else None,
        "cpu_ms_per_offered": cpu_seconds * 1000 / len(records) if records else None,
        "cpu_ms_per_success": cpu_seconds * 1000 / len(valid) if valid else None,
        "reserved_2cpu_ms_per_offered": 2 * wall_seconds * 1000 / len(records) if records else None,
        "ci_method": "circular moving-block bootstrap within process-run segments; block=floor(sqrt(n)), B="
        + str(bootstrap),
        "http_success": _distribution(
            [r["http_ms"] for r in valid], [r["run_id"] for r in valid], bootstrap
        ),
        "http_all_responses": _distribution(
            [r["http_ms"] for r in records], [r["run_id"] for r in records], bootstrap
        ),
        "scheduled_to_response_success": _distribution(
            [r["scheduled_http_ms"] for r in valid], [r["run_id"] for r in valid], bootstrap
        ),
        "stage": {},
    }
    for key in sorted({key for r in valid for key in r.get("timing_ms", {})}):
        subset = [r for r in valid if key in r["timing_ms"]]
        result["stage"][key] = _distribution(
            [r["timing_ms"][key] for r in subset], [r["run_id"] for r in subset], bootstrap
        )
    return result


def _worker(bundle, port, cpus, ready_file, memory_gib=16):
    env = thread_environment(2)
    actual = pin(cpus)
    memory_limit = cap_memory(memory_gib)
    before = time.perf_counter()
    import uvicorn
    from threadpoolctl import threadpool_info, threadpool_limits

    from esci_search import serving

    controller = threadpool_limits(limits=2)
    engine = serving.load_engine(Path(bundle))
    controller = threadpool_limits(limits=2)
    import numpy as np

    metadata = {
        "host": platform.node(),
        "processor": platform.processor(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "affinity": actual,
        "verified_smt_siblings": cpus,
        "memory_limit": memory_limit,
        "thread_environment": env,
        "threadpools": threadpool_info(),
        "engine_load_ms": (time.perf_counter() - before) * 1000,
        "bundle_id": engine.bundle_id,
        "serving_source_sha256": sha256(Path(serving.__file__)),
        "torch_loaded": "torch" in sys.modules,
        "timing_clock": vars(time.get_clock_info("perf_counter")),
        "cpu_features": {
            key: bool(value) for key, value in np._core._multiarray_umath.__cpu_features__.items()
        },
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "polars", "lightgbm", "bm25s", "fastapi", "uvicorn")
        },
    }
    if any(pool.get("num_threads", 0) > 2 for pool in metadata["threadpools"]):
        raise RuntimeError("a loaded numeric thread pool exceeds two threads")
    app = serving.create_app(engine)
    original_dense, original_scorer = engine.dense, engine.scorer

    class Failure:
        def search_text(self, *args, **kwargs):
            raise RuntimeError("intentional load-harness dense fault")

        def score_pairs(self, *args, **kwargs):
            raise RuntimeError("intentional load-harness scorer fault")

    @app.get("/__loadtest")
    def diagnostics():
        return {
            "process_cpu_seconds": time.process_time(),
            "memory": memory_usage(),
            "affinity": affinity(),
            "bundle_id": engine.bundle_id,
        }

    @app.post("/__fault")
    def fault(payload: dict):
        if payload.get("component") == "dense":
            engine.dense = Failure() if payload.get("enabled") else original_dense
        elif payload.get("component") == "scorer":
            engine.scorer = Failure() if payload.get("enabled") else original_scorer
        else:
            raise ValueError("unknown fault component")
        return {"ok": True}

    @app.post("/__stop")
    def stop():
        server.should_exit = True
        return {"ok": True}

    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, workers=1, access_log=False, log_level="warning"
        )
    )
    write_json(Path(ready_file), metadata)
    server.run()
    del controller


def validate_http(port, bundle_id, *, dense_enabled=False) -> dict:
    cases = [
        ("empty", {"query": ""}, 422),
        ("blank", {"query": " "}, 400),
        ("cleaned_empty", {"query": "<b></b>"}, 400),
        ("boolean_k", {"query": "shoe", "k": True}, 422),
        ("large_k", {"query": "shoe", "k": 11}, 422),
        ("extra", {"query": "shoe", "extra": 1}, 422),
        ("wrong_type", {"query": 1}, 422),
    ]
    checks = []
    for name, payload, expected in cases:
        response = request_json(port, "POST", "/search", payload)
        checks.append(
            {
                "case": name,
                "expected": expected,
                "actual": response["status"],
                "pass": response["status"] == expected,
            }
        )
    oov = request_json(port, "POST", "/search", {"query": "zzzxqvzzzxqvzzzxqv"})
    oov_results = oov["body"].get("results")
    checks.append(
        {
            "case": "OOV_dense_results" if dense_enabled else "OOV_empty",
            "pass": oov["status"] == 200
            and oov["body"].get("bundle_id") == bundle_id
            and isinstance(oov_results, list)
            and (bool(oov_results) if dense_enabled else oov_results == [])
            and not oov["body"].get("fallbacks"),
            "result_count": len(oov_results) if isinstance(oov_results, list) else None,
            "scope": "dense retrieval can return neighbors for lexically unknown text; no relevance assertion",
        }
    )
    request_json(port, "POST", "/__fault", {"component": "dense", "enabled": True})
    degraded = request_json(port, "POST", "/search", {"query": "red shoes"})
    request_json(port, "POST", "/__fault", {"component": "dense", "enabled": False})
    checks.append(
        {
            "case": "injected_dense_fallback",
            "pass": degraded["status"] == 200 and bool(degraded["body"].get("fallbacks")),
            "fault_injection": True,
        }
    )
    request_json(port, "POST", "/__fault", {"component": "scorer", "enabled": True})
    failed = request_json(port, "POST", "/search", {"query": "red shoes"})
    request_json(port, "POST", "/__fault", {"component": "scorer", "enabled": False})
    recovered = request_json(port, "POST", "/search", {"query": "red shoes"})
    checks.append(
        {
            "case": "scorer_fail_closed_then_recovery",
            "pass": failed["status"] == 500 and recovered["status"] == 200,
            "fault_injection": True,
        }
    )
    result = {
        "bundle_id": bundle_id,
        "checks": checks,
        "all_pass": all(c["pass"] for c in checks),
        "fallback_scope": "synthetic component failures on loaded real bundle, not an observed outage",
    }
    if not result["all_pass"]:
        raise RuntimeError("HTTP release checks failed: " + json.dumps(result))
    return result


def run(
    bundle: Path,
    *,
    requests=1000,
    qps=(1.0, 2.0, 5.0),
    closed_requests=100,
    max_minutes=40,
    resume: Path | None = None,
    bootstrap=1000,
) -> dict:
    """Run or resume deterministic HTTP scenarios; preserve evidence across time-budget exits."""
    thread_environment(2)
    from esci_search import config, runs, serving

    if (
        requests < 1
        or closed_requests < 1
        or not qps
        or len(set(qps)) != len(qps)
        or bootstrap < 1
        or any(not math.isfinite(q) or q <= 0 for q in qps)
    ):
        raise ValueError("positive request counts and QPS required")
    if not math.isfinite(max_minutes) or max_minutes <= 0:
        raise ValueError("positive finite max_minutes required")
    bundle = Path(bundle).resolve()
    manifest = serving.verify_bundle(bundle)
    original_affinity = affinity()
    cores = windows_cores()
    pair = choose_sibling_pair(cores, original_affinity)
    client_cpus = [c for c in original_affinity if c not in pair][:2]
    if not client_cpus:
        raise ValueError("load generator needs CPUs outside the server SMT pair")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]
    root = Path(resume) if resume else config.artifacts_dir() / "loadtest" / run_id
    root.mkdir(parents=True, exist_ok=True)
    query_frame = runs.candidates("dev").select("query_id", "query").unique().sort("query_id")
    queries = query_frame["query"].to_list()
    random.Random(0).shuffle(queries)
    identity = {
        "bundle_id": manifest["bundle_id"],
        "requests": requests,
        "qps": list(qps),
        "closed_requests": closed_requests,
        "bootstrap": bootstrap,
        "server_cpus": pair,
        "client_cpus": client_cpus,
        "query_sha256": hashlib.sha256(json.dumps(queries).encode()).hexdigest(),
        "loadtest_source_sha256": sha256(Path(__file__)),
        "serving_source_sha256": sha256(Path(serving.__file__)),
    }
    job = root / "job.json"
    if job.exists() and json.loads(job.read_text(encoding="utf-8"))["identity"] != identity:
        raise ValueError("resume identity differs; use a fresh job for changed code/data/settings")
    definitions = [(f"closed-c{c}", "closed", c, closed_requests) for c in (1, 2, 5)]
    definitions += [(f"poisson-{q:g}qps", "open", q, requests) for q in qps]
    validate_resume_evidence(root, definitions)
    write_json(
        job,
        {
            "identity": identity,
            "scope": "DONG localhost; two SMT threads of one physical core; no cloud claim",
        },
    )
    deadline = time.perf_counter() + max_minutes * 60
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    port = port_socket.getsockname()[1]
    port_socket.close()
    ready = root / f"worker-{run_id}.json"
    env = os.environ.copy()
    env.update(thread_environment(2))
    command = [
        sys.executable,
        "-m",
        "esci_search.loadtest",
        "--worker",
        "--bundle",
        str(bundle),
        "--port",
        str(port),
        "--cpus",
        ",".join(map(str, pair)),
        "--ready-file",
        str(ready),
    ]
    output = (root / f"worker-{run_id}.log").open("w", encoding="utf-8")
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        env=env,
        stdout=output,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    report = {
        "job": str(root),
        "identity": identity,
        "status": "partial",
        "scenarios": {},
        "minimum_replay_protocol_met": requests >= 1000
        and {1.0, 2.0, 5.0} <= set(qps)
        and closed_requests >= 100,
    }
    try:
        pin(client_cpus)
        while True:
            health = request_json(port, "GET", "/health", timeout=1)
            if health["status"] == 200:
                break
            if process.poll() is not None or time.perf_counter() - started > 180:
                raise RuntimeError(f"loadtest worker failed startup; inspect {output.name}")
            time.sleep(0.1)
        metadata = json.loads(ready.read_text(encoding="utf-8"))
        if (
            metadata["affinity"] != pair
            or metadata["serving_source_sha256"] != identity["serving_source_sha256"]
        ):
            raise RuntimeError("worker resource/source identity mismatch")
        report["worker"] = metadata
        report["process_cold_start_ms"] = (time.perf_counter() - started) * 1000
        first = request_json(port, "POST", "/search", {"query": queries[0], "k": 10})
        report["first_search_http_ms"] = first["http_ms"]
        report["startup_scope"] = "new process; OS filesystem page cache uncontrolled"
        report["http_validation"] = validate_http(
            port, manifest["bundle_id"], dense_enabled=bool(manifest["settings"].get("dense"))
        )
        for query in queries[:20]:
            request_json(port, "POST", "/search", {"query": query, "k": 10})
        for name, mode, value, count in definitions:
            if time.perf_counter() >= deadline:
                break
            path = root / f"{name}.jsonl"
            resources_path = root / f"{name}-resources.json"
            resources = json.loads(resources_path.read_text()) if resources_path.exists() else []
            existing_count = len(read_records(path))
            before = request_json(port, "GET", "/__loadtest")["body"]
            wall = time.perf_counter()
            if mode == "open":
                complete = run_open_loop(
                    port,
                    queries,
                    qps=value,
                    count=count,
                    seed=int(value * 100 + 7),
                    raw_path=path,
                    bundle_id=manifest["bundle_id"],
                    run_id=run_id,
                    deadline=deadline,
                )
            else:
                complete = run_closed_loop(
                    port,
                    queries,
                    count=count,
                    concurrency=value,
                    raw_path=path,
                    bundle_id=manifest["bundle_id"],
                    run_id=run_id,
                    deadline=deadline,
                )
            elapsed = time.perf_counter() - wall
            after = request_json(port, "GET", "/__loadtest")["body"]
            records = read_records(path)
            if len(records) > existing_count:
                resources.append(
                    {
                        "run_id": run_id,
                        "offered": len(records) - existing_count,
                        "cpu_seconds": after["process_cpu_seconds"] - before["process_cpu_seconds"],
                        "wall_seconds": elapsed,
                        "memory": after["memory"],
                        "affinity": after["affinity"],
                    }
                )
            if after["affinity"] != pair:
                raise RuntimeError("server affinity changed during measurement")
            write_json(resources_path, resources)
            result = summarize(
                records,
                cpu_seconds=sum(r["cpu_seconds"] for r in resources),
                wall_seconds=sum(r["wall_seconds"] for r in resources),
                bootstrap=bootstrap,
            )
            result.update(
                {
                    "complete": complete,
                    "mode": mode,
                    "concurrency" if mode == "closed" else "target_qps": value,
                    "raw_path": str(path),
                    "raw_sha256": sha256(path),
                    "resources_sha256": sha256(resources_path),
                    "resources": resources,
                }
            )
            report["scenarios"][name] = result
            write_json(root / "summary.json", report)
            print(
                f"[loadtest] {name}: {result['successes']}/{result['offered']} success, complete={complete}",
                flush=True,
            )
            if not complete:
                break
        if len(report["scenarios"]) == len(definitions) and all(
            s["complete"] for s in report["scenarios"].values()
        ):
            report["status"] = "complete"
        report["limitations"] = [
            "Localhost desktop proxy, not a named cloud deployment or price measurement.",
            "Affinity reserves CPU eligibility, not exclusive ownership against Windows/other processes.",
            "Windows commit-memory cap is 16 GiB; shared filesystem cache and OS scheduling remain external.",
            "Per-stage timings are server wall times; actual CPU is whole-process scenario delta, not per-stage CPU attribution.",
            "Successful-response latency is reported beside rejection rates; fast429 responses never establish SLA success.",
        ]
        write_json(root / "summary.json", report)
        destination = config.results_dir() / "loadtest" / f"{root.name}.json"
        write_json(destination, report)
        print(
            json.dumps(
                {"status": report["status"], "summary": str(destination), "job": str(root)},
                indent=2,
            ),
            flush=True,
        )
        return report
    finally:
        request_json(port, "POST", "/__stop", {}, timeout=1)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
        output.close()
        pin(original_affinity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--ready-file", type=Path, required=True)
    args = parser.parse_args()
    _worker(args.bundle, args.port, [int(c) for c in args.cpus.split(",")], args.ready_file)
