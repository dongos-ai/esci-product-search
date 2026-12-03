"""Fixed development operating-grid evidence and prospective selection. Agent-written.

No model or label access occurs on import. Benchmarks use the unchanged serving API and
are local in-process measurements; repeated development screens are selection diagnostics.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import platform
import time
from pathlib import Path

from esci_search import config, serving

FORMAT = "esci-operating-point-selection-v1"
POLICY_SHA = "3611c8f5a665dc4dbf8103229494d304bc841d60132a8e415dd8fa5eaa7a6e03"
SAMPLE_SHA = "aae3546d745482956ba3ad75b8104e5936f4814e696a3365d971db34f5270676"
CLARIFICATION_SHA = "ffaca64e879269a70ffc27ca8eb07427f7573da39eeac146e8b8c1877dcfdeb4"
COORDINATES = set(
    itertools.product(("ltr", "no_ltr"), (10, 20, 50), (32, 64, 128), ("fp32", "int8"))
)
METRICS = ("p95_ms", "protocol_a_ndcg", "clustered_dcg_lower", "clustered_dcg_upper")
_MEMORY_LIMIT = None


class BudgetExpired(TimeoutError):
    """A clean timing-body deadline, distinct from a writer-lock refusal."""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def read_json(raw):
    def refuse(value):
        raise ValueError(f"nonfinite JSON: {value}")

    return json.loads(raw, parse_constant=refuse)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    temporary.replace(path)


class Snapshot:
    """Hash and parse the same captured bytes; recheck every protected source at publish."""

    def __init__(self):
        self.files = {}

    def capture(self, path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        checksum = sha(raw)
        if expected is not None and checksum != expected:
            raise ValueError(f"source checksum differs: {path}")
        if path in self.files and self.files[path] != checksum:
            raise ValueError(f"source changed between reads: {path}")
        self.files[path] = checksum
        return raw

    def pin(self, path, expected):
        path = Path(path).resolve()
        if serving.sha256(path) != expected:
            raise ValueError(f"source checksum differs: {path}")
        if path in self.files and self.files[path] != expected:
            raise ValueError(f"source changed between reads: {path}")
        self.files[path] = expected

    def check(self):
        for path, checksum in self.files.items():
            if serving.sha256(path) != checksum:
                raise ValueError(f"source changed during operation: {path}")


def load_policy(snapshot=None, *, policy_path=None, sample_path=None):
    snapshot = snapshot or Snapshot()
    policy_path = Path(
        policy_path or config.results_dir() / "operating_point_prospective_policy.json"
    )
    sample_path = Path(
        sample_path or config.results_dir() / "completion/operating_point_requests.json"
    )
    policy = read_json(snapshot.capture(policy_path, POLICY_SHA))
    sample = read_json(snapshot.capture(sample_path, SAMPLE_SHA))
    snapshot.capture(
        config.results_dir() / "operating_point_comparison_clarification.json", CLARIFICATION_SHA
    )
    requests = sample.get("requests", [])
    if (
        policy.get("format") != "esci-operating-point-prospective-policy-v1"
        or sample.get("format") != "esci-operating-point-request-sample-v1"
        or sample.get("split") != "dev"
        or sample.get("population_queries") != 4068
        or sample.get("warmup") != 10
        or sample.get("repeats") != 1
        or len(requests) != 256
        or len({r["query_id"] for r in requests}) != 256
        or any(type(r["query_id"]) is not int or not isinstance(r["query"], str) for r in requests)
        or policy["latency"]["grid_request_sample"]["sha256"] != SAMPLE_SHA
    ):
        raise ValueError("fixed policy/request sample differs from the prospective design")
    return policy, sample


def cell_id(cell):
    return digest(
        {k: cell[k] for k in ("upstream", "k", "length", "precision", "bundle_id", "checkpoint")}
    )[:24]


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def _coordinate(c):
    return c["upstream"], c["k"], c["length"], c["precision"]


def validate_cells(cells):
    if len(cells) != 36 or {_coordinate(c) for c in cells} != COORDINATES:
        raise ValueError("exactly36 unique fixed-grid coordinates are required")
    if len({c["cell_id"] for c in cells}) != 36 or len({c["checkpoint"] for c in cells}) != 1:
        raise ValueError("unique cell identities and one shared checkpoint required")
    for c in cells:
        if c["cell_id"] != cell_id(c):
            raise ValueError(
                "cell identity does not bind its bundle/checkpoint/operating condition"
            )
        if c["status"] not in ("pending", "measured", "failed", "refused"):
            raise ValueError("unknown grid attempt status")
        if c.get("timing_scope") != "in_process" or c.get("acceptance_rate") is not None:
            raise ValueError("grid measurements are in-process; no HTTP acceptance claim")
        if not c.get("source_hashes"):
            raise ValueError("source evidence is required even for failed attempts")
        if c["status"] != "measured":
            if any(c.get(k) is not None for k in METRICS):
                raise ValueError("unmeasured/failed/refused metrics must be null")
            if c["status"] != "pending" and not c.get("failure_reason"):
                raise ValueError("resolved failed attempt requires specific failure evidence")
        elif (
            any(not numeric(c.get(k)) or c[k] < 0 for k in METRICS)
            or c["protocol_a_ndcg"] > 1 + 1e-12
            or c["clustered_dcg_upper"] + 1e-12 < c["clustered_dcg_lower"]
            or c.get("failure_reason") is not None
        ):
            raise ValueError("measured metrics must be finite, coherent numeric observations")


def _and(values):
    return False if False in values else (True if all(v is True for v in values) else None)


def _choose(pool):
    best = max(c["clustered_dcg_lower"] for c in pool)
    pool = [c for c in pool if best - c["clustered_dcg_lower"] <= 1e-12]
    best = max(c["clustered_dcg_upper"] for c in pool)
    pool = [c for c in pool if best - c["clustered_dcg_upper"] <= 1e-12]
    return min(
        pool,
        key=lambda c: (
            c["p95_ms"],
            c["k"],
            c["length"],
            c["precision"] != "fp32",
            c["upstream"] != "no_ltr",
            c["cell_id"],
        ),
    )


def delete_ltr_comparisons(cells):
    pairs, same_k = [], []
    measured = [c for c in cells if c["status"] == "measured"]
    for length, precision in itertools.product((32, 64, 128), ("fp32", "int8")):
        group = [c for c in measured if (c["length"], c["precision"]) == (length, precision)]
        candidates = []
        for a, b in itertools.product(
            [c for c in group if c["upstream"] == "ltr"],
            [c for c in group if c["upstream"] == "no_ltr"],
        ):
            denom = (a["p95_ms"] + b["p95_ms"]) / 2
            gap = abs(a["p95_ms"] - b["p95_ms"]) / denom if denom else 0.0
            row = {
                "length": length,
                "precision": precision,
                "ltr_cell_id": a["cell_id"],
                "no_ltr_cell_id": b["cell_id"],
                "k_ltr": a["k"],
                "k_no_ltr": b["k"],
                "p95_ltr": a["p95_ms"],
                "p95_no_ltr": b["p95_ms"],
                "absolute_p95_gap_ms": abs(a["p95_ms"] - b["p95_ms"]),
                "relative_p95_gap": gap,
                "matched_latency": gap <= 0.1,
                "delta_lower_no_ltr_minus_ltr": b["clustered_dcg_lower"] - a["clustered_dcg_lower"],
                "delta_upper_no_ltr_minus_ltr": b["clustered_dcg_upper"] - a["clustered_dcg_upper"],
            }
            candidates.append(row)
            if a["k"] == b["k"]:
                same_k.append(row)
        if candidates:
            pairs.append(
                min(
                    candidates,
                    key=lambda r: (
                        r["relative_p95_gap"],
                        r["k_ltr"],
                        r["k_no_ltr"],
                        r["ltr_cell_id"],
                        r["no_ltr_cell_id"],
                    ),
                )
            )
    return {
        "relative_gap_formula": "abs(a-b)/mean(a,b)",
        "interpolation": False,
        "nearest_observed_pairs": pairs,
        "same_k_pairs": same_k,
    }


def select(cells, *, bm25_lower, bm25_upper, policy=None):
    """Pure policy-derived aggregation. Call evidence.aggregate to verify source artifacts."""
    if policy is None:
        policy, _ = load_policy()
    result = copy.deepcopy(cells)
    validate_cells(result)
    peers = {_coordinate(c): c for c in result}
    for c in result:
        c["goals"] = {"quantization": None, "quality": None, "timing": None}
        if c["status"] != "measured":
            continue
        screens = c["screens"]
        if any(v is not None and type(v) is not bool for v in screens.values()):
            raise ValueError("statistical screen verdicts must be booleans or unidentified null")
        signs = c["clustered_dcg_lower"] > bm25_lower and c["clustered_dcg_upper"] > bm25_upper
        fp32 = peers[(c["upstream"], c["k"], c["length"], "fp32")]
        fp32_goal = fp32["status"] == "measured" and all(
            (
                fp32["screens"].get("teacher_distill") is True,
                fp32["screens"].get("l4_total") is True,
                fp32["clustered_dcg_lower"] > bm25_lower,
                fp32["clustered_dcg_upper"] > bm25_upper,
            )
        )
        quant = (
            None
            if c["precision"] == "fp32"
            else _and([screens.get("a_tost"), screens.get("robust_b")])
        )
        quality = (
            fp32_goal
            if c["precision"] == "fp32"
            else (
                fp32_goal
                and signs
                and screens.get("teacher_total") is True
                and screens.get("l4_total") is True
                and quant is True
            )
        )
        c["goals"] = {
            "quantization": quant,
            "quality": quality,
            "timing": c["p95_ms"] <= policy["latency"]["screen_p95_ms"],
        }
    complete = all(c["status"] != "pending" for c in result)
    eligible = [
        c
        for c in result
        if c["status"] == "measured"
        and (c["precision"] == "fp32" or c["goals"]["quantization"] is True)
    ]
    pool = [c for c in eligible if c["goals"]["quality"] and c["goals"]["timing"]]
    kind = "quality_and_timing"
    if not pool:
        pool, kind = [c for c in eligible if c["goals"]["timing"]], "experimental_quality_failed"
    if not pool:
        pool, kind = (
            [c for c in eligible if c["precision"] == "fp32"],
            "experimental_fp32_timing_failed",
        )
    chosen = _choose(pool) if complete and pool else None
    return {
        "format": FORMAT,
        "split": "dev",
        "status": "complete" if complete else "partial",
        "cells": result,
        "selected_cell_id": chosen["cell_id"] if chosen else None,
        "selection_kind": kind
        if chosen
        else "grid_incomplete"
        if not complete
        else "no_valid_cell",
        "dev_trials": {"grid_cells": 36, "a_inference_conditions": 18},
        "delete_ltr": delete_ltr_comparisons(result),
        "interpretation": "Repeated development selection diagnostics; no confirmatory, HTTP availability or cloud SLA claim",
    }


def runtime_identity():
    from esci_search import serving_runs

    identity = serving_runs.runtime_identity()
    identity["all_source_sha256"] = {
        p.relative_to(config.REPO_ROOT).as_posix(): serving.sha256(p)
        for p in sorted((config.REPO_ROOT / "src").rglob("*.py"))
    }
    identity["platform"] = platform.platform()
    return identity


def _resource_scope():
    from esci_search import loadtest

    actual = loadtest.affinity()
    if len(actual) != 2 or actual not in loadtest.windows_cores():
        raise ValueError("benchmark requires one verified two-thread SMT sibling pair")
    for key in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        if os.environ.get(key) != "2":
            raise ValueError(f"benchmark thread limit differs: {key}")
    if _MEMORY_LIMIT is None:
        raise ValueError("configure_resources must enforce and record the native memory cap first")
    return {
        "affinity": actual,
        "verified_smt_siblings": actual,
        "threads": 2,
        "memory_limit": _MEMORY_LIMIT,
        "host": platform.node(),
        "scope": "shared Windows host; other-process interference remains external",
    }


def configure_resources(cpus, memory_gib):
    """Explicit Windows preflight; call before loading a model, once per benchmark child."""
    from esci_search import loadtest

    global _MEMORY_LIMIT
    for key in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _MEMORY_LIMIT = loadtest.cap_memory(memory_gib)
    loadtest.pin(cpus)
    return _resource_scope()


def _checked_bundle(path, snapshot):
    path = Path(path).resolve()
    manifest = read_json(snapshot.capture(path / "manifest.json"))
    for name, checksum in manifest["assets"].items():
        snapshot.pin(serving._safe_asset(path, name), checksum)
    if serving.verify_bundle(path) != manifest:
        raise ValueError("bundle manifest changed during validation")
    snapshot.check()
    return manifest


def _check_calls(calls, sample, bundle_id):
    expected = sample["requests"][:10] + sample["requests"]
    if len(calls) != len(expected):
        raise ValueError("benchmark lacks exact full call population")
    for i, (row, request) in enumerate(zip(calls, expected, strict=True)):
        response = row["response"]
        if (
            row.get("index") != i
            or row.get("query_id") != request["query_id"]
            or row.get("query_sha256") != digest(request["query"])
            or row.get("warmup") is not (i < 10)
            or response.get("bundle_id") != bundle_id
        ):
            raise ValueError("benchmark actual call order/query/bundle differs")
        if not numeric(response["timing_ms"].get("total")) or response["timing_ms"]["total"] < 0:
            raise ValueError("actual response has invalid total latency")
        if response.get("fallbacks"):
            raise ValueError("benchmark actual path used an unexpected fallback")


def _benchmark_condition(bundle, manifest, cell, snapshot):
    from esci_search import student
    from esci_search.operating_grid_evidence import check_export_recipe

    settings = manifest["settings"]
    if (
        _coordinate(cell) not in COORDINATES
        or settings.get("rerank_k") != cell["k"]
        or settings.get("scorer_quantized") is not (cell["precision"] == "int8")
        or bool(settings.get("ltr")) != (cell["upstream"] == "ltr")
    ):
        raise ValueError("benchmark bundle K/precision/upstream settings differ from the cell")
    export = Path(bundle) / settings["scorer"]
    metadata = read_json(snapshot.capture(export / "manifest.json"))
    if (
        cell.get("export_manifest_sha256") is not None
        and cell["export_manifest_sha256"] != snapshot.files[(export / "manifest.json").resolve()]
    ):
        raise ValueError("benchmark full export-manifest identity differs from its declaration")
    if student.validate_export(export) != metadata:
        raise ValueError("benchmark export changed during validation")
    check_export_recipe(metadata, cell["length"])
    if (
        metadata.get("max_length") != cell["length"]
        or metadata.get("training_max_length") != 64
        or metadata.get("template") != "tbc"
        or metadata.get("score_kind") != "raw_scalar"
        or metadata.get("provenance", {}).get("training_fingerprint") != cell["checkpoint"]
        or metadata["provenance"].get("kind")
        not in ("trained_distilled_student", "trained_label_twin")
    ):
        raise ValueError(
            "benchmark export condition differs from chosen original trained64 checkpoint"
        )


def compatible_runtime(recorded, current):
    recorded, current = copy.deepcopy(recorded), copy.deepcopy(current)
    recorded.pop("observed_cpu_affinity", None)
    current.pop("observed_cpu_affinity", None)
    return recorded == current


def read_measurement(output, cell, snapshot, sample, *, runtime=None):
    """Replay checked actual-call journals, without loading an engine or using timing estimates."""
    import numpy as np

    output = Path(output).resolve()
    saved = read_json(snapshot.capture(output / "measurement.json"))
    contract = saved["contract"]
    if (
        saved.get("format") != "esci-operating-grid-benchmark-v1"
        or saved.get("status") != "measured"
        or contract.get("cell_id") != cell["cell_id"]
        or contract.get("cell")
        != {k: cell[k] for k in ("upstream", "k", "length", "precision", "bundle_id", "checkpoint")}
        or contract.get("policy_sha256") != POLICY_SHA
        or contract.get("sample_sha256") != SAMPLE_SHA
        or not compatible_runtime(contract["runtime"], runtime or runtime_identity())
        or saved.get("timing_scope") != "in_process"
        or saved.get("acceptance_rate") is not None
    ):
        raise ValueError("benchmark source/runtime/cell identity differs")
    resources = contract["resources"]
    if (
        resources.get("threads") != 2
        or len(resources.get("affinity", [])) != 2
        or resources["affinity"] != resources.get("verified_smt_siblings")
    ):
        raise ValueError("benchmark resource evidence lacks exact two-SMT scope")
    limit = resources.get("memory_limit", {})
    if (
        limit.get("enforced") is not True
        or type(limit.get("bytes")) is not int
        or limit["bytes"] <= 0
    ):
        raise ValueError("benchmark lacks its enforced native memory-cap evidence")
    calls = read_json(snapshot.capture(output / "calls.json", saved["calls_sha256"]))["calls"]
    _check_calls(calls, sample, cell["bundle_id"])
    attempt = Path(saved["attempt_path"]).resolve()
    if (
        attempt.parent != output / "attempts"
        or read_json(snapshot.capture(attempt / "contract.json")) != contract
    ):
        raise ValueError("actual-call journal belongs to another immutable benchmark attempt")
    snapshot.capture(attempt / "policy.json", POLICY_SHA)
    snapshot.capture(attempt / "requests.json", SAMPLE_SHA)
    snapshot.capture(attempt / "comparison-clarification.json", CLARIFICATION_SHA)
    for name, checksum in contract["runtime"].get("all_source_sha256", {}).items():
        snapshot.capture(attempt / "runtime-source" / name, checksum)
    names = {f"{i:03d}.json" for i in range(266)}
    if (
        set(saved.get("call_records", {})) != names
        or {p.name for p in (attempt / "calls").iterdir()} != names
    ):
        raise ValueError("actual-call journal population differs")
    for i, row in enumerate(calls):
        name = f"{i:03d}.json"
        if (
            read_json(snapshot.capture(attempt / "calls" / name, saved["call_records"][name]))
            != row
        ):
            raise ValueError("final calls differ from the actual immutable per-call journal")
    benchmark = read_json(snapshot.capture(attempt / "benchmark.json", saved["benchmark_sha256"]))
    if (
        benchmark != saved["benchmark"]
        or benchmark["requests"] != 256
        or benchmark["bundle_id"] != cell["bundle_id"]
    ):
        raise ValueError("benchmark return report differs from captured original return bytes")
    totals = [r["response"]["timing_ms"]["total"] for r in calls[10:]]
    for name, p in (("p50_ms", 50), ("p95_ms", 95), ("p99_ms", 99)):
        if benchmark[name] != float(np.percentile(totals, p)):
            raise ValueError("benchmark percentile differs from actual engine total timings")
    snapshot.check()
    return saved


def benchmark_cell(cell, bundle, output, *, policy_path=None, sample_path=None, max_minutes=8):
    """One atomic full-sample measurement; interrupted attempts are retained, never spliced."""
    from filelock import FileLock

    from esci_search import jobs

    output, bundle = Path(output).resolve(), Path(bundle).resolve()
    if not numeric(max_minutes) or not 0 < max_minutes <= 8:
        raise ValueError("benchmark body requires a positive finite budget at most8 minutes")
    if (
        output.is_relative_to(bundle)
        or bundle.is_relative_to(output)
        or output.is_relative_to(config.REPO_ROOT / "src")
    ):
        raise ValueError("measurement output cannot contain or replace bundle inputs")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "writer.lock"), timeout=0):
        snapshot = Snapshot()
        _, sample = load_policy(snapshot, policy_path=policy_path, sample_path=sample_path)
        manifest = _checked_bundle(bundle, snapshot)
        if manifest["bundle_id"] != cell["bundle_id"] or cell["cell_id"] != cell_id(cell):
            raise ValueError("benchmark bundle/cell identity mismatch")
        _benchmark_condition(bundle, manifest, cell, snapshot)
        runtime, resources = runtime_identity(), _resource_scope()
        contract = {
            "cell_id": cell["cell_id"],
            "cell": {
                k: cell[k]
                for k in ("upstream", "k", "length", "precision", "bundle_id", "checkpoint")
            },
            "selection_receipt_sha256": cell.get("selection_receipt_sha256"),
            "policy_sha256": POLICY_SHA,
            "sample_sha256": SAMPLE_SHA,
            "comparison_clarification_sha256": CLARIFICATION_SHA,
            "runtime": runtime,
            "resources": resources,
            "bundle_manifest_sha256": sha(snapshot.capture(bundle / "manifest.json")),
            "export_manifest_sha256": snapshot.files[
                (bundle / manifest["settings"]["scorer"] / "manifest.json").resolve()
            ],
        }
        completed = output / "measurement.json"
        if completed.exists():
            saved = read_json(snapshot.capture(completed))
            if saved.get("contract") != contract:
                raise ValueError("measurement source/runtime identity changed")
            return read_measurement(output, cell, snapshot, sample, runtime=runtime)
        attempt = (
            output
            / "attempts"
            / f"{len(list((output / 'attempts').glob('*'))) if (output / 'attempts').exists() else 0:04d}"
        )
        attempt.mkdir(parents=True)
        write(attempt / "contract.json", contract)
        policy_source = Path(
            policy_path or config.results_dir() / "operating_point_prospective_policy.json"
        )
        sample_source = Path(
            sample_path or config.results_dir() / "completion/operating_point_requests.json"
        )
        (attempt / "policy.json").write_bytes(snapshot.capture(policy_source, POLICY_SHA))
        (attempt / "requests.json").write_bytes(snapshot.capture(sample_source, SAMPLE_SHA))
        (attempt / "comparison-clarification.json").write_bytes(
            snapshot.capture(
                config.results_dir() / "operating_point_comparison_clarification.json",
                CLARIFICATION_SHA,
            )
        )
        for name, checksum in runtime.get("all_source_sha256", {}).items():
            target = attempt / "runtime-source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(snapshot.capture(config.REPO_ROOT / name, checksum))
        budget, calls = jobs.Budget(max_minutes), []
        engine = None
        expected = sample["requests"][:10] + sample["requests"]

        class Capture:
            def __getattr__(self, name):
                return getattr(engine, name)

            def search(self, query):
                if budget.expired():
                    raise BudgetExpired("benchmark budget expired; complete sample required")
                i = len(calls)
                if i >= len(expected) or query != expected[i]["query"]:
                    raise ValueError("unchanged benchmark did not use the fixed call order")
                response = engine.search(query)
                row = {
                    "index": i,
                    "query_id": expected[i]["query_id"],
                    "query_sha256": digest(query),
                    "warmup": i < 10,
                    "response": copy.deepcopy(response),
                }
                calls.append(row)
                write(attempt / "calls" / f"{i:03d}.json", row)
                return response

        try:
            engine = serving.load_engine(bundle)
            snapshot.check()
            if runtime_identity() != runtime:
                raise ValueError("runtime source changed while loading engine")
            benchmark = serving.benchmark(
                Capture(), [r["query"] for r in sample["requests"]], warmup=10, repeats=1
            )
            _check_calls(calls, sample, cell["bundle_id"])
            snapshot.check()
            if runtime_identity() != runtime:
                raise ValueError("benchmark runtime source changed")
        except BaseException as exc:
            failure = {"type": type(exc).__name__, "reason": str(exc), "actual_calls": len(calls)}
            write(attempt / "failure.json", failure)
            write(
                output / "resolution.json",
                {
                    "status": "pending"
                    if isinstance(exc, (BudgetExpired, KeyboardInterrupt))
                    else "failed",
                    "contract": contract,
                    "failure_reason": str(exc),
                    "failure_path": str(attempt / "failure.json"),
                    "failure_sha256": sha((attempt / "failure.json").read_bytes()),
                },
            )
            raise
        write(output / "calls.json", {"calls": calls})
        write(attempt / "benchmark.json", benchmark)
        saved = {
            "format": "esci-operating-grid-benchmark-v1",
            "status": "measured",
            "contract": contract,
            "benchmark": benchmark,
            "calls_sha256": sha((output / "calls.json").read_bytes()),
            "attempt_path": str(attempt),
            "timing_scope": "in_process",
            "acceptance_rate": None,
            "call_records": {p.name: sha(p.read_bytes()) for p in (attempt / "calls").iterdir()},
            "benchmark_sha256": sha((attempt / "benchmark.json").read_bytes()),
            "capture_scope": "engine total timings unchanged; proxy archive overhead included in benchmark CPU/wall accounting",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        from esci_search.loadtest import memory_usage

        saved["process_memory"] = memory_usage()
        saved["memory_scope"] = (
            "process lifetime includes source validation and engine loading; shared-host in-process measurement"
        )
        snapshot.check()
        write(completed, saved)
        return saved
