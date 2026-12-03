"""Refresh hash-checked local resource accounting; never infer unmeasured dollar prices.

Pure standard-library offline report generator. It reads only completed public HTTP reports,
their raw evidence hashes, model timing summaries, bundle metadata and the shared GPU ledger.
It never opens sealed labels, uses CUDA, contacts a service, or edits measurement artifacts.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import itertools
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _campaign(path, data_root):
    path = Path(path)
    raw = path.read_bytes()
    report = json.loads(raw)
    if report.get("status") != "complete":
        raise ValueError("cost attribution requires a completed HTTP campaign")
    root = Path(report["job"])
    scenarios = []
    for name, row in report["scenarios"].items():
        requests = root / f"{name}.jsonl"
        resource_path = root / f"{name}-resources.json"
        if sha256(requests) != row["raw_sha256"]:
            raise ValueError("raw request hash differs from completed report")
        if sha256(resource_path) != row.get("resources_sha256"):
            raise ValueError("resource evidence hash differs from completed report")
        segments = json.loads(resource_path.read_text(encoding="utf-8"))
        if segments != row.get("resources"):
            raise ValueError("compact resource segments differ from captured raw evidence")
        offered, successful = row["offered"], row["successes"]
        cpu, wall = row["server_cpu_seconds"], row["wall_seconds"]
        if (
            sum(s["offered"] for s in segments) != offered
            or not math.isclose(sum(s["cpu_seconds"] for s in segments), cpu, abs_tol=1e-8)
            or not math.isclose(sum(s["wall_seconds"] for s in segments), wall, abs_tol=1e-6)
            or sum(row["statuses"].values()) != offered
        ):
            raise ValueError("HTTP request/resource accounting mismatch")
        if (
            offered < 1
            or successful < 0
            or successful > offered
            or not all(math.isfinite(v) and v >= 0 for v in (cpu, wall))
        ):
            raise ValueError("invalid measured counts/costs")
        milliseconds = lambda value, count: value * 1000 / count if count else None
        million_hours = lambda value, count: value * 1e6 / 3600 / count if count else None
        scenarios.append(
            {
                "scenario": name,
                "offered": offered,
                "successful": successful,
                "http429": row["statuses"].get("429", 0),
                "http429_fraction": row["statuses"].get("429", 0) / offered,
                "statuses": row["statuses"],
                "wall_seconds": wall,
                "process_cpu_seconds": cpu,
                "cpu_ms_per_offered": milliseconds(cpu, offered),
                "cpu_ms_per_success": milliseconds(cpu, successful),
                "cpu_hours_per_million_offered": million_hours(cpu, offered),
                "cpu_hours_per_million_successful": million_hours(cpu, successful),
                "reserved_host_hours_per_million_offered": million_hours(wall, offered),
                "reserved_host_hours_per_million_successful": million_hours(wall, successful),
                "reserved_logical_cpu_hours_per_million_offered": million_hours(
                    wall * len(report["identity"]["server_cpus"]), offered
                ),
                "successful_qps": row["successful_qps"],
                "success_http_latency": row["http_success"],
                "raw_requests_sha256": row["raw_sha256"],
                "resource_segments_sha256": row["resources_sha256"],
                "peak_working_set_bytes": max(
                    s["memory"]["peak_working_set_bytes"] for s in segments
                ),
                "peak_commit_bytes": max(s["memory"]["peak_commit_bytes"] for s in segments),
            }
        )
    bundle = data_root / "bundles" / report["identity"]["bundle_id"]
    storage = None
    if (bundle / "manifest.json").exists():
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        assets = [
            {"path": name, "bytes": (bundle / name).stat().st_size, "sha256": digest}
            for name, digest in manifest["assets"].items()
        ]
        ann_assets = [
            a
            for a in assets
            if a["path"].startswith("dense/")
            and (a["path"].endswith(".faiss") or "hnsw" in a["path"] or "graph" in a["path"])
        ]
        storage = {
            "manifest_sha256": sha256(bundle / "manifest.json"),
            "assets": assets,
            "asset_bytes_total": sum(a["bytes"] for a in assets),
            "serialized_ann_index_bytes": sum(a["bytes"] for a in ann_assets)
            if ann_assets
            else None,
            "ann_scope": "Serialized index bytes may include vectors and links; not resident graph-only overhead.",
        }
    return {
        "report": str(path.resolve()),
        "report_sha256": hashlib.sha256(raw).hexdigest(),
        "job": str(root),
        "bundle_id": report["identity"]["bundle_id"],
        "host": report["worker"]["host"],
        "processor": report["worker"]["processor"],
        "measurement_identity": report["identity"],
        "scenarios": scenarios,
        "totals": {
            "offered": sum(s["offered"] for s in scenarios),
            "successful": sum(s["successful"] for s in scenarios),
            "http429": sum(s["http429"] for s in scenarios),
            "scenario_wall_seconds": sum(s["wall_seconds"] for s in scenarios),
            "scenario_process_cpu_seconds": sum(s["process_cpu_seconds"] for s in scenarios),
        },
        "process_cold_start_ms": report["process_cold_start_ms"],
        "first_search_http_ms": report["first_search_http_ms"],
        "startup_preflight_warmup_cpu_seconds": None,
        "bundle_storage": storage,
    }


def build_accounting(load_reports, *, ledger_path, data_root):
    data_root, ledger_path = Path(data_root), Path(ledger_path)
    campaigns = [_campaign(p, data_root) for p in load_reports]
    if len({c["job"] for c in campaigns}) != len(campaigns):
        raise ValueError("duplicate HTTP campaign would double-count measured CPU time")
    ledger_raw = ledger_path.read_bytes()
    ledger = ledger_raw.decode("utf-8")
    rows = []
    for line in ledger.splitlines():
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if not line.startswith("|") or len(cells) != 5 or not cells[2].startswith("esci-search"):
            continue
        hours = float(cells[4])
        if not math.isfinite(hours) or hours < 0:
            raise ValueError("invalid closed GPU-ledger wall-hours")
        rows.append(
            dict(
                zip(
                    ("start_text", "end_text", "session", "job", "reported_wall_hours"),
                    [*cells[:4], hours],
                    strict=True,
                )
            )
        )
    if len(rows) > 1:
        try:
            intervals = sorted(
                (
                    datetime.datetime.fromisoformat(r["start_text"]),
                    datetime.datetime.fromisoformat(r["end_text"]),
                )
                for r in rows
            )
            if any(end < start for start, end in intervals):
                raise ValueError("GPU-ledger interval ends before it starts")
            if any(right[0] < left[1] for left, right in itertools.pairwise(intervals)):
                raise ValueError(
                    "overlapping GPU-ledger blocks/jobs require reconciliation before summing"
                )
        except TypeError as error:
            raise ValueError("GPU-ledger timestamp zones cannot be compared for overlap") from error
        except ValueError as error:
            raise ValueError(
                f"cannot certify non-overlapping GPU-ledger wall time: {error}"
            ) from error
    holder = (
        ledger.split("## Held by", 1)[1].split("## ", 1)[0].strip()
        if "## Held by" in ledger
        else None
    )
    components = []
    for path in sorted((data_root / "models" / "L4").glob("*/train_summary.json")):
        raw = path.read_bytes()
        summary = json.loads(raw)
        if summary.get("smoke"):
            continue
        components.append(
            {
                "source": str(path),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
                **{
                    k: summary.get(k)
                    for k in (
                        "system",
                        "variant",
                        "seed",
                        "wall_seconds",
                        "loop_seconds",
                        "gpu_lock_wait_seconds",
                        "peak_gpu_mem_mib_last_session",
                        "finished_utc",
                    )
                },
            }
        )
    return {
        "schema_version": 2,
        "as_of_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "generator": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__))},
        "source_instrumentation_sha256": {
            name: sha256(REPO / "src" / "esci_search" / name)
            for name in ("loadtest.py", "gpu.py", "finetune_l4.py", "teacher.py")
        },
        "scope": "DONG measured local components; not exhaustive project cost or a cloud bill",
        "serving_campaigns": campaigns,
        "gpu_ledger": {
            "source": str(ledger_path.resolve()),
            "sha256": hashlib.sha256(ledger_raw).hexdigest(),
            "closed_esci_rows": rows,
            "closed_esci_reported_wall_hours": sum(r["reported_wall_hours"] for r in rows),
            "overlap_check": "Closed intervals are non-overlapping at native ledger timestamp precision; one-or-zero rows require no pairwise check.",
            "current_holder_snapshot": holder,
            "scope": "Closed ESCI job/block wall-time reports only; no active/queued/foreign/stale occupancy inferred. Rounded ledger intervals are not GPU utilization-hours or energy.",
        },
        "completed_l4_training_components": components,
        "completed_l4_train_wall_seconds_sum": sum(r["wall_seconds"] or 0 for r in components),
        "component_overlap_warning": "Training-summary operation wall times overlap ledger blocks; never add these totals together. Concurrent campaign wall times also are not disjoint host occupancy.",
        "financial": {
            "measured_local_dollar_cost": None,
            "cloud_bill_usd": None,
            "electricity_kwh": None,
            "electricity_tariff_usd_per_kwh": None,
            "hardware_amortization_usd": None,
            "paid_cloud_used_by_these_benchmarks": False,
            "explanation": "Prices and energy are unmeasured; existing local hardware is not financially free.",
        },
        "pricing_formulas": {
            "host_usd_per_million_successes": "H_usd_per_host_hour * reserved_host_hours_per_million_successful",
            "gpu_usd": "G_usd_per_exclusive_GPU_hour * independently measured exclusive_GPU_wall_hours",
            "scope": "H and G are unset. Benchmark an actual priced cloud host before transferring throughput, rejection rate, cost or SLA.",
        },
        "limitations": [
            "CPU deltas cover measured scenarios, excluding startup/preflight/warmup/client/evaluation and unlogged project work.",
            "Stage timings are wall time, not attributed per-stage CPU usage.",
            "Success-conditioned latency is reported beside rejection rates; accepted query mix can change with load.",
            "Two sibling logical SMT threads are one physical core; affinity is eligibility, not exclusive core ownership.",
            "Memory is process working set/commit, not exclusive physical RAM or cloud billing RAM.",
        ],
    }


def render_markdown(report):
    lines = [
        "# Measured local compute attribution",
        "",
        f"Snapshot: {report['as_of_utc']}",
        "",
        report["scope"] + ". Dollar prices and energy are unmeasured.",
        "",
    ]
    fmt = lambda value: f"{value:.2f}" if value is not None else "undefined"
    for campaign in report["serving_campaigns"]:
        lines += [
            f"## {campaign['host']}: bundle {campaign['bundle_id']}",
            "",
            "| Scenario | Success / offered | HTTP429 | Success p95 / p99 ms | CPU ms / success | CPU-h / million successes | Host-h / million successes |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for row in campaign["scenarios"]:
            latency = row["success_http_latency"]
            lines.append(
                f"| {row['scenario']} | {row['successful']}/{row['offered']} | "
                f"{row['http429_fraction']:.1%} | {fmt(latency.get('p95_ms'))} / {fmt(latency.get('p99_ms'))} | "
                f"{fmt(row['cpu_ms_per_success'])} | {fmt(row['cpu_hours_per_million_successful'])} | "
                f"{fmt(row['reserved_host_hours_per_million_successful'])} |"
            )
        totals = campaign["totals"]
        lines += [
            "",
            (
                f"Measured scenario CPU {totals['scenario_process_cpu_seconds']:.2f}s; "
                f"summed scenario wall {totals['scenario_wall_seconds']:.2f}s. "
                "Startup/preflight/warmup/client CPU are excluded. Success-conditioned latency and "
                "rejection rates must be interpreted together."
            ),
            "",
        ]
    gpu = report["gpu_ledger"]
    lines += [
        "## Closed GPU ledger",
        "",
        (
            f"ESCI reported closed job/block wall-hours: "
            f"**{gpu['closed_esci_reported_wall_hours']:.2f}**. These are not GPU utilization-hours or energy."
        ),
        "",
        "| Start text | End text | Job | Reported wall-hours |",
        "|---|---|---|---:|",
    ]
    for row in gpu["closed_esci_rows"]:
        job = row["job"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['start_text']} | {row['end_text']} | {job} | {row['reported_wall_hours']:.2f} |"
        )
    lines += [
        "",
        "Active holds, queued jobs, foreign work and unlogged/stale reservations contribute no inferred duration.",
        "",
        f"Completed non-smoke L4 operation wall-time summaries sum to "
        f"{report['completed_l4_train_wall_seconds_sum']:.1f}s. "
        + report["component_overlap_warning"],
        "",
        "## Monetary scope",
        "",
        (
            "Local dollar cost, cloud bill, electricity kWh/tariff and hardware "
            "amortization are unmeasured, represented by null in the JSON. No paid cloud service was "
            "used by these localhost benchmarks; existing hardware is not financially free."
        ),
        "",
        (
            "If an independently specified host price is H dollars/hour, multiply the host-hours-per-million "
            "column by H. H remains unset. Benchmark the actual priced host before transferring local performance or claiming a deployed SLA."
        ),
        "",
        "Source bytes, raw-resource hashes, native memory counters and generator identity are pinned in the adjacent JSON.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--load-report",
        action="append",
        type=Path,
        help="repeat for baseline and final bundles; completed reports only",
    )
    parser.add_argument("--gpu-ledger", type=Path, default=REPO.parents[1] / "GPU_LEDGER.md")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("ESCI_DATA", Path.home() / "esci-data")),
    )
    parser.add_argument("--output", type=Path, default=REPO / "results" / "cost_attribution.json")
    parser.add_argument("--markdown-output", type=Path, default=None)
    args = parser.parse_args()
    paths = args.load_report or [REPO / "results" / "loadtest" / "20261031T002609Z-387258.json"]
    report = build_accounting(paths, ledger_path=args.gpu_ledger, data_root=args.data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".part")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.output)
    markdown = args.markdown_output or args.output.with_suffix(".md")
    markdown.parent.mkdir(parents=True, exist_ok=True)
    temporary_markdown = markdown.with_name(markdown.name + ".part")
    temporary_markdown.write_text(render_markdown(report), encoding="utf-8")
    temporary_markdown.replace(markdown)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "campaigns": len(report["serving_campaigns"]),
                "closed_ledger_wall_hours": report["gpu_ledger"]["closed_esci_reported_wall_hours"],
            }
        )
    )


if __name__ == "__main__":
    main()
