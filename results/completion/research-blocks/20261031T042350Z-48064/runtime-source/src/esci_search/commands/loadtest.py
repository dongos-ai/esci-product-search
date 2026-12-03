"""CPU-affinity constrained localhost HTTP release validation. Agent-written (2026-10-30)."""

from __future__ import annotations

import argparse
from pathlib import Path


def _qps(value):
    import math

    try:
        values = tuple(float(v) for v in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("comma-separated positive QPS values required") from error
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise argparse.ArgumentTypeError("finite positive QPS required")
    return values


def register(subparsers):
    parser = subparsers.add_parser("loadtest", help="isolated local HTTP replay; not a cloud SLA")
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument(
        "--requests", type=int, default=1000, help="offered requests per Poisson QPS"
    )
    parser.add_argument("--qps", type=_qps, default=(1.0, 2.0, 5.0))
    parser.add_argument("--closed-requests", type=int, default=100)
    parser.add_argument("--max-minutes", type=float, default=40)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.set_defaults(func=_run)


def _run(args):
    from esci_search import jobs, loadtest

    result = loadtest.run(
        args.bundle,
        requests=args.requests,
        qps=args.qps,
        closed_requests=args.closed_requests,
        max_minutes=args.max_minutes,
        resume=args.resume,
        bootstrap=args.bootstrap,
    )
    return jobs.report(result["status"] == "complete", "loopback HTTP loadtest")
