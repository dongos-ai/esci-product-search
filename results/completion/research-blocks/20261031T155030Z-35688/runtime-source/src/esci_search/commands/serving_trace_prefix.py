"""Selected-K dev trace derivation and existing actual-batch quantization evaluation."""

from __future__ import annotations

import sys
from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser("trace-prefix", help="checked full-dev pre-CE trace prefixes")
    actions = parser.add_subparsers(dest="prefix_action", required=True)
    derive = actions.add_parser("derive", help="derive exact top-K from one max-K engine trace")
    derive.add_argument("--parent", type=Path, required=True)
    derive.add_argument("--out", type=Path, required=True)
    derive.add_argument("--k", type=int, required=True)
    derive.set_defaults(func=_derive)
    gate = actions.add_parser("gate", help="existing FP32/int8 gate on actual selected-K batches")
    gate.add_argument("--trace", type=Path, required=True)
    gate.add_argument("--export-dir", type=Path, required=True)
    gate.add_argument("--out", type=Path, required=True)
    gate.add_argument("--raw-dcg-margin", type=float, required=True)
    gate.add_argument("--proxy-ndcg-margin", type=float)
    gate.add_argument("--B", type=int, default=10000)
    gate.add_argument("--threads", type=int, choices=(1, 2), default=2)
    gate.add_argument("--max-minutes", type=float)
    gate.set_defaults(func=_gate)


def _run(action, detail):
    from filelock import Timeout

    from esci_search import jobs, student

    try:
        done = action()
    except (student.MismatchError, ValueError, OSError, Timeout) as error:
        print(f"[trace-prefix] refused: {error}", file=sys.stderr)
        return 2
    return jobs.report(done, detail)


def _derive(args):
    from esci_search import serving_trace_prefix as prefix

    return _run(lambda: prefix.derive(args.parent, args.out, k=args.k), "serving trace prefix")


def _gate(args):
    from esci_search import serving_trace_prefix as prefix

    return _run(
        lambda: prefix.quantization_gate(
            args.trace,
            args.export_dir,
            args.out,
            raw_dcg_margin=args.raw_dcg_margin,
            margin=args.proxy_ndcg_margin,
            B=args.B,
            threads=args.threads,
            max_minutes=args.max_minutes,
        ),
        "selected-K quantization evaluation (read report for gate verdict)",
    )
