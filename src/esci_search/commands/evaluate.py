"""One-command dev evaluation from verified run files. Agent-written (2026-10-30)."""
from __future__ import annotations

from pathlib import Path


def register(subparsers):
    p = subparsers.add_parser("eval", help="recompute dev metrics and CIs; never opens test labels")
    p.add_argument("--split", choices=("dev",), default="dev")
    p.add_argument("--B", type=int, default=1000)
    p.add_argument("--output", type=Path)
    p.set_defaults(func=_run)


def _run(args):
    from esci_search.evaluation import evaluate_available
    result = evaluate_available(split=args.split, B=args.B, output=args.output)
    print(f"DONE: {len(result['systems'])} Protocol A and {len(result['retrieval'])} Protocol B "
          f"dev systems; {result['n_queries']} queries; development-only evaluation")
    return 0
