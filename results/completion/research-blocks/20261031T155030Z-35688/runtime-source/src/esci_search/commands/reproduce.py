"""One CPU reproduction command; repeat after PARTIAL. Agent-written (2026-10-30)."""
from __future__ import annotations


def register(subparsers):
    parser = subparsers.add_parser("reproduce", help="resume the measured CPU baseline + LTR release")
    parser.add_argument("--max-minutes", type=float, default=8)
    parser.add_argument("--B", type=int, default=1000)
    parser.set_defaults(func=_run)


def _run(args):
    from esci_search import jobs
    from esci_search.pipeline import reproduce
    return jobs.report(reproduce(max_minutes=args.max_minutes, B=args.B),
                       "CPU baseline + LambdaMART release (GPU research campaign separate)")
