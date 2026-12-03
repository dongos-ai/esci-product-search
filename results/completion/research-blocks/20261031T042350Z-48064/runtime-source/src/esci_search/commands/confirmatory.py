"""Frozen family aggregates, with one logged label access. Agent-written 2026-10-30."""
from __future__ import annotations


def register(subparsers):
    parser = subparsers.add_parser("confirmatory", help="evaluate frozen family1/family2 or resume checked quarantine")
    parser.add_argument("family", choices=("family1", "family2"))
    parser.set_defaults(func=_run)


def _run(args):
    from esci_search.confirmatory import evaluate_family
    result = evaluate_family(args.family)
    print(f"DONE {args.family}: {len(result['comparisons'])} frozen comparisons; "
          f"n={result['n_primary_queries']}; aggregates only")
    return 0
