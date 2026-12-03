"""Label-free exact one-query serving run writer."""

import sys
from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser(
        "serving-run", help="write full served heads from an immutable bundle"
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument(
        "--max-queries",
        type=int,
        help="uniform seed-0 dev pilot; artifacts only, name must include pilot",
    )
    parser.set_defaults(func=_run)


def _run(args):
    from esci_search import jobs
    from esci_search.serving_runs import write_serving_run

    try:
        done = write_serving_run(
            bundle=args.bundle,
            split=args.split,
            system=args.system,
            max_minutes=args.max_minutes,
            max_queries=args.max_queries,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"[serving-run] refused: {exc}", file=sys.stderr)
        return 2
    return jobs.report(done, args.system)
