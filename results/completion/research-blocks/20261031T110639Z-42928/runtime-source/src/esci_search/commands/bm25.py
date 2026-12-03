"""`esci bm25 ...`: rung L1, the tuned BM25F scorer over the judged candidates.

Agent-written (2026-10-28). Run the actions in this order: index, parity, tune, runs, report.
`index` and `tune` can take longer than a tool call, so they take --max-minutes, resume from the
shards or grid batches already written, and print PARTIAL or DONE (docs/architecture.md, "GPU
and long jobs"); repeat them until DONE. The others finish in a few minutes. Everything runs on
the CPU; --workers sets how many processes tokenize or evaluate in parallel.
"""

from __future__ import annotations

import argparse


def _splits(text: str) -> list[str]:
    from esci_search.runs import SPLITS

    splits = list(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))
    if not splits or any(s not in SPLITS for s in splits):
        raise argparse.ArgumentTypeError(f"expected a comma-separated subset of {','.join(SPLITS)}")
    return splits


def _dtypes(text: str) -> list[str]:
    dtypes = list(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))
    if not dtypes or any(d not in ("float64", "float32") for d in dtypes):
        raise argparse.ArgumentTypeError("expected float64, float32 or both, comma-separated")
    return dtypes


def register(subparsers) -> None:
    from esci_search.bm25 import DEFAULT_WORKERS

    parser = subparsers.add_parser("bm25", help="L1: tuned BM25F over the judged candidates")
    actions = parser.add_subparsers(dest="bm25_action", required=True)

    def budgeted(p):
        p.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                       help=f"parallel processes (default {DEFAULT_WORKERS})")
        p.add_argument("--max-minutes", type=float, default=None,
                       help="stop cleanly after this many minutes and print PARTIAL; rerun to resume")
        p.add_argument("--force", action="store_true", help="rebuild even if current")

    index = actions.add_parser(
        "index", help="tokenize the US catalog: term counts per field, df and average lengths"
    )
    budgeted(index)
    index.set_defaults(func=_index)

    parity = actions.add_parser(
        "parity", help="the scorer against bm25s retrieve scores on dev queries (plan 2.8)"
    )
    parity.add_argument("--queries", type=int, default=100)
    parity.add_argument("--k", type=int, default=100, help="bm25s top k compared per query")
    parity.add_argument("--dtypes", type=_dtypes, default="float64,float32",
                        help="bm25s score dtypes to compare (one bm25s index each)")
    parity.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parity.set_defaults(func=_parity)

    tune = actions.add_parser("tune", help="grid-search k1, b and field weights on dev")
    budgeted(tune)
    tune.set_defaults(func=_tune)

    runs = actions.add_parser("runs", help="write L1-bm25-untuned and L1-bm25-tuned run files")
    runs.add_argument("--splits", type=_splits, default="train,dev,test")
    runs.add_argument("--force", action="store_true", help="rewrite run files that are current")
    runs.set_defaults(func=_runs)

    report = actions.add_parser(
        "report", help="dev and train metrics with cluster-bootstrap CIs, into results/bm25.json"
    )
    report.set_defaults(func=_report)

    status = actions.add_parser("status", help="the index fingerprint and what is built")
    status.set_defaults(func=_status)


def _index(args) -> int:
    import time

    from esci_search import bm25, jobs

    start = time.monotonic()
    done = bm25.build_index(workers=args.workers, budget=jobs.Budget(args.max_minutes),
                            force=args.force)
    return jobs.report(done, f"bm25 index in {time.monotonic() - start:.0f}s")


def _parity(args) -> int:
    from esci_search import bm25

    result = bm25.parity_check(n_queries=args.queries, k=args.k, dtypes=args.dtypes,
                               workers=args.workers)
    bm25._update_results("parity", result)
    ok = result["max_abs_err"] <= 1e-5
    print(f"bm25: parity {'PASS' if ok else 'FAIL'} at 1e-5 ({args.dtypes[0]}): "
          f"max abs error {result['max_abs_err']:.3e}", flush=True)
    return 0 if ok else 1


def _tune(args) -> int:
    import time

    from esci_search import bm25, jobs

    start = time.monotonic()
    done = bm25.tune(workers=args.workers, budget=jobs.Budget(args.max_minutes), force=args.force)
    return jobs.report(done, f"bm25 tune in {time.monotonic() - start:.0f}s")


def _runs(args) -> int:
    from esci_search import bm25

    bm25.write_runs(args.splits, force=args.force)
    return 0


def _report(args) -> int:
    from esci_search import bm25

    bm25.report()
    return 0


def _status(args) -> int:
    import json

    from esci_search import bm25

    status = bm25.index_status()
    print(f"index {status['dir']} ready={status['ready']}")
    print(json.dumps(status["key"], indent=2))
    results = bm25.read_results()
    for section in ("parity", "grid", "tuned", "evaluation"):
        print(f"results/bm25.json {section}: {'yes' if section in results else 'no'}")
    return 0
