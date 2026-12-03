"""Exact-batch offline catalog CE scoring."""

from pathlib import Path


def register(subparsers):
    p = subparsers.add_parser(
        "catalog-rerank", help="rerank upstream top-K with one-query ONNX batches"
    )
    p.add_argument("--export-dir", type=Path, required=True)
    p.add_argument("--system", required=True)
    p.add_argument("--input-system", required=True)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--max-queries", type=int, help="dev pilot only; name must include pilot")
    p.add_argument("--pilot-seed", type=int, default=0)
    p.set_defaults(func=_run)


def _run(args):
    from esci_search import jobs
    from esci_search.catalog_rerank import rerank_catalog

    done = rerank_catalog(
        export_dir=args.export_dir,
        system=args.system,
        input_system=args.input_system,
        split=args.split,
        k=args.k,
        quantized=not args.fp32,
        max_minutes=args.max_minutes,
        max_queries=args.max_queries,
        pilot_seed=args.pilot_seed,
    )
    return jobs.report(done, args.system)
