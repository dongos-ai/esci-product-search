"""Full-catalog dense/HNSW32 and weighted RRF commands. Agent-written (2026-10-28)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _splits(value):
    result = list(dict.fromkeys(value.split(",")))
    if not result or any(s not in ("train", "dev", "test") for s in result):
        raise argparse.ArgumentTypeError("expected comma-separated train,dev,test")
    return result


def register(subparsers):
    parser = subparsers.add_parser("hybrid", help="full-catalog dense retrieval and weighted RRF")
    actions = parser.add_subparsers(dest="hybrid_action", required=True)
    build = actions.add_parser("build", help="resume pinned BGE embeddings and HNSW32 index")
    build.add_argument("--directory", type=Path)
    build.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    build.add_argument("--threads", type=int, choices=(1, 2), default=2)
    build.add_argument(
        "--offline-threads",
        type=int,
        choices=range(1, 9),
        default=None,
        help="explicit bulk-only thread override; serving stays at --threads",
    )
    build.add_argument("--batch-size", type=int, default=32)
    build.add_argument(
        "--length-buckets",
        action="store_true",
        help="reduce padding using length buckets, restoring canonical vector rows",
    )
    build.add_argument("--shard-size", type=int, default=2048)
    build.add_argument("--ef-construction", type=int, default=200)
    build.add_argument("--ef-search", type=int, default=500)
    build.add_argument("--probe-queries", type=int, default=64)
    build.add_argument("--max-minutes", type=float, default=8)
    build.set_defaults(func=_build)

    index = actions.add_parser(
        "index", help="resume CPU HNSW from completed embeddings without reembedding"
    )
    index.add_argument("--directory", type=Path)
    index.add_argument("--threads", type=int, choices=(1, 2), default=2)
    index.add_argument("--offline-threads", type=int, choices=range(1, 9), default=None)
    index.add_argument("--ef-construction", type=int, default=200)
    index.add_argument("--ef-search", type=int, default=500)
    index.add_argument("--probe-queries", type=int, default=64)
    index.add_argument("--max-minutes", type=float, default=8)
    index.set_defaults(func=_index)

    retrieve = actions.add_parser("retrieve", help="resume Protocol B dense or RRF run files")
    retrieve.add_argument("--directory", type=Path)
    retrieve.add_argument("--splits", type=_splits, default=["dev"])
    retrieve.add_argument("--mode", choices=("dense", "hybrid"), default="hybrid")
    retrieve.add_argument("--threads", type=int, choices=(1, 2), default=2)
    retrieve.add_argument("--lexical-weight", type=float, default=1.0)
    retrieve.add_argument("--dense-weight", type=float, default=1.0)
    retrieve.add_argument("--rrf-k", type=float, default=60)
    retrieve.add_argument("--candidate-k", type=int, default=500)
    retrieve.add_argument("--ef-search", type=int, default=None)
    retrieve.add_argument("--k", type=int, default=500)
    retrieve.add_argument(
        "--deduplicate", action="store_true", help="catalog content clusters only"
    )
    retrieve.add_argument("--max-minutes", type=float, default=8)
    retrieve.set_defaults(func=_retrieve)

    report = actions.add_parser("report", help="dev only: pooled recall and corrected DCG bounds")
    report.add_argument("--systems", default="B-dense,B-hybrid-rrf")
    report.add_argument("--output", type=Path)
    report.set_defaults(func=_report)

    tune = actions.add_parser(
        "tune", help="ten-config dev RRF weight/dedup selection and paired bounds"
    )
    tune.add_argument("--output", type=Path)
    tune.add_argument("--B", type=int, default=10_000)
    tune.add_argument("--max-minutes", type=float, default=8)
    tune.set_defaults(func=_tune)

    fuse = actions.add_parser(
        "fuse", help="apply frozen dev fusion to saved dense/BM25 catalog runs"
    )
    fuse.add_argument("--selection", type=Path)
    fuse.add_argument("--splits", type=_splits, default=["train", "dev"])
    fuse.add_argument("--max-minutes", type=float, default=8)
    fuse.set_defaults(func=_fuse)

    calibrate = actions.add_parser(
        "calibrate", help="dev-query ANN/exact recall and search-latency sweep"
    )
    calibrate.add_argument("--directory", type=Path)
    calibrate.add_argument("--queries", type=int, default=256)
    calibrate.add_argument("--k", type=int, default=500)
    calibrate.add_argument("--output", type=Path)
    calibrate.set_defaults(func=_calibrate)


def _build(args):
    from esci_search import jobs
    from esci_search import retrieval_dense as dense

    if args.max_minutes <= 0:
        raise ValueError("max-minutes must be positive")
    budget = jobs.Budget(args.max_minutes)
    done = dense.build_embeddings(
        directory=args.directory,
        device=args.device,
        threads=args.threads,
        offline_threads=args.offline_threads,
        length_buckets=args.length_buckets,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
        budget=budget,
    )
    if done:
        done = dense.build_index(
            args.directory,
            threads=args.threads,
            offline_threads=args.offline_threads,
            budget=budget,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
            probe_queries=args.probe_queries,
        )
    return jobs.report(done, "dense catalog embeddings and HNSW32")


def _retrieve(args):
    from esci_search import jobs
    from esci_search import retrieval_dense as dense

    if args.max_minutes <= 0:
        raise ValueError("max-minutes must be positive")
    done = dense.write_runs(
        args.splits,
        directory=args.directory,
        threads=args.threads,
        weights=(args.lexical_weight, args.dense_weight),
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
        ef_search=args.ef_search,
        k=args.k,
        mode=args.mode,
        deduplicate=args.deduplicate,
        budget=jobs.Budget(args.max_minutes),
    )
    return jobs.report(done, f"{args.mode} Protocol B run files")


def _index(args):
    from esci_search import jobs
    from esci_search import retrieval_dense as dense

    if args.max_minutes <= 0:
        raise ValueError("max-minutes must be positive")
    done = dense.build_index(
        args.directory,
        threads=args.threads,
        offline_threads=args.offline_threads,
        ef_construction=args.ef_construction,
        ef_search=args.ef_search,
        probe_queries=args.probe_queries,
        budget=jobs.Budget(args.max_minutes),
    )
    return jobs.report(done, "CPU HNSW32 from completed catalog embeddings")


def _report(args):
    from esci_search import retrieval_dense as dense

    print(
        json.dumps(dense.dev_report(systems=args.systems.split(","), output=args.output), indent=2)
    )
    return 0


def _tune(args):
    from esci_search import jobs
    from esci_search import retrieval_dense as dense

    result = dense.tune_fusion(output=args.output, B=args.B, budget=jobs.Budget(args.max_minutes))
    return jobs.report(
        result["done"], f"fusion grid {len(result['entries'])}/{result['trial_count']}"
    )


def _fuse(args):
    from esci_search import config, jobs
    from esci_search import retrieval_dense as dense

    path = args.selection or config.results_dir() / "hybrid_full_dev.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    return jobs.report(
        dense.fuse_selected_runs(args.splits, selection, budget=jobs.Budget(args.max_minutes)),
        "frozen selected RRF run files",
    )


def _calibrate(args):
    import numpy as np

    from esci_search import retrieval_dense as dense
    from esci_search import retrieval_lexical as lexical

    queries = lexical.query_table("dev")
    if not 1 <= args.queries <= min(256, queries.height):
        raise ValueError("queries must be between 1 and min(256, dev query count)")
    sampled = np.sort(np.random.default_rng(0).choice(queries.height, args.queries, replace=False))
    queries = queries[sampled]
    directory = args.directory or dense.root()
    result = dense.calibrate_ann(
        dense.DenseIndex.load(directory, threads=2),
        queries,
        k=args.k,
        output=args.output or directory / "ann-calibration.json",
    )
    print(json.dumps(result, indent=2))
    return 0
