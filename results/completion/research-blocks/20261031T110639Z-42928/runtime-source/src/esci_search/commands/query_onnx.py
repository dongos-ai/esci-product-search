"""Local CPU query encoder export and development vector parity. Agent-written (2026-10-31)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser(
        "query-onnx", help="local FP32 ONNX query encoder; no runtime training libraries"
    )
    actions = parser.add_subparsers(dest="query_onnx_action", required=True)
    export = actions.add_parser("export", help="export a verified local BGE query package on CPU")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--threads", type=int, choices=(1, 2), default=2)
    export.set_defaults(func=_export)
    parity = actions.add_parser(
        "parity", help="fixed numeric comparison on a uniform dev-query sample; no labels"
    )
    parity.add_argument("--source", type=Path, required=True)
    parity.add_argument("--package", type=Path, required=True)
    parity.add_argument("--out", type=Path, required=True)
    parity.add_argument("--queries", type=int, choices=(64, 128, 256), default=64)
    parity.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parity.set_defaults(func=_parity)


def _export(args):
    from esci_search import query_onnx

    metadata = query_onnx.export_package(args.source, args.out, threads=args.threads)
    print(
        json.dumps(
            {
                "output": str(args.out.resolve()),
                "identity": metadata["identity"],
                "source_identity": metadata["source_identity"],
                "parity": metadata["parity"],
            },
            indent=2,
        )
    )
    return 0


def _parity(args):
    import numpy as np
    import polars as pl

    from esci_search import config, query_onnx

    if args.queries not in (64, 128, 256):
        raise ValueError("parity supports fixed64/128/256-query development samples")
    path = config.prepared_dir() / "us_train_dev.parquet"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    # Only role and query fields are projected; relevance labels are never decoded.
    queries = (
        pl.scan_parquet(io.BytesIO(raw))
        .filter(pl.col("role") == "dev")
        .select("query_id", "query")
        .unique()
        .sort("query_id")
        .collect()
    )
    if (
        queries.height != queries["query_id"].n_unique()
        or queries.null_count().sum_horizontal().sum()
        or queries.height < args.queries
    ):
        raise ValueError("enough unique, nonnull development query IDs/texts required")
    chosen = np.random.default_rng(0).permutation(queries.height)[: args.queries]
    values = [queries[int(i), "query"] for i in chosen]
    provenance = {
        "path": str(path.resolve()),
        "sha256": digest,
        "split": "dev",
        "projection": ["query_id", "query"],
        "population": queries.height,
        "selection": "rng0 permutation of ascending unique dev query IDs; firstN without replacement",
        "query_ids": [int(queries[int(i), "query_id"]) for i in chosen],
    }
    report = query_onnx.parity_report(
        args.source,
        args.package,
        values,
        args.out,
        threads=args.threads,
        query_provenance=provenance,
    )
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("development query source changed during numeric parity")
    print(
        json.dumps(
            {
                k: report.get(k)
                for k in ("passed", "queries", "max_absolute_error", "minimum_cosine")
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1
