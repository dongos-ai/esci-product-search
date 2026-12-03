"""Local bundle, search, serve and latency CLI. Agent-written (2026-10-30)."""

from __future__ import annotations

import json
from pathlib import Path


def register(subparsers):
    p = subparsers.add_parser("bundle", help="copy and checksum an immutable local serving bundle")
    p.add_argument("--lexical", type=Path)
    p.add_argument("--ltr", type=Path)
    p.add_argument("--scorer", type=Path)
    p.add_argument(
        "--fp32",
        action="store_true",
        help="serve the FP32 ONNX asset instead of the dynamic-int8 asset",
    )
    p.add_argument("--dense", type=Path)
    p.add_argument(
        "--query-encoder",
        type=Path,
        help="immutable local query encoder package matching the dense index",
    )
    p.add_argument(
        "--fusion",
        type=Path,
        help="completed dev fusion selection JSON, including weights/dedup/ANN breadth",
    )
    p.add_argument("--output", type=Path)
    p.add_argument("--retrieve-k", type=int, default=500)
    p.add_argument("--fuse-k", type=int, default=200)
    p.add_argument("--rerank-k", type=int, default=20)
    p.set_defaults(func=_bundle)
    for name in ("search", "serve", "benchmark"):
        p = subparsers.add_parser(name, help=f"{name} with a validated local bundle")
        p.add_argument("--bundle", required=True, type=Path)
        if name == "search":
            p.add_argument("query")
            p.add_argument("--k", type=int, default=10)
            p.set_defaults(func=_search)
        elif name == "serve":
            p.add_argument("--port", type=int, default=8000)
            p.set_defaults(func=_serve)
        else:
            p.add_argument("--queries", type=int, default=100)
            p.add_argument("--warmup", type=int, default=10)
            p.set_defaults(func=_benchmark)


def _bundle(args):
    from esci_search.serving import build_bundle

    print(
        build_bundle(
            lexical=args.lexical,
            ltr_model=args.ltr,
            scorer=args.scorer,
            dense=args.dense,
            output=args.output,
            retrieve_k=args.retrieve_k,
            fuse_k=args.fuse_k,
            rerank_k=args.rerank_k,
            fusion=args.fusion,
            quantized=not args.fp32,
            query_encoder=args.query_encoder,
        )
    )
    return 0


def _search(args):
    from esci_search.serving import load_engine

    print(json.dumps(load_engine(args.bundle).search(args.query, args.k), indent=2))
    return 0


def _serve(args):
    import uvicorn

    from esci_search.serving import create_app, load_engine

    uvicorn.run(create_app(load_engine(args.bundle)), host="127.0.0.1", port=args.port, workers=1)
    return 0


def _benchmark(args):
    from esci_search import config, runs
    from esci_search.serving import benchmark, load_engine

    if not 1 <= args.queries <= 4068:
        raise ValueError("queries must be between 1 and 4068")
    queries = runs.candidates("dev").select("query_id", "query").unique().sort("query_id")
    result = benchmark(
        load_engine(args.bundle), queries["query"].to_list()[: args.queries], warmup=args.warmup
    )
    target = config.results_dir() / "serving_latency.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0
