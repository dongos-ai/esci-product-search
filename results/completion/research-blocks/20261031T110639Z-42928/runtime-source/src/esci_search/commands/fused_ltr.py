"""Bounded CPU-only fused-candidate LambdaMART. Agent-written (2026-10-30)."""

from __future__ import annotations

import json
from pathlib import Path

from esci_search.commands.ltr import _seeds


def register(subparsers):
    parser = subparsers.add_parser(
        "fused-ltr", help="weighted fused-train-pool L5; lexical serving features"
    )
    actions = parser.add_subparsers(dest="fused_ltr_action", required=True)
    for name in ("prepare", "train", "score"):
        p = actions.add_parser(name)
        p.add_argument("--max-minutes", type=float, default=7.0)
        p.add_argument(
            "--memory-gib",
            type=int,
            choices=(1, 2, 3),
            default=3,
            help="enforced Windows process commit cap; measured peaks are also reported",
        )
        if name == "prepare":
            p.add_argument("--pool", required=True, type=Path)
            p.add_argument("--shard-rows", type=int, default=8192)
            p.set_defaults(func=_prepare)
        elif name == "train":
            p.add_argument("--cache", required=True, type=Path)
            p.add_argument("--seeds", type=_seeds, default=(1, 2, 3))
            p.add_argument("--iterations", type=int, default=160)
            p.set_defaults(func=_train)
        else:
            p.add_argument("--split", choices=("dev", "test"), default="dev")
            p.add_argument("--protocol", choices=("A", "B"), default="A")
            p.add_argument("--input-system", default="B-hybrid-rrf")
            p.add_argument("--input-k", type=int, default=200)
            p.add_argument("--output-k", type=int, default=50)
            p.add_argument("--query-shard-size", type=int, default=50)
            p.add_argument("--seeds", type=_seeds, default=(1, 2, 3))
            p.set_defaults(func=_score)


def _resources(args):
    from esci_search.loadtest import cap_memory, thread_environment

    thread_environment(2)
    print(
        json.dumps({"process_memory_limit": cap_memory(args.memory_gib), "cpu_threads": 2}),
        flush=True,
    )


def _prepare(args):
    _resources(args)
    from esci_search import augmented_ltr, jobs

    cache = augmented_ltr.prepare_features(
        args.pool, shard_rows=args.shard_rows, max_minutes=args.max_minutes
    )
    print(json.dumps({"cache": str(cache) if cache else None}), flush=True)
    return jobs.report(cache is not None, "fused LTR feature shards")


def _train(args):
    _resources(args)
    from esci_search import augmented_ltr, jobs

    result = augmented_ltr.train(
        args.cache, seeds=args.seeds, iterations=args.iterations, max_minutes=args.max_minutes
    )
    print(json.dumps(result, indent=2), flush=True)
    return jobs.report(
        len(result) == len(args.seeds) and all(r["complete"] for r in result), "fused LTR fits"
    )


def _score(args):
    _resources(args)
    from esci_search import augmented_ltr, jobs

    done = augmented_ltr.score(
        split=args.split,
        seeds=args.seeds,
        protocol=args.protocol,
        input_system=args.input_system,
        input_k=args.input_k,
        output_k=args.output_k,
        max_minutes=args.max_minutes,
        query_shard_size=args.query_shard_size,
    )
    return jobs.report(done, "fused LTR score runs")
