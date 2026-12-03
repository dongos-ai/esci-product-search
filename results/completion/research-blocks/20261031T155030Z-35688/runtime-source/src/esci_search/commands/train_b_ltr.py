"""Separate learned-retriever fold1 LTR pool, fits and candidate scoring."""

from __future__ import annotations

import json
from pathlib import Path

from esci_search.commands.fused_ltr import _resources
from esci_search.commands.ltr import _seeds


def register(subparsers):
    p = subparsers.add_parser(
        "train-b-ltr", help="fold1 LambdaMART paired with learned fold0 retriever"
    )
    actions = p.add_subparsers(dest="train_b_action", required=True)
    for name in ("pool", "prepare", "train", "score"):
        child = actions.add_parser(name)
        child.add_argument("--max-minutes", type=float, default=7.0)
        child.add_argument("--memory-gib", type=int, choices=(1, 2, 3), default=3)
        if name == "pool":
            child.add_argument("--input-system", required=True)
            child.add_argument("--out", type=Path)
            child.add_argument("--query-shard-size", type=int, default=50)
        elif name == "prepare":
            child.add_argument("--pool", type=Path, required=True)
            child.add_argument("--shard-rows", type=int, default=8192)
        elif name == "train":
            child.add_argument("--cache", type=Path, required=True)
            child.add_argument("--seeds", type=_seeds, default=(1, 2, 3))
        else:
            child.add_argument("--model-dir", type=Path, required=True)
            child.add_argument("--split", choices=("dev", "test"), default="dev")
            child.add_argument("--protocol", choices=("A", "B"), default="A")
            child.add_argument("--input-system")
            child.add_argument("--seeds", type=_seeds, default=(1, 2, 3))
            child.add_argument("--output-k", type=int, default=50)
            child.add_argument("--query-shard-size", type=int, default=50)
        child.set_defaults(func=_run)


def _run(args):
    _resources(args)
    from esci_search import jobs
    from esci_search import train_b_ltr as branch

    if args.train_b_action == "pool":
        result = branch.prepare_pool(
            args.input_system,
            args.out,
            query_shard_size=args.query_shard_size,
            max_minutes=args.max_minutes,
        )
        print(json.dumps({"pool": str(result) if result else None}), flush=True)
        done = result is not None
    elif args.train_b_action == "prepare":
        result = branch.prepare_features(
            args.pool, shard_rows=args.shard_rows, max_minutes=args.max_minutes
        )
        print(json.dumps({"cache": str(result) if result else None}), flush=True)
        done = result is not None
    elif args.train_b_action == "train":
        result = branch.train(args.cache, seeds=args.seeds, max_minutes=args.max_minutes)
        print(json.dumps(result, default=str, indent=2), flush=True)
        done = len(result) == len(args.seeds) and all(v["complete"] for v in result)
    else:
        done = branch.score(
            args.model_dir,
            split=args.split,
            protocol=args.protocol,
            input_system=args.input_system,
            seeds=args.seeds,
            output_k=args.output_k,
            query_shard_size=args.query_shard_size,
            max_minutes=args.max_minutes,
        )
    return jobs.report(done, f"train-B LTR {args.train_b_action}")
