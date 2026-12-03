"""Bounded train-A contrastive retriever experiments. Agent-written (2026-10-30)."""

from __future__ import annotations

import json
from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser("retriever", help="separate train-A fine-tuned retriever add-on")
    commands = parser.add_subparsers(dest="retriever_command", required=True)
    prepare = commands.add_parser(
        "prepare", help="freeze three matched negative arms using train-A only"
    )
    prepare.add_argument("--directory", type=Path)
    prepare.add_argument("--query-shard-size", type=int, default=100)
    prepare.add_argument("--max-minutes", type=float, default=8)
    prepare.set_defaults(func=_prepare)
    train = commands.add_parser(
        "train", help="one resumable arm/seed fit or a separate timing profile"
    )
    train.add_argument("--arm", choices=("in-batch", "labeled-i", "mined"), required=True)
    train.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
    train.add_argument("--prepared-directory", type=Path)
    train.add_argument("--output", type=Path)
    train.add_argument("--encoder-package", type=Path)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--mini-batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--max-minutes", type=float, default=8)
    train.add_argument(
        "--profile-steps", type=int, help="isolated profile, never an eligible full checkpoint"
    )
    train.set_defaults(func=_train)
    export = commands.add_parser("export", help="package a completed full retriever fit")
    export.add_argument("training_directory", type=Path)
    export.add_argument("--output", type=Path)
    export.set_defaults(func=_export)
    embed = commands.add_parser(
        "embed", help="re-embed the catalog into a separate checkpoint namespace"
    )
    embed.add_argument("training_directory", type=Path)
    embed.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    embed.add_argument("--max-minutes", type=float, default=8)
    embed.add_argument("--batch-size", type=int, default=256)
    embed.add_argument("--shard-size", type=int, default=8192)
    embed.set_defaults(func=_embed)
    index = commands.add_parser("index", help="build the learned-encoder HNSW graph on CPU")
    index.add_argument("training_directory", type=Path)
    index.add_argument("--max-minutes", type=float, default=8)
    index.add_argument("--offline-threads", type=int, default=8)
    index.add_argument("--ef-search", type=int, default=500)
    index.set_defaults(func=_index)


def _prepare(args):
    from esci_search import jobs, retriever_finetune

    result = retriever_finetune.prepare(
        args.directory, query_shard_size=args.query_shard_size, max_minutes=args.max_minutes
    )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return jobs.report(result["complete"], "train-A negative arms")


def _train(args):
    from esci_search import jobs, retriever_finetune

    result = retriever_finetune.train_one(
        args.arm,
        args.seed,
        prepared_directory=args.prepared_directory,
        output=args.output,
        encoder_package=args.encoder_package,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        mini_batch_size=args.mini_batch_size,
        learning_rate=args.learning_rate,
        max_minutes=args.max_minutes,
        profile_steps=args.profile_steps,
    )
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return jobs.report(result["status"] in ("complete", "profile-complete"), result["status"])


def _export(args):
    from esci_search import jobs, retriever_finetune

    result = retriever_finetune.export_encoder(args.training_directory, args.output)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return jobs.report(True, "local learned encoder")


def _embed(args):
    from esci_search import jobs, retriever_finetune

    done = retriever_finetune.embed_trained(
        args.training_directory,
        device=args.device,
        max_minutes=args.max_minutes,
        batch_size=args.batch_size,
        shard_size=args.shard_size,
    )
    return jobs.report(
        done, str(retriever_finetune.trained_dense_directory(args.training_directory))
    )


def _index(args):
    from esci_search import jobs, retriever_finetune

    done = retriever_finetune.index_trained(
        args.training_directory,
        max_minutes=args.max_minutes,
        offline_threads=args.offline_threads,
        ef_search=args.ef_search,
    )
    return jobs.report(
        done, str(retriever_finetune.trained_dense_directory(args.training_directory))
    )
