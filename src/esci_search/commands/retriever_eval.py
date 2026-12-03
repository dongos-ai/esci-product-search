"""CPU evaluation for separately namespaced train-A retrievers."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser(
        "retriever-eval", help="calibrate and evaluate registered learned retrievers on CPU"
    )
    commands = parser.add_subparsers(dest="retriever_eval_action", required=True)
    for action, help_text in (
        ("calibrate", "same256-query exact/HNSW recall calibration"),
        ("retrieve", "learned dense catalog runs; no judgments"),
        ("fuse", "apply frozen-v1 RRF and catalog deduplication"),
        ("report", "dev-only bounds, pool recall and paired comparisons"),
    ):
        command = commands.add_parser(action, help=help_text)
        command.add_argument("training_directory", type=Path)
        if action in ("retrieve", "fuse"):
            command.add_argument("--splits", default="dev")
            command.add_argument("--max-minutes", type=float, default=8)
        if action == "report":
            command.add_argument("--B", type=int, default=10_000)
        command.set_defaults(func=_run)
    select = commands.add_parser("select", help="verify all9 reports and freeze arm/median seed")
    select.add_argument("training_directories", nargs="*", type=Path)
    select.add_argument("--output", type=Path)
    select.set_defaults(func=_run)


def _run(args):
    from esci_search import jobs, retriever_evaluation

    action = args.retriever_eval_action
    try:
        if action == "calibrate":
            result = retriever_evaluation.calibrate_fit(args.training_directory)
        elif action in ("retrieve", "fuse"):
            splits = tuple(split.strip() for split in args.splits.split(",") if split.strip())
            if not splits or any(split not in ("train", "dev", "test") for split in splits):
                raise ValueError("splits must be a nonempty train/dev/test list")
            worker = (
                retriever_evaluation.retrieve_fit
                if action == "retrieve"
                else retriever_evaluation.fuse_fit
            )
            return jobs.report(
                worker(args.training_directory, splits, max_minutes=args.max_minutes),
                f"learned {action}",
            )
        elif action == "report":
            result = retriever_evaluation.report_fit(args.training_directory, B=args.B)
        else:
            result = retriever_evaluation.select_fits(
                args.training_directories or None, output=args.output
            )
    except (ValueError, FileNotFoundError, PermissionError) as error:
        print(f"[retriever-eval] refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return jobs.report(True, f"learned {action}")
