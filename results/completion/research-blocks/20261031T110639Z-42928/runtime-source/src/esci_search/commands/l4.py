"""`esci l4 train|score|check`: rung L4, the ESCI README cross-encoder recipe re-run.

Agent-written (2026-10-28). Training and scoring are resumable: they print PARTIAL when the
--max-minutes budget runs out (or the GPU is busy) and DONE when the work is complete. They exit
2 without either word when a finished model or run file does not match the request (a different
holdout or precision, or run files from another checkpoint): move the old model directory away,
or pass --force to `score`, as the message says.
"""

from __future__ import annotations

import sys


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "l4", help="rung L4: re-run the ESCI README cross-encoder recipe"
    )
    actions = parser.add_subparsers(dest="l4_action", required=True)

    train = actions.add_parser("train", help="fine-tune one (variant, seed); resumable")
    _common(train)
    train.add_argument(
        "--max-minutes", type=float, default=None, help="stop, checkpoint and print PARTIAL"
    )
    train.add_argument(
        "--n-holdout",
        type=int,
        default=400,
        help=(
            "README holdout size (launch-experiments-task1.sh passes 400 for us); 0 = no holdout,"
            " carve only (all 16,820 role=train queries, the pool L7 trains on)"
        ),
    )
    train.add_argument(
        "--tf32", action="store_true", help="TF32 matmuls (default: full fp32, as the recipe)"
    )
    train.add_argument(
        "--smoke",
        action="store_true",
        help="1,000-query subset, 300 steps, separate directory; never scored",
    )
    train.add_argument("--tag", default="", help="suffix for the smoke directory")
    train.add_argument(
        "--max-steps", type=int, default=None, help="stop after this many steps (smoke only)"
    )
    train.add_argument(
        "--subset-queries", type=int, default=None, help="train on the first N queries (smoke only)"
    )
    train.add_argument(
        "--save-every", type=int, default=2000, help="checkpoint every N steps (0 = only on expiry)"
    )
    train.set_defaults(func=_train)

    score = actions.add_parser(
        "score", help="write the Protocol A run files for a trained (variant, seed)"
    )
    _common(score)
    score.add_argument(
        "--splits", default=None, help="comma-separated; default dev,test (carve) or test (full)"
    )
    score.add_argument("--max-minutes", type=float, default=None)
    score.add_argument(
        "--force",
        action="store_true",
        help="rescore and overwrite existing run files (needed when they came from another "
        "checkpoint); rebuild the run manifest afterwards",
    )
    score.add_argument("--batch-size", type=int, default=256)
    score.set_defaults(func=_score)

    check = actions.add_parser(
        "check", help="dev mean within-query Spearman(score, gain) from the dev run file"
    )
    check.add_argument("--seed", type=int, required=True)
    check.set_defaults(func=_check)


def _common(parser) -> None:
    parser.add_argument(
        "--variant",
        choices=("carve", "full"),
        required=True,
        help="carve: role=train queries; full: train+dev, the README's pool (L4 anchor)",
    )
    parser.add_argument("--seed", type=int, required=True)


def _safe_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def _train(args) -> int:
    from esci_search import finetune_l4, jobs

    _safe_streams()
    if (args.max_steps or args.subset_queries) and not args.smoke:
        print("--max-steps and --subset-queries are for --smoke runs only", file=sys.stderr)
        return 2
    if args.n_holdout < 0 or (args.n_holdout == 0 and args.variant != "carve"):
        print(
            "--n-holdout must be positive; 0 (no holdout) is for --variant carve only",
            file=sys.stderr,
        )
        return 2
    try:
        done = finetune_l4.train(
            args.variant,
            args.seed,
            max_minutes=args.max_minutes,
            n_holdout=args.n_holdout,
            smoke=args.smoke,
            tag=args.tag,
            max_steps=args.max_steps,
            subset_queries=args.subset_queries,
            tf32=args.tf32,
            save_every=args.save_every,
        )
    except finetune_l4.MismatchError as e:
        print(f"[l4] refused: {e}", file=sys.stderr)
        return 2
    return jobs.report(done, f"l4 train {args.variant} s{args.seed}")


def _score(args) -> int:
    from esci_search import finetune_l4, jobs

    _safe_streams()
    splits = [s.strip() for s in args.splits.split(",")] if args.splits else None
    try:
        done = finetune_l4.score(
            args.variant,
            args.seed,
            splits,
            max_minutes=args.max_minutes,
            force=args.force,
            batch_size=args.batch_size,
        )
    except finetune_l4.MismatchError as e:
        print(f"[l4] refused: {e}", file=sys.stderr)
        return 2
    return jobs.report(done, f"l4 score {args.variant} s{args.seed}")


def _check(args) -> int:
    import json

    from esci_search import finetune_l4, runs

    _safe_streams()
    system = finetune_l4.system_name("carve", args.seed)
    if not runs.run_exists("A", "dev", system):
        print(
            f"no dev run file for {system}; run `esci l4 score --variant carve --seed {args.seed}`",
            file=sys.stderr,
        )
        return 1
    print(
        json.dumps(
            {"system": system, **finetune_l4.dev_spearman(runs.read_run("A", "dev", system))},
            indent=2,
        )
    )
    return 0
