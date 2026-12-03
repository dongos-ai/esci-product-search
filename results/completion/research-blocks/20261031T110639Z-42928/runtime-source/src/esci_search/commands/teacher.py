"""`esci teacher train|score|gate`: rung L6, the gte-reranker-modernbert-base 4-class teacher.

Agent-written (2026-10-28). Training and scoring are resumable: they print PARTIAL when the
--max-minutes budget runs out (or this project's GPU lock stays busy past it) and DONE when the
work is complete; repeat the same command until DONE. They print GPU UNAVAILABLE and exit 3 when
gpu.lock refuses because another session holds the GPU (the shared ledger) or its memory: report
that, never loop on it. They exit 2 without either word when a finished model, checkpoint or
output belongs to another config or checkpoint (move the model directory away, or pass --force
to `score`). `gate` reads only dev run files and needs no GPU.
"""

from __future__ import annotations

import argparse
import sys

VARIANTS = ("full", "f0", "f1")  # teacher.VARIANTS; repeated so `esci --help` stays light


def _splits(text: str) -> list[str]:
    splits = list(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))
    if not splits or any(s not in ("train", "dev", "test") for s in splits):
        raise argparse.ArgumentTypeError("expected a comma-separated subset of train,dev,test")
    return splits


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "teacher", help="rung L6: gte-reranker-modernbert-base fine-tuned on E/S/C/I"
    )
    actions = parser.add_subparsers(dest="teacher_action", required=True)

    train = actions.add_parser("train", help="fine-tune one variant; resumable")
    _variant(train)
    train.add_argument(
        "--max-minutes", type=float, default=None, help="stop, checkpoint and print PARTIAL"
    )
    train.add_argument(
        "--max-len", type=int, default=None, help="token cap (default teacher.MAX_LEN)"
    )
    train.add_argument(
        "--sampler",
        choices=("grouped", "random"),
        default=None,
        help="batch sampler (default teacher.SAMPLER); --smoke uses it to time the alternatives",
    )
    train.add_argument(
        "--smoke",
        action="store_true",
        help="1,000-query subset, 300 steps, separate directory; never scored",
    )
    train.add_argument("--tag", default="", help="suffix for the smoke directory")
    train.add_argument("--max-steps", type=int, default=None, help="smoke only")
    train.add_argument("--subset-queries", type=int, default=None, help="smoke only")
    train.add_argument(
        "--save-every", type=int, default=2000, help="checkpoint every N steps (0: only on expiry)"
    )
    train.set_defaults(func=_train)

    score = actions.add_parser(
        "score", help="write a trained variant's run files and logits; resumable"
    )
    _variant(score)
    score.add_argument(
        "--splits",
        type=_splits,
        default=None,
        help="full: dev,test (default); f0/f1: train,dev (default). train = the cross-fit half",
    )
    score.add_argument("--max-minutes", type=float, default=None)
    score.add_argument(
        "--force",
        action="store_true",
        help="rescore outputs that came from another checkpoint; rebuild the run manifest after",
    )
    score.add_argument(
        "--tf32", action="store_true", help="TF32 matmuls for scoring (default: full fp32)"
    )
    score.set_defaults(func=_score)

    gate = actions.add_parser(
        "gate", help="dev gate: teacher vs the best L3 (paired cluster bootstrap on nDCG)"
    )
    gate.add_argument("--epochs", type=int, default=1)
    gate.add_argument("--system", default=None, help="default L6-teacher (or -e<N>)")
    gate.add_argument(
        "--baselines", type=_names, default=None, help="comma-separated dev systems to compare"
    )
    gate.add_argument("--out", default=None, help="also write the JSON here")
    gate.set_defaults(func=_gate)


def _variant(parser) -> None:
    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        required=True,
        help="full: every role=train query; f0/f1: the role=train queries of fold 0/1",
    )
    parser.add_argument("--epochs", type=int, default=1, help="1 (the recipe) or 2 (the retry)")


def _safe_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def _train(args) -> int:
    from esci_search import jobs, teacher

    _safe_streams()
    if (args.max_steps or args.subset_queries) and not args.smoke:
        print("--max-steps and --subset-queries are for --smoke runs only", file=sys.stderr)
        return 2
    try:
        done = teacher.train(
            args.variant,
            epochs=args.epochs,
            max_minutes=args.max_minutes,
            smoke=args.smoke,
            tag=args.tag,
            max_steps=args.max_steps,
            subset_queries=args.subset_queries,
            max_len=args.max_len or teacher.MAX_LEN,
            sampler=args.sampler or teacher.SAMPLER,
            save_every=args.save_every,
        )
    except teacher.GpuUnavailable as e:
        print(f"GPU UNAVAILABLE teacher train {args.variant}: {e}", flush=True)
        return 3
    except (teacher.MismatchError, ValueError) as e:
        print(f"[teacher] refused: {e}", file=sys.stderr)
        return 2
    return jobs.report(done, f"teacher train {args.variant} e{args.epochs}")


def _score(args) -> int:
    from esci_search import jobs, teacher

    _safe_streams()
    try:
        done = teacher.score(
            args.variant,
            args.splits,
            epochs=args.epochs,
            max_minutes=args.max_minutes,
            force=args.force,
            tf32=args.tf32,
        )
    except teacher.GpuUnavailable as e:
        print(f"GPU UNAVAILABLE teacher score {args.variant}: {e}", flush=True)
        return 3
    except (teacher.MismatchError, FileNotFoundError, ValueError) as e:
        print(f"[teacher] refused: {e}", file=sys.stderr)
        return 2
    return jobs.report(done, f"teacher score {args.variant} e{args.epochs}")


def _gate(args) -> int:
    import json
    from pathlib import Path

    from esci_search import teacher

    _safe_streams()
    result = teacher.gate(args.system, args.baselines, epochs=args.epochs)
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    return 0
