"""Separate FP32 CUDA canonical scores; CPU ONNX deployment and old caches stay separate."""

from __future__ import annotations

import json
import os
from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser("student-gpu-scores", help="fixed CUDA-FP32 canonical L7 scores")
    actions = parser.add_subparsers(dest="student_gpu_action", required=True)
    for name in ("parity", "score"):
        action = actions.add_parser(name)
        action.add_argument("--variant", choices=("label", "distilled"), required=True)
        action.add_argument("--seed", type=int, choices=(1, 2, 3), required=True)
        action.add_argument("--experiment", required=True)
        action.add_argument("--policy", type=Path)
        action.add_argument("--threads", type=int, choices=(1, 2), default=2)
        action.add_argument("--max-minutes", type=float, default=8)
        if name == "parity":
            action.add_argument("--out", type=Path, required=True)
            action.add_argument("--queries", type=int, default=64)
        else:
            action.add_argument("--parity", type=Path, required=True)
            action.add_argument("--splits", default="dev,test")
        action.set_defaults(func=_run)


def _run(args):
    for key in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[key] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from esci_search import jobs
    from esci_search import student_gpu_scores as module

    common = {
        "experiment": args.experiment,
        "threads": args.threads,
        "max_minutes": args.max_minutes,
        "policy_path": args.policy,
    }
    try:
        if args.student_gpu_action == "parity":
            done = module.parity(
                args.variant, args.seed, out=args.out, n_queries=args.queries, **common
            )
            if done and not json.loads(args.out.read_bytes())["comparison"]["pass"]:
                print(
                    "PARITY FAIL: fixed FP32 tolerance exceeded; canonical GPU publication blocked"
                )
                return 2
        else:
            done = module.score(
                args.variant,
                args.seed,
                parity_path=args.parity,
                splits=args.splits.split(","),
                **common,
            )
    except (ValueError, FileNotFoundError) as exc:
        print(f"student CUDA scores refused: {exc}")
        return 2
    except RuntimeError as exc:
        if str(exc).startswith(("GPU ", "CUDA unavailable")):
            print(f"GPU UNAVAILABLE: {exc}")
            return 3
        raise
    return jobs.report(done, f"student CUDA-FP32 {args.student_gpu_action}")
