"""`esci student train|score|export`. Agent-written (2026-10-28).

Training and scoring use PARTIAL/DONE with checkpoint/cache resume. Missing teachers are an
error; --variant label is the explicit label-only fallback. Export is always CPU-only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "student", help="L7 MiniLM-L6 distillation, matched twin and ONNX export"
    )
    actions = parser.add_subparsers(dest="student_action", required=True)
    train = actions.add_parser(
        "train", help="resumable train-only fit; teacher required for distilled"
    )
    _model(train)
    train.add_argument("--source", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--batch-size", type=int, default=32)
    train.add_argument("--lr", type=float, default=2e-5)
    train.add_argument("--temperature", type=float, default=2.0)
    train.add_argument("--alpha", type=float, default=0.7)
    train.add_argument("--teacher-epochs", type=int, default=1)
    train.add_argument(
        "--objective",
        choices=("kl-bce", "margin-mse", "binary-bce", "gain-mse", "class-ce"),
        default="kl-bce",
    )
    train.add_argument("--template", choices=("t", "tbc", "tbcb", "tbcd"), default="tbc")
    train.add_argument(
        "--pool", type=Path, help="checked augmented train pool; requires margin-mse"
    )
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--threads", type=int, choices=(1, 2), default=2)
    train.add_argument("--max-minutes", type=float, default=None)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--max-steps", type=int)
    train.add_argument("--subset-queries", type=int)
    train.add_argument("--save-every", type=int, default=200)
    train.set_defaults(func=_train)
    score = actions.add_parser(
        "score", help="score every dev/test candidate from a finished student"
    )
    _model(score)
    score.add_argument("--splits", default="dev")
    score.add_argument("--export-dir", type=Path)
    score.add_argument("--int8", action="store_true", dest="quantized")
    score.add_argument("--batch-size", type=int, default=20)
    score.add_argument("--score-tag", default="", help="optional safe suffix for this scoring run")
    score.add_argument("--threads", type=int, choices=(1, 2), default=2)
    score.add_argument("--max-minutes", type=float, default=None)
    score.set_defaults(func=_score)
    export = actions.add_parser(
        "export", help="immutable CPU fp32 + per-channel dynamic int8 export"
    )
    export.add_argument("--source", required=True, help="cached model ID or local model directory")
    export.add_argument("--out", required=True, type=Path)
    export.add_argument(
        "--trained-student", action="store_true", help="verify completed student provenance"
    )
    export.add_argument("--threads", type=int, choices=(1, 2), default=2)
    export.add_argument("--reduce-range", action="store_true", help="use on hosts without VNNI")
    export.add_argument(
        "--max-length",
        type=int,
        choices=(32, 64, 128),
        default=64,
        help="deployment token cap; does not refit a trained64 model",
    )
    export.set_defaults(func=_export)
    pool = actions.add_parser("pool", help="freeze judged UNION retrieved top-K train candidates")
    pool.add_argument(
        "--candidate-run",
        required=True,
        help="Protocol B train system; e.g. B-hybrid-rrf or B-bm25",
    )
    pool.add_argument("--out", required=True, type=Path)
    pool.add_argument("--top-k", type=int, default=200)
    pool.add_argument("--unjudged-weight", type=float, default=0.1)
    pool.add_argument("--query-shard-size", type=int, default=100)
    pool.add_argument("--max-minutes", type=float)
    pool.set_defaults(func=_pool)
    pseudo = actions.add_parser(
        "pool-score", help="cross-fitted teacher targets for every augmented pair"
    )
    pseudo.add_argument("--pool", required=True, type=Path)
    pseudo.add_argument("--epochs", type=int, default=1)
    pseudo.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    pseudo.add_argument("--threads", type=int, choices=(1, 2), default=2)
    pseudo.add_argument("--shard-size", type=int, default=512)
    pseudo.add_argument("--max-minutes", type=float)
    pseudo.set_defaults(func=_pool_score)
    trace = actions.add_parser("trace", help="freeze exact engine pre-CE dev candidate batches")
    trace.add_argument("--bundle", required=True, type=Path)
    trace.add_argument("--out", required=True, type=Path)
    trace.add_argument("--k", type=int, help="explicit K operating-point ablation")
    trace.add_argument("--max-queries", type=int, help="pilot only; omitted means full dev")
    trace.add_argument("--max-minutes", type=float)
    trace.set_defaults(func=_trace)
    gate = actions.add_parser(
        "quantization-gate", help="actual serving-batch fp32/int8 dev bound TOST"
    )
    gate.add_argument("--trace", required=True, type=Path)
    gate.add_argument("--export-dir", required=True, type=Path)
    gate.add_argument("--out", required=True, type=Path)
    gate.add_argument(
        "--proxy-ndcg-margin",
        "--margin",
        dest="margin",
        type=float,
        help="optional endpoint-proxy nDCG margin; does not establish unknown-label equivalence",
    )
    gate.add_argument(
        "--raw-dcg-margin",
        required=True,
        type=float,
        help="explicit raw DCG@10 margin for shared-unknown-label robust gate",
    )
    gate.add_argument("--B", type=int, default=10000)
    gate.add_argument("--max-minutes", type=float)
    gate.set_defaults(func=_quantization_gate)
    agate = actions.add_parser(
        "protocol-a-gate", help="separate full-judged-list fp32/int8 nDCG TOST"
    )
    _model(agate)
    agate.add_argument("--export-dir", required=True, type=Path)
    agate.add_argument("--out", required=True, type=Path)
    agate.add_argument("--margin", required=True, type=float)
    agate.add_argument("--B", type=int, default=10000)
    agate.add_argument("--max-minutes", type=float)
    agate.add_argument("--batch-size", type=int, default=20)
    agate.add_argument("--score-tag", default="")
    agate.set_defaults(func=_protocol_a_gate)


def _model(parser) -> None:
    parser.add_argument("--variant", choices=("distilled", "label"), required=True)
    parser.add_argument("--seed", choices=(1, 2, 3), type=int, required=True)
    parser.add_argument(
        "--experiment", default="", help="separate original/augmentation/ablation artifact suffix"
    )


def _run(action, detail: str) -> int:
    from esci_search import jobs, student

    try:
        done = action()
    except RuntimeError as exc:
        if str(exc).startswith(("GPU held by another session", "GPU preflight")):
            print(f"GPU UNAVAILABLE student {detail}: {exc}", flush=True)
            return 3
        raise
    except (student.MismatchError, ValueError, FileNotFoundError) as exc:
        print(f"[student] refused: {exc}", file=sys.stderr)
        return 2
    return jobs.report(done, detail)


def _train(args) -> int:
    from esci_search import student

    kwargs = vars(args).copy()
    for key in ("func", "command", "student_action"):
        kwargs.pop(key, None)
    return _run(lambda: student.train(**kwargs), f"student train {args.variant} s{args.seed}")


def _score(args) -> int:
    from esci_search import student

    return _run(
        lambda: student.score(
            args.variant,
            args.seed,
            splits=[s.strip() for s in args.splits.split(",") if s.strip()],
            export_dir=args.export_dir,
            quantized=args.quantized,
            threads=args.threads,
            batch_size=args.batch_size,
            max_minutes=args.max_minutes,
            experiment=args.experiment,
            score_tag=args.score_tag,
        ),
        f"student score {args.variant} s{args.seed}",
    )


def _export(args) -> int:
    from esci_search import student

    def action():
        manifest = student.export_model(
            args.source,
            args.out,
            trained_student=args.trained_student,
            threads=args.threads,
            reduce_range=args.reduce_range,
            max_length=args.max_length,
        )
        print(
            json.dumps(
                {
                    "output": str(args.out),
                    "provenance": manifest["provenance"]["kind"],
                    "parity": manifest["parity"],
                    "int8_smoke": manifest["int8_smoke"],
                },
                indent=2,
            )
        )
        return True

    return _run(action, "student export")


def _pool(args):
    from esci_search import student

    def action():
        metadata = student.prepare_pool(
            args.candidate_run,
            args.out,
            top_k=args.top_k,
            unjudged_weight=args.unjudged_weight,
            query_shard_size=args.query_shard_size,
            max_minutes=args.max_minutes,
        )
        print(json.dumps(metadata, indent=2))
        return metadata.get("status") != "partial"

    return _run(action, "student augmented pool")


def _pool_score(args):
    from esci_search import student

    return _run(
        lambda: student.score_pool(
            args.pool,
            epochs=args.epochs,
            device=args.device,
            threads=args.threads,
            max_minutes=args.max_minutes,
            shard_size=args.shard_size,
        ),
        "student cross-fit pool targets",
    )


def _trace(args):
    from esci_search import student

    return _run(
        lambda: student.freeze_serving_trace(
            args.bundle,
            args.out,
            max_minutes=args.max_minutes,
            max_queries=args.max_queries,
            k=args.k,
        ),
        "student serving trace",
    )


def _quantization_gate(args):
    from esci_search import student

    return _run(
        lambda: student.quantization_gate(
            args.trace,
            args.export_dir,
            args.out,
            margin=args.margin,
            raw_dcg_margin=args.raw_dcg_margin,
            B=args.B,
            max_minutes=args.max_minutes,
        ),
        "student quantization evaluation (read report for gate verdict)",
    )


def _protocol_a_gate(args):
    from esci_search import student

    return _run(
        lambda: student.protocol_a_quantization_gate(
            args.variant,
            args.seed,
            args.export_dir,
            args.out,
            experiment=args.experiment,
            margin=args.margin,
            B=args.B,
            max_minutes=args.max_minutes,
            batch_size=args.batch_size,
            score_tag=args.score_tag,
        ),
        "Protocol A quantization evaluation (read report for gate verdict)",
    )
