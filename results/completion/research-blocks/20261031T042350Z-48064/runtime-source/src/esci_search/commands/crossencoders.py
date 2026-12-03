"""`esci crossencoders score|probe|report`: rung L3, zero-shot cross-encoders ranked on raw logits.

Agent-written (2026-10-28). `score` writes one model's Protocol A run files for any subset of
train, dev and test (default dev,test); a split whose run file carries the current recipe is
skipped. It takes --max-minutes, resumes from cached logit shards, and prints PARTIAL or DONE
(docs/architecture.md, "GPU and long jobs"). When the GPU lock refuses (another job past the
wait, another session's ledger hold, or the memory preflight) it prints GPU UNAVAILABLE and exits
3: report that, don't loop on it. It exits 2 when the pinned weights or the inputs fail a check.
`probe` measures what bge-reranker-v2-m3's max_length and precision rules need. `report` prints
the dev metrics of L3 beside L2 and L4; it never reads test.
"""

from __future__ import annotations

import argparse
import sys


def _splits(text: str) -> list[str]:
    from esci_search.runs import SPLITS

    splits = list(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))
    if not splits or any(s not in SPLITS for s in splits):
        raise argparse.ArgumentTypeError(f"expected a comma-separated subset of {','.join(SPLITS)}")
    return splits


def _safe_streams() -> None:
    """Product text holds characters the Windows console codepage can't print."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass


def register(subparsers) -> None:
    from esci_search.crossencoders import CROSS_ENCODERS, DEFAULT_SPLITS, TIMING_PAIRS

    parser = subparsers.add_parser(
        "crossencoders", help="L3: zero-shot cross-encoders on the judged candidates, raw logits"
    )
    actions = parser.add_subparsers(dest="crossencoders_action", required=True)

    score = actions.add_parser("score", help="write one model's Protocol A run files")
    score.add_argument("--model", required=True, choices=sorted(CROSS_ENCODERS))
    score.add_argument(
        "--splits",
        type=_splits,
        default=",".join(DEFAULT_SPLITS),
        help="subset of train,dev,test (default dev,test)",
    )
    score.add_argument("--batch-size", type=int, default=None, help="default: the model's own")
    score.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    score.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop cleanly after this many minutes and print PARTIAL; rerun to resume",
    )
    score.add_argument(
        "--force", action="store_true", help="rewrite run files that are already current"
    )
    score.add_argument(
        "--keep-cache",
        action="store_true",
        help="keep the logit shards under ESCI_DATA/artifacts/crossencoders after DONE",
    )
    score.set_defaults(func=_score)

    probe = actions.add_parser(
        "probe", help="pair lengths in the model's tokenizer, and fp32 vs TF32 timing"
    )
    probe.add_argument("--model", required=True, choices=sorted(CROSS_ENCODERS))
    probe.add_argument("--pairs", type=int, default=TIMING_PAIRS, help="dev pairs to time")
    probe.add_argument("--no-timing", action="store_true", help="lengths only (CPU)")
    probe.add_argument("--device", default=None)
    probe.set_defaults(func=_probe)

    rep = actions.add_parser("report", help="dev metrics of L3 beside L2 and L4 (never test)")
    rep.add_argument("--split", default="dev", choices=("train", "dev"))
    rep.add_argument("--systems", default=None, help="comma-separated run names")
    rep.add_argument("--no-bootstrap", action="store_true")
    rep.add_argument("--json", default=None, help="also write the report to this JSON file")
    rep.set_defaults(func=_report)


def _score(args) -> int:
    import time

    from esci_search import crossencoders, jobs, zeroshot

    _safe_streams()
    spec = crossencoders.CROSS_ENCODERS[args.model]
    start = time.monotonic()
    try:
        done = crossencoders.run_crossencoder(
            spec,
            args.splits,
            device=args.device,
            batch_size=args.batch_size,
            budget=jobs.Budget(args.max_minutes),
            force=args.force,
            keep_cache=args.keep_cache,
        )
    except crossencoders.GpuUnavailable as e:
        # Not PARTIAL: a caller looping until DONE must stop here and report (architecture.md).
        print(f"GPU UNAVAILABLE {spec.system}: {e}", flush=True)
        return 3
    except crossencoders.MismatchError as e:
        print(f"[l3] refused: {e}", file=sys.stderr, flush=True)
        return 2
    if done:
        for split in (s for s in args.splits if s in ("train", "dev")):
            s = zeroshot.sanity_check(spec.system, split)
            print(
                f"[l3] {spec.system} {split}: within-query Spearman(score, gain) mean "
                f"{s['mean_rho']:.4f} (se {s['se']:.4f}, median {s['median_rho']:.4f}, "
                f"{s['share_positive']:.1%} of queries above 0) over {s['n_queries']:,} queries",
                flush=True,
            )
    return jobs.report(
        done, f"{spec.system} [{','.join(args.splits)}] in {time.monotonic() - start:.0f}s"
    )


def _probe(args) -> int:
    import json

    from esci_search import crossencoders

    _safe_streams()
    spec = crossencoders.CROSS_ENCODERS[args.model]
    try:
        record = crossencoders.probe(
            spec, timing=not args.no_timing, n_pairs=args.pairs, device=args.device
        )
    except crossencoders.GpuUnavailable as e:
        print(f"GPU UNAVAILABLE probe {spec.key}: {e}", flush=True)
        return 3
    except crossencoders.MismatchError as e:
        print(f"[l3] refused: {e}", file=sys.stderr, flush=True)
        return 2
    summary = {
        "decision": record["decision"],
        "share_over": {s: v["share_over"] for s, v in record["lengths"]["splits"].items()},
        "over": {s: v["over"] for s, v in record["lengths"]["splits"].items()},
        "timing": record.get("timing"),
        "saved": str(crossencoders.probe_path(spec)),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def _report(args) -> int:
    import json
    from pathlib import Path

    from esci_search import crossencoders

    _safe_streams()
    systems = [s.strip() for s in args.systems.split(",")] if args.systems else None
    rep = crossencoders.report(args.split, systems, bootstrap=not args.no_bootstrap)
    print(crossencoders.format_report(rep), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0
