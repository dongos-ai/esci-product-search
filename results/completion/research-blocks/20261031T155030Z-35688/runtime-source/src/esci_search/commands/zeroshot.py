"""`esci zeroshot biencoders`: the L2 rung's Protocol A run files from pretrained bi-encoders.

Agent-written (2026-10-28). One model per call, any subset of train, dev and test. Splits whose
run file already carries the current recipe are skipped. The command takes --max-minutes, resumes
from cached embedding shards, and prints PARTIAL or DONE (docs/architecture.md, "GPU and long
jobs"). Repeat a forced job with the same arguments, --force included: it continues from its
force.json and does not rewrite the splits it already rewrote. When the GPU lock refuses
(another job past the wait, another session's ledger hold, or the memory preflight) it prints GPU
UNAVAILABLE and exits 3: report that, don't loop on it. For train and dev it ends with a label
sanity check that needs no evaluator.
"""

from __future__ import annotations

import argparse


def _splits(text: str) -> list[str]:
    from esci_search.runs import SPLITS

    splits = list(dict.fromkeys(s.strip() for s in text.split(",") if s.strip()))
    if not splits or any(s not in SPLITS for s in splits):
        raise argparse.ArgumentTypeError(f"expected a comma-separated subset of {','.join(SPLITS)}")
    return splits


def register(subparsers) -> None:
    from esci_search.zeroshot import BIENCODERS, DEFAULT_BATCH_SIZE

    parser = subparsers.add_parser(
        "zeroshot", help="zero-shot rungs: pretrained models on the judged candidates"
    )
    actions = parser.add_subparsers(dest="zeroshot_action", required=True)

    bi = actions.add_parser(
        "biencoders", help="L2: cosine of query and product-title embeddings, Protocol A run files"
    )
    bi.add_argument("--model", required=True, choices=sorted(BIENCODERS))
    bi.add_argument(
        "--splits", type=_splits, default="train,dev,test", help="subset of train,dev,test"
    )
    bi.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    bi.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    bi.add_argument(
        "--max-minutes",
        type=float,
        default=None,
        help="stop cleanly after this many minutes and print PARTIAL; rerun to resume",
    )
    bi.add_argument(
        "--force",
        action="store_true",
        help=(
            "rewrite run files that are already current; after PARTIAL, repeat the same command "
            "and the forced job continues where it stopped"
        ),
    )
    bi.add_argument(
        "--keep-embeddings",
        action="store_true",
        help="keep the embedding shards under ESCI_DATA/artifacts/zeroshot after writing the run",
    )
    bi.set_defaults(func=_biencoders)


def _biencoders(args) -> int:
    import time

    from esci_search import jobs, zeroshot

    spec = zeroshot.BIENCODERS[args.model]
    start = time.monotonic()
    try:
        done = zeroshot.run_biencoder(
            spec,
            args.splits,
            device=args.device,
            batch_size=args.batch_size,
            budget=jobs.Budget(args.max_minutes),
            force=args.force,
            keep_embeddings=args.keep_embeddings,
        )
    except zeroshot.GpuUnavailable as e:
        # Not PARTIAL: a caller looping until DONE must stop here and report (architecture.md).
        print(f"GPU UNAVAILABLE {spec.system}: {e}", flush=True)
        return 3
    if done:
        for split in (s for s in args.splits if s in ("train", "dev")):
            s = zeroshot.sanity_check(spec.system, split)
            print(
                f"[zeroshot] {spec.system} {split}: within-query Spearman(score, gain) "
                f"mean {s['mean_rho']:.4f} (se {s['se']:.4f}, median {s['median_rho']:.4f}, "
                f"{s['share_positive']:.1%} of queries above 0) over {s['n_queries']:,} queries; "
                f"{s['n_undefined']} queries with a single distinct gain left out",
                flush=True,
            )
    return jobs.report(
        done, f"{spec.system} [{','.join(args.splits)}] in {time.monotonic() - start:.0f}s"
    )
