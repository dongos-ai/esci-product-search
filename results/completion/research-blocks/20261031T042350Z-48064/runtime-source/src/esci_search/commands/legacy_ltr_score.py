"""Score the frozen judged-only L5 controls without whole-population token dictionaries."""

from esci_search.commands.ltr import _seeds


def register(subparsers):
    p = subparsers.add_parser(
        "legacy-ltr-score", help="bounded label-free A scoring for frozen L5 controls"
    )
    p.add_argument("--split", choices=("dev", "test"), default="test")
    p.add_argument("--variant", choices=("lexical", "noneg", "cosine"), default="lexical")
    p.add_argument("--seeds", type=_seeds, default=(1, 2, 3))
    p.add_argument("--query-shard-size", type=int, default=50)
    p.add_argument("--max-minutes", type=float, default=7.0)
    p.add_argument("--memory-gib", type=int, choices=(1, 2, 3), default=3)
    p.set_defaults(func=_run)


def _run(args):
    from esci_search import jobs
    from esci_search.loadtest import cap_memory, thread_environment

    thread_environment(2)
    print(cap_memory(args.memory_gib), flush=True)
    from esci_search.legacy_ltr_score import score

    return jobs.report(
        score(
            split=args.split,
            variant=args.variant,
            seeds=args.seeds,
            query_shard_size=args.query_shard_size,
            max_minutes=args.max_minutes,
        ),
        "legacy L5 A runs",
    )
