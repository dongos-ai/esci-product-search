"""Keep seed variability distinct from query intervals in development ablations."""


def register(subparsers):
    p = subparsers.add_parser("ablations", help="three-seed matched development comparison")
    p.add_argument("--name", required=True)
    p.add_argument("--a", required=True, help="system name with {seed} placeholder")
    p.add_argument("--b", required=True, help="system name or {seed} pattern")
    p.add_argument("--metric", default="ndcg")
    p.add_argument("--B", type=int, default=10000)
    p.add_argument("--recipes-tried", type=int, default=2)
    p.set_defaults(func=_run)


def _run(args):
    from esci_search.ablation_report import compare

    print(
        compare(
            args.name,
            args.a,
            args.b,
            metric=args.metric,
            B=args.B,
            recipes_tried=args.recipes_tried,
        )
    )
    return 0
