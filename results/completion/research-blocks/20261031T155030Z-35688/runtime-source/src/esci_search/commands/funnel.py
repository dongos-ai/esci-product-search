"""Development-only funnel diagnostics."""


def register(subparsers):
    p = subparsers.add_parser("funnel", help="judged Exact and teacher-top10 survival by dev stage")
    p.add_argument(
        "--stage",
        action="append",
        required=True,
        help="label=ProtocolBSystem:depth; repeat in pipeline order",
    )
    p.add_argument("--teacher", default="L6-teacher")
    p.add_argument("--B", type=int, default=10000)
    p.set_defaults(func=_run)


def _run(args):
    from esci_search.funnel import report_stages

    print(report_stages(args.stage, teacher_system=args.teacher, B=args.B))
    return 0
