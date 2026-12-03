"""Synthetic A/A and sample-size analysis. Agent-written 2026-10-30."""


def register(subparsers):
    parser=subparsers.add_parser("launch-aa",help="validate user-clustered launch analysis on synthetic A/A data")
    parser.add_argument("--replicates",type=int,default=2000)
    parser.add_argument("--users-per-arm",type=int,default=2000)
    parser.add_argument("--seed",type=int,default=0)
    parser.set_defaults(func=_run)


def _run(args):
    from esci_search.launch_design import write_aa_report
    result=write_aa_report(replicates=args.replicates,users_per_arm=args.users_per_arm,seed=args.seed)
    print(f"DONE synthetic A/A ({result['replicates']} replicates): naive={result['naive']['false_positive_rate']:.4f}, "
          f"user-delta={result['user_delta']['false_positive_rate']:.4f}; no observed shopper outcome")
    return 0
