"""Explicit dev loss/win sampling and reviewed taxonomy. Agent-written 2026-10-30."""
from pathlib import Path


def register(subparsers):
    p = subparsers.add_parser("errors",help="sample dev losses/wins or summarize completed analyst annotations")
    actions = p.add_subparsers(dest="errors_action",required=True)
    sample = actions.add_parser("sample")
    sample.add_argument("--system",required=True)
    sample.add_argument("--reference",default="L1-bm25-tuned")
    sample.add_argument("--losses",type=int,default=150)
    sample.add_argument("--wins",type=int,default=50)
    sample.set_defaults(func=_sample)
    review = actions.add_parser("summarize")
    review.add_argument("--review",required=True,type=Path)
    review.add_argument("--analyst",default="assistant")
    review.set_defaults(func=_review)


def _sample(args):
    from esci_search.error_analysis import create_sample
    print(create_sample(args.system,args.reference,losses=args.losses,wins=args.wins))
    return 0


def _review(args):
    from esci_search.error_analysis import finish_review
    print(finish_review(args.review,analyst=args.analyst))
    return 0
