"""Regenerate standalone figures from saved aggregate evidence."""

from pathlib import Path


def register(subparsers):
    p = subparsers.add_parser(
        "figures", help="render exploratory dev, load and synthetic A/A evidence"
    )
    p.add_argument("--evaluation", type=Path, default=Path("results/completion/evaluation.json"))
    p.add_argument("--output", type=Path, default=Path("results/figures"))
    p.add_argument("--loadtest", type=Path)
    p.add_argument("--launch", type=Path, default=Path("results/launch_aa.json"))
    p.set_defaults(func=_run)


def _run(args):
    from esci_search.figures import make_figures

    for path in make_figures(
        args.evaluation, output=args.output, loadtest=args.loadtest, launch=args.launch
    ):
        print(path)
    return 0
