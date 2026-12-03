"""`esci runs list|manifest`: inspect run files and rebuild the committed manifest."""

from __future__ import annotations


def register(subparsers) -> None:
    parser = subparsers.add_parser("runs", help="list run files or rebuild results/runs_manifest.json")
    actions = parser.add_subparsers(dest="runs_action", required=True)
    actions.add_parser("list", help="print every run file's sidecar summary").set_defaults(func=_list)
    actions.add_parser("manifest", help="rebuild results/runs_manifest.json").set_defaults(func=_manifest)


def _list(args) -> int:
    from esci_search import runs

    for e in runs.list_runs():
        print(f"{e['protocol']}/{e['split']:5} {e['system']:40} {e['n_queries']:>6} q {e['n_rows']:>9} rows")
    return 0


def _manifest(args) -> int:
    from esci_search import runs

    print(runs.write_manifest())
    return 0
