"""Command-line entry point: `uv run esci ...`. Agent-scaffolded plumbing."""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys


def _register_command_modules(commands) -> None:
    """Add every esci_search.commands module's subcommands. A broken module is reported, not fatal."""
    from esci_search import commands as package

    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda i: i.name):
        try:
            importlib.import_module(f"esci_search.commands.{info.name}").register(commands)
        except Exception as e:  # noqa: BLE001 - isolate arbitrary command import/registration failures
            print(f"warning: command module {info.name} failed to load: {e}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="esci", description="Hard-query product search on Amazon ESCI.")
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser("data", help="download, verify and prepare the ESCI files")
    actions = data.add_subparsers(dest="action", required=True)
    download = actions.add_parser("download", help="fetch the official files (~1.16 GB) into ESCI_DATA/raw")
    download.add_argument("--force", action="store_true", help="re-download even if valid files exist")
    actions.add_parser("verify", help="check sizes, checksums, the ESCI README counts and join integrity")
    actions.add_parser("prepare", help="build the US Task-1 tables and seal the test labels")
    actions.add_parser("where", help="print the data and ledger paths")

    commands.add_parser("smoke", help="day-1 install smoke test")
    _register_command_modules(commands)

    args = parser.parse_args(argv)

    if getattr(args, "func", None) is not None:
        return int(args.func(args) or 0)
    if args.command == "smoke":
        from esci_search import smoke

        return smoke.run()

    from esci_search import config
    from esci_search import data as esci_data

    if args.action == "where":
        for label, path in (
            ("data root", config.data_root()),
            ("raw", config.raw_dir()),
            ("prepared", config.prepared_dir()),
            ("sealed", config.sealed_dir()),
            ("ledger", config.ledger_path()),
        ):
            print(f"{label:10} {path}")
        return 0
    if args.action == "download":
        esci_data.download(force=args.force)
        return 0
    if args.action == "verify":
        return 0 if esci_data.verify() else 1
    if args.action == "prepare":
        print(json.dumps(esci_data.prepare(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
