"""Fixed development operating-grid commands; nothing is launched during import."""

from pathlib import Path


def register(subparsers):
    parser = subparsers.add_parser(
        "operating-grid", help="checked36-cell development operating-point evidence"
    )
    actions = parser.add_subparsers(dest="grid_action", required=True)
    for name in ("plan", "score-a", "benchmark", "aggregate"):
        action = actions.add_parser(name)
        action.add_argument("--manifest", type=Path, required=True)
        action.add_argument("--out", type=Path, required=True)
        if name in ("benchmark", "score-a"):
            action.add_argument("--cell-id", required=True)
            action.add_argument("--max-minutes", type=float, default=8)
        if name == "benchmark":
            action.add_argument("--cpus", required=True, help="exact verified SMT pair, e.g.14,15")
            action.add_argument("--memory-gib", type=int, choices=(8, 12, 16), default=12)
        if name == "score-a":
            action.add_argument("--cpus", default="8,9")
            action.add_argument("--memory-gib", type=int, choices=(3, 4, 8), default=4)
        action.set_defaults(func=_run)


def _run(args):
    import json
    import math
    import os

    for key in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[key] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from esci_search import operating_grid as grid
    from esci_search import operating_grid_evidence as evidence

    try:
        if args.grid_action == "plan":
            result = evidence.command_plan(args.manifest, args.out)
            grid.write(args.out / "commands.json", result)
        elif args.grid_action in ("benchmark", "score-a"):
            if not math.isfinite(args.max_minutes) or not 0 < args.max_minutes <= 8:
                raise ValueError("benchmark budget must be positive and at most8 minutes")
            if args.grid_action == "benchmark":
                grid.configure_resources([int(c) for c in args.cpus.split(",")], args.memory_gib)
                result = evidence.benchmark_manifest(
                    args.manifest, args.cell_id, args.out, max_minutes=args.max_minutes
                )
            else:
                from esci_search import loadtest

                limits = loadtest.cap_memory(args.memory_gib)
                affinity = loadtest.pin([int(c) for c in args.cpus.split(",")])
                if len(affinity) != 2:
                    raise ValueError("A child requires exactly two logical CPUs")
                result = evidence.score_a(
                    args.manifest,
                    args.cell_id,
                    max_minutes=args.max_minutes,
                    resource_scope={
                        "native_memory_limit": limits,
                        "observed_affinity": affinity,
                        "threads": 2,
                    },
                )
                grid.write(args.out / "a-scores" / (args.cell_id + ".json"), result)
        else:
            result = evidence.aggregate(args.manifest, args.out)
    except grid.BudgetExpired:
        print(
            "PARTIAL operating-grid benchmark; incomplete attempt preserved, rerun full fixed sample"
        )
        return 0
    except (ValueError, OSError) as error:
        print(f"operating-grid refused: {error}")
        return 2
    print(json.dumps({"status": result.get("status", "planned"), "output": str(args.out)}))
    if args.grid_action == "score-a":
        from esci_search import jobs

        return jobs.report(
            result["status"] == "complete", "operating-grid paired A score computation"
        )
    return 0
