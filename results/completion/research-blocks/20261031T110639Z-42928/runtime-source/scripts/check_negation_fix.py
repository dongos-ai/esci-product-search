"""Measure the existing three-seed negation-feature ablation's literal violation endpoint."""

from __future__ import annotations

import json

from esci_search import config, reporting, runs, text
from esci_search.evaluation import read_verified_run


def main():
    slices = text.slice_table("dev")
    population = (
        runs.candidates("dev")
        .select("query_id", "query_norm")
        .unique()
        .join(slices.select("query_id", "negation_checkable"), on="query_id")
        .filter("negation_checkable")
        .sort("query_id")
    )
    rows = []
    hashes = {}
    for seed in (1, 2, 3):
        frames = []
        for system in (f"L5-lambdamart-s{seed}", f"L5-lambdamart-noneg-s{seed}"):
            path = runs.run_path("A", "dev", system)
            run = read_verified_run(path)
            hashes[system] = runs._sha256(path)
            flags = text.negation_violations(run, "dev", template="tbc", k=1).sort("query_id")
            if flags["query_id"].to_list() != population["query_id"].to_list():
                raise ValueError("matched violation populations differ")
            frames.append(flags["flagged@1"].to_numpy())
        comparison = reporting.paired(
            frames[0], frames[1], population["query_norm"].to_numpy(), B=10000
        )
        rows.append(
            {
                "seed": seed,
                "fixed": float(frames[0].mean()),
                "without_fix": float(frames[1].mean()),
                "paired": comparison,
                "lower_is_better": True,
            }
        )
    report = {
        "split": "dev",
        "endpoint": "tie-aware chance that top1 mentions a checkable negated term; tbc template",
        "scope": "three matched train-only lexical LambdaMART fits, with/without negation features",
        "n_scored": population.height,
        "n_negation_queries": int(slices["negation"].sum()),
        "uncheckable_negation_queries": int(
            (slices["negation"] & ~slices["negation_checkable"]).sum()
        ),
        "rows": rows,
        "seed_effects": reporting.seed_block({row["seed"]: row["paired"]["diff"] for row in rows}),
        "run_hashes": hashes,
        "parser_source_sha256": reporting.file_sha256(text.__file__),
        "interpretation": "selection-affected development ablation; lexical compatibility is fallible and supplied grades can conflict with literal constraints",
    }
    target = config.results_dir() / "negation_fix_dev.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    lines = [
        "# Negation-feature fix: literal constraint endpoint",
        "",
        report["interpretation"],
        "",
        f"Scored {population.height} checkable development queries; omitted {report['uncheckable_negation_queries']} negation queries with no checkable term.",
        "",
        "| Seed | With fix | Without fix | Difference | Paired 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        pair = row["paired"]
        lines.append(
            f"| {row['seed']} | {row['fixed']:.4f} | {row['without_fix']:.4f} | {pair['diff']:+.4f} | {reporting.fmt_ci(pair['ci_low'], pair['ci_high'], signed=True)} |"
        )
    lines += [
        "",
        "Lower violation is better. Query-cluster intervals are conditional on each trained checkpoint; seed variation is reported separately in JSON. No held-out result or human-adjudicated intent label is implied.",
    ]
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
