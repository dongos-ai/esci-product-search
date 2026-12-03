"""Development comparisons that retain training-seed and query uncertainty separately."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from esci_search import config, evaluator, reporting, runs


def seed_effects(frames, clusters, *, metric="ndcg", B=10000):
    if set(frames) != {1, 2, 3}:
        raise ValueError("all three training seeds are required for a procedure comparison")
    order = frames[1][0]["query_id"].to_list()
    if len(order) != len(set(order)) or len(clusters) != len(order):
        raise ValueError("unique aligned query population required")
    arrays = {}
    keep = np.ones(len(order), dtype=bool)
    for seed, (a, b) in frames.items():
        if a["query_id"].to_list() != order or b["query_id"].to_list() != order:
            raise ValueError("matched seed/query populations differ")
        av, bv = a[metric].to_numpy().astype(float), b[metric].to_numpy().astype(float)
        keep &= np.isfinite(av) & np.isfinite(bv)
        arrays[seed] = (av, bv)
    if keep.sum() < 2:
        raise ValueError("at least two commonly defined queries required")
    clusters = np.asarray(clusters)[keep]
    rows = {}
    effects = {}
    differences = []
    for seed, (av, bv) in arrays.items():
        av, bv = av[keep], bv[keep]
        rows[str(seed)] = reporting.paired(av, bv, clusters, B=B)
        effects[seed] = float((av - bv).mean())
        differences.append(av - bv)
    seed_summary = reporting.seed_block(effects)
    return {
        "metric": metric,
        "n_queries_common": int(keep.sum()),
        "n_excluded": int((~keep).sum()),
        "n_training_seeds": 3,
        "paired_query_comparisons_by_seed": rows,
        "seed_summary": seed_summary,
        "procedure_effect_supported_by_seed_rule": bool(seed_summary["claim"]),
        "seed_rule": "all three effect signs agree and absolute mean exceeds two training-seed SEs; exploratory dev criterion",
        "conditional_query_interval_for_three_fit_mean": reporting.summarize(
            np.mean(differences, axis=0), clusters, B=B
        ),
        "interval_scope": "query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining",
        "inference": "selection-affected development analysis; no held-out or multiplicity-adjusted claim",
    }


def compare(name, a_pattern, b_pattern, *, metric="ndcg", B=10000, recipes_tried=2):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name) or recipes_tried < 2:
        raise ValueError("use a safe analysis name and report at least two observed recipes")
    if metric not in {"ndcg", "ndcg@10", "irrelevant@4", "exact_p@4"} or B < 1000:
        raise ValueError("supported metric and at least 1000 bootstrap replicates required")
    for pattern in (a_pattern, b_pattern):
        if (
            pattern.count("{seed}") > 1
            or not re.fullmatch(r"[A-Za-z0-9_.{}-]+", pattern)
            or "{" in pattern.replace("{seed}", "")
            or "}" in pattern.replace("{seed}", "")
        ):
            raise ValueError("system patterns may contain only a literal {seed} placeholder")
    qrels = runs.labels("dev")
    population = runs.candidates("dev").select("query_id", "query_norm").unique().sort("query_id")
    frames = {}
    sources = {}
    for seed in (1, 2, 3):
        pair = []
        for pattern in (a_pattern, b_pattern):
            system = pattern.format(seed=seed)
            path = runs.run_path("A", "dev", system)
            raw, observed = reporting.read_run_bytes(path)
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if metadata.get("sha256") != observed:
                raise ValueError("ablation input run checksum mismatch")
            runs._validate(raw, "A", "dev")
            values = evaluator.evaluate_frame(raw, qrels)
            if values["query_id"].to_list() != population["query_id"].to_list():
                raise ValueError("ablation run differs from complete development population")
            sources[system] = {
                "sha256": observed,
                "model_sha256": metadata.get("model_sha256"),
                "seed": metadata.get("seed"),
                "config": metadata.get("config"),
            }
            pair.append(values)
        frames[seed] = tuple(pair)
    report = seed_effects(frames, population["query_norm"].to_numpy(), metric=metric, B=B)
    report.update(
        name=name,
        a_pattern=a_pattern,
        b_pattern=b_pattern,
        split="dev",
        gain_table="linear_corrected",
        recipes_tried_in_this_analysis=recipes_tried,
        seeds_are_replicates_not_tuning_configs=True,
        input_runs=sources,
        source_sha256=runs._sha256(Path(__file__)),
        bootstrap_replicates=B,
    )
    directory = config.results_dir() / "ablations"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        f"# {name}: development seed analysis",
        "",
        report["inference"],
        "",
        f"All differences are `{a_pattern}` minus `{b_pattern}` on {metric}.",
        "",
        "| Seed | Difference | Query-cluster 95% CI |",
        "|---|---:|---:|",
    ]
    for seed, row in report["paired_query_comparisons_by_seed"].items():
        lines.append(
            f"| {seed} | {row['diff']:+.6f} | {reporting.fmt_ci(row['ci_low'], row['ci_high'], signed=True)} |"
        )
    summary = report["seed_summary"]
    lines += [
        "",
        f"Three-fit mean effect {summary['mean']:+.6f}; seed SD {summary['sd']:.6f}, seed SE {summary['se']:.6f}.",
        f"Seed consistency rule supported: {report['procedure_effect_supported_by_seed_rule']}.",
        "",
        report["interval_scope"],
        "",
        f"Observed recipes in this analysis: {recipes_tried}; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.",
    ]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
