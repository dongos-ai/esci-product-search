"""Recompute checksum-verified dev evidence. Agent-written (2026-10-30).

This command never opens test labels or calls the family-read machinery. Confidence intervals
describe reused dev data, not confirmatory evidence. No unavailable artifact gets a metric.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, evaluator, reporting, runs, text
from esci_search.serving import sha256


def read_verified_run(path: Path):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(path) != meta.get("sha256"):
        raise ValueError(f"run checksum mismatch: {path}")
    return pl.read_parquet(path)


def error_examples(run, qrels, queries, limit=200) -> list[dict]:
    """Mechanical dev audit sample. Tags describe queries, not human-adjudicated error causes."""
    top = (run.sort(["query_id", "score", "product_id"], descending=[False, True, False])
           .unique("query_id", keep="first", maintain_order=True)
           .join(qrels, on=["query_id", "product_id"], validate="1:1")
           .filter(pl.col("esci_label") != "E")
           .join(queries, on="query_id", validate="m:1").sort("query_id").head(limit))
    return [{"query_id": row["query_id"], "query": row["query"],
             "top1_product_id": row["product_id"], "top1_label": row["esci_label"],
             "query_tags": text.query_slices(row["query"]),
             "cause": "requires manual adjudication"} for row in top.iter_rows(named=True)]


def evaluate_available(*, split="dev", B=1000, output: Path | None = None) -> dict:
    if split != "dev":
        raise PermissionError("esci eval is dev-only; sealed test requires a preregistered family read")
    if B < 100:
        raise ValueError("use at least 100 bootstrap replicates")
    started = time.monotonic()
    qrels = runs.labels("dev")
    queries = runs.candidates("dev").select("query_id", "query", "query_norm").unique().sort("query_id")
    clusters = queries["query_norm"].to_numpy()
    systems, frames = {}, {}
    for path in sorted((config.runs_dir() / "A" / "dev").glob("*.parquet")):
        frame = evaluator.evaluate_frame(read_verified_run(path), qrels)
        if frame["query_id"].to_list() != queries["query_id"].to_list():
            raise ValueError(f"query alignment mismatch: {path}")
        frames[path.stem] = frame
        row = {"sha256": sha256(path), "aggregates": evaluator.aggregate(frame)}
        row["ndcg_ci"] = reporting.summarize(frame["ndcg"].to_numpy(), clusters, B=B)
        systems[path.stem] = row
    if not systems:
        raise FileNotFoundError("no dev run files: build baseline runs first")
    baseline = "L1-bm25-tuned"
    if baseline in frames:
        for name, frame in frames.items():
            systems[name]["vs_tuned_bm25"] = reporting.paired(
                frame["ndcg"].to_numpy(), frames[baseline]["ndcg"].to_numpy(), clusters, B=B)
    seeds = {group: reporting.seed_block({seed: systems[name]["aggregates"]["ndcg"]
                                        for seed, name in members.items()})
             for group, members in reporting.seed_groups(systems).items()}
    retrieval = {}
    for path in sorted((config.runs_dir() / "B" / "dev").glob("*.parquet")):
        run = read_verified_run(path)
        frame = evaluator.evaluate_retrieval(run, qrels, k_list=(10, 20, 50, 100, 200, 500))
        retrieval[path.stem] = {"sha256": sha256(path), "aggregates": evaluator.aggregate(frame),
                                "maximum_returned_depth": int(run["rank"].max()) if run.height else 0}
    negation = np.array([bool(text.negated_terms(q)) for q in queries["query"].to_list()])
    ablations = {}
    for seed in (1, 2, 3):
        model, control = f"L5-lambdamart-s{seed}", f"L5-lambdamart-noneg-s{seed}"
        if model in frames and control in frames:
            a, b = frames[model]["ndcg"].to_numpy(), frames[control]["ndcg"].to_numpy()
            ablations[f"negation-s{seed}"] = {
                "model": model, "control": control,
                "all_dev": reporting.paired(a, b, clusters, B=B),
                "negation_slice": reporting.paired(a[negation], b[negation], clusters[negation], B=B)}
        cosine = f"L5-lambdamart-cosine-s{seed}"
        if cosine in frames and model in frames:
            ablations[f"cosines-s{seed}"] = {
                "model": cosine, "control": model,
                "all_dev": reporting.paired(frames[cosine]["ndcg"].to_numpy(),
                                             frames[model]["ndcg"].to_numpy(), clusters, B=B)}
    report = {"split": "dev", "protocol": "A candidate reranking; B catalog retrieval reported separately",
              "gain_table": "linear_corrected", "gains": evaluator.GAINS["linear_corrected"],
              "n_queries": queries.height, "bootstrap_replicates": B,
              "interval_caveat": "descriptive selection-affected dev intervals; no held-out claim",
              "systems": systems, "seed_groups": seeds, "retrieval": retrieval,
              "ablations": ablations, "negation_slice_queries": int(negation.sum()),
              "test_labels_read": False, "elapsed_seconds": time.monotonic() - started,
              "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    destination = Path(output) if output else config.results_dir() / "completion"
    destination.mkdir(parents=True, exist_ok=True)
    reporting.write_json(destination / "evaluation.json", report)
    reporting.write_text(destination / "evaluation.md", render_report(report))
    best = max(systems, key=lambda name: systems[name]["aggregates"]["ndcg"])
    examples = error_examples(read_verified_run(runs.run_path("A", "dev", best)), qrels, queries)
    reporting.write_json(destination / "error_audit_sample.json",
                         {"split": "dev", "system": best, "selection": "first 200 non-Exact top-1 queries by id",
                          "ties": "deterministic product-id order for examples only; metrics are tie-aware",
                          "manual_adjudication_complete": False, "examples": examples})
    return report


def render_report(report: dict) -> str:
    lines = ["# Development evidence", "", (f"{report['n_queries']:,} dev queries; corrected linear gains. "
             "These are descriptive results on data used for development. Test access is tracked separately in the access ledger."), "",
             "| System | Full nDCG [95% CI] | Exact-P@4 | Irrelevant@4 | Δ nDCG vs tuned BM25 |",
             "|---|---:|---:|---:|---:|"]
    for name, row in report["systems"].items():
        agg, ci = row["aggregates"], row["ndcg_ci"]
        interval = reporting.fmt_ci(ci["ci_low"], ci["ci_high"])
        delta = row.get("vs_tuned_bm25", {}).get("diff")
        lines.append(f"| {name} | {agg['ndcg']:.4f} {interval} | {agg['exact_p@4']:.4f} | "
                     f"{agg['irrelevant@4']:.4f} | {reporting.fmt_signed(delta)} |")
    lines += ["", ("Irrelevant@4 is the probability of at least one judged Irrelevant in the first four. "
              "Lower is better. Exact-P@4 excludes queries with no judged Exact."), "",
              (f"Intervals resample normalized-query clusters ({report['bootstrap_replicates']:,} replicates). "
              "Multi-seed procedure variability is recorded separately in evaluation.json.")]
    if report["retrieval"]:
        lines += ["", "## Full-catalog retrieval", "", ("Unjudged products remain unjudged. "
                  "DCG bounds reflect the incomplete judgment pool; this table is separate from Protocol A."), "",
                  "| System | Pool Exact recall@500 | DCG@10 lower | DCG@10 upper | Judged@10 |",
                  "|---|---:|---:|---:|---:|"]
        for name, row in report["retrieval"].items():
            a = row["aggregates"]
            vals = [reporting.fmt(a.get(key)) for key in
                    ("pool_recall_e@500", "dcg@10_lower", "dcg@10_upper", "judged@10")]
            lines.append("| " + " | ".join([name] + vals) + " |")
        lines += ["", "## Stage survival", "", "| Run | Maximum returned depth | Exact recall@20 | Exact recall@50 | Exact recall@200 | Exact recall@500 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, row in report["retrieval"].items():
            vals = [reporting.fmt(row["aggregates"].get(f"pool_recall_e@{k}")) for k in (20, 50, 200, 500)]
            lines.append("| " + " | ".join([name, str(row["maximum_returned_depth"])] + vals) + " |")
        lines += ["", ("Recall is against the judged Exact pool, including queries with empty retrieval. "
                  "Teacher-top-10 survival and cross-encoder stage survival are not measured.")]
    if report.get("ablations"):
        lines += ["", "## Matched ablations (dev)", "",
                  "| Ablation | Seed | Population | Δ full nDCG [paired 95% CI] |", "|---|---:|---:|---:|"]
        for name, row in report["ablations"].items():
            for population in ("all_dev", "negation_slice"):
                if population in row:
                    r = row[population]
                    lines.append(f"| {name.rsplit('-s', 1)[0]} | {name.rsplit('-s', 1)[1]} | "
                                 f"{population}, n={r['n']} | {reporting.fmt_signed(r['diff'])} "
                                 f"{reporting.fmt_ci(r['ci_low'], r['ci_high'], signed=True)} |")
        lines += ["", "These are descriptive paired dev comparisons; no multiplicity-adjusted held-out claim is made."]
    return "\n".join(lines) + "\n"
