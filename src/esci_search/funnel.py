"""Development stage survival, including tie-aware teacher top-K membership."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, evaluator, reporting, runs


def expected_top_membership(teacher: pl.DataFrame, *, k=10) -> pl.DataFrame:
    """Probability each product occupies top K under uniform order within score ties."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("positive integer cutoff required")
    if teacher.select(pl.struct("query_id", "product_id").is_duplicated().any()).item():
        raise ValueError("duplicate teacher pair")
    if not np.isfinite(teacher["score"].to_numpy()).all():
        raise ValueError("finite teacher scores required")
    records = []
    for group in teacher.sort("query_id", "score", descending=[False, True]).partition_by(
        "query_id", maintain_order=True
    ):
        used = 0
        for tie in group.partition_by("score", maintain_order=True):
            weight = min(max(k - used, 0), tie.height) / tie.height
            records.extend(
                {"query_id": qid, "product_id": pid, "teacher_top_weight": weight}
                for qid, pid in tie.select("query_id", "product_id").iter_rows()
            )
            used += tie.height
    return pl.DataFrame(
        records,
        schema={"query_id": pl.Int64, "product_id": pl.String, "teacher_top_weight": pl.Float64},
    )


def survival_frames(
    stages: dict[str, pl.DataFrame],
    qrels: pl.DataFrame,
    teacher: pl.DataFrame,
    population: pl.DataFrame,
) -> pl.DataFrame:
    """One row per query/stage. Empty retrieval gets zero survival, never disappears."""
    ids = set(population["query_id"].to_list())
    if len(ids) != population.height:
        raise ValueError("unique query population required")
    if set(qrels["query_id"].to_list()) != ids or set(teacher["query_id"].to_list()) != ids:
        raise ValueError("judgments and teacher must cover the same complete population")
    keys = ["query_id", "product_id"]
    if qrels.select(pl.struct(keys).is_duplicated().any()).item():
        raise ValueError("duplicate judgment pair")
    if any(label not in evaluator.GAINS["linear_corrected"] for label in qrels["esci_label"]):
        raise ValueError("unknown relevance grade")
    if (
        qrels.select(keys).join(teacher.select(keys), on=keys, how="anti").height
        or teacher.select(keys).join(qrels.select(keys), on=keys, how="anti").height
    ):
        raise ValueError("teacher top-K reference must score the complete judged pool")
    weights = expected_top_membership(teacher)
    exact = qrels.filter(pl.col("esci_label") == "E").select(keys)
    exact_total = exact.group_by("query_id").len().rename({"len": "n_judged_exact"})
    teacher_total = weights.group_by("query_id").agg(
        pl.col("teacher_top_weight").sum().alias("teacher_top_mass")
    )
    output = []
    previous = None
    for name, frame in stages.items():
        frame = frame.select(keys)
        if (
            frame.select(pl.struct(keys).is_duplicated().any()).item()
            or not set(frame["query_id"].to_list()) <= ids
        ):
            raise ValueError("stage has duplicate candidates or unknown queries")
        # Callers may include independent retrieval arms; this diagnostic records expansion.
        added = (
            frame.height if previous is None else frame.join(previous, on=keys, how="anti").height
        )
        kept_e = (
            exact.join(frame, on=keys, how="semi")
            .group_by("query_id")
            .len()
            .rename({"len": "n_exact_survived"})
        )
        kept_t = (
            weights.join(frame, on=keys, how="semi")
            .group_by("query_id")
            .agg(pl.col("teacher_top_weight").sum().alias("teacher_top_survived"))
        )
        counts = frame.group_by("query_id").len().rename({"len": "n_candidates"})
        values = (
            population.select("query_id", "query_norm")
            .join(exact_total, on="query_id", how="left")
            .join(teacher_total, on="query_id", how="left")
            .join(kept_e, on="query_id", how="left")
            .join(kept_t, on="query_id", how="left")
            .join(counts, on="query_id", how="left")
            .with_columns(
                pl.col(
                    "n_judged_exact", "n_exact_survived", "teacher_top_survived", "n_candidates"
                ).fill_null(0)
            )
            .with_columns(
                pl.when(pl.col("n_judged_exact") > 0)
                .then(pl.col("n_exact_survived") / pl.col("n_judged_exact"))
                .otherwise(float("nan"))
                .alias("exact_survival"),
                (pl.col("teacher_top_survived") / pl.col("teacher_top_mass")).alias(
                    "teacher_top_survival"
                ),
                pl.lit(name).alias("stage"),
                pl.lit(added).alias("pairs_added_vs_previous_stage"),
            )
        )
        output.append(values)
        previous = frame
    if not output:
        raise ValueError("at least one stage required")
    return pl.concat(output).sort("stage", "query_id")


def report_stages(stage_specs: list[str], *, teacher_system="L6-teacher", B=10000) -> Path:
    """Specifications are label=ProtocolBSystem:depth; dev only by design."""
    stages = {}
    sources = {}
    for spec in stage_specs:
        label, value = spec.split("=", 1)
        system, depth = value.rsplit(":", 1)
        if not label or label in stages or int(depth) < 1:
            raise ValueError("unique named stages and positive depth required")
        path = runs.run_path("B", "dev", system)
        raw, observed = reporting.read_run_bytes(path)
        runs._validate(raw, "B", "dev")
        ranked = raw.sort("query_id", "rank").group_by("query_id").agg(pl.col("rank"))
        if any(value != list(range(1, len(value) + 1)) for value in ranked["rank"].to_list()):
            raise ValueError(
                "stage ranks must be positive, unique and contiguous before truncation"
            )
        stages[label] = raw.filter(pl.col("rank") <= int(depth))
        if observed != json.loads(path.with_suffix(".json").read_text())["sha256"]:
            raise ValueError("stage source checksum mismatch")
        sources[label] = {"system": system, "depth": int(depth), "sha256": observed}
    teacher_path = runs.run_path("A", "dev", teacher_system)
    teacher, teacher_sha = reporting.read_run_bytes(teacher_path)
    if (
        json.loads(teacher_path.with_suffix(".json").read_text(encoding="utf-8")).get("sha256")
        != teacher_sha
    ):
        raise ValueError("teacher run checksum mismatch")
    runs._validate(teacher, "A", "dev")
    population = runs.candidates("dev").select("query_id", "query_norm").unique().sort("query_id")
    values = survival_frames(stages, runs.labels("dev"), teacher, population)
    records = {}
    for name in stages:
        frame = values.filter(pl.col("stage") == name).sort("query_id")
        records[name] = {
            "n_queries": frame.height,
            "n_empty": int((frame["n_candidates"] == 0).sum()),
            "mean_candidates": frame["n_candidates"].mean(),
            "exact_survival": reporting.summarize(
                frame["exact_survival"].to_numpy(), frame["query_norm"].to_numpy(), B=B
            ),
            "teacher_top10_survival": reporting.summarize(
                frame["teacher_top_survival"].to_numpy(), frame["query_norm"].to_numpy(), B=B
            ),
            "pairs_added_vs_previous_stage": int(frame["pairs_added_vs_previous_stage"][0]),
        }
    directory = config.results_dir() / "funnel"
    directory.mkdir(parents=True, exist_ok=True)
    values.write_parquet(directory / "dev-per-query.parquet", compression="zstd")
    report = {
        "split": "dev",
        "n_queries": population.height,
        "sources": sources,
        "teacher": teacher_system,
        "teacher_sha256": teacher_sha,
        "stages": records,
        "bootstrap_replicates": B,
        "reference": "teacher top10 within the human-judged candidate pool, with expected membership at score ties",
        "caveat": "development diagnostics; judged Exact pool is incomplete and teacher membership is not catalog ground truth",
    }
    path = directory / "dev.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Development funnel survival",
        "",
        report["caveat"],
        "",
        "| Stage | Candidates/query | Empty queries | Judged Exact survival | Judged-pool teacher top10 survival |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, row in records.items():
        lines.append(
            f"| {name} | {row['mean_candidates']:.1f} | {row['n_empty']} | {row['exact_survival']['mean']:.4f} | {row['teacher_top10_survival']['mean']:.4f} |"
        )
    lines += [
        "",
        report["reference"],
        "",
        "These are per-query means. Empty retrieval is retained; queries without a judged Exact are excluded only from Exact survival. Intervals and excluded counts are in JSON. Stage timing is measured separately by the HTTP harness.",
    ]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
