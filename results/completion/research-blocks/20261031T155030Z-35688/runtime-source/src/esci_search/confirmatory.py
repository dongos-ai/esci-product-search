"""Prospectively frozen family evaluation and checked quarantine resume.

Agent-written 2026-10-30. Test labels are opened only through sealing. All sources and request
semantics are checked first. Per-query metrics stay under sealed/; only aggregates leave it.
The registration is JSON (also valid YAML 1.2) stored at prereg/prereg.yaml.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, evaluator, reporting, runs, sealing, stats, text


def _identity(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    part.replace(path)


def population_fingerprint(population: pl.DataFrame) -> str:
    return _identity(population.select("query_id", "query_norm").sort("query_id").to_dicts())


def analysis_identity() -> dict[str, str]:
    root = Path(__file__).parent
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in (
            "confirmatory.py",
            "sealing.py",
            "stats.py",
            "evaluator.py",
            "runs.py",
            "text.py",
            "reporting.py",
        )
    }


def _all_comparisons(family):
    return family.get("comparisons", []) + family.get("secondary_slices", {}).get("comparisons", [])


def auxiliary_input_paths():
    return {
        "catalog_clean": text.products_clean_path(),
        "test_candidates": config.prepared_dir() / "us_test_candidates.parquet",
        "catalog_clusters": config.artifacts_dir() / "catalog" / "dup_clusters.parquet",
    }


def load_registration(*, with_sha=False):
    raw = config.prereg_path().read_bytes()
    spec = json.loads(raw)
    if spec.get("schema_version") != 1 or spec.get("phase") != "frozen":
        raise ValueError("a frozen schema-version-1 registration is required")
    if spec.get("gain_table") != "linear_corrected":
        raise ValueError("confirmatory gain table must be linear_corrected")
    tables = spec.get("descriptive_gain_tables", ["linear_corrected"])
    if (
        not isinstance(tables, list)
        or not tables
        or len(set(tables)) != len(tables)
        or set(tables) - set(reporting.TABLES)
        or "linear_corrected" not in tables
    ):
        raise ValueError(
            "descriptive gain tables must be unique registered tables including linear_corrected"
        )
    B = spec.get("bootstrap_replicates")
    if isinstance(B, bool) or not isinstance(B, int) or B < 1000:
        raise ValueError("at least 1000 bootstrap replicates must be frozen")
    if (
        isinstance(spec.get("seed", 0), bool)
        or not isinstance(spec.get("seed", 0), int)
        or spec.get("seed", 0) < 0
    ):
        raise ValueError("bootstrap seed must be a nonnegative integer")
    if (
        not spec.get("families")
        or set(spec["families"]) - sealing.FAMILIES
        or not spec.get("primary_query_ids")
    ):
        raise ValueError("freeze families and the primary query population first")
    if not isinstance(spec.get("query_population_sha256"), str):
        raise TypeError("freeze the test query/normalization population fingerprint")
    if spec.get("analysis_code_hashes") != analysis_identity():
        raise ValueError("analysis code differs from the prospectively frozen implementation")
    ids = spec["primary_query_ids"]
    if len(set(ids)) != len(ids) or any(isinstance(i, bool) or not isinstance(i, int) for i in ids):
        raise ValueError("primary query IDs must be unique integers")
    auxiliary = spec.get("auxiliary_input_hashes", {})
    paths = auxiliary_input_paths()
    if set(auxiliary) - set(paths):
        raise ValueError("unknown auxiliary frozen input")
    if any(runs._sha256(paths[name]) != digest for name, digest in auxiliary.items()):
        raise ValueError("auxiliary input differs from its prospective snapshot")
    cluster_flags = (
        "catalog_cluster_credit",
        "descriptive_clustered_protocol_a",
        "descriptive_plain_protocol_b",
    )
    if any(not isinstance(spec.get(flag, False), bool) for flag in cluster_flags):
        raise TypeError("duplicate-credit choices must be explicit booleans")
    if (
        any(spec.get(flag, False) for flag in cluster_flags[:2])
        and "catalog_clusters" not in auxiliary
    ):
        raise ValueError("cluster credit requires the frozen catalog-cluster input hash")
    if any(
        row.get("metric") == "violation@1"
        for family in spec["families"].values()
        for row in _all_comparisons(family)
    ) and {"catalog_clean", "test_candidates"} - set(auxiliary):
        raise ValueError("negation outcomes require frozen catalog and test-candidate input hashes")
    return (spec, hashlib.sha256(raw).hexdigest()) if with_sha else spec


def query_population() -> pl.DataFrame:
    return (
        runs.candidates("test").select("query_id", "query", "query_norm").unique().sort("query_id")
    )


def _sources(family: dict, known_query_ids: set[int]) -> dict[str, pl.DataFrame]:
    comparisons = _all_comparisons(family)
    hashes = family.get("run_hashes", {})
    if any("query_ids" in row for row in family.get("comparisons", [])):
        raise ValueError("primary comparisons must use the entire frozen primary population")
    if (
        not family.get("comparisons")
        or not comparisons
        or not hashes
        or not 0 < family.get("alpha", 0) < 0.5
    ):
        raise ValueError("family needs frozen comparisons, run hashes and valid alpha")
    retained = family.get("retained_gain")
    if retained is not None and (
        retained.get("metric") != "ndcg"
        or any(
            retained.get(key) not in hashes or not retained.get(key, "").startswith("A/")
            for key in ("student", "teacher", "baseline")
        )
    ):
        raise ValueError("retained-gain sources must be frozen Protocol-A nDCG runs")
    secondary = family.get("secondary_slices")
    if secondary is not None:
        if not secondary.get("comparisons") or not 0 < secondary.get("alpha", 0) < 0.5:
            raise ValueError("secondary slices need comparisons and a valid alpha")
        for row in secondary["comparisons"]:
            ids = row.get("query_ids")
            if (
                not isinstance(ids, list)
                or len(set(ids)) != len(ids)
                or len(ids) < 2
                or any(isinstance(q, bool) or not isinstance(q, int) for q in ids)
                or not set(ids) <= known_query_ids
            ):
                raise ValueError("secondary slice query IDs must be unique known frozen queries")
    ids = [row["id"] for row in comparisons]
    if len(set(ids)) != len(ids):
        raise ValueError("comparison IDs must be unique")
    for row in comparisons:
        if row.get("test") not in {"superiority", "two_sided", "noninferiority", "tost"}:
            raise ValueError("unknown frozen test")
        margin = row.get("margin", 0.0)
        if (
            isinstance(margin, bool)
            or not isinstance(margin, (int, float))
            or not math.isfinite(margin)
        ):
            raise ValueError("margin must be a finite number")
        dev = row.get("development_difference")
        if dev is not None and (
            isinstance(dev, bool) or not isinstance(dev, (int, float)) or not math.isfinite(dev)
        ):
            raise ValueError("frozen development difference must be finite")
        if row["test"] in {"noninferiority", "tost"} and margin <= 0:
            raise ValueError("NI/TOST require a positive prospectively frozen margin")
        if not isinstance(row.get("higher_is_better"), bool):
            raise TypeError("comparison direction must be frozen explicitly")
        if row["a"] not in hashes or row["b"] not in hashes:
            raise ValueError("every compared run must have a frozen hash")
        if row["a"].split("/")[0] != row["b"].split("/")[0]:
            raise ValueError("comparisons cannot mix protocols")
        allowed = (
            {"ndcg", "ndcg@10", "dcg@10", "exact_p@4", "irrelevant@4", "violation@1"}
            if row["a"].startswith("A/")
            else {
                "dcg@10_lower",
                "dcg@10_upper",
                "ndcg@10_lower",
                "ndcg@10_upper",
                "judged@10",
                "pool_recall_e@100",
                "pool_recall_e@500",
                "pool_recall_es@100",
                "pool_recall_es@500",
            }
        )
        if row.get("metric") not in allowed:
            raise ValueError("unknown metric for the frozen protocol")
        corroborating = row.get("corroborating_metrics", [])
        if (
            not isinstance(corroborating, list)
            or any(not isinstance(metric, str) for metric in corroborating)
            or len(set(corroborating)) != len(corroborating)
            or set(corroborating) - allowed
            or row["metric"] in corroborating
        ):
            raise ValueError("corroborating metrics must be unique other metrics of this protocol")
    frames = {}
    for key, expected in hashes.items():
        if not re.fullmatch(r"[AB]/[A-Za-z0-9][A-Za-z0-9_.-]*", key):
            raise ValueError(f"invalid frozen run name: {key}")
        protocol, name = key.split("/")
        path = runs.run_path(protocol, "test", name)
        frame, observed = reporting.read_run_bytes(path)
        if observed != expected:
            raise ValueError(f"frozen run hash mismatch: {key}")
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta.get("sha256") != expected:
            raise ValueError(f"sidecar hash mismatch: {key}")
        runs._validate(frame, protocol, "test")
        if not set(frame["query_id"].to_list()) <= known_query_ids:
            raise ValueError("frozen run contains unknown test query IDs")
        if protocol == "B" and frame.height == 0:
            raise ValueError("catalog run has no matched test query results")
        if protocol == "B" and frame.height:
            ranks = frame.sort("query_id", "rank").group_by("query_id").agg(pl.col("rank"))
            if any(value != list(range(1, len(value) + 1)) for value in ranks["rank"].to_list()):
                raise ValueError("Protocol B ranks must be contiguous before test access")
        frames[key] = frame
    return frames


def compare_frames(
    frames: dict, comparisons: list[dict], clusters, *, B: int, alpha: float, seed: int = 0
) -> list[dict]:
    m = len(comparisons)
    level = stats.simultaneous_ci_level(m, alpha)
    rows = []
    for comparison in comparisons:
        a, b = frames[comparison["a"]], frames[comparison["b"]]
        if a["query_id"].to_list() != b["query_id"].to_list():
            raise ValueError("paired family query alignment differs")
        metric = comparison["metric"]
        av, bv = a[metric].to_numpy().astype(float), b[metric].to_numpy().astype(float)
        defined = np.isfinite(av) & np.isfinite(bv)
        scope = (
            np.isin(a["query_id"].to_numpy(), comparison["query_ids"])
            if "query_ids" in comparison
            else np.ones(a.height, dtype=bool)
        )
        keep = defined & scope
        if keep.sum() < 2:
            raise ValueError("insufficient defined primary-population pairs")
        cl = np.asarray(clusters)[keep]
        av, bv = av[keep], bv[keep]
        higher = comparison["higher_is_better"]
        kind, margin = comparison["test"], comparison.get("margin", 0.0)
        if kind in {"superiority", "two_sided"}:
            result = stats.cluster_paired_bootstrap(av, bv, cl, B=B, alpha=alpha, seed=seed)
            oriented = result.diff > 0 if higher else result.diff < 0
            sign_ok = oriented if kind == "superiority" else result.diff != 0
        elif kind == "noninferiority":
            result = stats.noninferiority(
                av, bv, margin, cl, alpha=alpha, higher_is_better=higher, B=B, seed=seed
            )
            sign_ok = True
        else:
            result = stats.tost(av, bv, margin, cl, alpha=alpha, B=B, seed=seed)
            sign_ok = True
        lo, hi = result.ci(level)
        sd = stats.effective_sd(av - bv, cl)
        detail = {
            **comparison,
            **asdict(result),
            "n_excluded": int((scope & ~defined).sum()),
            "n_outside_slice": int((~scope).sum()),
            "simultaneous_ci_low": lo,
            "simultaneous_ci_high": hi,
            "simultaneous_ci_level": level,
            "sd_d_realized": sd,
            "mdd_realized": stats.mdd(sd, len(av), m=m, alpha=alpha),
            "mean_a": float(av.mean()),
            "mean_b": float(bv.mean()),
            "direction_ok": sign_ok,
        }
        if comparison.get("corroborating_metrics"):
            detail["corroborating_results"] = {}
            for other_metric in comparison["corroborating_metrics"]:
                other_a = a[other_metric].to_numpy().astype(float)
                other_b = b[other_metric].to_numpy().astype(float)
                other_keep = scope & np.isfinite(other_a) & np.isfinite(other_b)
                if other_keep.sum() < 2:
                    raise ValueError("insufficient defined corroborating-metric pairs")
                other = stats.cluster_paired_bootstrap(
                    other_a[other_keep],
                    other_b[other_keep],
                    np.asarray(clusters)[other_keep],
                    B=B,
                    alpha=alpha,
                    seed=seed,
                )
                detail["corroborating_results"][other_metric] = {
                    **asdict(other),
                    "direction_agrees_with_primary": bool(result.diff * other.diff > 0),
                    "scope": "descriptive corroborating endpoint; no additional formal rejection",
                }
        if comparison.get("development_difference") is not None:
            dev = comparison["development_difference"]
            detail["test_minus_development_difference"] = float(result.diff - dev)
            detail["effect_retention_ratio_vs_development"] = (
                float(result.diff / dev) if abs(dev) > 1e-12 else None
            )
        if "query_ids" in comparison:
            detail["slice_minus_overall_difference"] = _slice_contrast(
                (a[metric].to_numpy() - b[metric].to_numpy())[defined],
                scope[defined],
                np.asarray(clusters)[defined],
                B=B,
                seed=seed,
            )
        rows.append(detail)
    for row, adjusted in zip(rows, stats.holm([row["p_value"] for row in rows])):
        row["p_holm"] = float(adjusted)
        row["reject_holm"] = bool(adjusted <= alpha and row["direction_ok"])
    return rows


def _slice_contrast(differences, mask, clusters, *, B, seed):
    """Descriptive paired cluster bootstrap of slice effect minus overall effect."""
    values = np.asarray(differences, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    _, codes = np.unique(clusters, return_inverse=True)
    n = int(codes.max()) + 1
    totals = np.bincount(codes, weights=values, minlength=n)
    counts = np.bincount(codes, minlength=n)
    slice_totals = np.bincount(codes, weights=values * mask, minlength=n)
    slice_counts = np.bincount(codes, weights=mask.astype(int), minlength=n)
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, B, 128):
        picks = rng.integers(0, n, size=(min(128, B - start), n))
        den = slice_counts[picks].sum(axis=1)
        valid = den > 0
        draws.extend(
            (
                slice_totals[picks].sum(axis=1)[valid] / den[valid]
                - totals[picks].sum(axis=1)[valid] / counts[picks].sum(axis=1)[valid]
            ).tolist()
        )
    if not draws:
        raise ValueError("slice contrast has no defined bootstrap replicates")
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "diff": float(values[mask].mean() - values.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "defined_replicates": len(draws),
        "undefined_empty_slice_replicates": B - len(draws),
        "method": "descriptive paired cluster percentile bootstrap; random slice denominator retained",
    }


GAIN_METRICS = ("ndcg", "ndcg@10", "dcg@10")


def _gain_column(metric, table):
    return metric if table == "linear_corrected" else f"{metric}__gain_{table}"


def _gain_summary(frames, tables):
    return {
        key: {
            table: {
                metric: float(frame[_gain_column(metric, table)].mean()) for metric in GAIN_METRICS
            }
            for table in tables
        }
        for key, frame in frames.items()
        if key.startswith("A/")
    }


def _primary_aggregates(frame):
    return evaluator.aggregate(frame.select([c for c in frame.columns if "__" not in c]))


PLAIN_CATALOG_METRICS = (
    "dcg@10_lower",
    "dcg@10_upper",
    "judged@10",
    "pool_recall_e@100",
    "pool_recall_e@500",
)
CLUSTERED_A_METRICS = (*GAIN_METRICS, "exact_p@4", "irrelevant@4")


def _duplicate_map(spec):
    if not (spec.get("catalog_cluster_credit") or spec.get("descriptive_clustered_protocol_a")):
        return None
    frame, observed = reporting.read_run_bytes(auxiliary_input_paths()["catalog_clusters"])
    if observed != spec["auxiliary_input_hashes"]["catalog_clusters"]:
        raise ValueError("frozen cluster map changed before evaluation")
    if "cluster_size" in frame.columns:
        frame = frame.filter(pl.col("cluster_size") > 1)
    frame = frame.select("product_id", "cluster_id")
    if (
        frame["product_id"].n_unique() != frame.height
        or frame.select(pl.any_horizontal(pl.all().is_null()).any()).item()
    ):
        raise ValueError("duplicate map has repeated or null product identifiers")
    return frame


def _cluster_label_summary(qrels, clusters):
    if clusters is None:
        return None
    grouped = (
        qrels.join(clusters, on="product_id", how="left")
        .with_columns(
            pl.when(pl.col("cluster_id").is_not_null())
            .then(pl.concat_str([pl.lit("cluster:"), pl.col("cluster_id").cast(pl.String)]))
            .otherwise(pl.concat_str([pl.lit("product:"), pl.col("product_id")]))
            .alias("cluster_key")
        )
        .group_by("query_id", "cluster_key")
        .agg(pl.col("esci_label").n_unique().alias("n_labels"), pl.len().alias("n_members"))
    )
    conflict = grouped.filter(pl.col("n_labels") > 1)
    return {
        "n_query_clusters": grouped.height,
        "n_conflicting_query_clusters": conflict.height,
        "judged_rows_in_conflicting_query_clusters": int(conflict["n_members"].sum()),
        "registered_gain_rule": "maximum judged gain per content cluster; credit first ranked member once",
    }


def _sensitivity_summary(frames, *, protocol, suffix, metrics):
    return {
        key: {metric: float(frame[metric + suffix].mean()) for metric in metrics}
        for key, frame in frames.items()
        if key.startswith(protocol + "/")
    }


def retained_gain_summary(frames, request, clusters, *, B, seed=0):
    if not request:
        return None
    metric = request["metric"]
    student_values = frames[request["student"]][metric].to_numpy().astype(float)
    teacher_values = frames[request["teacher"]][metric].to_numpy().astype(float)
    baseline_values = frames[request["baseline"]][metric].to_numpy().astype(float)
    numerator = student_values - baseline_values
    denominator = teacher_values - baseline_values
    record = {
        **request,
        "student_minus_baseline": float(numerator.mean()),
        "teacher_minus_baseline": float(denominator.mean()),
        "ratio": None,
        "scope": "descriptive paired ratio conditional on frozen checkpoints; primary NI/TOST decisions remain separate",
    }
    if denominator.mean() <= 0:
        return {
            **record,
            "reason": "teacher does not improve on baseline; retained positive gain is undefined",
        }
    try:
        result = asdict(
            stats.paired_ratio(
                student_values,
                baseline_values,
                teacher_values,
                baseline_values,
                clusters,
                B=B,
                seed=seed,
            )
        )
    except ValueError as error:
        return {**record, "reason": str(error)}
    if not math.isfinite(result["den_z"]):
        result["den_z"] = None
        result["deterministic_denominator"] = True
    return {**record, **result}


def evaluate_family(name: str) -> dict:
    if name not in sealing.FAMILIES:
        raise ValueError("only family1/family2 are registered reads")
    from filelock import FileLock, Timeout

    lock_path = config.sealed_dir() / "family_metrics" / f".{name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(lock_path), timeout=0):
            return _evaluate_family_locked(name)
    except Timeout as error:
        raise RuntimeError(f"{name} evaluation is already running") from error


def _evaluate_family_locked(name: str) -> dict:
    spec, registration_sha = load_registration(with_sha=True)
    family = spec["families"].get(name)
    if family is None:
        raise ValueError(f"{name} is not frozen in the registration")
    population = query_population()
    if population["query_id"].n_unique() != population.height:
        raise ValueError("test query IDs do not map uniquely to normalized query strings")
    secondary = family.get("secondary_slices")
    clusters = _duplicate_map(spec)
    cluster_label_summary = None
    population_sha = population_fingerprint(population)
    if population_sha != spec["query_population_sha256"]:
        raise ValueError("test query population differs from its prospectively frozen fingerprint")
    primary = population.filter(pl.col("query_id").is_in(spec["primary_query_ids"]))
    if primary.height != len(spec["primary_query_ids"]):
        raise ValueError("registered primary query IDs do not match test candidates")
    if primary["query_norm"].n_unique() < 2:
        raise ValueError("primary population needs at least two distinct query clusters")
    # Check the whole joint freeze before spending any family read. Other sources are released
    # immediately, so only the requested family's frames stay resident for evaluation.
    for other_name in [key for key in spec["families"] if key != name] + [name]:
        other = spec["families"][other_name]
        checked = _sources(other, set(population["query_id"].to_list()))
        slice_block = other.get("secondary_slices")
        needed = max(
            math.ceil(2 * len(block["comparisons"]) / block["alpha"]) - 1
            for block in (other, slice_block)
            if block
        )
        if spec["bootstrap_replicates"] < needed:
            raise ValueError(
                f"bootstrap replicates cannot resolve simultaneous intervals; need at least {needed}"
            )
        for row in (slice_block or {}).get("comparisons", []):
            subset = primary.filter(pl.col("query_id").is_in(row["query_ids"]))
            if subset.height != len(row["query_ids"]) or subset["query_norm"].n_unique() < 2:
                raise ValueError(
                    "secondary slice queries must belong to the primary population and at least two clusters"
                )
        if other_name == name:
            source_frames = checked
        else:
            del checked
    digest = _identity(
        {
            "family": family,
            "B": spec["bootstrap_replicates"],
            "seed": spec.get("seed", 0),
            "gain_table": spec["gain_table"],
            "primary_query_ids": spec["primary_query_ids"],
        }
    )
    quarantine = config.sealed_dir() / "family_metrics" / name
    cache = quarantine / "manifest.json"
    paths = tuple(
        runs.run_path(key.split("/")[0], "test", key.split("/")[1]) for key in source_frames
    )
    expected_hashes = {
        str(path): family["run_hashes"][key] for key, path in zip(source_frames, paths)
    }
    expected_auxiliary = {
        str(auxiliary_input_paths()[key]): digest
        for key, digest in spec.get("auxiliary_input_hashes", {}).items()
    }
    metrics = {}
    if cache.exists():
        frozen = json.loads(cache.read_text(encoding="utf-8"))
        cluster_label_summary = frozen.get("cluster_label_summary")
        if clusters is not None and cluster_label_summary is None:
            raise ValueError("quarantine lacks the frozen duplicate-label summary")
        if frozen["family_digest"] != digest:
            raise ValueError("quarantined family differs from the frozen registration")
        entries = [row for row in sealing.ledger_entries() if row["purpose"] == name]
        if (
            len(entries) != 1
            or entries[0]["prereg_sha256"] != frozen["registration_sha256"]
            or frozen["registration_sha256"] != registration_sha
            or registration_sha != runs._sha256(config.prereg_path())
            or entries[0]["run_files"] != expected_hashes
            or entries[0].get("auxiliary_input_files", {}) != expected_auxiliary
            or not frozen.get("qrels_sha256")
            or frozen["qrels_sha256"] != entries[0].get("qrels_sha256")
            or frozen.get("population_sha256") != population_sha
        ):
            raise ValueError(
                "quarantine provenance does not match the actual ledger and query population"
            )
        if set(frozen["metrics"]) != set(source_frames):
            raise ValueError("quarantine metric key set does not match frozen sources")
        for key, record in frozen["metrics"].items():
            path = quarantine / record["file"]
            if Path(record["file"]).name != record["file"]:
                raise ValueError("quarantined metric hash mismatch")
            values, observed = reporting.read_run_bytes(path)
            if observed != record["sha256"]:
                raise ValueError("quarantined metric hash mismatch")
            if values["query_id"].to_list() != population["query_id"].to_list():
                raise ValueError("quarantine query population differs from the frozen population")
            needed_columns = {
                row["metric"] for row in _all_comparisons(family) if key in {row["a"], row["b"]}
            }
            needed_columns.update(
                metric
                for row in _all_comparisons(family)
                if key in {row["a"], row["b"]}
                for metric in row.get("corroborating_metrics", [])
            )
            if key.startswith("A/"):
                needed_columns.update(
                    _gain_column(metric, table)
                    for table in spec.get("descriptive_gain_tables", ["linear_corrected"])
                    for metric in GAIN_METRICS
                )
                if spec.get("descriptive_clustered_protocol_a"):
                    needed_columns.update(metric + "__clustered" for metric in CLUSTERED_A_METRICS)
            if key.startswith("B/") and spec.get("descriptive_plain_protocol_b"):
                needed_columns.update(metric + "__plain" for metric in PLAIN_CATALOG_METRICS)
            if not needed_columns <= set(values.columns):
                raise ValueError("quarantine lacks registered metric columns")
            metrics[key] = values
    else:
        if any(row["purpose"] == name for row in sealing.ledger_entries()):
            raise PermissionError(
                "family was opened without a complete quarantine; do not silently reread"
            )
        prior_families = [
            row for row in sealing.ledger_entries() if row["purpose"] in sealing.FAMILIES
        ]
        if any(row["prereg_sha256"] != registration_sha for row in prior_families):
            raise PermissionError(
                "both confirmatory families must use the same prospective joint registration"
            )
        # All sources and query populations above are validated without labels.
        qrels = sealing.open_test_qrels(
            name,
            run_files=paths,
            note="frozen comparisons; aggregates only; checked metric quarantine",
            expected_run_hashes=expected_hashes,
            expected_prereg_sha256=registration_sha,
            expected_auxiliary_hashes=expected_auxiliary,
        )
        quarantine.mkdir(parents=True, exist_ok=True)
        cluster_label_summary = _cluster_label_summary(qrels, clusters)
        records = {}
        for key, frame in source_frames.items():
            protocol = key.split("/")[0]
            values = (
                evaluator.evaluate_frame(frame, qrels)
                if protocol == "A"
                else evaluator.evaluate_retrieval(
                    frame, qrels, clusters=clusters if spec.get("catalog_cluster_credit") else None
                )
            )
            if protocol == "A":
                if spec.get("descriptive_clustered_protocol_a"):
                    alt = evaluator.evaluate_frame(frame, qrels, clusters=clusters)
                    values = values.join(
                        alt.select(
                            "query_id",
                            *[
                                pl.col(metric).alias(metric + "__clustered")
                                for metric in CLUSTERED_A_METRICS
                            ],
                        ),
                        on="query_id",
                        how="left",
                        validate="1:1",
                    )
                for table in spec.get("descriptive_gain_tables", ["linear_corrected"]):
                    if table == "linear_corrected":
                        continue
                    alternative = evaluator.evaluate_frame(
                        frame, qrels, gains=evaluator.GAINS[table]
                    )
                    values = values.join(
                        alternative.select(
                            "query_id",
                            *[
                                pl.col(metric).alias(_gain_column(metric, table))
                                for metric in GAIN_METRICS
                            ],
                        ),
                        on="query_id",
                        how="left",
                        validate="1:1",
                    )
            elif spec.get("descriptive_plain_protocol_b"):
                alt = evaluator.evaluate_retrieval(frame, qrels)
                values = values.join(
                    alt.select(
                        "query_id",
                        *[
                            pl.col(metric).alias(metric + "__plain")
                            for metric in PLAIN_CATALOG_METRICS
                        ],
                    ),
                    on="query_id",
                    how="left",
                    validate="1:1",
                )
            if any(
                row["metric"] == "violation@1" and key in {row["a"], row["b"]}
                for row in _all_comparisons(family)
            ):
                # Inside the just-ledgered read; use validated immutable frame bytes, never reread the run.
                flags = text._violation_flags(frame, "test", "tbc", 1).select(
                    "query_id", pl.col("flagged@1").alias("violation@1")
                )
                values = values.join(flags, on="query_id", how="left", validate="1:1")
            metrics[key] = values
            filename = hashlib.sha256(key.encode()).hexdigest()[:16] + ".parquet"
            path = quarantine / filename
            values.write_parquet(path)
            records[key] = {"file": filename, "sha256": runs._sha256(path)}
        _write(
            cache,
            {
                "family_digest": digest,
                "registration_sha256": registration_sha,
                "metrics": records,
                "population_sha256": population_sha,
                "git_head": sealing._git("rev-parse", "HEAD"),
                "cluster_label_summary": cluster_label_summary,
                "qrels_sha256": next(
                    row["qrels_sha256"]
                    for row in sealing.ledger_entries()
                    if row["purpose"] == name
                ),
            },
        )
    selected = {
        key: value.join(primary.select("query_id"), on="query_id", how="inner").sort("query_id")
        for key, value in metrics.items()
    }
    comparisons = compare_frames(
        selected,
        family["comparisons"],
        primary["query_norm"].to_numpy(),
        B=spec["bootstrap_replicates"],
        alpha=family["alpha"],
        seed=spec.get("seed", 0),
    )
    slice_comparisons = (
        compare_frames(
            selected,
            secondary["comparisons"],
            primary["query_norm"].to_numpy(),
            B=spec["bootstrap_replicates"],
            alpha=secondary["alpha"],
            seed=spec.get("seed", 0),
        )
        if secondary
        else []
    )
    report = {
        "family": name,
        "family_digest": digest,
        "gain_table": spec["gain_table"],
        "n_primary_queries": primary.height,
        "n_all_queries": population.height,
        "bootstrap_replicates": spec["bootstrap_replicates"],
        "comparisons": comparisons,
        "secondary_slice_comparisons": slice_comparisons,
        "aggregates_primary": {key: _primary_aggregates(frame) for key, frame in selected.items()},
        "aggregates_all_descriptive": {
            key: _primary_aggregates(frame) for key, frame in metrics.items()
        },
        "gain_sensitivity_primary": _gain_summary(
            selected, spec.get("descriptive_gain_tables", ["linear_corrected"])
        ),
        "gain_sensitivity_all_descriptive": _gain_summary(
            metrics, spec.get("descriptive_gain_tables", ["linear_corrected"])
        ),
        "selection_caveat": "conditional on the prospectively frozen checkpoint/configuration",
        "per_query_outputs": "quarantined under sealed/family_metrics; not printed",
        "catalog_primary_unit": "content cluster credited once"
        if spec.get("catalog_cluster_credit")
        else "product",
        "catalog_cluster_label_conflicts": cluster_label_summary,
        "catalog_plain_sensitivity_primary": _sensitivity_summary(
            selected, protocol="B", suffix="__plain", metrics=PLAIN_CATALOG_METRICS
        )
        if spec.get("descriptive_plain_protocol_b")
        else {},
        "candidate_clustered_sensitivity_primary": _sensitivity_summary(
            selected, protocol="A", suffix="__clustered", metrics=CLUSTERED_A_METRICS
        )
        if spec.get("descriptive_clustered_protocol_a")
        else {},
        "retained_gain": retained_gain_summary(
            selected,
            family.get("retained_gain"),
            primary["query_norm"].to_numpy(),
            B=spec["bootstrap_replicates"],
            seed=spec.get("seed", 0),
        ),
        "registration_sha256": registration_sha,
        "frozen_run_hashes": family["run_hashes"],
        "git_head_at_read": next(
            row["git_head"] for row in sealing.ledger_entries() if row["purpose"] == name
        ),
        "qrels_sha256": next(
            row["qrels_sha256"] for row in sealing.ledger_entries() if row["purpose"] == name
        ),
    }
    target = config.results_dir() / "confirmatory" / f"{name}.json"
    _write(target, report)
    lines = [
        f"# {name}: frozen comparison family",
        "",
        (
            f"Primary n={primary.height}; corrected linear gains. "
            "Intervals are conditional on the frozen checkpoints."
        ),
        "",
        "| Comparison | Difference | Simultaneous interval | Holm p | Reject |",
        "|---|---:|---:|---:|---|",
    ]
    for row in comparisons:
        interval = reporting.fmt_ci(
            row["simultaneous_ci_low"], row["simultaneous_ci_high"], signed=True
        )
        lines.append(
            f"| {row['id']} | {row['diff']:+.5f} | {interval} | {row['p_holm']:.6f} | {row['reject_holm']} |"
        )
    corroborating = [row for row in comparisons if row.get("corroborating_results")]
    if corroborating:
        lines += [
            "",
            "## Corroborating endpoints",
            "",
            (
                "Descriptive paired endpoints. A catalog ordering requires both bounds to agree; "
                "these endpoint comparisons do not identify the unobserved true-gain ordering."
            ),
            "",
            "| Comparison | Endpoint | Difference | Direction agrees with primary |",
            "|---|---|---:|---|",
        ]
        for row in corroborating:
            for metric, item in row["corroborating_results"].items():
                lines.append(
                    f"| {row['id']} | {metric} | {item['diff']:+.5f} | "
                    f"{item['direction_agrees_with_primary']} |"
                )
    if slice_comparisons:
        lines += [
            "",
            "## Prospectively frozen secondary slice family",
            "",
            "Separate Holm adjustment within the declared slice family; not pooled with primary comparisons.",
            "",
            "| Comparison | n | Difference | Simultaneous interval | Holm p | Reject |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for row in slice_comparisons:
            interval = reporting.fmt_ci(
                row["simultaneous_ci_low"], row["simultaneous_ci_high"], signed=True
            )
            lines.append(
                f"| {row['id']} | {row['n']} | {row['diff']:+.5f} | {interval} | {row['p_holm']:.6f} | {row['reject_holm']} |"
            )
    gain_tables = spec.get("descriptive_gain_tables", ["linear_corrected"])
    if len(gain_tables) > 1 and report["gain_sensitivity_primary"]:
        lines += [
            "",
            "## Gain sensitivity on the primary population",
            "",
            "Descriptive full-list nDCG; the corrected linear table alone defines the registered hypotheses.",
            "",
            "| System | " + " | ".join(gain_tables) + " |",
            "|---|" + "---:|" * len(gain_tables),
        ]
        for key, values in report["gain_sensitivity_primary"].items():
            lines.append(
                "| "
                + key
                + " | "
                + " | ".join(f"{values[table]['ndcg']:.5f}" for table in gain_tables)
                + " |"
            )
    if report["retained_gain"]:
        retained = report["retained_gain"]
        lines += ["", "## Retained teacher gain", "", retained["scope"], ""]
        if retained["ratio"] is None:
            lines.append("Not identified: " + retained["reason"])
        else:
            lines.append(
                f"Ratio {retained['ratio']:.4f}; conditional 95% interval "
                + reporting.fmt_ci(retained["ci_low"], retained["ci_high"])
                + "."
            )
    target.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report
