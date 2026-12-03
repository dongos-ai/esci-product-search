"""Separate learned-retriever runs and prospectively fixed dev selection.

The base dense graph, zero-shot runs, fusion choice and training source stay unchanged.
No test judgments are read here. All final runs use the central Protocol B writer.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import shutil
from pathlib import Path

import numpy as np

from esci_search import retrieval_dense as dense

ARMS = ("in-batch", "labeled-i", "mined")
SEEDS = (1, 2, 3)
ENDPOINTS = ("dcg@10_lower", "dcg@10_upper")
METRICS = (*ENDPOINTS, "pool_recall_e@200", "pool_recall_e@500")
PROSPECTIVE_ID = "50db943a2dc2d00a1dc5df5a74e1be623f457e3300e61c7583e2dc0049f18fd8"


def load_prospective(path=None):
    """Load the pre-results registration, including its original identity and pinned sources."""
    from esci_search import config

    path = (
        config.results_dir() / "retriever_prospective_selection.json"
        if path is None
        else Path(path)
    )
    plan = dense._read(path)
    if (
        plan.get("identity") != PROSPECTIVE_ID
        or dense._identity({k: v for k, v in plan.items() if k != "identity"}) != PROSPECTIVE_ID
    ):
        raise ValueError("the frozen prospective procedure identity changed")
    for relative, expected in plan["source_sha256"].items():
        source = config.REPO_ROOT / "src/esci_search" / relative
        if not source.is_file() or dense._sha(source) != expected:
            raise ValueError(f"prospective source changed: {relative}")
    return plan


def calibration_queries(queries, plan):
    """Bind the registered text-only probe's explicit IDs to its actual query-row digest."""
    import polars as pl

    ids = plan["ann"]["query_ids"]
    probe = (
        queries.select("query_id", "query").filter(pl.col("query_id").is_in(ids)).sort("query_id")
    )
    if (
        probe.height != len(ids)
        or probe["query_id"].to_list() != sorted(ids)
        or dense._identity(probe.rows()) != plan["ann"]["query_sha256"]
    ):
        raise ValueError("registered ANN query IDs or actual query text changed")
    return probe


def check_calibration(record, index_id, plan):
    """A best-effort efSearch fallback is never a passing learned-index readiness gate."""
    ann = plan["ann"]
    settings = record.get("settings", [])
    values = [entry.get("ef_search") for entry in settings]
    if (
        record.get("index_id") != index_id
        or record.get("query_sha256") != ann["query_sha256"]
        or record.get("queries") != len(ann["query_ids"])
        or record.get("k") != ann["k"]
        or record.get("threads") != 2
        or record.get("target_recall") != ann["minimum_mean_recall"]
        or values != sorted(ann["ef_values"])
        or record.get("recall_gate_passed") is not True
    ):
        raise ValueError(
            "learned ANN calibration does not match the registered probe or recall gate"
        )
    for entry in settings:
        recall = entry.get("recall_at_k")
        if (
            not isinstance(recall, (int, float))
            or not math.isfinite(recall)
            or not 0 <= recall <= 1
        ):
            raise ValueError("learned ANN calibration recall must be finite and in [0,1]")
    passing = [
        entry["ef_search"]
        for entry in settings
        if entry["recall_at_k"] >= ann["minimum_mean_recall"]
    ]
    if not passing or record.get("selected_ef_search") != min(passing):
        raise ValueError("learned ANN calibration selected no passing minimum efSearch")
    return min(passing)


def validate_fit_recipe(meta, plan, prepared):
    """Validate a completed fixed-recipe CUDA fit without loading a model or training frame."""
    recipe = meta.get("recipe", {})
    arm, seed = recipe.get("arm"), recipe.get("seed")
    schedules = {entry["seed"]: entry for entry in plan["training_preparation"]["batch_schedules"]}
    if (
        meta.get("status") != "complete"
        or recipe.get("profile_steps") is not None
        or arm not in ARMS
        or type(seed) is not int
        or seed not in SEEDS
        or seed not in schedules
        or meta.get("fingerprint") != dense._identity(recipe)
    ):
        raise ValueError("a complete registered nonprofile retriever fit is required")
    training = plan["training"]
    rename = {
        "cached_mini_batch_size": "mini_batch_size",
        "warmup_fraction": "warmup_ratio",
        "bf16_autocast": "bf16",
    }
    same = (
        "epochs",
        "batch_size",
        "learning_rate",
        "max_length",
        "optimizer",
        "betas",
        "epsilon",
        "weight_decay",
        "max_grad_norm",
        "fused_optimizer",
        "device",
        "float32_matmul_precision",
        "threads",
        "loss",
        "scale",
    )
    expected = {key: training[key] for key in same}
    expected.update({target: training[source] for source, target in rename.items()})
    schedule = schedules[seed]
    expected.update(
        {
            "format": "esci-retriever-training-v1",
            "pool_identity": plan["training_preparation"]["identity"],
            "training_artifacts_identity": dense._identity(prepared["arms"]),
            "encoder_package_identity": plan["training_preparation"]["data_sources"][
                "query_package_identity"
            ],
            "sampler": "NO_DUPLICATES + mutual known-E/S cluster exclusion",
            "explicit_negative_batch": "flattened actual N; no fillers",
            "matched_positive_examples": plan["training_preparation"]["positive_examples_per_arm"],
            "batch_schedule_sha256": schedule["schedule_sha256"],
            "full_positive_batches": schedule["batches"],
            "code_sha256": plan["training_algorithm_sha256"],
        }
    )
    if (
        prepared.get("identity") != expected["pool_identity"]
        or any(recipe.get(key) != value for key, value in expected.items())
        or meta.get("global_step") != schedule["batches"]
    ):
        raise ValueError("retriever fit differs from the complete registered recipe or schedule")
    return {
        "plan_identity": plan["identity"],
        "arm": arm,
        "seed": seed,
        "training_fingerprint": meta["fingerprint"],
        "checkpoint_identity": meta["checkpoint_identity"],
    }


def fit_context(training_directory, *, plan=None):
    """Current source, bytes and fixed-recipe readiness; safe for campaign status checks."""
    from esci_search import config
    from esci_search import retriever_finetune as trained

    plan = load_prospective() if plan is None else plan
    allowed = {Path(entry["model_directory"]).resolve() for entry in plan["planned_fits"]}
    if plan.get("identity") != PROSPECTIVE_ID or Path(training_directory).resolve() not in allowed:
        raise ValueError("retriever fit directory is outside the registered nine-fit procedure")
    _, meta = trained.trained_checkpoint(training_directory)
    preparation = plan["training_preparation"]
    directory = Path(preparation["directory"])
    manifest = directory / "manifest.json"
    if dense._sha(manifest) != preparation["manifest_sha256"]:
        raise ValueError("registered retriever preparation manifest changed")
    prepared = dense._read(manifest)
    if not prepared.get("complete"):
        raise ValueError("registered retriever preparation is incomplete")
    if (
        dense._sha(directory / "token-identity-probe.json")
        != preparation["token_identity_probe_sha256"]
    ):
        raise ValueError("registered token-identity probe changed")
    for arm in prepared["arms"].values():
        for shard in arm["shards"]:
            path = (directory / shard["file"]).resolve()
            if (
                not path.is_relative_to(directory.resolve())
                or not path.is_file()
                or dense._sha(path) != shard["sha256"]
            ):
                raise ValueError("registered preparation shard path or checksum changed")
    source = preparation["data_sources"]
    if dense._sha(config.prepared_dir() / "us_train_dev.parquet") != source["train_dev_sha256"]:
        raise ValueError("registered train/dev input bytes changed")
    if dense._catalog_identity() != source["catalog"]:
        raise ValueError("registered retriever catalog snapshot changed")
    context = validate_fit_recipe(meta, plan, prepared)
    return {**context, "training_directory": str(Path(training_directory).resolve())}


def system_names(context):
    suffix = f"{context['arm']}-s{context['seed']}-{context['checkpoint_identity'][:16]}"
    return {"dense": f"B-trained-dense-{suffix}", "hybrid": f"B-trained-hybrid-{suffix}"}


def calibrate_fit(training_directory):
    """Recalibrate a learned graph on the original text-only256-query probe, CPU only."""
    from esci_search import retrieval_lexical as lexical
    from esci_search import retriever_finetune as trained

    plan = load_prospective()
    context = fit_context(training_directory, plan=plan)
    package = trained.export_encoder(training_directory)
    directory = trained.trained_dense_directory(training_directory)
    index = dense.DenseIndex.load(
        directory, threads=2, expected_encoder=package["encoder_contract"]
    )
    encoder = trained.FinetunedBGEEncoder(
        package["directory"], device="cpu", threads=2, batch_size=32
    )
    queries = calibration_queries(lexical.query_table("dev"), plan)
    record = dense.calibrate_ann(
        index,
        queries,
        encoder=encoder,
        ef_values=plan["ann"]["ef_values"],
        k=plan["ann"]["k"],
        target_recall=plan["ann"]["minimum_mean_recall"],
    )
    record.update({"fit": context, "code_sha256": dense._sha(Path(__file__))})
    dense._json(directory / "ann-calibration.json", record)
    check_calibration(record, index.meta["index_id"], plan)
    return record


def _calibrated_context(training_directory, plan):
    from esci_search import retriever_finetune as trained

    context = fit_context(training_directory, plan=plan)
    directory = trained.trained_dense_directory(training_directory)
    manifest = dense._read(directory / "manifest.json")
    package = trained.export_encoder(training_directory)
    dense._check_encoder_key(manifest["key"], package["encoder_contract"])
    recipe_id = dense._identity({"key": manifest["key"], "hnsw": manifest["hnsw"]})
    if manifest.get("recipe_id") != recipe_id or manifest.get("index_id") != dense._index_identity(
        recipe_id, manifest["index"]["sha256"]
    ):
        raise ValueError("learned graph manifest identity changed")
    dense._check_file(directory, manifest["index"])
    dense._check_file(directory, manifest["product_ids"])
    calibration_path = directory / "ann-calibration.json"
    calibration = dense._read(calibration_path)
    if calibration.get("fit") != context or calibration.get("code_sha256") != dense._sha(
        Path(__file__)
    ):
        raise ValueError("learned ANN calibration source or fit identity changed")
    ef_search = check_calibration(calibration, manifest["index_id"], plan)
    return directory, {
        **context,
        "dense_index_id": manifest["index_id"],
        "dense_ef_search": ef_search,
        "calibration_sha256": dense._sha(calibration_path),
    }


def retrieve_fit(training_directory, splits=("dev",), *, max_minutes=8):
    """Publish only learned-dense namespaces; query encoding and ANN use two CPU threads."""
    from esci_search import jobs
    from esci_search import retrieval_lexical as lexical
    from esci_search import retriever_finetune as trained

    budget = jobs.Budget(max_minutes)
    plan = load_prospective()
    directory, context = _calibrated_context(training_directory, plan)
    package = trained.export_encoder(training_directory)
    index = dense.DenseIndex.load(
        directory, threads=2, expected_encoder=package["encoder_contract"]
    )
    index.index.hnsw.efSearch = context["dense_ef_search"]
    encoder = trained.FinetunedBGEEncoder(
        package["directory"], device="cpu", threads=2, batch_size=32
    )
    system = system_names(context)["dense"]
    for split in splits:
        if not write_dense_run(
            index=index,
            encoder=encoder,
            queries=lexical.query_table(split),
            split=split,
            system=system,
            directory=directory / "retrieval",
            context=context,
            k=plan["fusion"]["candidate_k"],
            budget=budget,
        ):
            return False
    return True


def _seed_values(values):
    values = {str(seed): float(value) for seed, value in sorted(values.items())}
    array = np.asarray(list(values.values()), dtype=np.float64)
    mean = float(array.mean())
    sd = float(array.std(ddof=1))
    se = sd / math.sqrt(len(array))
    return {
        "values": values,
        "mean": mean,
        "sd": sd,
        "se": se,
        "sign_consistent": bool(np.all(array > 0) or np.all(array < 0)),
        "positive_consistency": bool(np.all(array > 0) and mean > 2 * se),
        "negative_consistency": bool(np.all(array < 0) and -mean > 2 * se),
    }


def select_quality(entries, *, plan_identity: str, baseline=None):
    """Combine exactly nine *learned dense* dev entries using the registered rule.

    This arithmetic helper accepts metric records; ``select_fits`` verifies persisted
    artifact provenance before invoking it. Fusion metrics never enter this selection.
    """
    expected = {(arm, seed) for arm in ARMS for seed in SEEDS}
    if (
        not plan_identity
        or len(entries) != 9
        or {(row["arm"], row["seed"]) for row in entries} != expected
        or any(type(row["seed"]) is not int for row in entries)
    ):
        raise ValueError("the complete fixed nine-fit matrix is required")
    ordered = sorted(entries, key=lambda row: (ARMS.index(row["arm"]), row["seed"]))
    for row in ordered:
        for mode in ("plain", "clustered"):
            for metric in ENDPOINTS:
                value = row[mode][metric]
                if not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError("all nine dev bounds must be finite")
    by_arm = {arm: [row for row in ordered if row["arm"] == arm] for arm in ARMS}
    summaries = {
        arm: {
            mode: {
                metric: _seed_values({row["seed"]: row[mode][metric] for row in rows})
                for metric in METRICS
                if all(row[mode].get(metric) is not None for row in rows)
            }
            for mode in ("plain", "clustered")
        }
        for arm, rows in by_arm.items()
    }
    best = max(summaries[arm]["clustered"][ENDPOINTS[0]]["mean"] for arm in ARMS)
    tied = [
        arm for arm in ARMS if summaries[arm]["clustered"][ENDPOINTS[0]]["mean"] >= best - 1e-12
    ]
    selected = max(tied, key=lambda arm: summaries[arm]["clustered"][ENDPOINTS[1]]["mean"])
    median = sorted(
        by_arm[selected], key=lambda row: (row["clustered"][ENDPOINTS[0]], row["seed"])
    )[1]
    comparisons = [("labeled-i", "in-batch"), ("mined", "labeled-i")]
    if baseline is not None:
        comparisons.extend((arm, "zero-shot dense") for arm in ARMS)
    evidence = {}
    for better, reference in comparisons:
        left = {row["seed"]: row for row in by_arm[better]}
        right = (
            {seed: baseline for seed in SEEDS}
            if reference == "zero-shot dense"
            else {row["seed"]: row for row in by_arm[reference]}
        )
        evidence[f"{better} minus {reference}"] = {
            mode: {
                metric: _seed_values(
                    {seed: left[seed][mode][metric] - right[seed][mode][metric] for seed in SEEDS}
                )
                for metric in METRICS
                if all(
                    left[seed][mode].get(metric) is not None
                    and right[seed][mode].get(metric) is not None
                    for seed in SEEDS
                )
            }
            for mode in ("plain", "clustered")
        }
    return {
        "format": "esci-retriever-quality-selection-v1",
        "plan_identity": plan_identity,
        "trial_count": 9,
        "selection_system": "learned dense retrieval only",
        "selected_arm": selected,
        "selected_seed": median["seed"],
        "entries": ordered,
        "arms": summaries,
        "procedure_evidence": evidence,
        "inference_scope": "descriptive procedure evidence; dev selection affected; not confirmatory",
        "pool_caveat": "incomplete ESCI pool favors trained retrievers by construction",
    }


def evaluate_dev_frames(
    run, qrels, query_norms, *, clusters=None, baselines=None, B=10_000, split="dev"
):
    """Actual plain/clustered bounds and paired normalized-query bootstrap comparisons."""
    if split != "dev":
        raise PermissionError("this learned-retriever quality report accepts dev only")
    from esci_search import evaluator, reporting

    queries = query_norms.select("query_id", "query_norm").sort("query_id")
    judged_ids = qrels.select("query_id").unique().sort("query_id")["query_id"].to_list()
    if (
        queries["query_id"].n_unique() != queries.height
        or queries.null_count().sum_horizontal().item()
        or queries["query_id"].to_list() != judged_ids
    ):
        raise ValueError("dev query normalization and judgment populations must agree")
    query_ids = queries["query_id"].to_list()
    units = queries["query_norm"].to_numpy().astype(str)

    def evaluate(frame, grouping):
        result = evaluator.evaluate_retrieval(
            frame,
            qrels,
            gains=evaluator.GAINS["linear_corrected"],
            k_list=(200, 500),
            clusters=grouping,
            dcg_k=10,
            allow_empty=True,
        ).sort("query_id")
        if result["query_id"].to_list() != query_ids:
            raise ValueError("evaluation omitted dev queries")
        return result

    frames = {
        mode: evaluate(run, grouping)
        for mode, grouping in (("plain", None), ("clustered", clusters))
    }
    out = {
        "n_queries": queries.height,
        "gain_table": "linear_corrected",
        "B": B,
        "bootstrap_seed": 0,
        "bootstrap_unit": "normalized query",
        "query_sha256": dense._identity(queries.rows()),
        "qrels_sha256": dense._identity(qrels.sort("query_id", "product_id").rows()),
        **{mode: evaluator.aggregate(frame) for mode, frame in frames.items()},
        "paired": {},
        "baselines": {},
    }
    for name, baseline in (baselines or {}).items():
        out["paired"][name] = {}
        out["baselines"][name] = {}
        for mode, grouping in (("plain", None), ("clustered", clusters)):
            other = evaluate(baseline, grouping)
            out["baselines"][name][mode] = evaluator.aggregate(other)
            out["paired"][name][mode] = {
                metric: reporting.paired(
                    reporting.metric_array(frames[mode], metric),
                    reporting.metric_array(other, metric),
                    units,
                    B=B,
                    seed=0,
                )
                for metric in METRICS
            }
    return out


def _read_checked_run(path, expected_sha):
    import polars as pl

    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("learned cached run checksum mismatch")
    return pl.read_parquet(io.BytesIO(raw))


def _cached_part(path, query_count):
    record = dense._read(path.with_suffix(".json"))
    if record.get("file") != path.name or record.get("queries") != query_count:
        raise ValueError("learned cached part file or declared query count differs")
    return _read_checked_run(path, record["sha256"])


def _query_counts(frame):
    return dict(frame.group_by("query_id").len().iter_rows())


def _validate_run_block(frame, expected_counts):
    """Validate declared query coverage, exact depths and ranks, including empty queries."""
    import polars as pl

    from esci_search import runs

    if (
        set(frame.columns) != {"query_id", "product_id", "score", "rank"}
        or not frame["query_id"].dtype.is_integer()
        or not frame["rank"].dtype.is_integer()
    ):
        raise ValueError("learned cached query block has an invalid schema or ranks")
    runs._validate(frame, "B", "dev")
    shape = frame.group_by("query_id").agg(
        pl.len().alias("n"),
        pl.col("rank").min().alias("lo"),
        pl.col("rank").max().alias("hi"),
        pl.col("rank").n_unique().alias("distinct"),
    )
    if dict(shape.select("query_id", "n").iter_rows()) != {
        qid: count for qid, count in expected_counts.items() if count
    }:
        raise ValueError("learned cached query block coverage or depth differs")
    if shape.filter(
        (pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("distinct") != pl.col("n"))
    ).height:
        raise ValueError("learned cached query block ranks must be consecutive from one")


def _dense_counts(queries, depth):
    from esci_search import text

    return {qid: depth if text.clean_field(query) else 0 for qid, query in queries.iter_rows()}


def _validate_fused_block(frame, expected):
    columns = ["query_id", "product_id", "score", "rank"]
    _validate_run_block(frame, _query_counts(expected))
    if (
        not frame.select(columns)
        .sort("query_id", "rank")
        .equals(expected.select(columns).sort("query_id", "rank"))
    ):
        raise ValueError("learned cached fusion block differs from its source query block")


def _cached_final(target, prior, recipe, recipe_id, split, system, query_count):
    frame = _read_checked_run(target, prior["sha256"])
    if (
        prior.get("protocol") != "B"
        or prior.get("split") != split
        or prior.get("system") != system
        or prior.get("n_rows") != frame.height
        or prior.get("n_queries") != frame["query_id"].n_unique()
        or prior.get("config")
        != {
            **recipe,
            "recipe_id": recipe_id,
            "query_count": query_count,
            "queries_without_rows": query_count - frame["query_id"].n_unique(),
        }
    ):
        raise ValueError("learned cached final run query metadata differs")
    return frame


def write_dense_run(
    *,
    index,
    encoder,
    queries,
    split,
    system,
    directory,
    context,
    k=500,
    query_block=32,
    budget=None,
):
    """Bounded namespaced catalog retrieval; encode text in batches, with no judgment access."""
    import polars as pl

    from esci_search import runs, text

    if not re.fullmatch(
        r"B-trained-dense-(in-batch|labeled-i|mined)-s[123](?:-[a-f0-9]{16})?", system
    ):
        raise ValueError("learned retrieval must use its separate trained-dense namespace")
    if split not in runs.SPLITS or type(k) is not int or k < 1 or query_block < 1:
        raise ValueError("a valid split, depth and query block are required")
    if not context.get("plan_identity") or not context.get("training_fingerprint"):
        raise ValueError("learned retrieval needs its plan and training identities")
    dense._check_query_encoder(index, encoder)
    queries = queries.select("query_id", "query").sort("query_id")
    if (
        queries["query_id"].n_unique() != queries.height
        or queries.null_count().sum_horizontal().item()
    ):
        raise ValueError("retrieval requires unique nonnull query ids and strings")
    recipe = {
        **context,
        "dense_index_id": index.meta["index_id"],
        "dense_ef_search": int(index.index.hnsw.efSearch),
        "query_encoder_source_identity": encoder.source_identity,
        "query_sha256": dense._identity(queries.rows()),
        "k": k,
        "query_block": query_block,
        "code_sha256": dense._sha(Path(__file__)),
    }
    recipe_id = dense._identity(recipe)
    expected_counts = _dense_counts(queries, min(k, index.num_docs))
    target = runs.run_path("B", split, system)
    if target.exists() and target.with_suffix(".json").exists():
        prior = dense._read(target.with_suffix(".json"))
        if prior.get("config", {}).get("recipe_id") == recipe_id:
            frame = _cached_final(target, prior, recipe, recipe_id, split, system, queries.height)
            _validate_run_block(frame, expected_counts)
            return True
    directory = Path(directory) / split / recipe_id
    directory.mkdir(parents=True, exist_ok=True)
    dense._json(directory / "key.json", recipe)
    parts = []
    for start in range(0, queries.height, query_block):
        part = directory / f"queries-{start:07d}.parquet"
        block = queries.slice(start, query_block)
        block_counts = {qid: expected_counts[qid] for qid in block["query_id"]}
        if part.with_suffix(".json").exists():
            frame = _cached_part(part, block.height)
            _validate_run_block(frame, block_counts)
            parts.append(frame)
            continue
        if budget is not None and budget.expired():
            return False
        clean = [(qid, text.clean_field(query)) for qid, query in block.iter_rows()]
        nonempty = [(qid, query) for qid, query in clean if query]
        rows = []
        if nonempty:
            ids, scores = index.search(
                encoder.encode([query for _, query in nonempty], queries=True), k=k
            )
            for (qid, _), products, values in zip(nonempty, ids, scores, strict=True):
                rows.extend(
                    (qid, str(pid), float(score), rank)
                    for rank, (pid, score) in enumerate(zip(products, values, strict=True), 1)
                )
        temporary = part.with_name(part.name + ".part")
        frame = dense._run_frame(rows)
        _validate_run_block(frame, block_counts)
        frame.write_parquet(temporary)
        temporary.replace(part)
        dense._json(
            part.with_suffix(".json"),
            {"file": part.name, "sha256": dense._sha(part), "queries": block.height},
        )
        parts.append(frame)
    frame = pl.concat(parts) if parts else dense._run_frame([])
    _validate_run_block(frame, expected_counts)
    runs.write_run(
        frame,
        protocol="B",
        split=split,
        system=system,
        meta={
            "rung": "B-2a",
            "description": "train-A learned full-catalog dense retrieval; no test judgments read",
            "config": {
                **recipe,
                "recipe_id": recipe_id,
                "query_count": queries.height,
                "queries_without_rows": queries.height - frame["query_id"].n_unique(),
            },
        },
    )
    return True


def _run_metadata(path):
    path = Path(path)
    meta = dense._read(path.with_suffix(".json"))
    if meta.get("protocol") != "B" or dense._sha(path) != meta.get("sha256"):
        raise ValueError(f"Protocol B run checksum or sidecar mismatch: {path}")
    return meta


def _verified_run(path, *, snapshot_directory):
    """Bind lazy bounded reads to a checked private snapshot, not a mutable source path."""
    import polars as pl

    meta = _run_metadata(path)
    snapshot_directory = Path(snapshot_directory)
    snapshot_directory.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_directory / f"source-{meta['sha256']}.parquet"
    if not snapshot.exists():
        temporary = snapshot.with_name(snapshot.name + ".part")
        shutil.copyfile(path, temporary)
        if dense._sha(temporary) != meta["sha256"]:
            raise ValueError("fusion source changed while its snapshot was copied")
        temporary.replace(snapshot)
    elif dense._sha(snapshot) != meta["sha256"]:
        raise ValueError("fusion source snapshot checksum mismatch")
    return pl.scan_parquet(snapshot), meta


def write_fused_run(
    *,
    split,
    lexical_path,
    dense_path,
    system,
    queries,
    directory,
    selected,
    clusters,
    context,
    query_block=128,
    budget=None,
):
    """Apply frozen fusion to separate learned runs in bounded query blocks, without labels."""
    import polars as pl

    from esci_search import runs

    if not re.fullmatch(
        r"B-trained-hybrid-(in-batch|labeled-i|mined)-s[123](?:-[a-f0-9]{16})?", system
    ):
        raise ValueError("learned fusion must use its separate trained-hybrid namespace")
    if split not in runs.SPLITS or query_block < 1 or not context.get("plan_identity"):
        raise ValueError("fusion requires its registered split, plan and positive query block")
    if bool(clusters is not None) != bool(selected["deduplicate"]):
        raise ValueError("frozen deduplication and supplied catalog clusters disagree")
    frames, metas = zip(
        *[
            _verified_run(path, snapshot_directory=Path(directory) / "sources")
            for path in (lexical_path, dense_path)
        ],
        strict=True,
    )
    if any(meta.get("split") != split for meta in metas):
        raise ValueError("fusion input splits disagree")
    queries = queries.select("query_id", "query").sort("query_id")
    if (
        queries["query_id"].n_unique() != queries.height
        or queries.null_count().sum_horizontal().item()
    ):
        raise ValueError("fusion requires unique nonnull query ids and strings")
    ids = queries["query_id"].to_list()
    for frame in frames:
        if (
            frame.select("query_id")
            .unique()
            .filter(~pl.col("query_id").is_in(ids))
            .collect()
            .height
        ):
            raise ValueError("fusion inputs contain queries outside the declared population")
    recipe = {
        **context,
        "selected": selected,
        "source_sha256": [meta["sha256"] for meta in metas],
        "catalog_clusters_identity": dense._identity(sorted(clusters.items()))
        if clusters
        else None,
        "query_sha256": dense._identity(queries.rows()),
        "query_block": query_block,
        "code_sha256": dense._sha(Path(__file__)),
    }
    recipe_id = dense._identity(recipe)
    target = runs.run_path("B", split, system)
    final_frame = None
    if target.exists() and target.with_suffix(".json").exists():
        prior = dense._read(target.with_suffix(".json"))
        if prior.get("config", {}).get("recipe_id") == recipe_id:
            final_frame = _cached_final(target, prior, recipe, recipe_id, split, system, len(ids))
            if set(final_frame["query_id"].unique().to_list()) - set(ids):
                raise ValueError("learned cached final run contains foreign queries")
    directory = Path(directory) / split / recipe_id
    directory.mkdir(parents=True, exist_ok=True)
    dense._json(directory / "key.json", recipe)
    parts = []
    for start in range(0, len(ids), query_block):
        part = directory / f"queries-{start:07d}.parquet"
        if (
            final_frame is None
            and not part.with_suffix(".json").exists()
            and budget is not None
            and budget.expired()
        ):
            return False
        block_ids = ids[start : start + query_block]
        inputs = [
            frame.filter(
                pl.col("query_id").is_in(block_ids) & (pl.col("rank") <= selected["candidate_k"])
            ).collect()
            for frame in frames
        ]
        block = dense.fuse_frames(
            inputs,
            weights=selected["weights"],
            rrf_k=selected["rrf_k"],
            k=selected["k"],
            clusters=clusters,
        )
        if final_frame is not None:
            _validate_fused_block(final_frame.filter(pl.col("query_id").is_in(block_ids)), block)
            continue
        if part.with_suffix(".json").exists():
            cached = _cached_part(part, len(block_ids))
            _validate_fused_block(cached, block)
            parts.append(cached)
            continue
        temporary = part.with_name(part.name + ".part")
        block.write_parquet(temporary)
        temporary.replace(part)
        dense._json(
            part.with_suffix(".json"),
            {"file": part.name, "sha256": dense._sha(part), "queries": len(block_ids)},
        )
        parts.append(block)
    if final_frame is not None:
        return True
    frame = pl.concat(parts) if parts else dense._run_frame([])
    runs.write_run(
        frame,
        protocol="B",
        split=split,
        system=system,
        meta={
            "rung": "B-2b",
            "description": "train-A learned dense plus frozen-v1 lexical RRF; catalog-only deduplication",
            "config": {
                **recipe,
                "recipe_id": recipe_id,
                "query_count": len(ids),
                "queries_without_rows": len(ids) - frame["query_id"].n_unique(),
            },
        },
    )
    return True


def frozen_fusion(plan, context):
    """Use the v1 quality choice, with only recall-calibrated learned efSearch changed."""
    from esci_search import config

    path = config.results_dir() / "hybrid_full_dev.json"
    if dense._sha(path) != plan["fusion"]["v1_selection_sha256"]:
        raise ValueError("frozen v1 fusion selection changed")
    record = dense._read(path)
    keys = ("weights", "rrf_k", "deduplicate", "candidate_k", "fuse_k", "k")
    if not record.get("done") or any(
        record["selected"][key] != plan["fusion"][key] for key in keys
    ):
        raise ValueError("v1 fusion differs from the registered fixed quality choice")
    return {
        **{key: plan["fusion"][key] for key in keys},
        "ef_search": context["dense_ef_search"],
        "template": "tbc",
    }


def fuse_fit(training_directory, splits=("dev",), *, max_minutes=8):
    """Fuse learned ranks with the unchanged lexical index; no FAISS/model load or labels."""
    from esci_search import config, jobs, runs
    from esci_search import retrieval_lexical as lexical

    budget = jobs.Budget(max_minutes)
    plan = load_prospective()
    directory, fit = _calibrated_context(training_directory, plan)
    selected = frozen_fusion(plan, fit)
    names = system_names(fit)
    cluster_path = config.artifacts_dir() / "catalog/dup_clusters.parquet"
    if dense._sha(cluster_path) != plan["fusion"]["clusters_sha256"]:
        raise ValueError("registered catalog duplicate map changed")
    grouping = dict(lexical.load_clusters().iter_rows()) if selected["deduplicate"] else None
    v1 = dense._read(config.results_dir() / "hybrid_full_dev.json")
    dev_lexical = _run_metadata(runs.run_path("B", "dev", "B-bm25"))
    if dev_lexical["sha256"] != v1["source"]["lexical_sha256"]:
        raise ValueError("lexical dev run differs from frozen v1 fusion")
    pairing = {
        "weights": selected["weights"],
        "rrf_k": selected["rrf_k"],
        "deduplicate": selected["deduplicate"],
        "ef_search": selected["ef_search"],
        "template": "tbc",
        "dense_index_id": fit["dense_index_id"],
    }
    context = {
        **fit,
        "fit": fit,
        "paired_dense_index_id": fit["dense_index_id"],
        "paired_fusion_params": pairing,
        "lexical_template": "tbcb",
        "clusters_sha256": plan["fusion"]["clusters_sha256"],
        "fusion_selection_sha256": plan["fusion"]["v1_selection_sha256"],
    }
    for split in splits:
        left = runs.run_path("B", split, "B-bm25")
        right = runs.run_path("B", split, names["dense"])
        lexical_meta = _run_metadata(left)
        dense_meta = _run_metadata(right)
        if (
            lexical_meta["config"]["index_id"] != dev_lexical["config"]["index_id"]
            or lexical_meta["config"]["template"] != "tbcb"
            or any(dense_meta.get("config", {}).get(key) != value for key, value in fit.items())
        ):
            raise ValueError("learned fusion source run uses another fit or lexical index")
        if not write_fused_run(
            split=split,
            lexical_path=left,
            dense_path=right,
            system=names["hybrid"],
            queries=lexical.query_table(split),
            directory=directory / "fusion",
            selected=selected,
            clusters=grouping,
            context=context,
            budget=budget,
        ):
            return False
    return True


def _report_artifacts(training_directory, directory, names):
    """Expected closure is derived from trusted paths, never arbitrary paths in a report."""
    from esci_search import config, runs
    from esci_search import retriever_finetune as trained

    training_directory, directory = Path(training_directory), Path(directory)
    model, meta = trained.trained_checkpoint(training_directory)
    manifest = dense._read(directory / "manifest.json")
    paths = [
        training_directory / "training.json",
        directory / "manifest.json",
        directory / "ann-calibration.json",
        directory / "encoder-source.json",
        dense._check_file(directory, manifest["index"]),
        dense._check_file(directory, manifest["product_ids"]),
        config.results_dir() / "retriever_prospective_selection.json",
        config.results_dir() / "hybrid_full_dev.json",
        config.artifacts_dir() / "catalog/dup_clusters.parquet",
        config.prepared_dir() / "us_train_dev.parquet",
        *[model / name for name in meta["model_files"]],
        *[
            config.REPO_ROOT / "src/esci_search" / name
            for name in (
                "retriever_evaluation.py",
                "retriever_finetune.py",
                "retrieval_dense.py",
                "dense_query.py",
                "evaluator.py",
                "reporting.py",
                "stats.py",
                "runs.py",
                "retrieval_lexical.py",
                "text.py",
                "config.py",
            )
        ],
    ]
    for system in (*names.values(), "B-bm25", "B-dense", "B-hybrid-rrf"):
        path = runs.run_path("B", "dev", system)
        paths.extend((path, path.with_suffix(".json")))
    return {str(path.resolve()): dense._sha(path) for path in paths}


def report_fit(training_directory, *, B=10_000, verify_existing=False):
    """Dev-only learned dense and fixed-fusion bounds, candidate recall and paired CIs."""
    from esci_search import retrieval_lexical as lexical
    from esci_search import runs

    plan = load_prospective()
    directory, fit = _calibrated_context(training_directory, plan)
    names = system_names(fit)
    baselines = {
        "BM25": dense._verified_run("dev", "B-bm25")[0],
        "zero-shot dense": dense._verified_run("dev", "B-dense")[0],
        "zero-shot fixed fusion": dense._verified_run("dev", "B-hybrid-rrf")[0],
    }
    qrels = runs.labels("dev")
    queries = runs.candidates("dev").select("query_id", "query_norm").unique().sort("query_id")
    clusters = lexical.load_clusters()
    metrics = {}
    for mode, system in names.items():
        frame, meta = dense._verified_run("dev", system)
        if any(meta.get("config", {}).get(key) != value for key, value in fit.items()):
            raise ValueError("learned dev run belongs to a different calibrated fit")
        metrics[mode] = evaluate_dev_frames(
            frame, qrels, queries, clusters=clusters, baselines=baselines, B=B
        )
    record = {
        "format": "esci-retriever-dev-report-v1",
        "split": "dev",
        "fit": fit,
        "plan_identity": plan["identity"],
        "systems": names,
        **metrics,
        "artifacts": _report_artifacts(training_directory, directory, names),
        "code_sha256": dense._sha(Path(__file__)),
        "caveats": [
            "incomplete pool; trained retrievers favored by construction",
            "dev selection affected; not confirmatory",
            "both endpoint comparisons do not identify true-gain ordering",
        ],
    }
    record["identity"] = dense._identity(record)
    if verify_existing and dense._read(directory / "dev-report.json") != record:
        raise ValueError(
            "persisted learned dev report differs from recomputed metrics or provenance"
        )
    dense._json(directory / "dev-report.json", record)
    return record


def select_fits(training_directories=None, *, output=None):
    """Verify all nine real full-fit reports and freeze the registered arm/median seed."""
    from esci_search import config

    plan = load_prospective()
    directories = (
        [entry["model_directory"] for entry in plan["planned_fits"]]
        if training_directories is None
        else list(training_directories)
    )
    if len(directories) != 9 or len({Path(path).resolve() for path in directories}) != 9:
        raise ValueError("all nine registered full fits are required for selection")
    entries, baseline, baseline_identity = [], None, None
    for training_directory in directories:
        directory, fit = _calibrated_context(training_directory, plan)
        record = dense._read(directory / "dev-report.json")
        if (
            record.get("format") != "esci-retriever-dev-report-v1"
            or record.get("split") != "dev"
            or record.get("fit") != fit
            or record.get("plan_identity") != plan["identity"]
            or record.get("identity")
            != dense._identity({k: v for k, v in record.items() if k != "identity"})
            or record.get("code_sha256") != dense._sha(Path(__file__))
            or record.get("artifacts")
            != _report_artifacts(training_directory, directory, system_names(fit))
        ):
            raise ValueError("learned dev report has stale source, bytes or fit provenance")
        if record["dense"]["B"] != 10_000 or record["hybrid"]["B"] != 10_000:
            raise ValueError("full learned dev selection requires 10000 bootstrap draws per report")
        # A consistently self-rehashed metrics edit must not choose a research checkpoint.
        # Regenerate from the verified runs and dev qrels, using the original bootstrap size.
        record = report_fit(training_directory, B=record["dense"]["B"], verify_existing=True)
        current_baseline = record["dense"]["baselines"]["zero-shot dense"]
        population = {
            key: record["dense"][key]
            for key in ("query_sha256", "qrels_sha256", "n_queries", "gain_table")
        }
        identity = dense._identity({"baseline": current_baseline, "population": population})
        if baseline_identity is not None and identity != baseline_identity:
            raise ValueError("the nine learned dev reports use different baseline populations")
        baseline, baseline_identity = current_baseline, identity
        entries.append(
            {
                **fit,
                "plain": record["dense"]["plain"],
                "clustered": record["dense"]["clustered"],
                "report_identity": record["identity"],
                "report_sha256": dense._sha(directory / "dev-report.json"),
            }
        )
    selection = select_quality(entries, plan_identity=plan["identity"], baseline=baseline)
    selection["identity"] = dense._identity(selection)
    output = (
        config.results_dir() / "retriever_finetuned_selection.json"
        if output is None
        else Path(output)
    )
    dense._json(output, selection)
    return selection
