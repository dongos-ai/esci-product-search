"""Freeze the Train-B seed and learned serving fusion envelope from completed runs.

Run in the original environment with no writers on these assets. The CPU
controller's completed receipts establish upstream readiness. This handoff
rechecks the referenced reports and the actual files each output consumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import runpy
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROLLER = ROOT / "scripts/run_retriever_cpu_block.py"
CONTROLLER_SHA = "1b9a9c0937499300973f74f97e23c38bf8c13bd49fbe239620434d50f7165924"
ANN_HELPER_SHA = "816fa89936a08c1aa48601f4ac2ae206efa99fbe6a7f4e5f2533f614efc3a06f"
MEDIAN_FORMAT = "esci-train-b-ltr-median-v1"
POPULATIONS = {"train": 16820, "dev": 4068, "test": 8956}
SEEDS = (1, 2, 3)
UNPINNED = object()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Evidence:
    def __init__(self, data):
        self.roots = (ROOT, data.resolve())
        self.hashes = {}
        self.stats = {}

    def path(self, path):
        path = Path(path).resolve()
        require(
            any(path.is_relative_to(root) for root in self.roots)
            and "sealed" not in {part.casefold() for part in path.parts}
            and path.name.casefold() != "us_test_qrels.parquet",
            f"input outside the project/data roots or sealed: {path}",
        )
        return path

    @staticmethod
    def identity(path):
        stat = path.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def bind(self, path, before, actual, expected=UNPINNED):
        key = str(path)
        require(expected is UNPINNED or actual == expected, f"input checksum differs: {key}")
        require(
            self.identity(path) == before == self.stats.setdefault(key, before)
            and self.hashes.setdefault(key, actual) == actual,
            f"input changed: {key}",
        )
        return actual

    def file(self, path, expected=UNPINNED):
        path = self.path(path)
        before = self.identity(path)
        actual = self.hashes.get(str(path))
        if actual is None:
            actual = sha(path)
        return self.bind(path, before, actual, expected)

    def metadata(self, path, expected=UNPINNED):
        path = self.path(path)
        require(path.suffix == ".json", f"JSON metadata required: {path}")
        before = self.identity(path)
        with path.open("rb") as stream:
            raw = stream.read(8 * 1024**2 + 1)
        require(len(raw) <= 8 * 1024**2, f"metadata exceeds 8 MiB: {path}")
        self.bind(path, before, hashlib.sha256(raw).hexdigest(), expected)
        return json.loads(raw)

    def closure(self, hashes):
        for path, expected in hashes.items():
            require(Path(path).is_absolute(), f"absolute source path required: {path}")
            self.file(path, expected)

    def recheck(self):
        for key, expected in self.hashes.items():
            path = Path(key)
            require(self.identity(path) == self.stats[key], f"input changed before publish: {key}")
            if path.suffix in (".json", ".py"):
                require(sha(path) == expected, f"metadata changed before publish: {key}")


def stage_receipt(evidence, core, directory, snapshot, task, expected=UNPINNED):
    path = core["receipt_path"](directory, task)
    record = evidence.metadata(path, expected)
    require(
        record["format"] == "esci-retriever-cpu-stage-v1" and record["status"] == "complete"
        and record["task"] == task.key and record["stage"] == task.stage
        and record["source_identity"] == snapshot["identity"]
        and record["identity"] == core["digest"]({k: v for k, v in record.items() if k != "identity"}),
        f"invalid source-bound original stage receipt: {path}",
    )
    return record


def learned_dir(config, fit):
    return config.artifacts_dir().resolve() / "dense" / (
        f"trained-{fit['arm']}-s{fit['seed']}-{fit['checkpoint_identity'][:16]}"
    )


def read_campaign(directory, evidence):
    from esci_search import config
    from esci_search import retriever_evaluation as ev

    directory = evidence.path(directory)
    require(directory.is_relative_to(ROOT / "results"), "original results campaign required")
    evidence.file(CONTROLLER, CONTROLLER_SHA)
    core = runpy.run_path(str(CONTROLLER))
    snapshot = evidence.metadata(directory / "source-closure.json")
    policy = ROOT / core["POLICY"]
    require(
        Path(snapshot["root"]).resolve() == ROOT
        and Path(snapshot["policy"]).resolve() == policy
        and snapshot["files"].get("scripts/run_retriever_cpu_block.py") == CONTROLLER_SHA,
        "original retriever source closure required",
    )
    core["check_sources"](snapshot)
    evidence.file(policy, core["POLICY_SHA"])
    plan = ev.load_prospective(policy)
    progress = evidence.metadata(directory / "progress.json")
    require(
        progress.get("status") == "complete"
        and progress.get("source_identity") == snapshot["identity"]
        and not any((directory / name).exists() for name in ("refusal.json", "needs-granularity.json")),
        "a completed original CPU campaign is required",
    )
    selection_path = config.results_dir() / "retriever_finetuned_selection.json"
    selection = evidence.metadata(selection_path)
    selected = core["selected_entry"](plan, selection)
    tasks = [
        core["Task"](stage, row["arm"], row["seed"], row["model_directory"])
        for row in plan["planned_fits"]
        for stage in core["STAGES"]
    ]
    tasks.append(core["Task"]("select"))
    tasks.extend(
        core["Task"](stage, selected["arm"], selected["seed"], selected["model_directory"])
        for stage in core["FINAL_STAGES"]
    )
    expected_paths = {core["receipt_path"](directory, task) for task in tasks}
    require(
        len(expected_paths) == 60 and set((directory / "receipts").glob("*.json")) == expected_paths,
        "exactly the 60 registered CPU stage receipts are required",
    )
    choice = stage_receipt(evidence, core, directory, snapshot, core["Task"]("select"))
    computed = ev.select_quality(selection["entries"], plan_identity=plan["identity"])
    require(
        choice["outputs"][str(selection_path)] == evidence.hashes[str(selection_path)]
        and choice["context"]["selection_identity"] == selection["identity"]
        and selection["trial_count"] == 9
        and all(selection[key] == computed[key] for key in ("selected_arm", "selected_seed", "entries", "arms")),
        "original select receipt or fixed nine-fit choice differs",
    )
    # The completed upstream controller checked all report inputs. Rebind its exact
    # verified report bytes rather than replaying unrelated model and graph checks.
    for row in selection["entries"]:
        task = core["Task"]("verify", row["arm"], row["seed"], row["training_directory"])
        proof_path = core["receipt_path"](directory, task)
        proof = stage_receipt(evidence, core, directory, snapshot, task, choice["inputs"][str(proof_path)])
        report = learned_dir(config, row) / "dev-report.json"
        require(
            proof["outputs"][str(report)] == choice["inputs"][str(report)] == row["report_sha256"],
            "verified report reference differs from original selection",
        )
        evidence.file(report, row["report_sha256"])

    package = stage_receipt(evidence, core, directory, snapshot, tasks[-1])
    fit = package["context"]
    training = evidence.path(selected["model_directory"])
    entry = next(
        row for row in selection["entries"]
        if (row["arm"], row["seed"]) == (selected["arm"], selected["seed"])
    )
    require(
        fit and all(entry[key] == value for key, value in fit.items())
        and Path(fit["training_directory"]).resolve() == training,
        "selected fit differs from the package receipt",
    )
    training_record = training / "training.json"
    evidence.file(training_record, package["inputs"][str(training_record)])
    dense_dir = learned_dir(config, fit)
    hybrid_outputs = {}
    for split, stage in (("dev", "fuse"), ("train", "fuse-train"), ("test", "fuse-test")):
        task = core["Task"](stage, selected["arm"], selected["seed"], selected["model_directory"])
        proof = stage_receipt(evidence, core, directory, snapshot, task)
        require(proof["context"] == fit, f"selected {split} hybrid receipt belongs to another fit")
        hybrid_outputs[split] = proof["outputs"]
    return plan, snapshot, selection, fit, training, dense_dir, core, hybrid_outputs


def pairing(fit, selected, cluster_sha):
    params = {key: selected[key] for key in ("weights", "rrf_k", "deduplicate", "ef_search", "template")}
    index = fit["dense_index_id"]
    return {
        "encoder_context": fit,
        "paired_dense_index_id": index,
        "paired_fusion_params": {**params, "dense_index_id": index},
        "paired_clusters_sha256": cluster_sha,
    }


def run_record(evidence, runs, protocol, split, name, *, outputs=UNPINNED):
    path = evidence.path(runs.run_path(protocol, split, name))
    sidecar_path = evidence.path(path.with_suffix(".json"))
    sidecar = evidence.metadata(sidecar_path)
    require(
        (sidecar["protocol"], sidecar["split"], sidecar["system"]) == (protocol, split, name),
        f"run sidecar identity differs: {path}",
    )
    if outputs is not UNPINNED:
        require(
            outputs == {str(path): sidecar["sha256"],
                        str(sidecar_path): evidence.hashes[str(sidecar_path)]},
            f"current hybrid run and sidecar differ from the original {split} stage receipt",
        )
    evidence.file(path, sidecar["sha256"])
    return path, sidecar


def train_b_inputs(cache, model_dir, evidence, fit, expected, train_outputs):
    from esci_search import config, ltr, runs
    from esci_search import retriever_evaluation as ev
    from esci_search import train_b_ltr as branch

    cache = evidence.path(cache)
    require(cache.parent == config.artifacts_dir().resolve() / "train-b-ltr/features", "Train-B cache required")
    features_path = cache / "features.json"
    features = evidence.metadata(features_path)
    pool_path = evidence.path(features["pool_directory"])
    require(pool_path.is_relative_to(config.artifacts_dir().resolve()), "Train-B pool must be in artifacts")
    pool = evidence.metadata(pool_path / "pool.json")
    contract = pool["contract"]
    system = ev.system_names(fit)["hybrid"]
    train_run, train_sidecar = run_record(
        evidence, runs, "B", "train", system, outputs=train_outputs
    )
    train_pair = branch._pairing(train_sidecar)
    require(
        pool["format"] == branch.FORMAT and pool["split"] == "train-B"
        and pool["complete"] is True and features["complete"] is True
        and pool["identity"] == branch._digest(contract)
        and contract["source_system"] == system and Path(contract["source_run_path"]) == train_run
        and contract["source_run_sha256"] == train_sidecar["sha256"]
        and contract["source_sidecar_sha256"] == evidence.hashes[str(train_run.with_suffix(".json"))]
        and all(contract[key] == train_pair[key] == value for key, value in expected.items())
        and contract["encoder_training_fold"] == 0 and contract["ranker_train_fold"] == 1
        and contract["fold_salt"] == runs.FOLD_SALT
        and contract["top_k"] == 200 and contract["unjudged_assumption"] == branch.ASSUMPTION
        and contract["query_shard_size"] == 50
        and features["contract"] == branch._feature_contract(pool_path, 8192, validated=pool)
        and cache.name == branch._digest(features["contract"])[:20]
        and bool(pool["shards"]) and bool(features["shards"]),
        "incomplete or foreign Train-B pool/features pairing",
    )
    evidence.closure(contract["source_hashes"])

    require(evidence.path(model_dir) == branch.model_directory(pool["identity"]).resolve(), "Train-B model namespace differs")
    models = {}
    source_sha = evidence.file(branch.__file__)
    for seed in SEEDS:
        path = branch.model_path(model_dir, seed=seed)
        record = evidence.metadata(path.with_suffix(".json"))
        fitting = {
            **features["contract"], "seed": seed, "iterations": 160,
            "feature_manifest_sha256": evidence.hashes[str(features_path)],
        }
        require(
            record["training_contract"] == fitting and record["seed"] == seed
            and record["training_fold"] == 1 and record["encoder_training_fold"] == 0
            and record["feature_signature"] == ltr.feature_signature()
            and record["feature_names"] == list(ltr.FEATURE_NAMES)
            and record["pairing_identity"] == pool["identity"]
            and record["catalog_sha256"] == contract["catalog_sha256"]
            and record["train_b_source_sha256"] == source_sha
            and all(record[key] == value for key, value in expected.items()),
            f"Train-B model training/source contract differs for seed {seed}",
        )
        model_sha = evidence.file(path, record["model_sha256"])
        models[seed] = {
            "path": str(path.resolve()), "sha256": model_sha,
            "sidecar_sha256": evidence.hashes[str(path.with_suffix(".json").resolve())],
        }
    return pool, models


def median_receipt(args, evidence, plan, selection, fit, expected, train_outputs):
    import polars as pl

    from esci_search import config, ltr, reporting, runs
    from esci_search import train_b_ltr as branch

    pool, models = train_b_inputs(
        args.feature_cache, args.model_dir, evidence, fit, expected, train_outputs
    )
    ladder = evidence.metadata(args.ladder, args.ladder_sha256)
    prepared = evidence.path(config.prepared_dir() / "us_train_dev.parquet")
    evidence.file(prepared, plan["training_preparation"]["data_sources"]["train_dev_sha256"])
    keys = pl.scan_parquet(prepared).filter(pl.col("role") == "dev").select(ltr.KEYS).collect()
    count = POPULATIONS["dev"]
    require(
        ladder["kind"] == "esci ladder" and ladder["split"] == "dev" and ladder["protocol"] == "A"
        and ladder["gain_table"] == "linear_corrected" and ladder["bootstrap"]["B"] == 10000
        and ladder["bootstrap"]["seed"] == 0 and ladder["n_queries"] == count
        and ladder["n_judgments"] == keys.height and keys["query_id"].n_unique() == count,
        "complete corrected Protocol A development ladder required",
    )
    population = sorted(keys["query_id"].unique().to_list())
    values, records = {}, {}
    for seed in SEEDS:
        system = branch.system_name(pool["identity"], seed, "A")
        path, sidecar = run_record(evidence, runs, "A", "dev", system)
        row = ladder["systems"][system]
        metric = row["metrics"]["ndcg"]
        source = sidecar["config"]["source_hashes"]
        model = models[seed]
        value = metric["mean"]
        require(
            row["synthetic"] is False and row["seed"] == seed
            and row["sha256"] == row["sidecar_sha256"] == sidecar["sha256"]
            and row["created_utc"] == sidecar["created_utc"]
            and metric["n"] == count and metric["n_excluded"] == 0
            and type(value) in (int, float) and 0 <= value <= 1
            and math.isclose(value, row["gain_tables"]["ndcg"]["linear_corrected"], rel_tol=0, abs_tol=1e-12)
            and sidecar["seed"] == seed and sidecar["n_rows"] == keys.height
            and sidecar["n_queries"] == sidecar["query_population"] == count
            and sidecar["query_ids"] == population and sidecar["empty_queries"] == []
            and sidecar["labels_used_for_predictions"] is False
            and sidecar["training_split"] == "train-B" and sidecar["training_fold"] == 1
            and sidecar["encoder_training_fold"] == 0
            and sidecar["config"]["pairing_identity"] == pool["identity"]
            and sidecar["config"]["protocol"] == "A" and sidecar["config"]["split"] == "dev"
            and all(sidecar[key] == val for key, val in expected.items())
            and source[model["path"]] == model["sha256"]
            and source[str(Path(model["path"]).with_suffix(".json"))] == model["sidecar_sha256"]
            and source[str(prepared)] == evidence.hashes[str(prepared)],
            f"ladder/run/model lineage or full dev population differs for seed {seed}",
        )
        evidence.closure(source)
        before = evidence.identity(path)
        frame, frame_sha = reporting.read_run_bytes(path)
        evidence.bind(path, before, frame_sha, sidecar["sha256"])
        require(
            frame.schema == {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64},
            f"A run schema differs for seed {seed}",
        )
        branch._check_output(frame, keys, "A", 50)
        values[seed] = value
        records[seed] = {
            "system": system, "run_path": str(path), "run_sha256": sidecar["sha256"],
            "run_sidecar_sha256": evidence.hashes[str(path.with_suffix(".json"))],
            "unrounded_ndcg": value, "model": model,
        }
    chosen = branch.median_dev_seed(values)
    return {
        "format": MEDIAN_FORMAT, "status": "complete", "selection_identity": selection["identity"],
        "pool_identity": pool["identity"], "pairing": expected, "n_queries": count,
        "metric": "Protocol A full-list dev nDCG, linear_corrected",
        "rule": "exact median value, lowest seed at an exact tie",
        "selected_seed": chosen, "selected_model": models[chosen], "seeds": records,
        "ladder": {"path": str(evidence.path(args.ladder)), "sha256": args.ladder_sha256},
    }


def check_onnx(args, evidence, plan, snapshot, fit, training, dense_dir):
    from esci_search import query_onnx, serving
    from esci_search import retriever_evaluation as ev

    ann = evidence.metadata(args.ann, args.ann_sha256)
    pins = ann["source_hashes"]
    require(
        ann["format"] == "esci-learned-query-ann-v1" and ann["status"] == "complete"
        and ann["ready_for_unchanged_pairing"] is True and ann["fit"] == fit
        and ann["source_closure_identity"] == snapshot["identity"]
        and ann["query_ids"] == sorted(plan["ann"]["query_ids"])
        and ann["prepared_candidates_sha256"] == plan["training_preparation"]["data_sources"]["train_dev_sha256"]
        and ann["labels_decoded"] is False and ann["test_labels_read"] is False
        and ann["paired_hf_ef_search"] == ann["minimum_passing_ef_search"] == fit["dense_ef_search"]
        and ev.check_calibration(ann, fit["dense_index_id"], plan) == fit["dense_ef_search"]
        and ann["paired_hf_recall"] >= plan["ann"]["minimum_mean_recall"],
        "passing registered learned ONNX ANN proof with unchanged pairing required",
    )
    helper = ROOT / "results/completion/learned-query-ann.py"
    require(pins[str(helper)] == ANN_HELPER_SHA, "ANN receipt is from another helper")
    parity_path = evidence.path(args.parity)
    parity = evidence.metadata(parity_path, pins[str(parity_path)])
    require(parity["passed"] is True, "passing learned ONNX vector parity required")
    vectors = parity_path.with_name(parity_path.name + ".vectors.npz")
    require(pins[str(vectors)] == parity["vector_proof"]["sha256"], "parity vector proof differs")

    package = evidence.path(args.query_package)
    require(package.parent == training and package.name != "query-encoder", "selected ONNX export required")
    parent_path = training / "query-encoder/manifest.json"
    onnx_path = package / "manifest.json"
    parent = evidence.metadata(parent_path, pins[str(parent_path)])
    onnx = evidence.metadata(onnx_path, pins[str(onnx_path)])
    graph_path, source_path = dense_dir / "manifest.json", dense_dir / "encoder-source.json"
    graph = evidence.metadata(graph_path, pins[str(graph_path)])
    source = evidence.metadata(source_path, pins[str(source_path)])
    require(
        onnx["format"] == query_onnx.FORMAT
        and onnx["identity"] == ann["onnx_package_identity"] == parity["contract"]["onnx_package_identity"]
        and parent["identity"] == ann["reference_package_identity"] == source["query_package_identity"]
        and parent["identity"] == parity["contract"]["source_package_identity"]
        and onnx["source_identity"] == parent["source_identity"] == source["files_identity"]
        and graph["index_id"] == source["index_id"] == fit["dense_index_id"]
        and graph["key"]["encoder_contract"] == source["encoder_contract"] == onnx["encoder_contract"],
        "ANN/vector parity does not bind the selected graph and exact HF/ONNX packages",
    )
    for directory, metadata in ((parent_path.parent, parent), (package, onnx)):
        require(metadata["files"] and all(
            pins[str(evidence.path(directory / name))] == checksum
            for name, checksum in metadata["files"].items()
        ), "ANN receipt omits original or exported query package files")
    for key in ("index", "product_ids"):
        require(pins[str(evidence.path(dense_dir / graph[key]["file"]))] == graph[key]["sha256"],
                "ANN receipt omits selected graph files")
    require(pins[str(dense_dir / "ann-calibration.json")] == fit["calibration_sha256"],
            "ANN receipt omits the original HF calibration")
    serving._query_source(onnx, source)
    evidence.closure(pins)
    return package, ann


def selected_v1(args, evidence, lexical_meta):
    from esci_search import config, serving, text
    from esci_search import retrieval_lexical as lex

    operating = evidence.metadata(ROOT / "results/operating_point_selection.json", args.operating_sha256)
    cells = [cell for cell in operating["cells"] if cell["cell_id"] == operating["selected_cell_id"]]
    require(operating["status"] == "complete" and len(cells) == 1, "completed v1 operating selection required")
    cell = cells[0]
    bundle = config.bundles_dir() / cell["bundle_id"]
    manifest = evidence.metadata(bundle / "manifest.json", cell["source_hashes"]["bundle_manifest"])
    settings = manifest["settings"]
    require(
        manifest["bundle_id"] == bundle.name == serving.bundle_identity(manifest["assets"], settings)
        and cell["status"] == "measured" and cell["precision"] in ("fp32", "int8")
        and settings["rerank_k"] == cell["k"]
        and settings["scorer_quantized"] is (cell["precision"] == "int8"),
        "selected v1 serving bundle and scored operating point differ",
    )
    lexical = evidence.path(bundle / settings["lexical"])
    scorer = evidence.path(bundle / settings["scorer"])
    for path in (lexical, scorer):
        prefix = path.relative_to(bundle.resolve()).as_posix() + "/"
        assets = {key: val for key, val in manifest["assets"].items() if key.startswith(prefix)}
        require(assets and set(assets) == {
            member.relative_to(bundle.resolve()).as_posix()
            for member in path.rglob("*") if member.is_file()
        }, f"selected v1 bundle input closure differs: {path}")
        evidence.closure({str(bundle / key): val for key, val in assets.items()})
    lexical_manifest = evidence.metadata(lexical / "manifest.json")
    current = lex._fresh_catalog()
    require(
        lexical_manifest["index_id"] == lexical_meta["config"]["index_id"]
        and lexical_manifest["template"] == lexical_meta["config"]["template"] == "tbcb"
        and lexical_manifest["catalog_source_sha256"] == current["source_sha256"]
        and lexical_manifest["tokenizer_sha256"] == lex.tokenizer_fingerprint()
        and lexical_manifest["cleaning_sha256"] == current["cleaning_sha256"] == text.cleaning_fingerprint()
        and evidence.metadata(scorer / "manifest.json")["max_length"] == cell["length"],
        "selected v1 lexical/catalog or student cap does not match the frozen sources",
    )
    evidence.file(config.prepared_dir() / "us_products.parquet", current["source_sha256"])
    evidence.file(text.products_clean_path().with_suffix(".json"))
    return lexical, scorer, {**cell, "selection_kind": operating["selection_kind"]}


def fusion_receipt(
    args, evidence, plan, snapshot, selection, fit, training, dense_dir, selected, expected,
    hybrid_outputs,
):
    from esci_search import retriever_evaluation as ev
    from esci_search import runs
    from esci_search import train_b_ltr as branch

    median = evidence.metadata(args.median, args.median_sha256)
    evidence.closure(median["source_hashes"])
    seeds = median["seeds"]
    seed = branch.median_dev_seed({int(key): row["unrounded_ndcg"] for key, row in seeds.items()})
    model = median["selected_model"]
    model_path = evidence.path(model["path"])
    require(
        median["format"] == MEDIAN_FORMAT and median["status"] == "complete"
        and median["selection_identity"] == selection["identity"] and median["pairing"] == expected
        and set(seeds) == {"1", "2", "3"} and median["selected_seed"] == seed
        and median["n_queries"] == POPULATIONS["dev"] and model == seeds[str(seed)]["model"]
        and model_path == branch.model_path(branch.model_directory(median["pool_identity"]), seed=seed).resolve(),
        "complete immutable Train-B median receipt for the selected fit required",
    )
    ranker = evidence.metadata(model_path.with_suffix(".json"), model["sidecar_sha256"])
    evidence.file(model_path, model["sha256"])
    require(
        ranker["seed"] == seed and ranker["pairing_identity"] == median["pool_identity"]
        and ranker["model_sha256"] == model["sha256"]
        and all(ranker[key] == value for key, value in expected.items()),
        "chosen Train-B model is not bound to this dense/fusion/cluster lineage",
    )
    package, ann = check_onnx(args, evidence, plan, snapshot, fit, training, dense_dir)
    frozen = evidence.metadata(ROOT / "results/hybrid_full_dev.json", plan["fusion"]["v1_selection_sha256"])
    _, lexical_meta = run_record(evidence, runs, "B", "dev", "B-bm25")
    require(lexical_meta["sha256"] == frozen["source"]["lexical_sha256"], "frozen BM25 dev run differs")
    for split, population in POPULATIONS.items():
        _, sidecar = run_record(
            evidence, runs, "B", split, ev.system_names(fit)["hybrid"], outputs=hybrid_outputs[split]
        )
        recipe = sidecar["config"]
        paired = branch._pairing(sidecar)
        require(
            all(paired[key] == value for key, value in expected.items())
            and recipe["selected"] == selected and recipe["query_count"] == population
            and population == sidecar["n_queries"] + recipe["queries_without_rows"]
            and recipe["fusion_selection_sha256"] == plan["fusion"]["v1_selection_sha256"],
            f"selected learned hybrid {split} pairing/population differs",
        )
    lexical, scorer, cell = selected_v1(args, evidence, lexical_meta)
    return {
        "format": "esci-learned-v2-serving-fusion-v1", "done": True, "split": "dev",
        "gain_table": "linear_corrected", "selected": selected,
        "source": {"dense_index_id": fit["dense_index_id"], "clusters_sha256": expected["paired_clusters_sha256"]},
        "selection_identity": selection["identity"], "train_b_median_seed": seed,
        "bundle_inputs": {
            "lexical": str(lexical), "ltr": str(model_path), "dense": str(dense_dir.resolve()),
            "query_encoder": str(package), "scorer": str(scorer), "retrieve_k": selected["candidate_k"],
            "fuse_k": selected["fuse_k"], "rerank_k": cell["k"], "max_length": cell["length"],
            "precision": cell["precision"], "v1_bundle_id": cell["bundle_id"],
            "v1_selection_kind": cell["selection_kind"],
            "onnx_package_identity": ann["onnx_package_identity"],
        },
    }


def publish(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}-{uuid.uuid4().hex}.part")
    stream = part.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.link(part, path)
    finally:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    median = commands.add_parser("median")
    fusion = commands.add_parser("fusion")
    for command in (median, fusion):
        command.add_argument("--campaign", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    for name in ("--feature-cache", "--model-dir", "--ladder"):
        median.add_argument(name, type=Path, required=True)
    median.add_argument("--ladder-sha256", required=True)
    for name in ("--median", "--ann", "--parity", "--query-package"):
        fusion.add_argument(name, type=Path, required=True)
    for name in ("--median-sha256", "--ann-sha256", "--operating-sha256"):
        fusion.add_argument(name, required=True)
    args = parser.parse_args()

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "src"))
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", RAYON_NUM_THREADS="2")
    from esci_search import config, loadtest

    loadtest.thread_environment(2)
    cap = loadtest.cap_memory(3)
    affinity = loadtest.pin([6, 7])
    require(cap["enforced"] and affinity == [6, 7] and config.REPO_ROOT == ROOT,
            "native 3 GiB cap, CPUs 6–7 and original source root required")
    evidence = Evidence(config.data_root())
    out = evidence.path(args.out)
    require(out.suffix == ".json" and out.is_relative_to(ROOT / "results") and not out.exists(),
            "fresh JSON output under original results required")
    evidence.file(Path(__file__))
    plan, snapshot, selection, fit, training, dense_dir, core, hybrid_outputs = read_campaign(
        args.campaign, evidence
    )
    from esci_search import retriever_evaluation as ev

    frozen = ROOT / "results/hybrid_full_dev.json"
    evidence.file(frozen, plan["fusion"]["v1_selection_sha256"])
    selected = ev.frozen_fusion(plan, fit)
    cluster_sha = evidence.file(config.artifacts_dir() / "catalog/dup_clusters.parquet",
                                plan["fusion"]["clusters_sha256"])
    paired = pairing(fit, selected, cluster_sha)
    if args.command == "median":
        result = median_receipt(args, evidence, plan, selection, fit, paired, hybrid_outputs["train"])
    else:
        result = fusion_receipt(
            args, evidence, plan, snapshot, selection, fit, training, dense_dir, selected, paired,
            hybrid_outputs,
        )
    core["check_sources"](snapshot)
    evidence.recheck()
    result.update(source_hashes=evidence.hashes, source_closure_identity=snapshot["identity"],
                  resources={"cap": cap, "affinity": affinity, "numeric_threads": 2})
    publish(out, result)
    print(str(out))


if __name__ == "__main__":
    main()
