"""Serialized CPU follow-up for the exact nine registered learned retrievers.

Eight minutes is cooperative, not a hardwall guarantee for existing indivisible APIs.
No CUDA, training, held-out judgments, new fusion search or train-B fitting is permitted.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

POLICY = "results/retriever_prospective_selection.json"
POLICY_SHA = "ea3c235cae2793971fdb2203101017b61bea60c064e59d2d5ed5d13aa941b618"
POLICY_ID = "50db943a2dc2d00a1dc5df5a74e1be623f457e3300e61c7583e2dc0049f18fd8"
STAGES = ("index", "calibrate", "retrieve", "fuse", "report", "verify")
FINAL_STAGES = ("retrieve-train", "fuse-train", "retrieve-test", "fuse-test", "package")
CATALOG_ROWS = 1_215_854
_LOADED_SOURCE = Path(__file__).read_bytes()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def source_paths(root, policy):
    root = Path(root).resolve()
    return sorted(
        {*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py"), Path(policy).resolve()}
    )


def capture_sources(root, directory, policy, *, expected_policy_sha=POLICY_SHA):
    root, directory, policy = (
        Path(root).resolve(),
        Path(directory).resolve(),
        Path(policy).resolve(),
    )
    captured = {p.relative_to(root).as_posix(): p.read_bytes() for p in source_paths(root, policy)}
    if Path(__file__).resolve().is_relative_to(root):
        own = Path(__file__).resolve().relative_to(root).as_posix()
        if captured.get(own) != _LOADED_SOURCE:
            raise RuntimeError("CPU controller changed after import")
    policy_name = policy.relative_to(root).as_posix()
    if hashlib.sha256(captured[policy_name]).hexdigest() != expected_policy_sha:
        raise RuntimeError("CPU controller prospective policy bytes changed")
    for name, raw in captured.items():
        target = directory / "runtime-source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != raw:
            raise RuntimeError("archived CPU source differs; use a separate reviewed run directory")
        if not target.exists():
            target.write_bytes(raw)
    snapshot = {
        "root": str(root),
        "policy": str(policy),
        "files": {name: hashlib.sha256(raw).hexdigest() for name, raw in captured.items()},
    }
    snapshot["identity"] = digest(snapshot)
    check_sources(snapshot)
    path = directory / "source-closure.json"
    if path.exists() and read(path) != snapshot:
        raise RuntimeError("CPU campaign source closure differs from its saved invocation")
    write(path, snapshot)
    return snapshot


def check_sources(snapshot):
    root = Path(snapshot["root"])
    current = {
        p.relative_to(root).as_posix(): sha(p) for p in source_paths(root, snapshot["policy"])
    }
    if (
        current != snapshot["files"]
        or digest({k: v for k, v in snapshot.items() if k != "identity"}) != snapshot["identity"]
    ):
        raise RuntimeError("CPU campaign source closure changed")


def validate_worker_snapshot(snapshot):
    """Direct --worker invocation cannot substitute another archive root or policy."""
    from esci_search import config

    if Path(snapshot["root"]).resolve() != config.REPO_ROOT.resolve():
        raise RuntimeError("CPU worker archive belongs to another repository")
    if (
        snapshot["files"].get("scripts/run_retriever_cpu_block.py")
        != hashlib.sha256(_LOADED_SOURCE).hexdigest()
    ):
        raise RuntimeError("loaded CPU controller differs from archived source")
    if snapshot["files"].get(POLICY) != POLICY_SHA:
        raise RuntimeError("CPU worker policy differs from the approved exact bytes")


def cpu_environment(env=None):
    out = dict(os.environ if env is None else env)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        out[key] = "2"
    out.update(
        CUDA_VISIBLE_DEVICES="",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    return out


def resources(stage):
    if stage not in (*STAGES, *FINAL_STAGES, "select"):
        raise ValueError("only the fixed CPU retrieval/evaluation stages are allowed")
    heavy = stage in ("index", "calibrate")
    return {
        "memory_gib": 12 if heavy else 8,
        "free_gib": 14 if heavy else 10,
        "affinity": list(range(8)) if stage == "index" else [6, 7],
        "numeric_threads": 2,
        "offline_threads": 8 if stage == "index" else 2,
    }


def available_gib():
    if os.name != "nt":
        raise RuntimeError("this controller requires the verified native Windows resource limiter")

    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong)
            for n in (
                "total",
                "free",
                "page_total",
                "page_free",
                "virtual_total",
                "virtual_free",
                "extended",
            )
        ]

    info = Memory()
    info.length = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise ctypes.WinError()
    return info.free / 1024**3


def outcome(complete, *, elapsed, minutes):
    if elapsed > minutes * 60 + 30:
        return "needs_granularity"
    return "complete" if complete else "partial"


@dataclass(frozen=True)
class Task:
    stage: str
    arm: str = ""
    seed: int = 0
    training: str = ""

    @property
    def key(self):
        return f"{self.arm}-s{self.seed}:{self.stage}" if self.arm else self.stage


def next_task(plan, done, eligible, selected=None):
    for entry in plan["planned_fits"]:
        if (entry["arm"], entry["seed"]) not in eligible:
            continue
        for stage in STAGES:
            task = Task(stage, entry["arm"], entry["seed"], entry["model_directory"])
            if task.key not in done:
                return task
    if len(eligible) != 9:
        return None
    if "select" not in done:
        return Task("select")
    if selected is not None:
        for stage in FINAL_STAGES:
            task = Task(stage, selected["arm"], selected["seed"], selected["model_directory"])
            if task.key not in done:
                return task
    return None


def selection_from_checked(checked, *, plan_identity, code_sha256):
    """Same select_fits record validation/arithmetic, with separately verified report receipts."""
    from esci_search import retriever_evaluation as ev

    if len(checked) != 9:
        raise ValueError("all nine individually verified reports are required")
    entries, baseline, population_identity = [], None, None
    for item in checked:
        raw = item["raw"]
        if hashlib.sha256(raw).hexdigest() != item["verified_report_sha256"]:
            raise ValueError("report bytes differ from their recomputation receipt")
        record = json.loads(raw)
        if (
            record.get("format") != "esci-retriever-dev-report-v1"
            or record.get("split") != "dev"
            or record.get("fit") != item["expected_fit"]
            or record.get("artifacts") != item["expected_artifacts"]
            or record.get("plan_identity") != plan_identity
            or record.get("code_sha256") != code_sha256
            or record.get("identity")
            != digest({k: v for k, v in record.items() if k != "identity"})
            or record["dense"]["B"] != 10000
            or record["hybrid"]["B"] != 10000
        ):
            raise ValueError(
                "learned dev report has stale recipe/source/artifact/population evidence"
            )
        current_baseline = record["dense"]["baselines"]["zero-shot dense"]
        population = {
            key: record["dense"][key]
            for key in ("query_sha256", "qrels_sha256", "n_queries", "gain_table")
        }
        identity = digest({"baseline": current_baseline, "population": population})
        if population_identity is not None and identity != population_identity:
            raise ValueError("nine reports have different baseline populations")
        population_identity, baseline = identity, current_baseline
        entries.append(
            {
                **record["fit"],
                "plain": record["dense"]["plain"],
                "clustered": record["dense"]["clustered"],
                "report_identity": record["identity"],
                "report_sha256": item["verified_report_sha256"],
            }
        )
    selected = ev.select_quality(entries, plan_identity=plan_identity, baseline=baseline)
    selected["identity"] = digest(selected)
    return selected


def receipt_path(directory, task):
    return Path(directory) / "receipts" / (task.key.replace(":", "-") + ".json")


def save_receipt(directory, task, snapshot, inputs, outputs, context):
    record = {
        "format": "esci-retriever-cpu-stage-v1",
        "task": task.key,
        "stage": task.stage,
        "source_identity": snapshot["identity"],
        "status": "complete",
        "inputs": inputs,
        "outputs": outputs,
        "context": context,
    }
    record["identity"] = digest(record)
    path = receipt_path(directory, task)
    if path.exists() and read(path) != record:
        raise ValueError("refusing a different completed CPU stage receipt")
    write(path, record)
    return path


def _sha_once(path, cache):
    if cache is None:
        return sha(path)
    path = Path(path)
    before = path.stat()
    key = (
        str(path.resolve()),
        before.st_size,
        before.st_mtime_ns,
        before.st_ctime_ns,
        before.st_ino,
    )
    if key not in cache:
        value = sha(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
            after.st_ino,
        ):
            raise ValueError("artifact changed during checksum validation")
        cache[key] = value
    return cache[key]


def check_receipt(path, task, snapshot, *, allowed_roots, hashes=None, raw=None):
    record = json.loads(Path(path).read_bytes() if raw is None else raw)
    if (
        record.get("format") != "esci-retriever-cpu-stage-v1"
        or record.get("task") != task.key
        or record.get("stage") != task.stage
        or record.get("status") != "complete"
        or record.get("source_identity") != snapshot["identity"]
        or record.get("identity") != digest({k: v for k, v in record.items() if k != "identity"})
        or not record.get("inputs")
        or not record.get("outputs")
    ):
        raise ValueError("CPU receipt has stale source/task/identity evidence")
    for name, expected in {**record["inputs"], **record["outputs"]}.items():
        if (
            name in record["inputs"]
            and name in record["outputs"]
            and record["inputs"][name] != record["outputs"][name]
        ):
            raise ValueError("CPU receipt has conflicting input/output checksums")
        target = Path(name).resolve()
        if (
            "sealed" in target.parts
            or target.name == "us_test_qrels.parquet"
            or not any(target.is_relative_to(Path(root).resolve()) for root in allowed_roots)
        ):
            raise ValueError("unsafe/sealed artifact reference in CPU receipt")
        if not target.is_file() or _sha_once(target, hashes) != expected:
            raise ValueError("CPU receipt artifact checksum changed")
    return record


def eligible_entries(plan):
    """Cheap queue inspection only. A capped worker still performs full byte validation."""
    from esci_search import config

    eligible = set()
    for entry in plan["planned_fits"]:
        path = Path(entry["model_directory"]) / "training.json"
        if not path.exists():
            continue
        trained = read(path)
        if trained.get("status") == "partial":
            continue
        recipe, checkpoint = trained.get("recipe", {}), trained.get("checkpoint_identity", "")
        if (
            trained.get("status") != "complete"
            or recipe.get("profile_steps") is not None
            or trained.get("smoke") is True
            or recipe.get("smoke") is True
            or recipe.get("arm") != entry["arm"]
            or recipe.get("seed") != entry["seed"]
            or trained.get("fingerprint") != digest(recipe)
            or not isinstance(checkpoint, str)
            or re.fullmatch("[0-9a-f]{64}", checkpoint) is None
        ):
            raise ValueError("registered fit has incomplete/foreign/profile metadata")
        dense_dir = (
            config.artifacts_dir()
            / "dense"
            / f"trained-{entry['arm']}-s{entry['seed']}-{checkpoint[:16]}"
        )
        embeddings = dense_dir / "embeddings.json"
        if not embeddings.exists() or not read(embeddings).get("complete"):
            continue
        eligible.add((entry["arm"], entry["seed"]))
    return eligible


def _roots(snapshot):
    from esci_search import config

    return [snapshot["root"], config.data_root()]


def _all_tasks(plan):
    return [
        Task(stage, row["arm"], row["seed"], row["model_directory"])
        for row in plan["planned_fits"]
        for stage in (*STAGES, *FINAL_STAGES)
    ] + [Task("select")]


def data_input_paths(stage, config, dense_system):
    """Only the actual unsealed query and fixed numeric fusion inputs for this stage."""
    if stage != "calibrate" and not stage.startswith(("retrieve", "fuse")):
        return []
    split = stage.split("-", 1)[1] if "-" in stage else "dev"
    query = "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    paths = [config.prepared_dir() / query]
    if stage.startswith("fuse"):
        for system in ("B-bm25", dense_system):
            path = config.runs_dir() / "B" / split / (system + ".parquet")
            paths.extend((path, path.with_suffix(".json")))
        paths.extend(
            (
                config.results_dir() / "hybrid_full_dev.json",
                config.artifacts_dir() / "catalog/dup_clusters.parquet",
            )
        )
    return paths


def _report_context(task, plan, cache=None, api=None):
    """Derive current fit/artifact expectations without reading report-declared paths."""
    key = (task.arm, task.seed, str(Path(task.training).resolve()))
    if cache is not None and key in cache:
        return cache[key]
    if plan is None or not any(
        row["arm"] == task.arm
        and row["seed"] == task.seed
        and Path(row["model_directory"]).resolve() == Path(task.training).resolve()
        for row in plan["planned_fits"]
    ):
        raise ValueError("report context is outside the registered nine fits")
    # _calibrated_context reuses this package. Never let a readiness call create one.
    if not (Path(task.training) / "query-encoder/manifest.json").is_file():
        raise ValueError("report context requires its existing local encoder package")
    api = _api() if api is None else api
    dense_dir, fit = api.ev._calibrated_context(task.training, plan)
    if (
        fit.get("arm") != task.arm
        or fit.get("seed") != task.seed
        or fit.get("plan_identity") != plan["identity"]
        or Path(fit["training_directory"]).resolve() != Path(task.training).resolve()
    ):
        raise ValueError("report context differs from the registered fit")
    artifacts = api.ev._report_artifacts(task.training, dense_dir, api.ev.system_names(fit))
    value = (dense_dir, fit, artifacts)
    if cache is not None:
        cache[key] = value
    return value


def _required_receipt_paths(task, directory, plan=None, report_contexts=None):
    """Trusted paths, never a receipt's arbitrary claim about what it checked."""
    from esci_search import config

    if task.stage == "select":
        inputs = set()
        for entry in plan["planned_fits"]:
            verify = Task("verify", entry["arm"], entry["seed"], entry["model_directory"])
            required, reports = _required_receipt_paths(verify, directory, plan, report_contexts)
            inputs.update(required | reports | {str(receipt_path(directory, verify).resolve())})
        return inputs, {
            str((config.results_dir() / "retriever_finetuned_selection.json").resolve())
        }
    training = Path(task.training).resolve()
    metadata = read(training / "training.json")
    checkpoint = metadata.get("checkpoint_identity", "")
    if not isinstance(checkpoint, str) or re.fullmatch("[0-9a-f]{64}", checkpoint) is None:
        raise ValueError("receipt has no valid complete checkpoint namespace")
    dense_dir = (
        config.artifacts_dir() / "dense" / f"trained-{task.arm}-s{task.seed}-{checkpoint[:16]}"
    )
    package = training / "query-encoder"
    encoder, embedding = read(package / "manifest.json"), read(dense_dir / "embeddings.json")
    inputs = {
        training / "training.json",
        package / "manifest.json",
        dense_dir / "embeddings.json",
        dense_dir / embedding["product_ids"]["file"],
        *[dense_dir / part["file"] for part in embedding["shards"]],
        *[training / "model" / name for name in metadata["model_files"]],
        *[package / name for name in encoder["files"]],
    }
    dense_system = f"B-trained-dense-{task.arm}-s{task.seed}-{checkpoint[:16]}"
    inputs.update(data_input_paths(task.stage, config, dense_system))
    if task.stage == "index":
        manifest = read(dense_dir / "manifest.json")
        outputs = {
            dense_dir / "manifest.json",
            dense_dir / "encoder-source.json",
            dense_dir / manifest["index"]["file"],
            dense_dir / manifest["product_ids"]["file"],
        }
    elif task.stage == "calibrate":
        outputs = {dense_dir / "ann-calibration.json"}
    elif task.stage in ("report", "verify"):
        current_dir, _, artifacts = _report_context(task, plan, report_contexts)
        if current_dir.resolve() != dense_dir.resolve():
            raise ValueError("report context has another checkpoint namespace")
        inputs.update(Path(name) for name in artifacts)
        outputs = {dense_dir / "dev-report.json"}
    elif task.stage == "package":
        outputs = {package / "manifest.json", dense_dir / "encoder-source.json"}
    else:
        mode = "hybrid" if task.stage.startswith("fuse") else "dense"
        split = task.stage.split("-", 1)[1] if "-" in task.stage else "dev"
        name = f"B-trained-{mode}-{task.arm}-s{task.seed}-{checkpoint[:16]}"
        path = config.runs_dir() / "B" / split / (name + ".parquet")
        outputs = {path, path.with_suffix(".json")}
    return {str(p.resolve()) for p in inputs}, {str(p.resolve()) for p in outputs}


def done_keys(plan, snapshot, directory, selection=None):
    done = set()
    hashes = {}  # Deduplicate only this single artifact snapshot, never across a worker.
    report_contexts = {}
    for task in _all_tasks(plan):
        path = receipt_path(directory, task)
        if path.exists():
            record = check_receipt(
                path, task, snapshot, allowed_roots=[*_roots(snapshot), directory], hashes=hashes
            )
            inputs, outputs = _required_receipt_paths(task, directory, plan, report_contexts)
            if not inputs <= record["inputs"].keys() or not outputs <= record["outputs"].keys():
                raise ValueError("CPU receipt omits trusted required artifact paths")
            if task.stage == "select":
                expected, captured = _checked_selection(
                    plan, snapshot, directory, _api(), hashes=hashes, contexts=report_contexts
                )
                if any(record["inputs"].get(name) != value for name, value in captured.items()):
                    raise ValueError("selection receipt differs from checked report dependencies")
                selected_path = Path(next(iter(outputs)))
                raw = selected_path.read_bytes()
                if (
                    hashlib.sha256(raw).hexdigest() != record["outputs"][str(selected_path)]
                    or json.loads(raw) != expected
                    or record.get("context", {}).get("selection_identity") != expected["identity"]
                ):
                    raise ValueError(
                        "persisted selection differs from the fixed nine-report choice"
                    )
                if selection is not None:
                    selection.update(expected)
            done.add(task.key)
    return done


def selected_entry(plan, record):
    """Use the recomputed captured choice, never reread a mutable selection path."""
    if (
        record.get("identity") != digest({k: v for k, v in record.items() if k != "identity"})
        or record.get("plan_identity") != plan["identity"]
    ):
        raise ValueError("selected retriever has another policy/identity")
    return next(
        row
        for row in plan["planned_fits"]
        if row["arm"] == record["selected_arm"] and row["seed"] == record["selected_seed"]
    )


def _api():
    from types import SimpleNamespace

    from esci_search import (
        config,
        dense_query,
        retrieval_dense,
        retriever_evaluation,
        retriever_finetune,
        runs,
    )

    return SimpleNamespace(
        config=config,
        package=dense_query,
        dense=retrieval_dense,
        ev=retriever_evaluation,
        trained=retriever_finetune,
        runs=runs,
    )


def _files(paths):
    return {str(Path(path).resolve()): sha(path) for path in paths}


def _binding(task, plan, api):
    fit = api.ev.fit_context(task.training, plan=plan)
    if (
        fit["arm"] != task.arm
        or fit["seed"] != task.seed
        or fit["plan_identity"] != plan["identity"]
    ):
        raise ValueError("actual complete fit differs from requested registered arm/seed")
    training = Path(task.training)
    package = training / "query-encoder"
    metadata = api.package.validate_local_package(package)
    contract = api.trained.encoder_contract_from_package(package)
    directory = api.trained.trained_dense_directory(training)
    embeddings = api.dense._validate_embedding_manifest(directory, expected_encoder=contract)
    if embeddings["key"]["rows"] != CATALOG_ROWS:
        raise ValueError("learned embeddings do not cover the registered full catalog")
    source = read(directory / "encoder-source.json")
    if (
        source.get("files_identity") != contract["source_identity"]
        or source.get("encoder_contract") != contract
        or source.get("query_package_identity") != metadata["identity"]
    ):
        raise ValueError("learned embedding source/package identity changed")
    model, trained = api.trained.trained_checkpoint(training)
    paths = [
        training / "training.json",
        package / "manifest.json",
        directory / "embeddings.json",
        api.dense._check_file(directory, embeddings["product_ids"]),
        *[api.dense._check_file(directory, shard) for shard in embeddings["shards"]],
        *[package / name for name in metadata["files"]],
        *[model / name for name in trained["model_files"]],
    ]
    return directory, fit, _files(paths)


def _run_outputs(api, fit, stage):
    mode = "hybrid" if stage.startswith("fuse") else "dense"
    split = stage.split("-", 1)[1] if "-" in stage else "dev"
    system = api.ev.system_names(fit)[mode]
    path = api.runs.run_path("B", split, system)
    sidecar = path.with_suffix(".json")
    metadata_raw = sidecar.read_bytes()
    metadata = json.loads(metadata_raw)
    raw = path.read_bytes()
    if metadata.get("sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("published learned run differs from its sidecar checksum")
    return {
        str(path.resolve()): hashlib.sha256(raw).hexdigest(),
        str(sidecar.resolve()): hashlib.sha256(metadata_raw).hexdigest(),
    }


def _merge_files(files, more):
    if any(files[name] != value for name, value in more.items() if name in files):
        raise ValueError("checked selection dependencies have conflicting checksums")
    files.update(more)


def _checked_selection(plan, snapshot, directory, api, *, hashes=None, contexts=None):
    checked, files = [], {}
    for entry in plan["planned_fits"]:
        task = Task("verify", entry["arm"], entry["seed"], entry["model_directory"])
        proof_path = receipt_path(directory, task)
        proof_raw = proof_path.read_bytes()
        receipt = check_receipt(
            proof_path,
            task,
            snapshot,
            allowed_roots=[*_roots(snapshot), directory],
            hashes=hashes,
            raw=proof_raw,
        )
        inputs, outputs = _required_receipt_paths(task, directory, plan, contexts)
        if not inputs <= receipt["inputs"].keys() or not outputs <= receipt["outputs"].keys():
            raise ValueError("verification receipt omits trusted required report artifacts")
        dense_dir, fit, expected = _report_context(task, plan, contexts, api)
        path = dense_dir / "dev-report.json"
        raw = path.read_bytes()
        if any(receipt["inputs"].get(name) != value for name, value in expected.items()):
            raise ValueError("verified report dependencies differ from the current trusted fit")
        checked.append(
            {
                "raw": raw,
                "expected_fit": fit,
                "expected_artifacts": expected,
                "verified_report_sha256": receipt["outputs"].get(str(path.resolve())),
            }
        )
        _merge_files(files, receipt["inputs"])
        _merge_files(files, expected)
        _merge_files(
            files,
            {
                str(path.resolve()): hashlib.sha256(raw).hexdigest(),
                str(proof_path.resolve()): hashlib.sha256(proof_raw).hexdigest(),
            },
        )
    result = selection_from_checked(
        checked, plan_identity=plan["identity"], code_sha256=sha(api.ev.__file__)
    )
    return result, files


def _select(plan, snapshot, directory, api):
    result, files = _checked_selection(plan, snapshot, directory, api, contexts={})
    path = api.config.results_dir() / "retriever_finetuned_selection.json"
    if path.exists() and read(path) != result:
        raise ValueError("refusing to replace another learned selection")
    api.dense._json(path, result)
    return files, _files([path]), {"selection_identity": result["identity"]}


def worker(task, snapshot, directory, *, minutes=8):
    """One capped CPU stage; parent replay only hashes inputs and applies pure selection."""
    settings = resources(task.stage)
    os.environ.update(cpu_environment())
    from esci_search import loadtest

    cap = loadtest.cap_memory(settings["memory_gib"])
    affinity = loadtest.pin(settings["affinity"])
    if affinity != settings["affinity"] or not cap.get("enforced"):
        raise RuntimeError("native CPU resource cap/affinity was not enforced")
    started = time.monotonic()
    check_sources(snapshot)
    validate_worker_snapshot(snapshot)
    api = _api()
    plan = api.ev.load_prospective(snapshot["policy"])
    if plan["identity"] != POLICY_ID:
        raise ValueError("registered retriever policy identity changed")
    if available_gib() < settings["free_gib"]:
        return {
            "status": "waiting_memory",
            "task": task.key,
            "source_identity": snapshot["identity"],
            "resources": settings,
        }
    if task.stage == "select":
        inputs, outputs, context = _select(plan, snapshot, directory, api)
        complete = True
    else:
        if not any(
            Path(e["model_directory"]).resolve() == Path(task.training).resolve()
            and e["arm"] == task.arm
            and e["seed"] == task.seed
            for e in plan["planned_fits"]
        ):
            raise ValueError("worker directory is outside the fixed nine-fit matrix")
        dense_dir, context, inputs = _binding(task, plan, api)
        stage = task.stage
        if stage == "calibrate" or stage.startswith(("retrieve", "fuse")):
            inputs.update(
                _files(data_input_paths(stage, api.config, api.ev.system_names(context)["dense"]))
            )
        if stage != "index":
            manifest = read(dense_dir / "manifest.json")
            inputs.update(
                _files(
                    [
                        dense_dir / "manifest.json",
                        dense_dir / "encoder-source.json",
                        api.dense._check_file(dense_dir, manifest["index"]),
                        api.dense._check_file(dense_dir, manifest["product_ids"]),
                    ]
                )
            )
        if stage not in ("index", "calibrate"):
            _, calibrated = api.ev._calibrated_context(task.training, plan)
            context.update(calibrated)
            inputs.update(_files([dense_dir / "ann-calibration.json"]))
        if stage in ("report", "verify"):
            # Capture before computing. Never replace old expected hashes with values
            # observed only after evaluation; that would mask an input-read race.
            inputs.update(
                api.ev._report_artifacts(task.training, dense_dir, api.ev.system_names(context))
            )
        remaining = max(0, minutes - (time.monotonic() - started) / 60)
        if remaining == 0:
            return {
                "status": "partial",
                "task": task.key,
                "source_identity": snapshot["identity"],
                "resources": settings,
            }
        if stage == "index":
            complete = api.trained.index_trained(
                task.training, max_minutes=remaining, offline_threads=8, ef_search=500
            )
            manifest = read(dense_dir / "manifest.json") if complete else None
            outputs = (
                _files(
                    [
                        dense_dir / "manifest.json",
                        dense_dir / "encoder-source.json",
                        api.dense._check_file(dense_dir, manifest["index"]),
                        api.dense._check_file(dense_dir, manifest["product_ids"]),
                    ]
                )
                if complete
                else {}
            )
            if (
                complete
                and read(dense_dir / "encoder-source.json").get("index_id") != manifest["index_id"]
            ):
                raise ValueError("learned encoder source record lacks the actual built index ID")
        elif stage == "calibrate":
            api.ev.calibrate_fit(task.training)
            _, calibrated = api.ev._calibrated_context(task.training, plan)
            context.update(calibrated)
            complete, outputs = True, _files([dense_dir / "ann-calibration.json"])
        elif stage.startswith(("retrieve", "fuse")):
            split = stage.split("-", 1)[1] if "-" in stage else "dev"
            method = api.ev.fuse_fit if stage.startswith("fuse") else api.ev.retrieve_fit
            complete = method(task.training, (split,), max_minutes=remaining)
            outputs = _run_outputs(api, context, stage) if complete else {}
        elif stage in ("report", "verify"):
            api.ev.report_fit(task.training, B=10000, verify_existing=stage == "verify")
            complete, outputs = True, _files([dense_dir / "dev-report.json"])
        else:
            exported = api.trained.export_encoder(task.training)
            manifest, source = (
                read(dense_dir / "manifest.json"),
                read(dense_dir / "encoder-source.json"),
            )
            metadata = api.package.validate_local_package(exported["directory"])
            if (
                source.get("index_id") != manifest["index_id"]
                or source.get("encoder_contract") != exported["encoder_contract"]
                or source.get("query_package_identity") != metadata["identity"]
            ):
                raise ValueError(
                    "selected local query package/source record is not paired with its index"
                )
            complete, outputs = (
                True,
                _files(
                    [
                        dense_dir / "encoder-source.json",
                        Path(exported["directory"]) / "manifest.json",
                        *[Path(exported["directory"]) / name for name in metadata["files"]],
                    ]
                ),
            )
    if any(inputs[path] != outputs[path] for path in inputs.keys() & outputs.keys()):
        raise ValueError("CPU stage has conflicting input/output checksums")
    for label, proof in (("input", inputs), ("output", outputs)):
        for path, expected in proof.items():
            if sha(path) != expected:
                raise ValueError(f"CPU stage {label} bytes changed while running")
    check_sources(snapshot)
    elapsed = time.monotonic() - started
    status = outcome(complete, elapsed=elapsed, minutes=minutes)
    if status == "complete":
        save_receipt(directory, task, snapshot, inputs, outputs, context)
    return {
        "status": status,
        "task": task.key,
        "source_identity": snapshot["identity"],
        "elapsed_seconds": elapsed,
        "resources": settings,
        "native_memory_cap": cap,
        "actual_affinity": affinity,
        "memory": loadtest.memory_usage(),
    }


def launch_worker(task, snapshot, directory, minutes):
    result = Path(directory) / "worker-result.json"
    result.unlink(missing_ok=True)
    args = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        task.stage,
        "--training",
        task.training,
        "--arm",
        task.arm,
        "--seed",
        str(task.seed),
        "--directory",
        str(directory),
        "--child-minutes",
        str(minutes),
    ]
    log = Path(directory) / "logs" / (task.key.replace(":", "-") + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as output:
        output.write(f"\nSTART {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        process = subprocess.Popen(
            args,
            cwd=snapshot["root"],
            env=cpu_environment(),
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            code = process.wait()
        finally:
            # Never leave an unbudgeted publication running behind the controller.
            if process.poll() is None:
                process.wait()
    if code or not result.exists():
        raise RuntimeError(f"CPU worker refused/failed ({code}); inspect {log}")
    record = read(result)
    if record.get("task") != task.key or record.get("source_identity") != snapshot["identity"]:
        raise RuntimeError("CPU worker result belongs to another task")
    return record


def run_block(
    plan, snapshot, directory, *, child_minutes=8, max_children=1, wait_minutes=0, runner=None
):
    runner = launch_worker if runner is None else runner
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    blocked = directory / "needs-granularity.json"
    refusal = directory / "refusal.json"
    check_sources(snapshot)
    if refusal.exists():
        prior = read(refusal)
        if prior.get("status") != "refused" or prior.get("source_identity") != snapshot["identity"]:
            raise ValueError("CPU refusal diagnostic has another status/source identity")
        return prior
    if blocked.exists():
        prior = read(blocked)
        if (
            prior.get("status") != "needs_granularity"
            or prior.get("source_identity") != snapshot["identity"]
        ):
            raise ValueError("CPU overrun diagnostic has another status/source identity")
        return prior
    report = {
        "status": "partial",
        "source_identity": snapshot["identity"],
        "children": [],
        "scope": "registered learned retrieval CPU follow-up only",
    }
    wait_deadline = time.monotonic() + wait_minutes * 60
    for _ in range(max_children):
        check_sources(snapshot)
        eligible = eligible_entries(plan)
        selection = {}
        done = done_keys(plan, snapshot, directory, selection)
        selected = selected_entry(plan, selection) if "select" in done else None
        task = next_task(plan, done, eligible, selected)
        if task is None:
            report["status"] = (
                "complete"
                if len(eligible) == 9
                and "select" in done
                and selected is not None
                and all(
                    Task(s, selected["arm"], selected["seed"], selected["model_directory"]).key
                    in done
                    for s in FINAL_STAGES
                )
                else "waiting_inputs"
            )
            break
        limits = resources(task.stage)
        while available_gib() < limits["free_gib"]:
            check_sources(snapshot)
            if time.monotonic() >= wait_deadline:
                report["status"] = "waiting_memory"
                break
            time.sleep(min(5, max(0, wait_deadline - time.monotonic())))
        if report["status"] == "waiting_memory":
            break
        check_sources(snapshot)
        try:
            result = runner(task, snapshot, directory, child_minutes)
        except (RuntimeError, ValueError) as error:
            failed = {**report, "status": "refused", "task": task.key, "reason": str(error)}
            write(refusal, failed)
            write(directory / "progress.json", failed)
            raise
        report["children"].append(result)
        check_sources(snapshot)
        if result.get("status") == "needs_granularity":
            report["status"] = "needs_granularity"
            write(blocked, report)
            break
        if result.get("status") != "complete":
            report["status"] = result.get("status", "partial")
            break
        current_selection = {}
        current_done = done_keys(plan, snapshot, directory, current_selection)
        if task.key not in current_done:
            raise RuntimeError("worker claimed complete without an actual verified stage receipt")
        current_selected = (
            selected_entry(plan, current_selection) if "select" in current_done else None
        )
        if (
            len(eligible) == 9
            and current_selected is not None
            and next_task(plan, current_done, eligible, current_selected) is None
        ):
            report["status"] = "complete"
            break
    check_sources(snapshot)
    write(directory / "progress.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--child-minutes", type=float, default=8)
    parser.add_argument("--max-children", type=int, default=1)
    parser.add_argument("--wait-minutes", type=float, default=0)
    parser.add_argument("--worker", choices=(*STAGES, *FINAL_STAGES, "select"))
    parser.add_argument("--training", default="")
    parser.add_argument("--arm", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (
        not math.isfinite(args.child_minutes)
        or not 0 < args.child_minutes <= 8
        or not math.isfinite(args.wait_minutes)
        or not 0 <= args.wait_minutes <= 360
        or not 1 <= args.max_children <= 64
    ):
        raise ValueError("positive child<=8min, nonnegative wait, positive child count required")
    os.environ.update(cpu_environment())
    from filelock import FileLock

    from esci_search import config, loadtest

    directory = args.directory.resolve()
    if loadtest.pin([6, 7]) != [6, 7]:
        raise RuntimeError("CPU controller parent affinity readback failed")
    if any(
        directory.is_relative_to(path.resolve())
        for path in (
            config.REPO_ROOT / "src",
            config.REPO_ROOT / "scripts",
            config.sealed_dir(),
            config.models_dir(),
        )
    ):
        raise ValueError("campaign artifacts must stay outside source/model/sealed directories")
    if args.worker:
        snapshot = read(directory / "source-closure.json")
        result = worker(
            Task(args.worker, args.arm, args.seed, args.training),
            snapshot,
            directory,
            minutes=args.child_minutes,
        )
        write(directory / "worker-result.json", result)
        return 0
    snapshot = capture_sources(config.REPO_ROOT, directory, config.REPO_ROOT / POLICY)
    plan = read(snapshot["policy"])
    if plan.get("identity") != POLICY_ID or len(plan.get("planned_fits", [])) != 9:
        raise ValueError("fixed nine-fit prospective procedure is required")
    lock = config.artifacts_dir() / "retriever-cpu-campaign.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock), timeout=0):
        report = run_block(
            plan,
            snapshot,
            directory,
            child_minutes=args.child_minutes,
            max_children=args.max_children,
            wait_minutes=args.wait_minutes,
        )
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
