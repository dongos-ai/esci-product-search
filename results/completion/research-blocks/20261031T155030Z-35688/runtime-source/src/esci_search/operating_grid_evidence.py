"""Checked dev-only artifacts behind the fixed operating-grid selection. Agent-written.

The explicit score_a entry delegates CPU inference to the frozen A producer. Readers and
aggregation perform no inference: existing evaluator/stats/quantization functions supply all
quality calculations from checked full-run and exact whole-prefix numeric observations.
"""

from __future__ import annotations

import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import evaluator, runs, stats, student, teacher, text
from esci_search import operating_grid as grid


def _unsealed_source(path):
    path = Path(path).resolve()
    if path.name.lower() == "us_test_qrels.parquet" or path.is_relative_to(
        grid.config.sealed_dir().resolve()
    ):
        raise ValueError("checkpoint/grid evidence must never reference sealed labels")
    return path


def development(snapshot):
    path = grid.config.prepared_dir() / "us_train_dev.parquet"
    frame = pl.read_parquet(io.BytesIO(snapshot.capture(path))).filter(pl.col("role") == "dev")
    frame = frame.select(
        "query_id", "product_id", "query", "query_norm", "source", "esci_label"
    ).sort("query_id", "product_id")
    if (
        not frame.height
        or frame.null_count().sum_horizontal().item()
        or frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item()
    ):
        raise ValueError("development candidates/labels must be nonempty, unique and nonnull")
    queries = frame.select("query_id", "query", "query_norm").unique().sort("query_id")
    if queries["query_id"].n_unique() != queries.height:
        raise ValueError("development query text/normalization is ambiguous")
    return {
        "frame": frame,
        "qrels": frame.select("query_id", "product_id", "esci_label"),
        "queries": queries,
    }


def numeric_cache(directory, identity, n_rows, snapshot):
    """Frozen cached_scores format: exactly one complete query, no pickle, same hash/parse bytes."""
    directory = Path(directory)
    meta = grid.read_json(snapshot.capture(directory / "cache.json"))
    if any(
        meta.get(k) != v
        for k, v in {"identity": identity, "n_rows": n_rows, "shard_size": n_rows}.items()
    ):
        raise ValueError("paired cache contract/selected-K batch differs")
    if set(meta.get("shards", {})) != {"00000000.npy"} or {p.name for p in directory.iterdir()} != {
        "cache.json",
        "00000000.npy",
    }:
        raise ValueError("paired cache has missing or unexpected files/shards")
    raw = snapshot.capture(directory / "00000000.npy", meta["shards"]["00000000.npy"])
    values = np.load(io.BytesIO(raw), allow_pickle=False)
    if values.dtype != np.float64 or values.shape != (n_rows,) or not np.isfinite(values).all():
        raise ValueError("paired cache needs one finite float64 value per selected-K row")
    return values


def upstream_identity(manifest, *, delete_ltr=False):
    settings = dict(manifest["settings"])
    scorer = settings.pop("scorer", None)
    settings.pop("scorer_quantized", None)
    settings.pop("rerank_k", None)
    ltr = settings.pop("ltr", None) if delete_ltr else None
    sidecar = Path(ltr).with_suffix(".json").as_posix() if ltr in manifest["assets"] else None
    assets = {
        name: checksum
        for name, checksum in manifest["assets"].items()
        if not (scorer and name.startswith(scorer.rstrip("/") + "/"))
        and not (ltr and (name == ltr or name == sidecar or name.startswith(ltr.rstrip("/") + "/")))
    }
    return grid.digest({"settings": settings, "assets": assets})


def a_screens(run, fp32, teacher_run, l4, qrels, queries, margins, *, B=10000):
    metrics = [
        evaluator.evaluate_frame(frame, qrels).sort("query_id")
        for frame in (run, fp32, teacher_run, l4)
    ]
    ids = queries["query_id"].to_list()
    if any(frame["query_id"].to_list() != ids for frame in metrics):
        raise ValueError("A quality must cover the exact full development query population")
    own, base, teacher_values, l4_values = [frame["ndcg"].to_numpy() for frame in metrics]
    clusters = queries["query_norm"].to_list()
    return {
        "ndcg": float(own.mean()),
        "teacher_distill": asdict(
            stats.noninferiority(
                own, teacher_values, margins["delta_distill"], clusters, B=B, seed=0
            )
        ),
        "teacher_total": asdict(
            stats.noninferiority(own, teacher_values, margins["delta_total"], clusters, B=B, seed=0)
        ),
        "l4_total": asdict(
            stats.noninferiority(own, l4_values, margins["delta_total"], clusters, B=B, seed=0)
        ),
        "a_tost": asdict(stats.tost(own, base, margins["delta_int8"], clusters, B=B, seed=0)),
    }


def check_a_contract(meta, *, k, quantized, training, fingerprint, model_sha, identity):
    expected = {
        "training": training,
        "score_identity": identity,
        "batch_size": k,
        "batching": "one query at a time, product_id order",
        "threads": 2,
        "quantized": quantized,
    }
    if any(meta.get("config", {}).get(key) != value for key, value in expected.items()) or meta.get(
        "model_ids"
    ) != {"training_fingerprint": fingerprint, "checkpoint_sha256": model_sha}:
        raise ValueError("A score provenance/batch differs from the exact selected-K export recipe")


def scored_head(scored, precision):
    return (
        scored.select("query_id", "product_id", pl.col("score_" + precision).alias("score"))
        .sort(["query_id", "score", "product_id"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("query_id").cast(pl.Int32).alias("rank"))
    )


def check_scored_head(run, scored, precision):
    expected = scored_head(scored, precision)
    if not run.sort("query_id", "rank").equals(expected):
        raise ValueError(
            "actual B full head coverage/order/scores differ from exact selected-K paired cache"
        )


def checked_run(record, protocol, snapshot):
    for key in ("sha256", "sidecar_sha256"):
        if record.get(key) is None:
            raise FileNotFoundError("run evidence hash is not frozen yet")
        if (
            not isinstance(record[key], str)
            or len(record[key]) != 64
            or any(c not in "0123456789abcdef" for c in record[key])
        ):
            raise ValueError("run evidence has an invalid required checksum")
    system = record["system"]
    if not isinstance(system, str) or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in system
    ):
        raise ValueError("unsafe run system name")
    path = runs.run_path(protocol, "dev", system)
    raw = snapshot.capture(path, record["sha256"])
    meta = grid.read_json(snapshot.capture(path.with_suffix(".json"), record["sidecar_sha256"]))
    frame = pl.read_parquet(io.BytesIO(raw))
    if (
        any(
            meta.get(k) != v
            for k, v in {
                "system": system,
                "protocol": protocol,
                "split": "dev",
                "sha256": grid.sha(raw),
                "n_rows": frame.height,
                "n_queries": frame["query_id"].n_unique(),
            }.items()
        )
        or frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item()
        or frame.null_count().sum_horizontal().item()
        or not frame["score"].is_finite().all()
    ):
        raise ValueError("run checksum/sidecar/coverage/schema differs from captured observations")
    schema = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    if protocol == "B":
        schema["rank"] = pl.Int32
    if frame.schema != pl.Schema(schema):
        raise ValueError("run has noncanonical schema")
    return frame, meta


def checked_export(bundle, manifest, cell, summary, snapshot):
    directory = Path(bundle) / manifest["settings"]["scorer"]
    captured = grid.read_json(snapshot.capture(directory / "manifest.json"))
    if student.validate_export(directory) != captured:
        raise ValueError("CE export changed while reading")
    for name, checksum in captured["files"].items():
        snapshot.pin(directory / name, checksum)
    check_export_recipe(captured, cell["length"], summary)
    provenance = captured.get("provenance", {})
    if (
        captured.get("max_length") != cell["length"]
        or captured.get("training_max_length") != 64
        or captured.get("template") != summary["recipe"]["template"]
        or captured.get("score_kind") != "raw_scalar"
        or provenance.get("training_fingerprint") != summary["fingerprint"]
        or provenance.get("source_identity") != summary["source_final"]
        or provenance.get("seed") != summary["seed"]
        or provenance.get("kind")
        != (
            "trained_distilled_student"
            if summary["variant"] == "distilled"
            else "trained_label_twin"
        )
        or captured.get("contract", {}).get("code_sha256")
        != student._sha256(Path(student.__file__))
    ):
        raise ValueError("export does not bind selected original trained64 weights/template/length")
    if (
        manifest["settings"].get("rerank_k") != cell["k"]
        or manifest["settings"].get("scorer_quantized") is not (cell["precision"] == "int8")
        or bool(manifest["settings"].get("ltr")) != (cell["upstream"] == "ltr")
    ):
        raise ValueError("bundle operating settings differ from its fixed cell")
    return captured


def check_export_recipe(export, length, summary=None):
    provenance = export.get("provenance", {})
    kind = (
        ("trained_distilled_student" if summary["variant"] == "distilled" else "trained_label_twin")
        if summary
        else provenance.get("kind")
    )
    source = summary["source_final"] if summary else provenance.get("source_identity", {})
    expected = {
        "source": source.get("sha256"),
        "provenance_kind": kind,
        "opset": student.OPSET,
        "max_length": length,
        "reduce_range": False,
        "code_sha256": student._sha256(Path(student.__file__)),
    }
    if (
        not expected["source"]
        or export.get("contract") != expected
        or export.get("export_identity") != student._digest(expected)
        or export.get("export_identity") != student._digest(export.get("contract", {}))
        or export.get("opset") != student.OPSET
        or export.get("max_length") != length
        or type(export.get("max_length")) is not int
        or type(export.get("opset")) is not int
        or export.get("contract", {}).get("reduce_range") is not False
    ):
        raise ValueError(
            "export identity/contract/source/cap is not the coherent fixed original recipe"
        )


def export_score_tag(raw_export_manifest):
    if not isinstance(raw_export_manifest, bytes):
        raise TypeError("exact export manifest bytes required")
    return "operating-grid-x" + grid.sha(raw_export_manifest)[:20]


def _a_export_bytes(cell, export, snapshot):
    bundle = grid.read_json(
        snapshot.capture(Path(cell["bundle"]) / "manifest.json", cell["bundle_manifest_sha256"])
    )
    path = Path(cell["bundle"]) / bundle["settings"]["scorer"] / "manifest.json"
    raw = snapshot.capture(path, cell.get("export_manifest_sha256"))
    if grid.read_json(raw) != export:
        raise ValueError("A export metadata differs from actual served manifest")
    if cell.get("export_manifest_sha256") != grid.sha(raw):
        raise ValueError("A inference condition requires the full raw export-manifest SHA")
    return raw


def _a_name(cell, export, summary, raw):
    return student.score_system_name(
        summary["variant"],
        summary["seed"],
        experiment=summary["experiment"],
        quantized=cell["precision"] == "int8",
        export_metadata=export,
        batch_size=cell["k"],
        score_tag=export_score_tag(raw),
    )


def _checked_a_run(record, cell, export, summary, context, snapshot):
    raw = _a_export_bytes(cell, export, snapshot)
    check_export_recipe(export, cell["length"], summary)
    if record["system"] != _a_name(cell, export, summary, raw):
        raise ValueError("A system length/K/precision/checkpoint/export namespace differs")
    frame, meta = checked_run(record, "A", snapshot)
    template = summary["recipe"]["template"]
    catalog = text.products_clean_path()
    catalog_sha = student._sha256(catalog)
    snapshot.pin(catalog, catalog_sha)
    catalog_meta = grid.read_json(snapshot.capture(catalog.with_suffix(".json")))
    snapshot.pin(grid.config.prepared_dir() / "us_products.parquet", catalog_meta["source_sha256"])
    if not text.catalog_cache_status()["fresh"]:
        raise ValueError("cleaned catalog is stale")
    pairs = context["frame"].select("query_id", "product_id", "query", "query_norm")
    products = (
        pl.scan_parquet(catalog)
        .filter(pl.col("product_id").is_in(pairs["product_id"].unique().implode()))
        .select("product_id", text.doc_text_expr(template).alias("doc"))
        .collect(engine="streaming")
    )
    pairs = pairs.join(products, on="product_id", how="left", validate="m:1").sort(
        "query_id", "product_id"
    )
    if pairs["doc"].null_count():
        raise ValueError("A candidate catalog text missing")
    model_sha = export["files"]["model." + cell["precision"] + ".onnx"]
    identity = student._digest(
        {
            "model": model_sha,
            "training": summary["fingerprint"],
            "texts": teacher.texts_sha256(pairs["query"], pairs["doc"]),
            "pairs": teacher.pairs_sha256(pairs),
            "quantized": cell["precision"] == "int8",
            "batch_size": cell["k"],
            "threads": 2,
            "code_sha256": student._sha256(Path(student.__file__)),
        }
    )
    check_a_contract(
        meta,
        k=cell["k"],
        quantized=cell["precision"] == "int8",
        training=summary["recipe"],
        fingerprint=summary["fingerprint"],
        model_sha=model_sha,
        identity=identity,
    )
    if not frame.select("query_id", "product_id").equals(pairs.select("query_id", "product_id")):
        raise ValueError("A run lacks the exact full candidate keys/order")
    arrays = []
    base = grid.config.artifacts_dir() / "student/scores" / f"{record['system']}-dev"
    for i, group in enumerate(pairs.partition_by("query_id", maintain_order=True)):
        arrays.append(numeric_cache(base / f"q{i:06d}", identity, group.height, snapshot))
    if not np.array_equal(frame["score"].to_numpy(), np.concatenate(arrays)):
        raise ValueError("A run differs from the exact checked whole-query inference caches")
    return frame


def _a_proof_contract(cell, export, summary, snapshot):
    raw = _a_export_bytes(cell, export, snapshot)
    runtime = grid.runtime_identity()
    runtime.pop("observed_cpu_affinity", None)
    for name, checksum in runtime.get("all_source_sha256", {}).items():
        snapshot.pin(grid.config.REPO_ROOT / name, checksum)
    producer = student._sha256(Path(__file__))
    snapshot.pin(Path(__file__), producer)
    prepared = grid.config.prepared_dir() / "us_train_dev.parquet"
    catalog = text.products_clean_path()
    if prepared.resolve() not in snapshot.files:
        snapshot.capture(prepared)
    snapshot.pin(catalog, student._sha256(catalog))
    snapshot.capture(catalog.with_suffix(".json"))
    return {
        "split": "dev",
        "k": cell["k"],
        "length": cell["length"],
        "threads": 2,
        "variant": summary["variant"],
        "seed": summary["seed"],
        "experiment": summary["experiment"],
        "training_fingerprint": summary["fingerprint"],
        "checkpoint_sha256": summary["source_final"]["sha256"],
        "export_manifest_sha256": grid.sha(raw),
        "score_tag": export_score_tag(raw),
        "prepared_sha256": snapshot.files[prepared.resolve()],
        "catalog_sha256": snapshot.files[catalog.resolve()],
        "runtime_identity": runtime,
        "producer_sha256": producer,
    }


def _a_proof_path(contract):
    return (
        grid.config.artifacts_dir()
        / "student/operating-a"
        / grid.digest(contract)[:20]
        / "proof.json"
    )


def checked_a(record, cell, export, summary, context, snapshot):
    raw = _a_export_bytes(cell, export, snapshot)
    if record.get("export_manifest_sha256") != grid.sha(raw):
        raise ValueError("A receipt omits or changes the full raw export-manifest identity")
    if record["system"] != _a_name(cell, export, summary, raw):
        raise ValueError("A system length/K/precision/selected checkpoint/export namespace differs")
    contract = _a_proof_contract(cell, export, summary, snapshot)
    expected_path = _a_proof_path(contract)
    if not record.get("proof") or not record.get("proof_sha256"):
        raise FileNotFoundError("full export-bound A execution proof is absent")
    if Path(record["proof"]).resolve() != expected_path.resolve():
        raise ValueError("A proof belongs to another full export/input/runtime namespace")
    proof = grid.read_json(snapshot.capture(expected_path, record["proof_sha256"]))
    if (
        proof.get("format") != "esci-operating-a-score-proof-v1"
        or proof.get("status") != "complete"
        or proof.get("contract") != contract
        or proof.get("identity") != grid.digest(contract)
        or proof.get("runs", {}).get(cell["precision"])
        != {k: record[k] for k in ("system", "sha256", "sidecar_sha256")}
    ):
        raise ValueError("A execution receipt is incomplete or has another actual input contract")
    required = _required_a_sources(expected_path, proof, export, summary, context)
    protected = proof.get("source_hashes", {})
    if not isinstance(protected, dict) or any(
        protected.get(str(name)) != checksum for name, checksum in required.files.items()
    ):
        raise ValueError("A proof omits or changes its mandatory protected source closure")
    for name, checksum in protected.items():
        snapshot.pin(_unsealed_source(name), checksum)
    for name, checksum in required.files.items():
        snapshot.pin(name, checksum)
    return _checked_a_run(record, cell, export, summary, context, snapshot)


def _required_a_sources(path, proof, export, summary, context):
    """Reconstruct mandatory producer inputs; a receipt cannot choose its own guard set."""
    required = grid.Snapshot()
    directory = path.parent
    copied = directory / "grid-inputs.json"
    checksum = proof.get("initial_grid_inputs_sha256")
    if not isinstance(checksum, str) or len(checksum) != 64:
        raise ValueError("A proof lacks its exact initial grid-inputs byte identity")
    required.capture(copied, checksum)
    manifest = load_manifest(copied, required)
    selected = selected_training(manifest["checkpoint"], required, manifest["checkpoint_selection"])
    if selected != summary:
        raise ValueError("A private initial inputs selected another training checkpoint")
    origins = [c for c in manifest["cells"] if c["cell_id"] == proof.get("origin_cell_id")]
    if len(origins) != 1:
        raise ValueError("A proof lacks its actual producer origin cell")
    origin = origins[0]
    bundle = grid._checked_bundle(origin["bundle"], required)
    if checked_export(origin["bundle"], bundle, origin, summary, required) != export:
        raise ValueError("A producer origin export differs from the actual inference condition")
    if _a_proof_contract(origin, export, summary, required) != proof["contract"]:
        raise ValueError("A producer origin input/runtime contract changed")
    grid.load_policy(required)
    private = directory / "export"
    raw = required.capture(private / "manifest.json", proof["contract"]["export_manifest_sha256"])
    if grid.read_json(raw) != export:
        raise ValueError("A private export manifest differs from the actual served export")
    # Always pin each asset ourselves, before validation, regardless of receipt entries.
    for name, asset_sha in export["files"].items():
        required.pin(grid.serving._safe_asset(private, name), asset_sha)
    if student.validate_export(private) != export:
        raise ValueError("A private export bytes/tokenizer assets differ from actual served export")
    required.capture(directory / "protocol-a.json")
    for precision in ("fp32", "int8"):
        _checked_a_run(
            proof["runs"][precision],
            {**origin, "precision": precision},
            export,
            summary,
            context,
            required,
        )
    required.check()
    return required


def _a_unchanged(snapshot, contract):
    snapshot.check()
    current = grid.runtime_identity()
    current.pop("observed_cpu_affinity", None)
    if current != contract["runtime_identity"]:
        raise ValueError("A scoring source/runtime changed")


def _a_result(path, proof):
    checksum = student._sha256(path)
    return {
        "status": proof["status"],
        "proof": str(path),
        "proof_sha256": checksum,
        "score_tag": proof["contract"]["score_tag"],
        "export_manifest_sha256": proof["contract"]["export_manifest_sha256"],
        "runs": {
            p: {
                **r,
                "proof": str(path),
                "proof_sha256": checksum,
                "export_manifest_sha256": proof["contract"]["export_manifest_sha256"],
            }
            for p, r in proof.get("runs", {}).items()
        },
    }


def score_a(manifest_path, cell_id, *, max_minutes=8, resource_scope=None):
    """Thin CPU delegate to frozen A gate, with export-bound cache ownership and receipts."""
    from filelock import FileLock

    from esci_search import jobs, serving_trace_prefix

    if not grid.numeric(max_minutes) or not 0 < max_minutes <= 8:
        raise ValueError("positive A scoring budget at most8 minutes required")
    budget = jobs.Budget(max_minutes)
    snapshot = grid.Snapshot()
    manifest = load_manifest(manifest_path, snapshot)
    summary = selected_training(manifest["checkpoint"], snapshot, manifest["checkpoint_selection"])
    matches = [c for c in manifest["cells"] if c["cell_id"] == cell_id]
    if len(matches) != 1:
        raise ValueError("unknown fixed A inference condition")
    cell = matches[0]
    bundle = grid._checked_bundle(cell["bundle"], snapshot)
    export = checked_export(cell["bundle"], bundle, cell, summary, snapshot)
    contract = _a_proof_contract(cell, export, summary, snapshot)
    path = _a_proof_path(contract)
    directory = path.parent
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock", timeout=0):
        proof = grid.read_json(path.read_bytes()) if path.exists() else None
        names = {
            p: _a_name(
                {**cell, "precision": p}, export, summary, _a_export_bytes(cell, export, snapshot)
            )
            for p in ("fp32", "int8")
        }
        if proof is not None and (
            proof.get("format") != "esci-operating-a-score-proof-v1"
            or proof.get("contract") != contract
            or proof.get("identity") != grid.digest(contract)
        ):
            raise ValueError(
                "A full-contract namespace collided or has stale source/runtime identity"
            )
        if cell["a"]["system"] != names[cell["precision"]]:
            raise ValueError("requested A system does not use exact cap/K/precision/export tag")
        if (
            proof is not None
            and cell["a"].get("proof_sha256") is not None
            and cell["a"]["proof_sha256"] != student._sha256(path)
        ):
            raise ValueError("frozen A execution proof checksum changed")
        if proof is None:
            if directory.exists() and any(directory.iterdir()):
                raise ValueError("untracked A namespace files; refuse adoption")
            for name in names.values():
                run = runs.run_path("A", "dev", name)
                cache = grid.config.artifacts_dir() / "student/scores" / f"{name}-dev"
                if run.exists() or run.with_suffix(".json").exists() or cache.exists():
                    raise ValueError(
                        "pre-existing untracked A run/cache; refuse stale score adoption"
                    )
            directory.mkdir(parents=True, exist_ok=True)
            source_copy = directory / "grid-inputs.json"
            source_copy.write_bytes(snapshot.capture(manifest_path))
            proof = {
                "format": "esci-operating-a-score-proof-v1",
                "status": "partial",
                "identity": grid.digest(contract),
                "contract": contract,
                "origin_cell_id": cell_id,
                "initial_grid_inputs_sha256": snapshot.files[Path(manifest_path).resolve()],
            }
            grid.write(path, proof)
        source_copy = directory / "grid-inputs.json"
        snapshot.capture(source_copy, proof.get("initial_grid_inputs_sha256"))
        if not proof.get("initial_grid_inputs_sha256") or not proof.get("origin_cell_id"):
            raise ValueError("A owner lacks initial grid-input bytes/producer origin")
        # The staging manifest gains output checksums later. Preserve its exact initial bytes
        # privately; guard the live staging file only during this invocation, not forever.
        mutable = Path(manifest_path).resolve()
        private_pins = {}
        private = serving_trace_prefix._gate_export(
            Path(cell["bundle"]) / bundle["settings"]["scorer"],
            directory,
            _a_export_bytes(cell, export, snapshot),
            private_pins,
        )
        for name, checksum in private_pins.items():
            snapshot.pin(name, checksum)
        if proof["status"] == "complete":
            context = development(snapshot)
            for p in ("fp32", "int8"):
                record = {
                    **proof["runs"][p],
                    "proof": str(path),
                    "proof_sha256": student._sha256(path),
                    "export_manifest_sha256": contract["export_manifest_sha256"],
                }
                checked_a(record, {**cell, "precision": p}, export, summary, context, snapshot)
            snapshot.check()
            return _a_result(path, proof)
        if proof["status"] != "partial":
            raise ValueError("unexpected A execution status")
        if budget.expired():
            _a_unchanged(snapshot, contract)
            return _a_result(path, proof)
        policy, _ = grid.load_policy(snapshot)
        done = student.protocol_a_quantization_gate(
            summary["variant"],
            summary["seed"],
            private,
            directory / "protocol-a.json",
            experiment=summary["experiment"],
            margin=policy["margins"]["protocol_A"]["delta_int8"],
            B=10000,
            batch_size=cell["k"],
            score_tag=contract["score_tag"],
            max_minutes=budget.remaining_s() / 60,
        )
        _a_unchanged(snapshot, contract)
        if not done:
            return _a_result(path, proof)
        context = development(snapshot)
        records = {}
        for p, name in names.items():
            run = runs.run_path("A", "dev", name)
            record = {
                "system": name,
                "sha256": student._sha256(run),
                "sidecar_sha256": student._sha256(run.with_suffix(".json")),
            }
            _checked_a_run(record, {**cell, "precision": p}, export, summary, context, snapshot)
            records[p] = record
        snapshot.capture(directory / "protocol-a.json")
        snapshot.check()
        proof = {
            **proof,
            "status": "complete",
            "runs": records,
            "source_hashes": {
                str(name): checksum
                for name, checksum in sorted(snapshot.files.items())
                if name != mutable
            },
            "inference": "frozen student.protocol_a_quantization_gate; CPU ONNX; exact whole-query chunk K; synthetic export parity is not a quality pass",
        }
        from esci_search.loadtest import memory_usage

        proof["execution_resources"] = resource_scope or {
            "scope": "caller-controlled API process",
            "threads": 2,
        }
        proof["process_memory"] = memory_usage()
        grid.write(path, proof)
        return _a_result(path, proof)


def checked_b(record, cell, bundle_manifest, context, snapshot):
    from esci_search import serving_runs

    frame, meta = checked_run(record, "B", snapshot)
    c = meta.get("config", {})
    identity = serving_runs._digest(c)
    expected_ids = context["queries"]["query_id"].to_list()
    prepared = grid.config.prepared_dir() / "us_train_dev.parquet"
    if (
        meta.get("format") != "esci-exact-serving-run-v1"
        or meta.get("complete") is not True
        or meta.get("identity") != identity
        or meta.get("scope") != "full-dev"
        or meta.get("query_population") != len(expected_ids)
        or meta.get("query_ids") != expected_ids
        or c.get("bundle_id") != cell["bundle_id"]
        or c.get("scope") != "full-dev"
        or c.get("query_ids") != expected_ids
        or c.get("max_queries") is not None
        or c.get("prepared_candidates_sha256") != snapshot.files[prepared.resolve()]
        or c.get("candidate_rows_sha256")
        != grid.sha(
            context["frame"]
            .select("query_id", "product_id", "query", "query_norm", "source")
            .write_csv()
            .encode()
        )
        or c.get("query_population_sha256") != serving_runs._digest(context["queries"].to_dicts())
        or c.get("bundle_manifest_sha256")
        != snapshot.files[(Path(cell["bundle"]) / "manifest.json").resolve()]
        or c.get("batching")
        != "one actual engine.rank_for_evaluation(query) call per prepared query"
        or c.get("score_scope") != "full reranked CE head, or full fused pool when CE is absent"
        or c.get("threads") != 2
        or meta.get("fallback_queries") != 0
        or meta.get("labels_read") is not False
        or c.get("labels_read") is not False
    ):
        raise ValueError(
            "B run must be actual full-dev single-query serving evidence for this bundle"
        )
    current = serving_runs.runtime_identity()
    saved = dict(c["runtime_identity"])
    # Aggregation may run on different CPUs; preserve recorded affinity without claiming
    # it was observed by this reader. All scoring source and dependency identities agree.
    current.pop("observed_cpu_affinity", None)
    saved.pop("observed_cpu_affinity", None)
    if saved != current:
        raise ValueError("B serving source/runtime changed")
    cache = Path(record["cache"])
    progress = grid.read_json(snapshot.capture(cache / "progress.json"))
    if (
        progress.get("identity") != identity
        or progress.get("contract") != c
        or set(progress.get("queries", {})) != {str(q) for q in expected_ids}
        or progress.get("published", {}).get("parquet_sha256") != record["sha256"]
        or progress.get("published", {}).get("metadata_sha256") != record["sidecar_sha256"]
        or meta.get("query_records_sha256") != serving_runs._digest(progress["queries"])
    ):
        raise ValueError("B per-query proof is incomplete or has another source contract")
    frames = []
    empty = []
    for qid, query, norm in context["queries"].iter_rows():
        proof = progress["queries"][str(qid)]
        path = cache / "queries" / f"{qid}.parquet"
        part = pl.read_parquet(io.BytesIO(snapshot.capture(path, proof["parquet_sha256"])))
        row = grid.read_json(snapshot.capture(path.with_suffix(".json"), proof["record_sha256"]))
        serving_runs._validate_record(row, part, qid, query, norm, identity, bundle_manifest)
        if row["fallbacks"] or part.height > cell["k"]:
            raise ValueError("B actual head used fallback or wrong K")
        if row["legitimate_empty"]:
            empty.append(qid)
        frames.append(part)
    if meta.get("empty_query_ids") != empty or not frame.equals(
        pl.concat(frames).sort("query_id", "product_id")
    ):
        raise ValueError("B full run differs from its exact actual per-query heads/empty records")
    return frame


def paired_prefix(record, cell, bundle_manifest, export, context, policy, snapshot):
    from esci_search import serving_trace_prefix as prefix

    if record.get("sha256") is None:
        raise FileNotFoundError("paired report hash is not frozen yet")
    directory = Path(record["trace"]).resolve()
    frame, trace, pins = prefix._load(directory)
    for path, checksum in pins.items():
        snapshot.pin(path, checksum)
    if trace["contract"]["k_override"] != cell["k"]:
        raise ValueError("prefix selected K differs; never truncate K50 scores")
    parent_manifest = grid.read_json(
        snapshot.capture(Path(trace["contract"]["bundle_path"]) / "manifest.json")
    )
    if upstream_identity(parent_manifest) != upstream_identity(bundle_manifest):
        raise ValueError("prefix parent and actual cell lack identical non-CE upstream lineage")
    if trace["contract"]["prefix"]["parent_k"] != 50:
        raise ValueError("grid prefix parent must be the exact actual maximum-K50 trace")
    if (
        Path(trace["contract"]["prefix"]["parent_path"]).resolve()
        != Path(record["parent_trace"]).resolve()
    ):
        raise ValueError("paired prefix comes from another declared maximum-K parent")
    report = grid.read_json(snapshot.capture(record["path"], record["sha256"]))
    private_contract = {
        "trace_identity": trace["identity"],
        "trace_manifest_sha256": snapshot.files[(directory / "trace.json").resolve()],
        "pairs_sha256": trace["pairs_sha256"],
        "export_manifest_sha256": report.get("prefix_export_manifest_sha256"),
    }
    private_identity = student._digest(private_contract)
    private = directory / "prefix-gate-inputs" / private_identity[:20]
    if (
        Path(report.get("prefix_gate_input_path", "")).resolve() != private
        or report.get("prefix_gate_input_identity") != private_identity
        or grid.read_json(snapshot.capture(private / "inputs.json"))
        != {"identity": private_identity, "contract": private_contract}
        or Path(report.get("prefix_gate_export_path", "")).resolve() != private / "export"
    ):
        raise ValueError("quantization private input/export proof has another trace or export")
    for name in ("trace.json", "pairs.parquet"):
        if snapshot.capture(private / name) != snapshot.capture(directory / name):
            raise ValueError("private paired trace differs from checked original bytes")
    private_export = grid.read_json(snapshot.capture(private / "export/manifest.json"))
    if (
        private_export != export
        or grid.sha(snapshot.capture(private / "export/manifest.json"))
        != private_contract["export_manifest_sha256"]
    ):
        raise ValueError("paired export differs from actual served weights/template/length")
    if student.validate_export(private / "export") != export:
        raise ValueError("private paired export asset closure changed")
    for name, checksum in export["files"].items():
        snapshot.pin(private / "export" / name, checksum)
    if (
        export["template"] != trace["contract"]["prefix"]["document_template"]
        or report.get("operating_point")
        != {
            "k": cell["k"],
            "max_length": cell["length"],
            "threads": 2,
            "precision_comparison": ["fp32", "int8"],
        }
        or report.get("trace_identity") != trace["identity"]
        or report.get("trace_scope") != "full-dev"
        or report.get("empty_queries") != len(trace["empty_queries"])
        or report.get("fp32_sha256") != export["files"]["model.fp32.onnx"]
        or report.get("int8_sha256") != export["files"]["model.int8.onnx"]
        or report.get("max_length") != cell["length"]
        or report.get("model_provenance") != export["provenance"]
        or report.get("prefix_provenance") != trace["contract"]["prefix"]
        or report.get("dev_label_source_sha256")
        != snapshot.files[(grid.config.prepared_dir() / "us_train_dev.parquet").resolve()]
    ):
        raise ValueError("paired report source/template/length/K provenance differs")
    identity = student._digest(
        {
            "trace": trace["identity"],
            "pairs": trace["pairs_sha256"],
            "fp32": export["files"]["model.fp32.onnx"],
            "int8": export["files"]["model.int8.onnx"],
            "max_length": cell["length"],
            "threads": 2,
        }
    )
    parts = []
    for group in frame.partition_by("query_id", maintain_order=True):
        qid = group["query_id"][0]
        arrays = {
            "score_" + p: numeric_cache(
                private / "quantization-cache" / identity[:20] / f"{qid}-{p}",
                identity,
                group.height,
                snapshot,
            )
            for p in ("fp32", "int8")
        }
        parts.append(
            group.select("query_id", "product_id", "query_norm").with_columns(
                *[pl.Series(k, v) for k, v in arrays.items()]
            )
        )
    if not parts:
        raise ValueError("all-empty prefix has no identified paired quality gate")
    scored = pl.concat(parts)
    measured = student.quantization_metrics(
        scored,
        context["qrels"],
        raw_dcg_margin=policy["margins"]["catalog_quantization_screen"]["margin"],
        margin=policy["margins"]["endpoint_proxy"]["margin"],
        B=10000,
        queries=context["queries"].select("query_id", "query_norm"),
    )
    if any(report.get(k) != v for k, v in measured.items()):
        raise ValueError(
            "reported quantization verdict/metrics differ from checked actual paired caches"
        )
    return scored, measured


def selected_training(choice, snapshot, receipt_record):
    checksum = receipt_record.get("sha256")
    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(c not in "0123456789abcdef" for c in checksum)
    ):
        raise ValueError("checkpoint selection receipt requires an exact lowercase SHA256")
    if (
        choice.get("variant") not in ("distilled", "label")
        or choice.get("seed") not in (1, 2, 3)
        or choice.get("experiment") != "original-hybrid-aug"
    ):
        raise ValueError(
            "one explicitly selected original checkpoint and selection reason required"
        )
    receipt = grid.read_json(snapshot.capture(receipt_record["path"], receipt_record["sha256"]))
    identity = grid.digest(
        {k: v for k, v in receipt.items() if k not in ("identity", "generated_utc")}
    )
    policies = {
        "results/student_prospective_selection.json": "90606f7e6cab3869b37ecf5c99ad8c128b935601d55935f04663cf6fbb0289a0",
        "results/operating_point_prospective_policy.json": grid.POLICY_SHA,
        "results/student_scoring_prospective_policy.json": "3f79a303a6960021e5f934c6e5584ce8237107a0200465d85630087676846282",
    }
    chosen = receipt.get("choice", {})
    if (
        receipt.get("format") != "esci-student-checkpoint-selection-v1"
        or receipt.get("status") != "complete"
        or receipt.get("identity") != identity
        or receipt.get("split") != "dev"
        or receipt.get("gain_table") != "linear_corrected"
        or receipt.get("n_queries") != 4068
        or receipt.get("canonical_backend") != "torch-cuda-fp32"
        or receipt.get("canonical_score_tag") != "cuda-fp32"
        or receipt.get("policy_sha256") != policies
        or receipt.get("test_labels_read") is not False
        or receipt.get("bootstrap_replicates") != 10000
        or receipt.get("bootstrap_seed") != 0
        or chosen.get("serving_variant") != choice["variant"]
        or chosen.get("serving_seed") != choice["seed"]
        or chosen.get("fallback_reason") != choice.get("reason")
    ):
        raise ValueError(
            "checkpoint declaration differs from the exact prospective selection receipt"
        )
    if not receipt.get("source_hashes"):
        raise ValueError("checkpoint receipt lacks actual source byte proof")
    for name, checksum in policies.items():
        snapshot.capture(grid.config.REPO_ROOT / name, checksum)
    for name, checksum in receipt["source_hashes"].items():
        snapshot.pin(_unsealed_source(name), checksum)
    system = student.score_system_name(
        choice["variant"], choice["seed"], experiment=choice["experiment"], score_tag="cuda-fp32"
    )
    canonical = receipt["sources"][system]
    canonical_path = runs.run_path("A", "dev", system)
    for path, checksum in (
        (canonical_path, canonical["run_sha256"]),
        (canonical_path.with_suffix(".json"), canonical["sidecar_sha256"]),
    ):
        if receipt["source_hashes"].get(str(path.resolve())) != checksum:
            raise ValueError("checkpoint receipt omits its chosen actual canonical source proof")
    directory = student.model_dir(
        choice["variant"], choice["seed"], experiment=choice["experiment"]
    )
    captured = grid.read_json(snapshot.capture(directory / "train_summary.json"))
    summary, final = student.trained(
        choice["variant"], choice["seed"], experiment=choice["experiment"]
    )
    if any(
        summary.get(key) != choice[key] or summary["recipe"].get(key) != choice[key]
        for key in ("variant", "seed", "experiment")
    ):
        raise ValueError("selected checkpoint summary/recipe variant, seed or experiment differs")
    if (
        summary != captured
        or summary["fingerprint"] != choice["training_fingerprint"]
        or student._digest(summary["recipe"]) != summary["fingerprint"]
        or summary["recipe"].get("loss") != "margin-mse"
        or summary["recipe"].get("max_length") != 64
        or summary["recipe"].get("template") != "tbc"
        or summary["recipe"].get("code_sha256") != student._sha256(Path(student.__file__))
        or canonical.get("training_fingerprint") != summary["fingerprint"]
        or canonical.get("checkpoint_sha256") != summary["source_final"]["sha256"]
        or canonical.get("recipe") != summary["recipe"]
        or canonical.get("training_summary_sha256")
        != snapshot.files[(directory / "train_summary.json").resolve()]
    ):
        raise ValueError("selected checkpoint is not a verified completed original tbc/64 fit")
    for name, checksum in summary["source_final"]["files"].items():
        snapshot.pin(grid.serving._safe_asset(final, name), checksum)
    return summary


def frozen_references(manifest, policy, context, snapshot):
    reports = {}
    for name, checksum in policy["inputs"].items():
        path = grid.config.REPO_ROOT / Path(name.replace("\\", "/"))
        reports[path.name] = grid.read_json(snapshot.capture(path, checksum))
    hybrid, budget = reports["hybrid_full_dev.json"], reports["compression_budget_dev.json"]
    refs = manifest["references"]
    if (
        refs["teacher"]["sha256"] != budget["teacher_run_sha256"]
        or refs["bm25_b"]["sha256"] != hybrid["source"]["lexical_sha256"]
        or manifest["clusters"]["sha256"] != hybrid["source"]["clusters_sha256"]
    ):
        raise ValueError("reference runs/cluster map differ from the frozen dev anchors")
    clusters = pl.read_parquet(
        io.BytesIO(snapshot.capture(manifest["clusters"]["path"], manifest["clusters"]["sha256"]))
    )
    teacher_run, teacher_meta = checked_run(refs["teacher"], "A", snapshot)
    l4, l4_meta = checked_run(refs["l4"], "A", snapshot)
    bm25, _ = checked_run(refs["bm25_b"], "B", snapshot)
    if teacher_meta.get("rung") != "L6" or l4_meta.get("rung") != "L4":
        raise ValueError("teacher/reproduced-L4 reference roles differ")
    teacher_ndcg = evaluator.aggregate(evaluator.evaluate_frame(teacher_run, context["qrels"]))[
        "ndcg"
    ]
    baseline = evaluator.aggregate(
        evaluator.evaluate_retrieval(
            bm25, context["qrels"], clusters=clusters, k_list=(10,), dcg_k=10
        )
    )
    if abs(teacher_ndcg - budget["teacher_dev_ndcg"]) > 1e-12 or any(
        abs(baseline[key] - hybrid["baselines"]["clustered"]["bm25"][key]) > 1e-12
        for key in ("dcg@10_lower", "dcg@10_upper")
    ):
        raise ValueError(
            "recomputed current dev reference metrics differ from the prospective anchors"
        )
    return teacher_run, l4, clusters, baseline


def load_manifest(path, snapshot):
    manifest = grid.read_json(snapshot.capture(path))
    if manifest.get("format") != "esci-operating-grid-inputs-v1":
        raise ValueError("unknown operating-grid input manifest")
    cells = manifest.get("cells", [])
    fingerprints = {c.get("checkpoint") for c in cells}
    if (
        len(cells) != 36
        or {grid._coordinate(c) for c in cells} != grid.COORDINATES
        or len({c["cell_id"] for c in cells}) != 36
        or any(c["cell_id"] != grid.cell_id(c) for c in cells)
        or fingerprints != {manifest["checkpoint"]["training_fingerprint"]}
    ):
        raise ValueError("input manifest lacks the exact36 cells with one checkpoint")
    conditions = {}
    pairs = {}
    traces = {}
    parents = {}
    for c in cells:
        key = (c["k"], c["length"], c["precision"])
        if key in conditions and conditions[key] != c["a"]:
            raise ValueError(
                "the two upstream states must share the same exact18 A inference conditions"
            )
        conditions[key] = c["a"]
        key = (c["upstream"], c["k"], c["length"])
        if key in pairs and pairs[key] != c["quantization"]:
            raise ValueError(
                "paired precisions must share one actual selected-K quantization proof"
            )
        pairs[key] = c["quantization"]
        key = (c["upstream"], c["k"])
        trace = str(Path(c["quantization"]["trace"]).resolve())
        if key in traces and traces[key] != trace:
            raise ValueError(
                "all lengths/precisions must share the same six exact selected-K prefixes"
            )
        traces[key] = trace
        parent = str(Path(c["quantization"]["parent_trace"]).resolve())
        if c["upstream"] in parents and parents[c["upstream"]] != parent:
            raise ValueError("grid requires one maximum-K50 parent per upstream state")
        parents[c["upstream"]] = parent
    if len(set(parents.values())) != 2:
        raise ValueError("LTR and deleted-LTR traces need their distinct actual upstream parents")
    return manifest


def aggregate(manifest_path, output):
    """Recompute selection from actual dev evidence. Does not load models or read test labels."""
    from filelock import FileLock

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "writer.lock"), timeout=0):
        snapshot = grid.Snapshot()
        manifest = load_manifest(manifest_path, snapshot)
        policy, sample = grid.load_policy(snapshot)
        runtime = grid.runtime_identity()
        for name, checksum in runtime.get("all_source_sha256", {}).items():
            snapshot.pin(grid.config.REPO_ROOT / name, checksum)
        for c in manifest["cells"]:
            roots = [
                Path(c["bundle"]),
                Path(c["quantization"]["trace"]),
                grid.config.REPO_ROOT / "src",
            ]
            if c.get("b"):
                roots.append(Path(c["b"]["cache"]))
            if any(output.is_relative_to(root.resolve()) for root in roots):
                raise ValueError(
                    "aggregate output must stay outside bundle/trace/cache/source inputs"
                )
        summary = selected_training(
            manifest["checkpoint"], snapshot, manifest["checkpoint_selection"]
        )
        for evidence in manifest.get("selection_evidence", []):
            snapshot.capture(evidence["path"], evidence["sha256"])
        context = development(snapshot)
        if context["queries"].height != sample["population_queries"]:
            raise ValueError("quality requires the full frozen development population")
        population = {qid: query for qid, query, _ in context["queries"].iter_rows()}
        if any(population.get(r["query_id"]) != r["query"] for r in sample["requests"]):
            raise ValueError(
                "frozen benchmark sample text/IDs differ from actual development queries"
            )
        teacher_run, l4, clusters, baseline = frozen_references(manifest, policy, context, snapshot)
        a_cache = {}
        a_statistics = {}
        paired = {}
        rows = []
        resources = None
        exports = {}
        upstreams = {}
        retrieval = None
        specs = {grid._coordinate(c): c for c in manifest["cells"]}
        for c in manifest["cells"]:
            row = {
                k: c[k]
                for k in (
                    "cell_id",
                    "upstream",
                    "k",
                    "length",
                    "precision",
                    "bundle_id",
                    "checkpoint",
                )
            }
            row.update(
                status="pending",
                failure_reason=None,
                timing_scope="in_process",
                acceptance_rate=None,
                source_hashes={
                    "manifest": grid.sha(snapshot.capture(manifest_path)),
                    "policy": grid.POLICY_SHA,
                    "requests": grid.SAMPLE_SHA,
                    "analysis": grid.digest(runtime),
                },
                screens={},
            )
            row.update({k: None for k in grid.METRICS})
            measurement = output / "benchmarks" / c["cell_id"]
            if not (measurement / "measurement.json").exists():
                resolution = measurement / "resolution.json"
                if resolution.exists():
                    failure = grid.read_json(snapshot.capture(resolution))
                    contract = failure["contract"]
                    if (
                        contract.get("cell_id") != c["cell_id"]
                        or contract.get("policy_sha256") != grid.POLICY_SHA
                        or contract.get("sample_sha256") != grid.SAMPLE_SHA
                        or not grid.compatible_runtime(contract["runtime"], runtime)
                    ):
                        raise ValueError("failed attempt has stale/different source evidence")
                    path = Path(failure["failure_path"]).resolve()
                    if not path.is_relative_to(measurement / "attempts"):
                        raise ValueError("failure evidence is outside its actual benchmark attempt")
                    captured = grid.read_json(snapshot.capture(path, failure["failure_sha256"]))
                    attempt_contract = grid.read_json(
                        snapshot.capture(path.parent / "contract.json")
                    )
                    expected_cell = {
                        k: c[k]
                        for k in ("upstream", "k", "length", "precision", "bundle_id", "checkpoint")
                    }
                    if (
                        captured.get("reason") != failure["failure_reason"]
                        or attempt_contract != contract
                        or contract.get("cell") != expected_cell
                    ):
                        raise ValueError("failure reason differs from actual attempt evidence")
                    row.update(status=failure["status"], failure_reason=failure["failure_reason"])
                    row["source_hashes"]["failed_attempt"] = failure["failure_sha256"]
                rows.append(row)
                continue
            # Missing required artifacts are pending, while corrupt/stale proof is an error.
            try:
                bundle = grid._checked_bundle(c["bundle"], snapshot)
                if (
                    bundle["bundle_id"] != c["bundle_id"]
                    or snapshot.files[(Path(c["bundle"]) / "manifest.json").resolve()]
                    != c["bundle_manifest_sha256"]
                ):
                    raise ValueError("cell bundle manifest differs from frozen input declaration")
                export = checked_export(c["bundle"], bundle, c, summary, snapshot)
                if c["length"] in exports and exports[c["length"]] != export:
                    raise ValueError(
                        "grid must share one exact immutable export per deployment length"
                    )
                exports[c["length"]] = export
                upstream = upstream_identity(bundle)
                if c["upstream"] in upstreams and upstreams[c["upstream"]] != upstream:
                    raise ValueError("grid upstream changed across K/length/precision cells")
                upstreams[c["upstream"]] = upstream
                shared_retrieval = upstream_identity(bundle, delete_ltr=True)
                if retrieval is not None and retrieval != shared_retrieval:
                    raise ValueError("delete-LTR states must differ only in LTR assets/settings")
                retrieval = shared_retrieval
                if snapshot.capture(measurement / "input-manifest.json") != snapshot.capture(
                    manifest_path
                ):
                    raise ValueError(
                        "benchmark was measured under a different frozen input manifest"
                    )
                timing = grid.read_measurement(measurement, c, snapshot, sample, runtime=runtime)
                if timing["contract"].get("selection_receipt_sha256") != manifest[
                    "checkpoint_selection"
                ]["sha256"] or snapshot.capture(
                    measurement / "checkpoint-receipt.json",
                    manifest["checkpoint_selection"]["sha256"],
                ) != snapshot.capture(
                    manifest["checkpoint_selection"]["path"],
                    manifest["checkpoint_selection"]["sha256"],
                ):
                    raise ValueError(
                        "benchmark checkpoint-selection receipt differs from actual frozen choice"
                    )
                if resources is None:
                    resources = timing["contract"]["resources"]
                elif resources != timing["contract"]["resources"]:
                    raise ValueError("grid benchmarks differ in CPU/affinity/cap resource scope")
                for condition in (c, specs[(c["upstream"], c["k"], c["length"], "fp32")]):
                    key = (condition["k"], condition["length"], condition["precision"])
                    if key not in a_cache:
                        a_cache[key] = checked_a(
                            condition["a"], condition, export, summary, context, snapshot
                        )
                own = a_cache[(c["k"], c["length"], c["precision"])]
                fp32 = a_cache[(c["k"], c["length"], "fp32")]
                a_key = (c["k"], c["length"], c["precision"])
                if a_key not in a_statistics:
                    a_statistics[a_key] = a_screens(
                        own,
                        fp32,
                        teacher_run,
                        l4,
                        context["qrels"],
                        context["queries"],
                        policy["margins"]["protocol_A"],
                    )
                a = a_statistics[a_key]
                key = (c["upstream"], c["k"], c["length"])
                if key not in paired:
                    paired[key] = paired_prefix(
                        c["quantization"], c, bundle, export, context, policy, snapshot
                    )
                scored, quant = paired[key]
                b = scored_head(scored, c["precision"])
                if c.get("b"):
                    actual = checked_b(c["b"], c, bundle, context, snapshot)
                    check_scored_head(actual, scored, c["precision"])
                b_metrics = evaluator.aggregate(
                    evaluator.evaluate_retrieval(
                        b,
                        context["qrels"],
                        clusters=clusters,
                        k_list=(10,),
                        dcg_k=10,
                        allow_empty=True,
                    )
                )
                row.update(
                    status="measured",
                    p95_ms=timing["benchmark"]["p95_ms"],
                    protocol_a_ndcg=a["ndcg"],
                    clustered_dcg_lower=b_metrics["dcg@10_lower"],
                    clustered_dcg_upper=b_metrics["dcg@10_upper"],
                    screens={
                        k: a[k]["passed"]
                        for k in ("teacher_distill", "teacher_total", "l4_total", "a_tost")
                    },
                )
                row["screens"]["robust_b"] = quant["robust_catalog_gate"]["passed"]
                row["quality_evidence"] = {
                    "A": a,
                    "B": b_metrics,
                    "quantization": quant,
                    "catalog_path": "exact checked pre-CE prefix plus fresh actual selected-K CE batch",
                    "actual_engine_crosscheck": bool(c.get("b")),
                    "final_selected_actual_engine_dev_test_runs_still_required": True,
                }
                row["source_hashes"].update(
                    {
                        "bundle_manifest": c["bundle_manifest_sha256"],
                        "a_run": c["a"]["sha256"],
                        "quantization_report": c["quantization"]["sha256"],
                        "benchmark": snapshot.files[(measurement / "measurement.json").resolve()],
                    }
                )
                if c.get("b"):
                    row["source_hashes"]["b_run"] = c["b"]["sha256"]
            except FileNotFoundError:
                row["pending_reason"] = (
                    "A required checked source artifact is absent; no measured-quality claim"
                )
            rows.append(row)
        snapshot.check()
        if grid.runtime_identity() != runtime:
            raise ValueError("analysis source/runtime changed during aggregation")
        result = grid.select(
            rows,
            bm25_lower=baseline["dcg@10_lower"],
            bm25_upper=baseline["dcg@10_upper"],
            policy=policy,
        )
        source_proof = {str(path): checksum for path, checksum in sorted(snapshot.files.items())}
        result.update(
            checkpoint_choice=manifest["checkpoint"],
            policy_sha256=grid.POLICY_SHA,
            request_sample_sha256=grid.SAMPLE_SHA,
            runtime_identity=runtime,
            baseline_clustered=baseline,
            source_proof_sha256=grid.sha(
                (json.dumps(source_proof, indent=2, allow_nan=False) + "\n").encode("utf-8")
            ),
            source_hashes={
                "manifest": grid.sha(snapshot.capture(manifest_path)),
                "policy": grid.POLICY_SHA,
                "requests": grid.SAMPLE_SHA,
            },
        )
        target = output / "selection.json"
        for path in (target, output / "sources.json"):
            if path.resolve() in snapshot.files:
                raise ValueError("output would replace a protected source")
        if target.exists():
            previous = grid.read_json(target.read_bytes())
            if previous.get("status") == "complete" and previous != result:
                raise ValueError(
                    "refusing to replace a different complete operating-grid selection"
                )
        snapshot.check()
        grid.write(output / "sources.json", source_proof)
        grid.write(target, result)
        return result


def benchmark_manifest(manifest_path, cell_id, output, *, max_minutes=8):
    snapshot = grid.Snapshot()
    manifest = load_manifest(manifest_path, snapshot)
    summary = selected_training(manifest["checkpoint"], snapshot, manifest["checkpoint_selection"])
    matches = [c for c in manifest["cells"] if c["cell_id"] == cell_id]
    if len(matches) != 1:
        raise ValueError("unknown/ambiguous fixed cell ID")
    c = dict(matches[0])
    bundle = grid._checked_bundle(c["bundle"], snapshot)
    checked_export(c["bundle"], bundle, c, summary, snapshot)
    c["selection_receipt_sha256"] = manifest["checkpoint_selection"]["sha256"]
    target = Path(output) / "benchmarks" / cell_id
    target.mkdir(parents=True, exist_ok=True)
    archive = target / "input-manifest.json"
    raw = snapshot.capture(manifest_path)
    if archive.exists() and archive.read_bytes() != raw:
        raise ValueError("benchmark input manifest changed; use a new reviewed campaign directory")
    if not archive.exists():
        archive.write_bytes(raw)
    receipt = snapshot.capture(
        manifest["checkpoint_selection"]["path"], manifest["checkpoint_selection"]["sha256"]
    )
    receipt_archive = target / "checkpoint-receipt.json"
    if receipt_archive.exists() and receipt_archive.read_bytes() != receipt:
        raise ValueError("benchmark chosen-checkpoint receipt changed")
    if not receipt_archive.exists():
        receipt_archive.write_bytes(receipt)
    result = grid.benchmark_cell(c, c["bundle"], target, max_minutes=max_minutes)
    snapshot.check()
    return result


def command_plan(manifest_path, output):
    """Return reviewed existing-command argv; never spawn a process or read labels."""
    import sys

    snapshot = grid.Snapshot()
    manifest = load_manifest(manifest_path, snapshot)
    policy, _ = grid.load_policy(snapshot)
    choice = manifest["checkpoint"]
    common = [sys.executable, "-m", "esci_search.cli"]
    commands = []
    a_seen = set()
    parents = {}
    prefixes = {}
    gates = set()
    for c in manifest["cells"]:
        bundle = grid.read_json(
            snapshot.capture(Path(c["bundle"]) / "manifest.json", c["bundle_manifest_sha256"])
        )
        export_dir = Path(c["bundle"]) / bundle["settings"]["scorer"]
        raw_export = snapshot.capture(export_dir / "manifest.json", c["export_manifest_sha256"])
        export = grid.read_json(raw_export)
        tag = export_score_tag(raw_export)
        expected_name = student.score_system_name(
            choice["variant"],
            choice["seed"],
            quantized=c["precision"] == "int8",
            experiment=choice["experiment"],
            export_metadata=export,
            batch_size=c["k"],
            score_tag=tag,
        )
        if c["a"]["system"] != expected_name:
            raise ValueError(
                "A system name differs from the generated exact batch/length/precision/tag command"
            )
        key = c["k"], c["length"]
        if key not in a_seen:
            a_seen.add(key)
            commands.append(
                {
                    "stage": "A paired cap/batch scores and diagnostic gate",
                    "batch_size": c["k"],
                    "length": c["length"],
                    "export_manifest_sha256": grid.sha(raw_export),
                    "argv": common
                    + [
                        "operating-grid",
                        "score-a",
                        "--manifest",
                        str(manifest_path),
                        "--cell-id",
                        c["cell_id"],
                        "--out",
                        str(output),
                        "--max-minutes",
                        "8",
                    ],
                }
            )
        q = c["quantization"]
        if c["k"] == 50 and c["length"] == 64 and c["precision"] == "fp32":
            parent_bundle = manifest.get("parent_bundles", {}).get(c["upstream"], c["bundle"])
            parents[c["upstream"]] = {
                "stage": "actual maximum-K pre-CE trace",
                "argv": common
                + [
                    "student",
                    "trace",
                    "--bundle",
                    parent_bundle,
                    "--out",
                    q["parent_trace"],
                    "--k",
                    "50",
                    "--max-minutes",
                    "8",
                ],
            }
        prefixes[(c["upstream"], c["k"])] = {
            "stage": "exact selected-K prefix",
            "argv": common
            + [
                "trace-prefix",
                "derive",
                "--parent",
                q["parent_trace"],
                "--out",
                q["trace"],
                "--k",
                str(c["k"]),
            ],
        }
        key = c["upstream"], c["k"], c["length"]
        if key not in gates:
            gates.add(key)
            commands.append(
                {
                    "stage": "actual selected-K paired catalog gate",
                    "argv": common
                    + [
                        "trace-prefix",
                        "gate",
                        "--trace",
                        q["trace"],
                        "--export-dir",
                        str(export_dir),
                        "--out",
                        q["path"],
                        "--raw-dcg-margin",
                        str(policy["margins"]["catalog_quantization_screen"]["margin"]),
                        "--proxy-ndcg-margin",
                        str(policy["margins"]["endpoint_proxy"]["margin"]),
                        "--B",
                        "10000",
                        "--threads",
                        "2",
                        "--max-minutes",
                        "8",
                    ],
                }
            )
    a = [c for c in commands if c["stage"].startswith("A ")]
    quant = [c for c in commands if not c["stage"].startswith("A ")]
    timing = [
        {
            "stage": "actual fixed-sample in-process benchmark",
            "argv": common
            + [
                "operating-grid",
                "benchmark",
                "--manifest",
                str(manifest_path),
                "--cell-id",
                c["cell_id"],
                "--out",
                str(output),
                "--cpus",
                "14,15",
                "--memory-gib",
                "12",
                "--max-minutes",
                "8",
            ],
        }
        for c in manifest["cells"]
    ]
    snapshot.check()
    return {
        "format": "esci-operating-grid-command-plan-v1",
        "executed": False,
        "input_manifest_sha256": grid.sha(snapshot.capture(manifest_path)),
        "policy_sha256": grid.POLICY_SHA,
        "source_scope": "commands only; no artifacts/results/completion implied",
        "resume": "Repeat only clean PARTIAL commands with identical arguments; stop every refusal/error. Gates DONE means computation finished, not verdict passed.",
        "commands": a + list(parents.values()) + list(prefixes.values()) + quant + timing,
        "final_selected_actual_engine_runs": "Still required separately via serving-run for dev and label-free test, for final v1/v2 bundles.",
    }
