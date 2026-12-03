"""Populate a NEW grid manifest from pinned completed metadata; never run a model or read qrels.

Usage: python finalize_evidence.py --request pinned-records.json --out NEW-inputs-frozen.json
Request format esci-grid-evidence-finalization-request-v1 has staging:{path,sha256},
a_scores:[{path,sha256}] (exactly9) and catalog_gates:[{path,sha256}] (exactly18).
The result is populated_pending_core_validation: core aggregate must still validate numeric
caches, model assets, full query coverage and recompute scientific decisions. Negative gate
verdicts are preserved. Regenerate operating-grid plan against the NEW manifest before timing.
Only standard-library metadata I/O occurs; no core/model modules or execution workers import.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import uuid
from pathlib import Path

LOADED_SOURCE = Path(__file__).read_bytes()
UNPINNED = object()


def assembly_api():
    path = Path(__file__).with_name("assemble_grid.py")
    spec = importlib.util.spec_from_file_location("grid_finalization_assembly", path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def safe_metadata(path):
    path = Path(path).resolve()
    if path.name.lower() == "us_test_qrels.parquet" or any(
        p.lower() == "sealed" for p in path.parts
    ):
        raise ValueError("finalization cannot reference sealed labels")
    if path.suffix.lower() not in (".json", ".py"):
        raise ValueError("finalization reads small JSON/source metadata only")
    return path


class Metadata:
    def __init__(self, api):
        self.api, self.sources, self.runtime_roots = api, {}, {}

    def raw(self, path, checksum=UNPINNED):
        path = safe_metadata(path)
        if checksum is UNPINNED:
            return self.api.capture(path, sources=self.sources)
        self.api.exact_sha256(checksum, "required metadata SHA256")
        return self.api.capture(path, checksum, self.sources)

    def read(self, path, checksum=UNPINNED):
        value = json.loads(
            self.raw(path, checksum), parse_constant=lambda _: fail("nonfinite JSON metadata")
        )
        if not isinstance(value, dict):
            fail("JSON metadata object required")
        return value

    def check(self):
        self.api.unchanged(self.sources)
        for runtime, expected in self.runtime_roots.items():
            current = {
                p.relative_to(runtime).as_posix(): self.api.sha(p)
                for p in (runtime / "src").rglob("*.py")
            }
            if current != expected:
                fail("runtime source additions/deletions/changes after assembly")


def fail(message):
    raise ValueError(message)


def required_pin(api, pin):
    if not isinstance(pin, dict) or not isinstance(pin.get("path"), str):
        fail("explicit metadata path/checksum required")
    api.exact_sha256(pin.get("sha256"), "required metadata SHA256")
    return safe_metadata(pin["path"])


def validate_staging(staging, metadata):
    api = metadata.api
    if staging.get("format") != "esci-operating-grid-inputs-v1":
        fail("initial operating-grid staging manifest required")
    cells = staging.get("cells", [])
    coordinates = ("upstream", "k", "length", "precision")
    if len(cells) != 36 or {tuple(c[k] for k in coordinates) for c in cells} != set(
        api.COORDINATES
    ):
        fail("exact36 initial grid cells required")
    if len({c["cell_id"] for c in cells}) != 36:
        fail("duplicate cell identity")
    for cell in cells:
        expected = api.digest({k: cell[k] for k in (*coordinates, "bundle_id", "checkpoint")})[:24]
        if (
            cell["cell_id"] != expected
            or cell["checkpoint"] != staging["checkpoint"]["training_fingerprint"]
        ):
            fail("cell identity/checkpoint differs from initial staging")
        if (
            any(
                cell["a"].get(k) is not None
                for k in ("sha256", "sidecar_sha256", "proof", "proof_sha256")
            )
            or cell["quantization"].get("sha256") is not None
        ):
            fail("finalizer requires initial unfilled staging, not an edited or completed manifest")
    owner = staging.get("assembly", {})
    if owner.get("status") != "built_inputs_pending_measurements" or not owner.get("source_hashes"):
        fail("checked assembly source/plan provenance is required")
    for path, checksum in owner["source_hashes"].items():
        metadata.raw(path, checksum)
    plan = metadata.read(owner["plan_path"])
    if (
        plan.get("format") != "esci-grid-assembly-plan-v1"
        or plan.get("identity") != api.digest({k: v for k, v in plan.items() if k != "identity"})
        or plan["identity"] != owner.get("plan_identity")
    ):
        fail("assembly plan identity differs from initial staging")
    if (
        staging["checkpoint"] != plan["checkpoint"]
        or staging["checkpoint_selection"] != plan["checkpoint_selection"]
    ):
        fail("staging selection receipt differs from the assembly plan")
    runtime = Path(plan["runtime_repo"]).resolve()
    metadata.runtime_roots[runtime] = {
        Path(p).relative_to(runtime).as_posix(): checksum
        for p, checksum in owner["source_hashes"].items()
        if Path(p).is_relative_to(runtime / "src") and Path(p).suffix == ".py"
    }
    required_pin(api, staging["checkpoint_selection"])
    choice, summary = api.selected(
        {
            "selection": staging["checkpoint_selection"],
            "data_root": plan["data_root"],
            "runtime_repo": plan["runtime_repo"],
        },
        metadata.sources,
    )
    if choice != staging["checkpoint"]:
        fail("staging checkpoint differs from actual selected receipt metadata")
    for cell in cells:
        task = next(
            t
            for t in plan["tasks"]
            if tuple(t[k] for k in coordinates) == tuple(cell[k] for k in coordinates)
        )
        receipt = metadata.read(
            Path(owner["plan_path"]).parent / "receipts" / (task["task_id"] + ".json")
        )
        bundle = api.verify_built(plan, task, receipt, metadata.sources)
        if (
            any(
                cell[k] != receipt[k]
                for k in ("bundle", "bundle_id", "bundle_manifest_sha256", "export_manifest_sha256")
            )
            or cell["bundle_id"] != bundle["bundle_id"]
        ):
            fail("staging cell differs from its completed assembly receipt")
        prefix = next(
            p for p in plan["prefixes"] if (p["upstream"], p["k"]) == (cell["upstream"], cell["k"])
        )
        expected_quantization = {
            "parent_trace": plan["parents"][cell["upstream"]]["trace_path"],
            "trace": prefix["path"],
            "path": str(
                Path(plan["gate_output"])
                / cell["upstream"]
                / f"k{cell['k']}-l{cell['length']}.json"
            ),
            "sha256": None,
        }
        if cell["quantization"] != expected_quantization:
            fail("staging paired gate/prefix path differs from the assembly plan")
    return plan, summary


def a_pair(pin, staging_pin, staging, plan, summary, metadata):
    api = metadata.api
    result = metadata.read(pin["path"], pin["sha256"])
    if result.get("status") != "complete" or set(result.get("runs", {})) != {"fp32", "int8"}:
        fail("both complete A score records required")
    proof_pin = {"path": result.get("proof"), "sha256": result.get("proof_sha256")}
    required_pin(api, proof_pin)
    proof = metadata.read(proof_pin["path"], proof_pin["sha256"])
    contract = proof.get("contract", {})
    identity = api.digest(contract)
    expected_path = (
        Path(plan["data_root"]) / "artifacts/student/operating-a" / identity[:20] / "proof.json"
    )
    if (
        Path(proof_pin["path"]).resolve() != expected_path.resolve()
        or proof.get("format") != "esci-operating-a-score-proof-v1"
        or proof.get("status") != "complete"
        or proof.get("identity") != identity
    ):
        fail("A proof namespace/completion/identity differs")
    if (
        Path(pin["path"]).name != proof.get("origin_cell_id", "") + ".json"
        or Path(pin["path"]).parent.name != "a-scores"
    ):
        fail("A result path aliases another receipt or producer origin")
    matched = [c for c in staging["cells"] if c["cell_id"] == proof.get("origin_cell_id")]
    if len(matched) != 1:
        fail("A proof has unknown origin cell")
    origin = matched[0]
    key = origin["k"], origin["length"]
    expected = {
        "split": "dev",
        "k": key[0],
        "length": key[1],
        "threads": 2,
        "variant": summary["variant"],
        "seed": summary["seed"],
        "experiment": summary["experiment"],
        "training_fingerprint": summary["fingerprint"],
        "checkpoint_sha256": summary["source_final"]["sha256"],
        "export_manifest_sha256": origin["export_manifest_sha256"],
        "score_tag": "operating-grid-x" + origin["export_manifest_sha256"][:20],
    }
    if (
        any(contract.get(k) != value for k, value in expected.items())
        or result.get("score_tag") != expected["score_tag"]
        or result.get("export_manifest_sha256") != expected["export_manifest_sha256"]
    ):
        fail("A proof/result selected checkpoint/K/length/full export differs")
    if proof.get("initial_grid_inputs_sha256") != staging_pin["sha256"] or metadata.raw(
        expected_path.parent / "grid-inputs.json", staging_pin["sha256"]
    ) != metadata.raw(staging_pin["path"], staging_pin["sha256"]):
        fail("A proof initial staging copy differs")
    export_pin = plan["exports"][str(key[1])]
    export_raw = metadata.raw(
        Path(export_pin["path"]) / "manifest.json", origin["export_manifest_sha256"]
    )
    if (
        metadata.raw(
            expected_path.parent / "export/manifest.json", origin["export_manifest_sha256"]
        )
        != export_raw
    ):
        fail("A private export metadata differs")
    export = json.loads(export_raw)
    current_sources = {
        p.relative_to(Path(plan["runtime_repo"])).as_posix(): metadata.api.sha(p)
        for p in (Path(plan["runtime_repo"]) / "src").rglob("*.py")
    }
    if contract.get("runtime_identity", {}).get(
        "all_source_sha256"
    ) != current_sources or contract.get("producer_sha256") != current_sources.get(
        "src/esci_search/operating_grid_evidence.py"
    ):
        fail("A scoring source closure changed")
    protected = proof.get("source_hashes", {})
    if not isinstance(protected, dict):
        fail("A proof metadata source closure missing")
    for path, checksum in protected.items():
        if Path(path).name.lower() == "us_test_qrels.parquet" or any(
            p.lower() == "sealed" for p in Path(path).parts
        ):
            fail("A proof cannot reference sealed labels")
        api.exact_sha256(checksum, "A source SHA256")
    for precision in ("fp32", "int8"):
        record = result["runs"][precision]
        expected_record = {
            **proof["runs"][precision],
            "proof": proof_pin["path"],
            "proof_sha256": proof_pin["sha256"],
            "export_manifest_sha256": expected["export_manifest_sha256"],
        }
        if record != expected_record:
            fail("A result run differs from its actual completed proof")
        cells = [
            c
            for c in staging["cells"]
            if (c["k"], c["length"], c["precision"]) == (*key, precision)
        ]
        if len(cells) != 2 or any(
            c["a"]["system"] != record["system"]
            or c["export_manifest_sha256"] != expected["export_manifest_sha256"]
            for c in cells
        ):
            fail("A run name/full export differs from initial paired cells")
        run = Path(plan["data_root"]) / "runs/A/dev" / (record["system"] + ".parquet")
        sidecar = run.with_suffix(".json")
        api.exact_sha256(record.get("sha256"), "A run SHA256")
        api.exact_sha256(record.get("sidecar_sha256"), "A sidecar SHA256")
        meta = metadata.read(sidecar, record.get("sidecar_sha256"))
        if (
            not run.is_file()
            or protected.get(str(run.resolve())) != record["sha256"]
            or protected.get(str(sidecar.resolve())) != record["sidecar_sha256"]
        ):
            fail("A proof omits completed run/sidecar provenance")
        if any(
            meta.get(k) != v
            for k, v in {
                "system": record["system"],
                "protocol": "A",
                "split": "dev",
                "sha256": record["sha256"],
                "n_queries": 4068,
            }.items()
        ) or meta.get("model_ids") != {
            "training_fingerprint": summary["fingerprint"],
            "checkpoint_sha256": export["files"]["model." + precision + ".onnx"],
        }:
            fail("A sidecar selected recipe/model/coverage metadata differs")
        config = meta.get("config", {})
        if any(
            config.get(k) != v
            for k, v in {
                "training": summary["recipe"],
                "batch_size": key[0],
                "threads": 2,
                "quantized": precision == "int8",
                "batching": "one query at a time, product_id order",
            }.items()
        ):
            fail("A sidecar actual batching/recipe differs")
    return key, result["runs"]


def catalog_pair(pin, staging, plan, metadata):
    api = metadata.api
    cells = [
        c
        for c in staging["cells"]
        if Path(c["quantization"]["path"]).resolve() == Path(pin["path"]).resolve()
    ]
    if len(cells) != 2 or {c["precision"] for c in cells} != {"fp32", "int8"}:
        fail("catalog gate path aliases another receipt or is not an exact paired cell")
    cell = cells[0]
    key = cell["upstream"], cell["k"], cell["length"]
    if any((c["upstream"], c["k"], c["length"]) != key for c in cells):
        fail("catalog gate mixes different upstream/K/length conditions")
    report = metadata.read(pin["path"], pin["sha256"])
    trace_path = Path(cell["quantization"]["trace"]) / "trace.json"
    trace_raw = metadata.raw(trace_path)
    trace = json.loads(trace_raw)
    export_pin = plan["exports"][str(cell["length"])]
    export_raw = metadata.raw(
        Path(export_pin["path"]) / "manifest.json", cell["export_manifest_sha256"]
    )
    export = json.loads(export_raw)
    expected = {
        "split": "dev",
        "gain_table": "linear_corrected",
        "n_queries": 4068,
        "trace_scope": "full-dev",
        "bootstrap_replicates": 10000,
        "trace_identity": trace["identity"],
        "max_length": cell["length"],
        "model_provenance": export["provenance"],
        "fp32_sha256": export["files"]["model.fp32.onnx"],
        "int8_sha256": export["files"]["model.int8.onnx"],
        "prefix_provenance": trace["contract"]["prefix"],
        "prefix_export_manifest_sha256": cell["export_manifest_sha256"],
        "operating_point": {
            "k": cell["k"],
            "max_length": cell["length"],
            "threads": 2,
            "precision_comparison": ["fp32", "int8"],
        },
    }
    if (
        trace["identity"] != api.student_digest(trace["contract"])
        or trace["contract"]["k_override"] != cell["k"]
        or Path(trace["contract"]["prefix"]["parent_path"]).resolve()
        != Path(cell["quantization"]["parent_trace"]).resolve()
        or any(report.get(k) != v for k, v in expected.items())
    ):
        fail("catalog gate trace/selected K/length/export/recipe metadata differs")
    if not isinstance(report.get("robust_catalog_gate", {}).get("passed"), bool) or not isinstance(
        report.get("proxy_endpoints_equivalent"), bool
    ):
        fail("catalog gate computation is incomplete; false verdicts are allowed")
    contract = {
        "trace_identity": trace["identity"],
        "trace_manifest_sha256": hashlib.sha256(trace_raw).hexdigest(),
        "pairs_sha256": trace["pairs_sha256"],
        "export_manifest_sha256": cell["export_manifest_sha256"],
    }
    identity = api.student_digest(contract)
    private = trace_path.parent / "prefix-gate-inputs" / identity[:20]
    if (
        report.get("prefix_gate_input_identity") != identity
        or Path(report.get("prefix_gate_input_path", "")).resolve() != private.resolve()
        or Path(report.get("prefix_gate_export_path", "")).resolve()
        != (private / "export").resolve()
        or metadata.read(private / "inputs.json") != {"identity": identity, "contract": contract}
    ):
        fail("catalog gate private input identity/paths differ")
    if (
        metadata.raw(private / "trace.json") != trace_raw
        or metadata.raw(private / "export/manifest.json", cell["export_manifest_sha256"])
        != export_raw
    ):
        fail("catalog private trace/export metadata differs")
    return key, pin["sha256"]


def finalize(request_path, output):
    output = Path(output).resolve()
    if output.exists():
        fail("refusing existing finalization output")
    if output.suffix.lower() != ".json":
        fail("new output must be a JSON manifest")
    api, metadata = assembly_api(), None
    metadata = Metadata(api)
    request = metadata.read(request_path)
    if (
        request.get("format") != "esci-grid-evidence-finalization-request-v1"
        or len(request.get("a_scores", [])) != 9
        or len(request.get("catalog_gates", [])) != 18
    ):
        fail("exact9 A and18 catalog records required")
    pins = [request.get("staging"), *request["a_scores"], *request["catalog_gates"]]
    paths = [required_pin(api, pin) for pin in pins]
    if len(set(paths)) != len(paths) or Path(request_path).resolve() in paths:
        fail("duplicate or aliased evidence input paths")
    staging = metadata.read(request["staging"]["path"], request["staging"]["sha256"])
    plan, summary = validate_staging(staging, metadata)
    protected_roots = [Path(c["bundle"]) for c in staging["cells"]] + [
        Path(c["quantization"][k]) for c in staging["cells"] for k in ("trace", "parent_trace")
    ]
    protected_roots += [Path(plan["runtime_repo"]) / k for k in ("src", "scripts")]
    protected_roots += [Path(plan["data_root"]) / "artifacts/student/operating-a"] + [
        Path(e["path"]) for e in plan["exports"].values()
    ]
    if output in paths or any(output.is_relative_to(p.resolve()) for p in protected_roots):
        fail("output aliases protected runtime, receipt or asset input")
    a_records, b_records = {}, {}
    for pin in request["a_scores"]:
        key, value = a_pair(pin, request["staging"], staging, plan, summary, metadata)
        if key in a_records:
            fail("duplicate A inference condition")
        a_records[key] = value
    for pin in request["catalog_gates"]:
        key, value = catalog_pair(pin, staging, plan, metadata)
        if key in b_records:
            fail("duplicate catalog paired condition")
        b_records[key] = value
    if set(a_records) != {(k, length) for _, k, length, _ in api.COORDINATES} or set(b_records) != {
        (u, k, length) for u, k, length, _ in api.COORDINATES
    }:
        fail("missing fixed-grid proof conditions")
    filled = copy.deepcopy(staging)
    for cell in filled["cells"]:
        cell["a"] = a_records[(cell["k"], cell["length"])][cell["precision"]]
        cell["quantization"]["sha256"] = b_records[(cell["upstream"], cell["k"], cell["length"])]
    if metadata.raw(__file__) != LOADED_SOURCE:
        fail("finalizer changed after import")
    filled["evidence_finalization"] = {
        "status": "populated_pending_core_validation",
        "request_sha256": metadata.sources[Path(request_path).resolve().as_posix()],
        "staging_sha256": request["staging"]["sha256"],
        "source_hashes": metadata.sources,
        "scope": "metadata mapping only; numeric caches/model bytes/coverage/statistics must still be checked by core aggregate; no model choice or gate verdict changed",
        "next": "REPLAN operating-grid against this NEW frozen manifest before all36 timing jobs",
    }
    metadata.check()
    raw = (json.dumps(filled, indent=2, allow_nan=False) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + "." + uuid.uuid4().hex + ".part")
    try:
        temporary.write_bytes(raw)
        metadata.check()
        if output in {Path(p).resolve() for p in metadata.sources}:
            fail("output would replace a protected input")
        try:
            os.link(temporary, output)
        except FileExistsError:
            fail("refusing existing finalization output")
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "status": "populated_pending_core_validation",
        "output": str(output),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "cells": 36,
        "a_conditions": 9,
        "catalog_conditions": 18,
        "next": "replan timing against this exact output",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = finalize(args.request, args.out)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps({"status": "refused", "reason": str(error)}))
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
