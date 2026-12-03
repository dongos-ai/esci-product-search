"""Plan36 single-process bundle builds and assemble checked staging metadata.

Plan/stage use the standard library only. Only explicit build-one may load a bundle.
No inference scores, relevance labels, selection arithmetic or gate outcomes are produced.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import os
import re
import sys
import uuid
from pathlib import Path

LOADED_SOURCE = Path(__file__).read_bytes()
UNPINNED = object()
COORDINATES = tuple(itertools.product(("ltr", "no_ltr"), (10, 20, 50), (32, 64, 128), ("fp32", "int8")))
REFERENCES = {"teacher": ("A", "L6-teacher"), "l4": ("A", "L4-readme-s2"), "bm25_b": ("B", "B-bm25")}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def student_digest(value):
    """Exact frozen student._digest encoding, separate from grid/receipt identities."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exact_sha256(value, label):
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a 64 lowercase hex SHA256 string")
    return value


def require_request_pins(request):
    """Draft nulls are not approved inputs; later measurement placeholders live elsewhere."""
    pins = [(name + ".sha256", request.get(name), "sha256") for name in ("selection", "parents", "prefixes")]
    exports, references = request.get("exports"), request.get("references")
    pins.extend((f"exports.{length}.manifest_sha256", exports.get(length) if isinstance(exports, dict) else None, "manifest_sha256")
                for length in ("32", "64", "128"))
    pins.extend((f"references.{role}.{key}", references.get(role) if isinstance(references, dict) else None, key)
                for role in REFERENCES for key in ("sha256", "sidecar_sha256"))
    for label, record, key in pins:
        exact_sha256(record.get(key) if isinstance(record, dict) else None, label)


def capture(path, expected=UNPINNED, sources=None):
    if expected is not UNPINNED:
        exact_sha256(expected, "expected input checksum")
    path = Path(path).resolve()
    if "sealed" in path.parts or path.name == "us_test_qrels.parquet":
        raise ValueError("assembly must never read sealed labels")
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("only small JSON/source metadata can be captured")
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if expected is not UNPINNED and checksum != expected:
        raise ValueError(f"input source checksum differs: {path}")
    if sources is not None:
        if path.as_posix() in sources and sources[path.as_posix()] != checksum:
            raise ValueError("input changed between metadata captures")
        sources[path.as_posix()] = checksum
    return raw


def read(path, expected=UNPINNED, sources=None):
    def refuse(value):
        raise ValueError(f"nonfinite JSON metadata: {value}")

    return json.loads(capture(path, expected, sources), parse_constant=refuse)


def unchanged(sources):
    for name, checksum in sources.items():
        if sha(name) != checksum:
            raise ValueError(f"assembly input source changed: {name}")


def immutable(path, value):
    """Atomic create; concurrent or resumed writers may only publish identical bytes."""
    path = Path(path).resolve()
    raw = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    temporary.write_bytes(raw)
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != raw:
                raise ValueError(f"refusing another immutable assembly output: {path}") from None
    finally:
        temporary.unlink(missing_ok=True)


def asset(root, relative):
    root, relative = Path(root).resolve(), str(relative)
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or ".." in Path(relative).parts or not path.is_relative_to(root):
        raise ValueError("unsafe parent bundle asset")
    return path


def upstream_identity(manifest, *, delete_ltr=False):
    """Same metadata projection as operating_grid_evidence.upstream_identity."""
    settings = dict(manifest["settings"])
    scorer = settings.pop("scorer", None)
    settings.pop("scorer_quantized", None)
    settings.pop("rerank_k", None)
    ltr = settings.pop("ltr", None) if delete_ltr else None
    sidecar = Path(ltr).with_suffix(".json").as_posix() if ltr in manifest["assets"] else None
    assets = {name: checksum for name, checksum in manifest["assets"].items()
              if not (scorer and name.startswith(scorer.rstrip("/") + "/"))
              and not (ltr and (name == ltr or name == sidecar or name.startswith(ltr.rstrip("/") + "/")))}
    return digest({"settings": settings, "assets": assets})


def bundle_metadata(path, expected, sources=None):
    manifest = read(Path(path) / "manifest.json", expected, sources)
    if (manifest.get("schema_version") != 1 or not manifest.get("assets")
        or manifest.get("bundle_id") != digest({"assets": manifest["assets"], "settings": manifest["settings"]})[:24]):
        raise ValueError("bundle metadata identity differs from assets/settings")
    for name, checksum in manifest["assets"].items():
        asset(path, name)
        if not isinstance(checksum, str) or re.fullmatch("[0-9a-f]{64}", checksum) is None:
            raise ValueError("bundle has invalid asset checksums")
    return manifest


def selected(request, sources):
    receipt = read(request["selection"]["path"], request["selection"]["sha256"], sources)
    if (receipt.get("format") != "esci-student-checkpoint-selection-v1"
        or receipt.get("status") != "complete" or receipt.get("split") != "dev"
        or receipt.get("gain_table") != "linear_corrected" or receipt.get("n_queries") != 4068
        or receipt.get("canonical_backend") != "torch-cuda-fp32"
        or receipt.get("canonical_score_tag") != "cuda-fp32"
        or receipt.get("test_labels_read") is not False
        or receipt.get("bootstrap_replicates") != 10000 or receipt.get("bootstrap_seed") != 0
        or receipt.get("identity") != digest({k: v for k, v in receipt.items() if k not in ("identity", "generated_utc")})):
        raise ValueError("actual completed canonical checkpoint-selection receipt required")
    choice = receipt["choice"]
    variant, seed = choice["serving_variant"], choice["serving_seed"]
    if variant not in ("distilled", "label") or type(seed) is not int or seed not in (1, 2, 3):
        raise ValueError("unsupported selected original checkpoint")
    experiment = "original-hybrid-aug"
    system = f"L7-{'distilled' if variant == 'distilled' else 'label-twin'}-s{seed}-{experiment}-cuda-fp32"
    proof = receipt["sources"][system]
    summary_path = Path(request["data_root"]) / "models/L7" / f"{variant}-s{seed}-{experiment}/train_summary.json"
    summary = read(summary_path, proof["training_summary_sha256"], sources)
    recipe = summary["recipe"]
    if (summary.get("status") != "complete" or summary.get("smoke")
        or summary.get("fingerprint") != student_digest(recipe) or summary["fingerprint"] != proof["training_fingerprint"]
        or recipe != proof["recipe"] or summary["source_final"]["sha256"] != proof["checkpoint_sha256"]
        or any(summary.get(k) != v or recipe.get(k) != v for k, v in {"variant": variant, "seed": seed, "experiment": experiment}.items())
        or recipe.get("loss") != "margin-mse" or recipe.get("max_length") != 64 or recipe.get("template") != "tbc"):
        raise ValueError("selected summary differs from the receipt's complete original tbc/64 checkpoint")
    for relative, checksum in receipt["policy_sha256"].items():
        read(asset(request["runtime_repo"], relative), checksum, sources)
    return {"variant": variant, "seed": seed, "experiment": experiment,
            "training_fingerprint": summary["fingerprint"], "reason": choice.get("fallback_reason")}, summary


def prepare(request_path, output):
    output, sources = Path(output).resolve(), {}
    request = read(request_path, sources=sources)
    if request.get("format") != "esci-grid-assembly-request-v1":
        raise ValueError("unknown assembly request format")
    require_request_pins(request)
    own = Path(__file__).resolve()
    if capture(own, sources=sources) != LOADED_SOURCE:
        raise ValueError("assembly helper changed after import")
    runtime = Path(request["runtime_repo"]).resolve()
    source_files = sorted((runtime / "src").rglob("*.py"))
    if not source_files or not Path(request["python"]).is_file():
        raise ValueError("actual runtime source and existing Python executable required")
    for path in source_files:
        capture(path, sources=sources)
    checkpoint, summary = selected(request, sources)
    parent_record = read(request["parents"]["path"], request["parents"]["sha256"], sources)
    if parent_record.get("format") != "esci-v1-pre-ce-parent-declaration-v1" or set(parent_record["parents"]) != {"ltr", "no_ltr"}:
        raise ValueError("the two declared actual no-CE parents are required")
    parents, parent_metas = parent_record["parents"], {}
    for upstream, parent in parents.items():
        manifest = bundle_metadata(parent["path"], parent["manifest_sha256"], sources)
        settings = manifest["settings"]
        if (manifest["bundle_id"] != parent["bundle_id"] or settings.get("scorer")
            or settings.get("template") != "tbc" or settings.get("rerank_k") != 50
            or settings.get("threads") != 2 or bool(settings.get("ltr")) != (upstream == "ltr")):
            raise ValueError("parent is not the declared exact TBC K50 upstream-only bundle")
        for name in ("products", "clusters", "lexical", "dense", "query_encoder", "fusion_selection"):
            relative = settings[name]
            asset(parent["path"], relative)
            if not any(n == relative or n.startswith(relative.rstrip("/") + "/") for n in manifest["assets"]):
                raise ValueError("parent setting is not covered by its asset map")
        if upstream == "ltr" and Path(settings["ltr"]).with_suffix(".json").as_posix() not in manifest["assets"]:
            raise ValueError("parent LTR model lacks its exact sidecar asset")
        parent_metas[upstream] = manifest
        parent["upstream_identity"] = upstream_identity(manifest)
    if upstream_identity(parent_metas["ltr"], delete_ltr=True) != upstream_identity(parent_metas["no_ltr"], delete_ltr=True):
        raise ValueError("the two parents differ beyond the deleted LTR model and sidecar")
    prefix_record = read(request["prefixes"]["path"], request["prefixes"]["sha256"], sources)
    prefixes = prefix_record["prefixes"]
    if (prefix_record.get("format") != "esci-v1-pre-ce-prefix-readiness-v1" or prefix_record.get("status") != "complete"
        or prefix_record.get("parents_sha256") != request["parents"]["sha256"]
        or len(prefixes) != 6 or {(p["upstream"], p["k"]) for p in prefixes} != set(itertools.product(("ltr", "no_ltr"), (10, 20, 50)))):
        raise ValueError("six exact parent-bound prefixes are required")
    for prefix in prefixes:
        parent = parents[prefix["upstream"]]
        trace = read(Path(prefix["path"]) / "trace.json", prefix["manifest_sha256"], sources)
        parent_trace = Path(parent["trace_path"]) / "trace.json"
        read(parent_trace, sources=sources)
        contract = trace["contract"]
        lineage = contract["prefix"]
        if (trace.get("identity") != student_digest(contract) or trace["identity"] != prefix["identity"]
            or trace.get("bundle_id") != parent["bundle_id"] or trace.get("pairs_sha256") != prefix["pairs_sha256"]
            or trace.get("n_pairs") != prefix["n_pairs"] or prefix["n_queries"] != 4068
            or contract.get("split") != "dev" or contract.get("k_override") != prefix["k"]
            or contract.get("n_queries") != 4068 or Path(lineage["parent_path"]).resolve() != Path(parent["trace_path"]).resolve()
            or lineage.get("parent_manifest_sha256") != sha(parent_trace)
            or lineage.get("parent_k") != 50 or lineage.get("selected_k") != prefix["k"] or lineage.get("document_template") != "tbc"):
            raise ValueError("prefix metadata differs from its exact declared parent/K/template")
    if set(request["exports"]) != {"32", "64", "128"}:
        raise ValueError("all three actual paired export lengths are required")
    for length, record in request["exports"].items():
        export = read(Path(record["path"]) / "manifest.json", record["manifest_sha256"], sources)
        kind = "trained_distilled_student" if checkpoint["variant"] == "distilled" else "trained_label_twin"
        expected = {"source": summary["source_final"]["sha256"], "provenance_kind": kind,
                    "opset": 17, "max_length": int(length), "reduce_range": False,
                    "code_sha256": sources[(runtime / "src/esci_search/student.py").as_posix()]}
        if (export.get("format") != "esci-student-onnx-v1" or export.get("contract") != expected
            or export.get("export_identity") != student_digest(expected) or export.get("max_length") != int(length)
            or export.get("template") != "tbc" or export.get("provenance", {}).get("training_fingerprint") != summary["fingerprint"]
            or not {"model.fp32.onnx", "model.int8.onnx", "tokenizer.json", "tokenizer_config.json"} <= export.get("files", {}).keys()):
            raise ValueError("actual paired export differs from selected checkpoint/cap/recipe")
        record["score_tag"] = "operating-grid-x" + record["manifest_sha256"][:20]
    if set(request["references"]) != set(REFERENCES):
        raise ValueError("explicit teacher/L4/BM25 dev references required")
    for key, (protocol, system) in REFERENCES.items():
        record = request["references"][key]
        sidecar = Path(request["data_root"]) / "runs" / protocol / "dev" / (system + ".json")
        metadata = read(sidecar, record["sidecar_sha256"], sources)
        if (record["system"] != system or metadata.get("system") != system or metadata.get("protocol") != protocol
            or metadata.get("split") != "dev" or metadata.get("sha256") != record["sha256"]):
            raise ValueError("explicit development reference differs from its actual sidecar")
    plan = {"format": "esci-grid-assembly-plan-v1", "checkpoint": checkpoint,
            "request": str(Path(request_path).resolve()),
            "checkpoint_selection": request["selection"], "runtime_repo": str(runtime),
            "data_root": str(Path(request["data_root"]).resolve()), "bundle_output": str(Path(request["bundle_output"]).resolve()),
            "gate_output": str(Path(request["gate_output"]).resolve()), "parents": parents, "prefixes": prefixes,
            "exports": request["exports"], "references": request["references"], "source_hashes": sources,
            "helper": str(own), "helper_sha256": hashlib.sha256(LOADED_SOURCE).hexdigest(), "tasks": []}
    for upstream, k, length, precision in COORDINATES:
        task_id = f"{upstream}-k{k}-l{length}-{precision}"
        plan["tasks"].append({"task_id": task_id, "upstream": upstream, "k": k, "length": length, "precision": precision,
            "argv": [request["python"], str(own), "build-one", "--plan", str(output / "plan.json"), "--task-id", task_id]})
    plan["identity"] = digest(plan)
    unchanged(sources)
    immutable(output / "plan.json", plan)
    return plan


def checked_plan(path):
    plan = read(path)
    if (plan.get("format") != "esci-grid-assembly-plan-v1" or plan.get("identity") != digest({k: v for k, v in plan.items() if k != "identity"})
        or plan.get("helper_sha256") != hashlib.sha256(LOADED_SOURCE).hexdigest()
        or Path(plan["helper"]).resolve() != Path(__file__).resolve()
        or {(t["upstream"], t["k"], t["length"], t["precision"]) for t in plan["tasks"]} != set(COORDINATES)
        or len(plan["tasks"]) != 36):
        raise ValueError("assembly plan identity/source/fixed coordinates changed")
    unchanged(plan["source_hashes"])
    if prepare(plan["request"], Path(path).parent) != plan:
        raise ValueError("assembly plan differs from the captured actual request")
    return plan


def free_gib():
    if os.name != "nt":
        raise RuntimeError("actual bundle workers require the native Windows resource guard")
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]
    info = Memory()
    info.length = ctypes.sizeof(info)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise ctypes.WinError()
    return info.free / 1024**3


def configure_resources():
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS"):
        os.environ[name] = "2"
    os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from esci_search import loadtest
    cap, affinity = loadtest.cap_memory(12), loadtest.pin(list(range(14)))
    if not cap.get("enforced") or affinity != list(range(14)):
        raise RuntimeError("native12GiB cap/affinity0-13 was not enforced")
    return {"cap": cap, "affinity": affinity, "threads": 2}


def build_api():
    from types import SimpleNamespace

    from esci_search import operating_grid, operating_grid_evidence, serving, student
    return SimpleNamespace(grid=operating_grid, evidence=operating_grid_evidence, serving=serving, student=student)


def verify_built(plan, task, receipt, sources=None):
    if (receipt.get("format") != "esci-grid-bundle-build-v1" or receipt.get("status") != "complete"
        or receipt.get("plan_identity") != plan["identity"] or receipt.get("task_id") != task["task_id"]
        or receipt.get("source_hashes") != plan["source_hashes"]
        or receipt.get("identity") != digest({k: v for k, v in receipt.items() if k != "identity"})):
        raise ValueError("bundle build receipt identity/dependencies differ")
    target = Path(receipt["bundle"]).resolve()
    if target.parent != Path(plan["bundle_output"]).resolve():
        raise ValueError("built bundle is outside its declared output")
    manifest = bundle_metadata(target, receipt["bundle_manifest_sha256"], sources)
    parent = plan["parents"][task["upstream"]]
    settings = manifest["settings"]
    export = plan["exports"][str(task["length"]) ]
    if (manifest["bundle_id"] != receipt["bundle_id"] or target.name != receipt["bundle_id"]
        or upstream_identity(manifest) != parent["upstream_identity"] or settings.get("rerank_k") != task["k"]
        or settings.get("scorer_quantized") is not (task["precision"] == "int8")
        or receipt.get("export_manifest_sha256") != export["manifest_sha256"]):
        raise ValueError("built bundle differs from exact upstream parent/export/coordinate identity")
    scorer = asset(target, settings["scorer"])
    copied = read(scorer / "manifest.json", export["manifest_sha256"], sources)
    expected_scorer = {settings["scorer"] + "/" + n: h for n, h in copied["files"].items()}
    expected_scorer[settings["scorer"] + "/manifest.json"] = export["manifest_sha256"]
    if {n: h for n, h in manifest["assets"].items() if n.startswith(settings["scorer"] + "/")} != expected_scorer:
        raise ValueError("actual scorer graph/tokenizer bytes differ from the paired export")
    return manifest


def build_one(plan_path, task_id):
    plan = checked_plan(plan_path)
    matches = [t for t in plan["tasks"] if t["task_id"] == task_id]
    if len(matches) != 1:
        raise ValueError("unknown single-cell task")
    task = matches[0]
    sys.path.insert(0, str(Path(plan["runtime_repo"]) / "src"))
    os.environ["ESCI_DATA"] = plan["data_root"]
    resources = configure_resources()
    if free_gib() < 14:
        return {"status": "waiting_memory", "task_id": task_id, "resources": resources}
    api = build_api()
    if api.grid.config.REPO_ROOT.resolve() != Path(plan["runtime_repo"]).resolve():
        raise ValueError("bundle worker imported another runtime checkout")
    proof_path = Path(plan_path).parent / "receipts" / (task_id + ".json")
    if proof_path.exists():
        receipt = read(proof_path)
        manifest = verify_built(plan, task, receipt)
        if api.serving.verify_bundle(receipt["bundle"]) != manifest:
            raise ValueError("built bundle changed during actual asset validation")
        unchanged(plan["source_hashes"])
        return receipt
    api.evidence.selected_training(plan["checkpoint"], api.grid.Snapshot(), plan["checkpoint_selection"])
    parent = plan["parents"][task["upstream"]]
    manifest = bundle_metadata(parent["path"], parent["manifest_sha256"])
    if api.serving.verify_bundle(parent["path"]) != manifest:
        raise ValueError("actual parent assets differ from captured metadata")
    export = plan["exports"][str(task["length"])]
    api.student.validate_export(export["path"])
    settings = manifest["settings"]
    result = api.serving.build_bundle(
        lexical=asset(parent["path"], settings["lexical"]),
        ltr_model=asset(parent["path"], settings["ltr"]) if settings.get("ltr") else None,
        dense=asset(parent["path"], settings["dense"]), query_encoder=asset(parent["path"], settings["query_encoder"]),
        fusion=asset(parent["path"], settings["fusion_selection"]), scorer=Path(export["path"]),
        retrieve_k=settings["retrieve_k"], fuse_k=settings["fuse_k"], rerank_k=task["k"],
        quantized=task["precision"] == "int8", output=Path(plan["bundle_output"]))
    raw = capture(Path(result) / "manifest.json")
    built = json.loads(raw)
    receipt = {"format": "esci-grid-bundle-build-v1", "status": "complete", "plan_identity": plan["identity"],
               "task_id": task_id, "source_hashes": plan["source_hashes"], "bundle": str(Path(result).resolve()),
               "bundle_id": built["bundle_id"], "bundle_manifest_sha256": hashlib.sha256(raw).hexdigest(),
               "export_manifest_sha256": export["manifest_sha256"], "resources": resources}
    receipt["identity"] = digest(receipt)
    verify_built(plan, task, receipt)
    if api.serving.verify_bundle(result) != built:
        raise ValueError("built actual assets changed during publication checks")
    unchanged(plan["source_hashes"])
    if sha(Path(result) / "manifest.json") != receipt["bundle_manifest_sha256"]:
        raise ValueError("built manifest changed before receipt publication")
    immutable(proof_path, receipt)
    return receipt


def stage(plan_path, output):
    plan = checked_plan(plan_path)
    sources = dict(plan["source_hashes"])
    sources[Path(plan_path).resolve().as_posix()] = sha(plan_path)
    cells = []
    for task in plan["tasks"]:
        path = Path(plan_path).parent / "receipts" / (task["task_id"] + ".json")
        receipt = read(path, sources=sources)
        manifest = verify_built(plan, task, receipt, sources)
        export = plan["exports"][str(task["length"])]
        name = "distilled" if plan["checkpoint"]["variant"] == "distilled" else "label-twin"
        system = (f"L7-{name}-s{plan['checkpoint']['seed']}-original-hybrid-aug-onnx-l{task['length']}"
                  f"-b{task['k']}-{task['precision']}-{export['score_tag']}")
        prefix = next(p for p in plan["prefixes"] if (p["upstream"], p["k"]) == (task["upstream"], task["k"]))
        cell = {k: task[k] for k in ("upstream", "k", "length", "precision")}
        cell.update(bundle=receipt["bundle"], bundle_id=manifest["bundle_id"], bundle_manifest_sha256=receipt["bundle_manifest_sha256"],
                    checkpoint=plan["checkpoint"]["training_fingerprint"], export_manifest_sha256=export["manifest_sha256"])
        cell["cell_id"] = digest({k: cell[k] for k in ("upstream", "k", "length", "precision", "bundle_id", "checkpoint")})[:24]
        cell["a"] = {"system": system, "sha256": None, "sidecar_sha256": None, "proof": None,
                     "proof_sha256": None, "export_manifest_sha256": export["manifest_sha256"]}
        cell["quantization"] = {"parent_trace": plan["parents"][task["upstream"]]["trace_path"], "trace": prefix["path"],
            "path": str(Path(plan["gate_output"]) / task["upstream"] / f"k{task['k']}-l{task['length']}.json"), "sha256": None}
        cells.append(cell)
    for key, (protocol, system) in REFERENCES.items():
        numeric = Path(plan["data_root"]) / "runs" / protocol / "dev" / (system + ".parquet")
        if sha(numeric) != plan["references"][key]["sha256"]:
            raise ValueError("actual development reference bytes differ from the explicit request")
    parent = plan["parents"]["ltr"]
    meta = bundle_metadata(parent["path"], parent["manifest_sha256"])
    cluster_path = asset(parent["path"], meta["settings"]["clusters"])
    result = {"format": "esci-operating-grid-inputs-v1", "checkpoint_selection": plan["checkpoint_selection"],
              "checkpoint": plan["checkpoint"], "references": plan["references"],
              "clusters": {"path": str(cluster_path), "sha256": meta["assets"][meta["settings"]["clusters"]]},
              "parent_bundles": {key: value["path"] for key, value in plan["parents"].items()}, "cells": cells,
              "assembly": {"status": "built_inputs_pending_measurements", "plan_identity": plan["identity"],
                           "plan_path": str(Path(plan_path).resolve()), "source_hashes": sources}}
    unchanged(sources)
    immutable(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    plan = actions.add_parser("plan")
    plan.add_argument("--request", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    build = actions.add_parser("build-one")
    build.add_argument("--plan", type=Path, required=True)
    build.add_argument("--task-id", required=True)
    final = actions.add_parser("stage")
    final.add_argument("--plan", type=Path, required=True)
    final.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = prepare(args.request, args.out) if args.action == "plan" else (
            build_one(args.plan, args.task_id) if args.action == "build-one" else stage(args.plan, args.out))
    except FileNotFoundError as error:
        print(json.dumps({"status": "pending_inputs", "reason": str(error)}))
        return 3
    except (ValueError, RuntimeError) as error:
        print(json.dumps({"status": "refused", "reason": str(error)}))
        return 2
    print(json.dumps({"status": result.get("status", "planned"), "scope": "bundle assembly only; no measurement outcome"}))
    return 3 if result.get("status") == "waiting_memory" else 0


if __name__ == "__main__":
    raise SystemExit(main())
