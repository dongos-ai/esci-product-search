"""Metadata-only assembly fixtures; no model, label or actual bundle load."""

import builtins
import copy
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def student_digest(value):
    """Fixture encoding from frozen student._digest; grid/receipt encoding stays spaced."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": sha(path)}


def module():
    path = Path(__file__).with_name("assemble_grid.py")
    assert path.is_file(), "grid assembly helper is missing"
    spec = importlib.util.spec_from_file_location("assemble_grid", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def inputs(tmp_path):
    runtime, data = tmp_path / "runtime", tmp_path / "data"
    student_code = runtime / "src/esci_search/student.py"
    student_code.parent.mkdir(parents=True)
    student_code.write_bytes(b"synthetic source; never imported")
    policy_names = ("student_prospective_selection", "student_scoring_prospective_policy",
                    "operating_point_prospective_policy")
    policies = {"results/" + n + ".json": write(runtime / "results" / (n + ".json"), {})["sha256"]
                for n in policy_names}
    recipe = {"variant": "distilled", "seed": 2, "experiment": "original-hybrid-aug",
              "loss": "margin-mse", "max_length": 64, "template": "tbc",
              "code_sha256": sha(student_code)}
    summary = {"status": "complete", "variant": "distilled", "seed": 2,
               "experiment": "original-hybrid-aug", "recipe": recipe,
               "fingerprint": student_digest(recipe), "source_final": {"sha256": "c" * 64}}
    training = data / "models/L7/distilled-s2-original-hybrid-aug/train_summary.json"
    write(training, summary)
    canonical = "L7-distilled-s2-original-hybrid-aug-cuda-fp32"
    receipt = {"format": "esci-student-checkpoint-selection-v1", "status": "complete",
               "split": "dev", "gain_table": "linear_corrected", "n_queries": 4068,
               "canonical_backend": "torch-cuda-fp32", "canonical_score_tag": "cuda-fp32",
               "test_labels_read": False, "bootstrap_replicates": 10000, "bootstrap_seed": 0,
               "policy_sha256": policies,
               "choice": {"serving_variant": "distilled", "serving_seed": 2, "fallback_reason": None},
               "sources": {canonical: {"training_fingerprint": summary["fingerprint"],
                                        "checkpoint_sha256": "c" * 64,
                                        "training_summary_sha256": sha(training), "recipe": recipe}},
               "source_hashes": {str(training): sha(training)}}
    receipt["identity"] = digest(receipt)
    selection = write(tmp_path / "selected.json", receipt)
    exports = {}
    for length in (32, 64, 128):
        contract = {"source": "c" * 64, "provenance_kind": "trained_distilled_student",
                    "opset": 17, "max_length": length, "reduce_range": False,
                    "code_sha256": sha(student_code)}
        record = {"format": "esci-student-onnx-v1", "max_length": length, "opset": 17,
                  "contract": contract, "export_identity": student_digest(contract), "template": "tbc",
                  "provenance": {"kind": "trained_distilled_student",
                                 "source_identity": {"sha256": "c" * 64},
                                 "training_fingerprint": summary["fingerprint"], "seed": 2},
                  "files": {n: hashlib.sha256(n.encode()).hexdigest() for n in (
                      "model.fp32.onnx", "model.int8.onnx", "tokenizer.json", "tokenizer_config.json")}}
        path = tmp_path / f"exports/l{length}/manifest.json"
        exports[str(length)] = {"path": str(path.parent), "manifest_sha256": write(path, record)["sha256"]}
    parents = {}
    parent_metas = {}
    for upstream in ("ltr", "no_ltr"):
        path = tmp_path / "parents" / upstream
        assets = {n: hashlib.sha256(n.encode()).hexdigest() for n in (
            "products.parquet", "clusters.parquet", "lexical/manifest.json", "dense/manifest.json",
            "query_encoder/manifest.json", "fusion-selection.json")}
        settings = {"lexical": "lexical", "dense": "dense", "query_encoder": "query_encoder",
                    "fusion_selection": "fusion-selection.json", "products": "products.parquet",
                    "clusters": "clusters.parquet", "threads": 2, "retrieve_k": 500,
                    "fuse_k": 200, "rerank_k": 50, "template": "tbc"}
        if upstream == "ltr":
            settings["ltr"] = "ltr/lexical-s2.txt"
            assets.update({"ltr/lexical-s2.txt": "d" * 64, "ltr/lexical-s2.json": "e" * 64})
        manifest = {"schema_version": 1, "settings": settings, "assets": assets,
                    "bundle_id": digest({"settings": settings, "assets": assets})[:24]}
        parent_metas[upstream] = manifest
        parents[upstream] = {"path": str(path), "bundle_id": manifest["bundle_id"],
                             "manifest_sha256": write(path / "manifest.json", manifest)["sha256"],
                             "trace_path": str(tmp_path / "traces" / upstream)}
    parent_record = write(tmp_path / "parents.json", {
        "format": "esci-v1-pre-ce-parent-declaration-v1", "parents": parents})
    prefixes = []
    for upstream, k in itertools.product(("ltr", "no_ltr"), (10, 20, 50)):
        parent = parents[upstream]
        root_contract = {"split": "dev", "k_override": 50, "n_queries": 4068,
                         "bundle_path": parent["path"]}
        parent_trace = {"contract": root_contract, "identity": student_digest(root_contract),
                        "bundle_id": parent["bundle_id"], "pairs_sha256": "f" * 64}
        parent_sha = write(Path(parent["trace_path"]) / "trace.json", parent_trace)["sha256"]
        contract = {**root_contract, "k_override": k, "prefix": {
            "parent_path": parent["trace_path"], "parent_manifest_sha256": parent_sha,
            "parent_k": 50, "selected_k": k, "document_template": "tbc"}}
        trace = {"format": "esci-serving-trace-v1", "contract": contract,
                 "identity": student_digest(contract), "bundle_id": parent["bundle_id"],
                 "pairs_sha256": "f" * 64, "n_pairs": 4068 * k}
        path = tmp_path / "prefixes" / f"{upstream}-k{k}"
        prefixes.append({"upstream": upstream, "k": k, "path": str(path),
                         "manifest_sha256": write(path / "trace.json", trace)["sha256"],
                         "identity": trace["identity"], "pairs_sha256": "f" * 64,
                         "n_pairs": trace["n_pairs"], "n_queries": 4068})
    prefix_record = write(tmp_path / "prefixes.json", {
        "format": "esci-v1-pre-ce-prefix-readiness-v1", "status": "complete",
        "parents_sha256": parent_record["sha256"], "prefixes": prefixes})
    refs = {}
    for key, protocol, system in (("teacher", "A", "L6-teacher"),
                                  ("l4", "A", "L4-readme-s2"), ("bm25_b", "B", "B-bm25")):
        path = data / "runs" / protocol / "dev" / (system + ".json")
        run = path.with_suffix(".parquet")
        run.parent.mkdir(parents=True, exist_ok=True)
        run.write_bytes(b"synthetic numeric reference never parsed")
        refs[key] = {"system": system, "sha256": sha(run),
                     "sidecar_sha256": write(path, {"system": system, "protocol": protocol,
                                                    "split": "dev", "sha256": sha(run)})["sha256"]}
    request = {"format": "esci-grid-assembly-request-v1", "runtime_repo": str(runtime),
               "data_root": str(data), "python": sys.executable, "selection": selection,
               "parents": parent_record, "prefixes": prefix_record, "exports": exports,
               "references": refs, "bundle_output": str(tmp_path / "built"),
               "gate_output": str(tmp_path / "paired-gates")}
    request_path = tmp_path / "request.json"
    write(request_path, request)
    return request_path, tmp_path / "assembly", request, parent_metas


def test_selected_accepts_compact_frozen_student_recipe_identity(inputs):
    _, _, value, _ = inputs
    checkpoint, summary = module().selected(value, {})
    assert checkpoint["training_fingerprint"] == summary["fingerprint"]
    assert summary["fingerprint"] != digest(summary["recipe"])


def test_identity_encodings_match_frozen_producers_and_literal_input_bytes():
    from esci_search import operating_grid, student

    value = {"max_length": 64, "seed": 3, "template": "tbc"}
    # Golden SHA256 of literal compact/spaced JSON bytes, not the fixture serializer.
    compact = "b2aafe0bd14a483139adcf7cde9c70c7f89b5a06ccc1e6d04edbafc6badb2eb2"
    spaced = "e2e4e4b8c7e6485cbef388ab559337907df89a3e3465949692611bb470ce73b0"
    assert module().student_digest(value) == student._digest(value) == compact
    assert module().digest(value) == operating_grid.digest(value) == spaced


def test_selected_rejects_self_consistent_wrong_spaced_recipe_identity(inputs):
    _, _, value, _ = inputs
    path = Path(value["selection"]["path"])
    receipt = json.loads(path.read_bytes())
    system = next(iter(receipt["sources"]))
    training = Path(next(iter(receipt["source_hashes"])))
    summary = json.loads(training.read_bytes())
    summary["fingerprint"] = digest(summary["recipe"])
    summary_pin = write(training, summary)
    receipt["sources"][system].update(
        training_fingerprint=summary["fingerprint"], training_summary_sha256=summary_pin["sha256"])
    receipt["source_hashes"][str(training)] = summary_pin["sha256"]
    receipt["identity"] = digest({k: v for k, v in receipt.items() if k != "identity"})
    value["selection"] = write(path, receipt)
    with pytest.raises(ValueError, match="selected summary"):
        module().selected(value, {})


@pytest.mark.parametrize("producer", ["prefix", "export"])
def test_plan_rejects_rehashed_wrong_spaced_student_identity(inputs, producer):
    request, output, value, _ = inputs
    if producer == "export":
        record = value["exports"]["32"]
        path = Path(record["path"]) / "manifest.json"
        export = json.loads(path.read_bytes())
        export["export_identity"] = digest(export["contract"])
        record["manifest_sha256"] = write(path, export)["sha256"]
    else:
        record = value["prefixes"]
        prefixes = json.loads(Path(record["path"]).read_bytes())
        prefix = prefixes["prefixes"][0]
        path = Path(prefix["path"]) / "trace.json"
        trace = json.loads(path.read_bytes())
        trace["identity"] = digest(trace["contract"])
        prefix.update(identity=trace["identity"], manifest_sha256=write(path, trace)["sha256"])
        record["sha256"] = write(Path(record["path"]), prefixes)["sha256"]
    write(request, value)
    with pytest.raises(ValueError, match=producer):
        module().prepare(request, output)
    assert not output.exists()


def test_plan_is_stdlib_only_and_has36_exact_single_cell_commands(inputs, monkeypatch):
    request, output, _, _ = inputs
    m = module()
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name.split(".")[0] not in {"esci_search", "torch", "transformers", "polars", "numpy"}
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    plan = m.prepare(request, output)
    assert len(plan["tasks"]) == 36
    assert {(t["upstream"], t["k"], t["length"], t["precision"]) for t in plan["tasks"]} == set(
        itertools.product(("ltr", "no_ltr"), (10, 20, 50), (32, 64, 128), ("fp32", "int8")))
    assert all(t["argv"][2] == "build-one" for t in plan["tasks"])
    assert not list(Path(plan["bundle_output"]).glob("*"))
    assert m.prepare(request, output) == plan


def test_missing_or_wrong_actual_selected_export_refuses_plan(inputs):
    request, output, value, _ = inputs
    m = module()
    export_path = Path(value["exports"]["32"]["path"]) / "manifest.json"
    record = json.loads(export_path.read_bytes())
    record["contract"]["source"] = "b" * 64
    value["exports"]["32"]["manifest_sha256"] = write(export_path, record)["sha256"]
    write(request, value)
    with pytest.raises(ValueError, match="export"):
        m.prepare(request, output)
    Path(value["selection"]["path"]).unlink()
    with pytest.raises(FileNotFoundError):
        m.prepare(request, output)


@pytest.mark.parametrize("field", ["selection", "parents", "prefixes", "teacher_sidecar",
                                   "parent_manifest", "prefix_manifest"])
def test_explicit_null_declared_hash_never_disables_required_input_binding(inputs, field):
    request, output, value, _ = inputs
    m = module()
    prefix_path = Path(value["prefixes"]["path"])
    prefixes = json.loads(prefix_path.read_bytes())
    if field in ("selection", "prefixes"):
        value[field]["sha256"] = None
    elif field == "teacher_sidecar":
        value["references"]["teacher"]["sidecar_sha256"] = None
    elif field == "parents":
        value["parents"]["sha256"] = None
        prefixes["parents_sha256"] = None
        value["prefixes"]["sha256"] = write(prefix_path, prefixes)["sha256"]
    elif field == "parent_manifest":
        parent_path = Path(value["parents"]["path"])
        parents = json.loads(parent_path.read_bytes())
        parents["parents"]["ltr"]["manifest_sha256"] = None
        value["parents"]["sha256"] = write(parent_path, parents)["sha256"]
        prefixes["parents_sha256"] = value["parents"]["sha256"]
        value["prefixes"]["sha256"] = write(prefix_path, prefixes)["sha256"]
    else:
        prefixes["prefixes"][0]["manifest_sha256"] = None
        value["prefixes"]["sha256"] = write(prefix_path, prefixes)["sha256"]
    write(request, value)
    with pytest.raises(ValueError, match="SHA256"):
        m.prepare(request, output)
    assert not (output / "plan.json").exists()


REQUIRED_PINS = [
    (name, "sha256") for name in ("selection", "parents", "prefixes")
] + [
    ("exports", length, "manifest_sha256") for length in ("32", "64", "128")
] + [
    ("references", role, key)
    for role in ("teacher", "l4", "bm25_b") for key in ("sha256", "sidecar_sha256")
]


@pytest.mark.parametrize("field", REQUIRED_PINS, ids=lambda p: ".".join(p))
def test_request_hashes_fail_before_any_referenced_input_is_opened(inputs, monkeypatch, field):
    request, output, value, _ = inputs
    target = value
    for part in field[:-1]:
        target = target[part]
    target[field[-1]] = None
    write(request, value)
    m, original = module(), None
    original = m.capture

    def request_only(path, *args, **kwargs):
        if Path(path).resolve() != request.resolve():
            pytest.fail("invalid required pin reached a referenced input")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(m, "capture", request_only)
    with pytest.raises(ValueError, match="64 lowercase hex SHA256"):
        m.prepare(request, output)
    assert not output.exists()


@pytest.mark.parametrize("bad", [True, "", "A" * 64, "g" * 64, "a" * 63, "a" * 65])
def test_required_request_hash_has_exact_lowercase_hex_shape(inputs, bad):
    request, output, value, _ = inputs
    value["selection"]["sha256"] = bad
    write(request, value)
    with pytest.raises(ValueError, match="64 lowercase hex SHA256"):
        module().prepare(request, output)


def test_direct_selected_reader_cannot_treat_explicit_null_as_unpinned(inputs):
    _, _, value, _ = inputs
    value["selection"]["sha256"] = None
    with pytest.raises(ValueError, match="SHA256"):
        module().selected(value, {})


def test_capture_distinguishes_omitted_internal_pin_from_explicit_null(tmp_path):
    m = module()
    path = tmp_path / "metadata.json"
    path.write_bytes(b"{}")
    assert m.capture(path) == b"{}"
    with pytest.raises(ValueError, match="SHA256"):
        m.capture(path, None)


def test_memory_gate_precedes_any_actual_bundle_api(inputs, monkeypatch):
    request, output, _, _ = inputs
    m = module()
    plan = m.prepare(request, output)
    monkeypatch.setattr(m, "configure_resources", lambda: {"native": True})
    monkeypatch.setattr(m, "free_gib", lambda: 13.99)
    monkeypatch.setattr(m, "build_api", lambda *_: pytest.fail("bundle API loaded below RAM gate"))
    assert m.build_one(output / "plan.json", plan["tasks"][0]["task_id"])["status"] == "waiting_memory"
    assert not (output / "receipts").exists()


def built_fixture(m, plan, output, parents):
    for task in plan["tasks"]:
        record = copy.deepcopy(parents[task["upstream"]])
        source = Path(plan["exports"][str(task["length"])]["path"])
        record["settings"].update(scorer="scorer", scorer_quantized=task["precision"] == "int8",
                                  rerank_k=task["k"])
        export = json.loads((source / "manifest.json").read_bytes())
        record["assets"].update({"scorer/" + n: checksum for n, checksum in export["files"].items()})
        record["assets"]["scorer/manifest.json"] = sha(source / "manifest.json")
        record["bundle_id"] = digest({"settings": record["settings"], "assets": record["assets"]})[:24]
        target = Path(plan["bundle_output"]) / record["bundle_id"]
        write(target / "manifest.json", record)
        write(target / "scorer/manifest.json", export)
        receipt = {"format": "esci-grid-bundle-build-v1", "status": "complete",
                   "plan_identity": plan["identity"], "task_id": task["task_id"],
                   "source_hashes": plan["source_hashes"],
                   "bundle": str(target), "bundle_id": record["bundle_id"],
                   "bundle_manifest_sha256": sha(target / "manifest.json"),
                   "export_manifest_sha256": sha(source / "manifest.json")}
        receipt["identity"] = digest(receipt)
        write(output / "receipts" / (task["task_id"] + ".json"), receipt)


def test_stage_requiresall36_actual_receipts_and_generates_current_schema(inputs):
    request, output, _, parents = inputs
    m = module()
    plan = m.prepare(request, output)
    with pytest.raises(FileNotFoundError):
        m.stage(output / "plan.json", output / "staging.json")
    built_fixture(m, plan, output, parents)
    staged = m.stage(output / "plan.json", output / "staging.json")
    assert staged["format"] == "esci-operating-grid-inputs-v1" and len(staged["cells"]) == 36
    assert staged["checkpoint"]["seed"] == 2 and staged["checkpoint"]["reason"] is None
    first = staged["cells"][0]
    assert first["a"]["system"] == (
        "L7-distilled-s2-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x"
        + first["export_manifest_sha256"][:20])
    assert all(c["a"]["sha256"] is None and c["a"]["proof_sha256"] is None
               and c["quantization"]["sha256"] is None for c in staged["cells"])
    by_condition = {}
    for c in staged["cells"]:
        key = c["k"], c["length"], c["precision"]
        assert by_condition.setdefault(key, c["a"]) == c["a"]
    from esci_search import student

    assert first["a"]["system"] == student.score_system_name(
        "distilled", 2, experiment="original-hybrid-aug", export_metadata={"max_length": 32},
        batch_size=10, score_tag="operating-grid-x" + first["export_manifest_sha256"][:20])


@pytest.mark.parametrize("asset", ["products.parquet", "ltr/lexical-s2.json"])
def test_self_rehashed_wrong_parent_asset_identity_cannot_be_staged(inputs, asset):
    request, output, _, parents = inputs
    m = module()
    plan = m.prepare(request, output)
    built_fixture(m, plan, output, parents)
    task = plan["tasks"][0]
    proof = output / "receipts" / (task["task_id"] + ".json")
    receipt = json.loads(proof.read_bytes())
    bundle_manifest = Path(receipt["bundle"]) / "manifest.json"
    record = json.loads(bundle_manifest.read_bytes())
    record["assets"][asset] = "0" * 64
    record["bundle_id"] = digest({"settings": record["settings"], "assets": record["assets"]})[:24]
    write(bundle_manifest, record)
    receipt.update(bundle_id=record["bundle_id"], bundle_manifest_sha256=sha(bundle_manifest))
    receipt["identity"] = digest({k: v for k, v in receipt.items() if k != "identity"})
    write(proof, receipt)
    with pytest.raises(ValueError, match="upstream|parent|identity"):
        m.stage(output / "plan.json", output / "staging.json")


def test_source_drift_prevents_any_build_or_staging_reuse(inputs, monkeypatch):
    request, output, value, parents = inputs
    m = module()
    plan = m.prepare(request, output)
    built_fixture(m, plan, output, parents)
    Path(value["exports"]["64"]["path"]).joinpath("manifest.json").write_bytes(b"changed")
    monkeypatch.setattr(m, "configure_resources", lambda: pytest.fail("source drift reached resources"))
    with pytest.raises(ValueError, match="source|input"):
        m.build_one(output / "plan.json", plan["tasks"][0]["task_id"])
    with pytest.raises(ValueError, match="source|input"):
        m.stage(output / "plan.json", output / "staging.json")


def test_rehashed_plan_cannot_replace_the_actual_request_parent_or_output(inputs):
    request, output, _, _ = inputs
    m = module()
    plan = m.prepare(request, output)
    plan["bundle_output"] = str(output / "foreign-bundles")
    plan["identity"] = digest({k: v for k, v in plan.items() if k != "identity"})
    write(output / "plan.json", plan)
    with pytest.raises(ValueError, match="request|immutable|plan"):
        m.checked_plan(output / "plan.json")


@pytest.mark.parametrize("mutate", [False, True])
def test_one_worker_uses_exact_parent_arguments_and_checks_inputs_after_build(inputs, monkeypatch, mutate):
    request, output, value, parents = inputs
    m = module()
    plan = m.prepare(request, output)
    built_fixture(m, plan, output, parents)
    task = plan["tasks"][0]
    proof_path = output / "receipts" / (task["task_id"] + ".json")
    fixture_receipt = json.loads(proof_path.read_bytes())
    proof_path.unlink()
    calls = []

    def builder(**kwargs):
        parent = Path(plan["parents"]["ltr"]["path"])
        assert kwargs == {
            "lexical": parent / "lexical", "ltr_model": parent / "ltr/lexical-s2.txt",
            "dense": parent / "dense", "query_encoder": parent / "query_encoder",
            "fusion": parent / "fusion-selection.json", "scorer": Path(plan["exports"]["32"]["path"]),
            "retrieve_k": 500, "fuse_k": 200, "rerank_k": 10, "quantized": False,
            "output": Path(plan["bundle_output"]),
        }
        calls.append(kwargs)
        if mutate:
            Path(value["exports"]["32"]["path"]).joinpath("manifest.json").write_bytes(b"changed during build")
        return Path(fixture_receipt["bundle"])

    api = SimpleNamespace(
        grid=SimpleNamespace(config=SimpleNamespace(REPO_ROOT=Path(plan["runtime_repo"])), Snapshot=dict),
        evidence=SimpleNamespace(selected_training=lambda *_: None),
        student=SimpleNamespace(validate_export=lambda path: json.loads((Path(path) / "manifest.json").read_bytes())),
        serving=SimpleNamespace(build_bundle=builder,
                                verify_bundle=lambda path: json.loads((Path(path) / "manifest.json").read_bytes())),
    )
    monkeypatch.setenv("ESCI_DATA", "restore this test environment afterwards")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(m, "configure_resources", lambda: {"native": True})
    monkeypatch.setattr(m, "free_gib", lambda: 20)
    monkeypatch.setattr(m, "build_api", lambda: api)
    if mutate:
        with pytest.raises(ValueError, match="source|input"):
            m.build_one(output / "plan.json", task["task_id"])
        assert not proof_path.exists()
    else:
        result = m.build_one(output / "plan.json", task["task_id"])
        assert result["status"] == "complete" and proof_path.is_file()
        again = m.build_one(output / "plan.json", task["task_id"])
        assert again == result  # Completed reuse verifies assets but never rebuilds/loads an engine.
    assert len(calls) == 1


def test_staging_matches_actual_grid_reader_and_metadata_projections(inputs):
    grid = pytest.importorskip("esci_search.operating_grid")
    evidence = pytest.importorskip("esci_search.operating_grid_evidence")
    request, output, _, parents = inputs
    m = module()
    plan = m.prepare(request, output)
    built_fixture(m, plan, output, parents)
    staged = m.stage(output / "plan.json", output / "staging.json")
    actual = evidence.load_manifest(output / "staging.json", grid.Snapshot())
    assert actual == staged
    assert all(grid.cell_id(c) == c["cell_id"] for c in actual["cells"])
    assert all(m.upstream_identity(p) == evidence.upstream_identity(p) for p in parents.values())
