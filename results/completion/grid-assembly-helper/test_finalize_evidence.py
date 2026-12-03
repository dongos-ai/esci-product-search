"""Tiny metadata-only finalization fixtures; no models, judgments or numeric run reads."""

import builtins
import importlib.util
import itertools
import json
from pathlib import Path

import pytest
import test_assemble_grid as fixtures
from test_assemble_grid import built_fixture, digest, sha, student_digest, write
from test_assemble_grid import module as assembly_module

inputs = fixtures.inputs


def module():
    path = Path(__file__).with_name("finalize_evidence.py")
    assert path.is_file(), "metadata finalizer is missing"
    spec = importlib.util.spec_from_file_location("finalize_evidence", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_metadata_capture_distinguishes_internal_omission_from_explicit_null(tmp_path):
    m = module()
    metadata = m.Metadata(m.assembly_api())
    path = tmp_path / "metadata.json"
    path.write_bytes(b"{}")
    assert metadata.raw(path) == b"{}"
    with pytest.raises(ValueError, match="SHA256"):
        metadata.raw(path, None)


@pytest.fixture
def evidence(inputs):
    request, output, value, parents = inputs
    runtime = Path(value["runtime_repo"])
    producer = runtime / "src/esci_search/operating_grid_evidence.py"
    producer.write_bytes(b"synthetic producer source, never imported")
    assembly = assembly_module()
    plan = assembly.prepare(request, output)
    built_fixture(assembly, plan, output, parents)
    staged_path = output / "staging.json"
    staging = assembly.stage(output / "plan.json", staged_path)
    source_map = {
        p.relative_to(runtime).as_posix(): sha(p) for p in (runtime / "src").rglob("*.py")
    }
    selection = json.loads(Path(value["selection"]["path"]).read_bytes())
    summary = next(iter(selection["sources"].values()))
    a_records, b_records = [], []
    for k, length in itertools.product((10, 20, 50), (32, 64, 128)):
        cell = next(
            c
            for c in staging["cells"]
            if (c["upstream"], c["k"], c["length"], c["precision"]) == ("ltr", k, length, "fp32")
        )
        export_path = Path(cell["bundle"]) / "scorer/manifest.json"
        export = json.loads(export_path.read_bytes())
        contract = {
            "split": "dev",
            "k": k,
            "length": length,
            "threads": 2,
            "variant": "distilled",
            "seed": 2,
            "experiment": "original-hybrid-aug",
            "training_fingerprint": staging["checkpoint"]["training_fingerprint"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "export_manifest_sha256": sha(export_path),
            "score_tag": "operating-grid-x" + sha(export_path)[:20],
            "prepared_sha256": "a" * 64,
            "catalog_sha256": "b" * 64,
            "runtime_identity": {"all_source_sha256": source_map},
            "producer_sha256": sha(producer),
        }
        directory = (
            Path(value["data_root"]) / "artifacts/student/operating-a" / digest(contract)[:20]
        )
        directory.mkdir(parents=True)
        (directory / "grid-inputs.json").write_bytes(staged_path.read_bytes())
        (directory / "export").mkdir()
        (directory / "export/manifest.json").write_bytes(export_path.read_bytes())
        runs = {}
        protected = {
            str((directory / "grid-inputs.json").resolve()): sha(staged_path),
            str((directory / "export/manifest.json").resolve()): sha(export_path),
            str(producer.resolve()): sha(producer),
        }
        for precision in ("fp32", "int8"):
            c = next(
                c
                for c in staging["cells"]
                if c["k"] == k and c["length"] == length and c["precision"] == precision
            )
            system = c["a"]["system"]
            run = Path(value["data_root"]) / "runs/A/dev" / (system + ".parquet")
            run.parent.mkdir(parents=True, exist_ok=True)
            run.write_bytes(b"synthetic numeric run; finalizer must not read it")
            meta = {
                "system": system,
                "protocol": "A",
                "split": "dev",
                "sha256": sha(run),
                "n_queries": 4068,
                "model_ids": {
                    "training_fingerprint": contract["training_fingerprint"],
                    "checkpoint_sha256": export["files"]["model." + precision + ".onnx"],
                },
                "config": {
                    "training": summary["recipe"],
                    "batch_size": k,
                    "threads": 2,
                    "quantized": precision == "int8",
                    "batching": "one query at a time, product_id order",
                    "score_identity": "e" * 64,
                },
            }
            side = write(run.with_suffix(".json"), meta)
            runs[precision] = {
                "system": system,
                "sha256": sha(run),
                "sidecar_sha256": side["sha256"],
            }
            protected[str(run.resolve())] = runs[precision]["sha256"]
            protected[str(run.with_suffix(".json").resolve())] = side["sha256"]
        proof = {
            "format": "esci-operating-a-score-proof-v1",
            "status": "complete",
            "identity": digest(contract),
            "contract": contract,
            "origin_cell_id": cell["cell_id"],
            "initial_grid_inputs_sha256": sha(staged_path),
            "runs": runs,
            "source_hashes": protected,
        }
        proof_pin = write(directory / "proof.json", proof)
        result = {
            "status": "complete",
            "proof": proof_pin["path"],
            "proof_sha256": proof_pin["sha256"],
            "score_tag": contract["score_tag"],
            "export_manifest_sha256": sha(export_path),
            "runs": {
                p: {
                    **r,
                    "proof": proof_pin["path"],
                    "proof_sha256": proof_pin["sha256"],
                    "export_manifest_sha256": sha(export_path),
                }
                for p, r in runs.items()
            },
        }
        a_records.append(write(output / "quality/a-scores" / (cell["cell_id"] + ".json"), result))
    for upstream, k, length in itertools.product(("ltr", "no_ltr"), (10, 20, 50), (32, 64, 128)):
        cell = next(
            c
            for c in staging["cells"]
            if (c["upstream"], c["k"], c["length"], c["precision"]) == (upstream, k, length, "fp32")
        )
        trace_path = Path(cell["quantization"]["trace"]) / "trace.json"
        trace = json.loads(trace_path.read_bytes())
        export_path = Path(cell["bundle"]) / "scorer/manifest.json"
        export = json.loads(export_path.read_bytes())
        private_contract = {
            "trace_identity": trace["identity"],
            "trace_manifest_sha256": sha(trace_path),
            "pairs_sha256": trace["pairs_sha256"],
            "export_manifest_sha256": sha(export_path),
        }
        private = trace_path.parent / "prefix-gate-inputs" / student_digest(private_contract)[:20]
        write(
            private / "inputs.json",
            {"identity": student_digest(private_contract), "contract": private_contract},
        )
        (private / "trace.json").write_bytes(trace_path.read_bytes())
        (private / "export").mkdir()
        (private / "export/manifest.json").write_bytes(export_path.read_bytes())
        report = {
            "split": "dev",
            "gain_table": "linear_corrected",
            "n_queries": 4068,
            "trace_scope": "full-dev",
            "bootstrap_replicates": 10000,
            "trace_identity": trace["identity"],
            "empty_queries": 0,
            "max_length": length,
            "model_provenance": export["provenance"],
            "fp32_sha256": export["files"]["model.fp32.onnx"],
            "int8_sha256": export["files"]["model.int8.onnx"],
            "prefix_provenance": trace["contract"]["prefix"],
            "prefix_export_manifest_sha256": sha(export_path),
            "prefix_gate_input_path": str(private),
            "prefix_gate_input_identity": student_digest(private_contract),
            "prefix_gate_export_path": str(private / "export"),
            "operating_point": {
                "k": k,
                "max_length": length,
                "threads": 2,
                "precision_comparison": ["fp32", "int8"],
            },
            "robust_catalog_gate": {"passed": False},
            "proxy_endpoints_equivalent": False,
        }
        b_records.append(write(Path(cell["quantization"]["path"]), report))
    final_request = {
        "format": "esci-grid-evidence-finalization-request-v1",
        "staging": {"path": str(staged_path), "sha256": sha(staged_path)},
        "a_scores": a_records,
        "catalog_gates": b_records,
    }
    path = output / "finalization-request.json"
    write(path, final_request)
    return path, output / "frozen.json", final_request, staging


def test_complete_mapping_is_metadata_only_and_preserves_failed_verdicts(evidence, monkeypatch):
    path, target, request, staging = evidence
    read_bytes, original_import, path_open = Path.read_bytes, builtins.__import__, Path.open

    def metadata_only(p):
        assert p.suffix in (".json", ".py"), "non-metadata file read"
        return read_bytes(p)

    def no_models(name, *args, **kwargs):
        assert name.split(".")[0] not in {
            "torch",
            "transformers",
            "onnxruntime",
            "sentence_transformers",
            "polars",
            "numpy",
        }
        return original_import(name, *args, **kwargs)

    def metadata_open(p, mode="r", *args, **kwargs):
        if "r" in mode:
            assert p.suffix in (".json", ".py"), "non-metadata file opened"
        return path_open(p, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", metadata_only)
    monkeypatch.setattr(Path, "open", metadata_open)
    monkeypatch.setattr(builtins, "__import__", no_models)
    result = module().finalize(path, target)
    filled = json.loads(target.read_bytes())
    assert result["status"] == "populated_pending_core_validation"
    assert len(filled["cells"]) == 36 and filled["checkpoint"] == staging["checkpoint"]
    assert all(
        c["a"]["sha256"] and c["a"]["proof_sha256"] and c["quantization"]["sha256"]
        for c in filled["cells"]
    )
    assert all(
        c["a"]["system"] == before["a"]["system"]
        for c, before in zip(filled["cells"], staging["cells"], strict=True)
    )
    assert all(
        json.loads(Path(r["path"]).read_bytes())["robust_catalog_gate"]["passed"] is False
        for r in request["catalog_gates"]
    )
    with pytest.raises(ValueError, match="existing"):
        module().finalize(path, target)


@pytest.mark.parametrize(
    "change",
    [
        "null_pin",
        "missing_a",
        "duplicate_a",
        "duplicate_b",
        "partial_a",
        "wrong_export",
        "wrong_origin",
        "wrong_receipt",
        "gate_K",
        "gate_trace",
        "gate_export",
        "alias",
        "source_drift",
    ],
)
def test_incomplete_mismatched_or_aliased_evidence_never_publishes(evidence, change):
    path, target, request, staging = evidence
    if change == "null_pin":
        request["staging"]["sha256"] = None
    elif change == "missing_a":
        request["a_scores"].pop()
    elif change == "duplicate_a":
        request["a_scores"][-1] = request["a_scores"][0]
    elif change == "duplicate_b":
        request["catalog_gates"][-1] = request["catalog_gates"][0]
    elif change == "alias":
        request["catalog_gates"][0] = request["a_scores"][0]
    elif change == "source_drift":
        source = next(k for k in staging["assembly"]["source_hashes"] if k.endswith("student.py"))
        Path(source).write_bytes(b"changed")
    elif change.startswith("gate_"):
        pin = request["catalog_gates"][0]
        value = json.loads(Path(pin["path"]).read_bytes())
        if change == "gate_K":
            value["operating_point"]["k"] = 50
        if change == "gate_trace":
            value["trace_identity"] = "f" * 64
        if change == "gate_export":
            value["prefix_export_manifest_sha256"] = "a" * 64
        pin["sha256"] = write(Path(pin["path"]), value)["sha256"]
    else:
        pin = request["a_scores"][0]
        value = json.loads(Path(pin["path"]).read_bytes())
        if change == "partial_a":
            value["status"] = "partial"
        if change == "wrong_export":
            value["export_manifest_sha256"] = "a" * 64
        if change == "wrong_origin":
            value["runs"]["fp32"]["system"] = "another-system"
        if change == "wrong_receipt":
            value["proof"] = staging["checkpoint_selection"]["path"]
            value["proof_sha256"] = staging["checkpoint_selection"]["sha256"]
        pin["sha256"] = write(Path(pin["path"]), value)["sha256"]
    write(path, request)
    with pytest.raises((ValueError, FileNotFoundError)):
        module().finalize(path, target)
    assert not target.exists()


def test_source_change_at_publication_and_protected_new_output_are_refused(evidence, monkeypatch):
    path, target, _request, staging = evidence
    m = module()
    source = next(k for k in staging["assembly"]["source_hashes"] if k.endswith("student.py"))
    original = Path(source).read_bytes()
    check = m.Metadata.check

    def change_then_check(self):
        Path(source).write_bytes(original + b"changed before publication")
        check(self)

    monkeypatch.setattr(m.Metadata, "check", change_then_check)
    try:
        with pytest.raises(ValueError, match="changed"):
            m.finalize(path, target)
    finally:
        Path(source).write_bytes(original)
    assert not target.exists()
    protected = Path(staging["cells"][0]["bundle"]) / "new-untracked.json"
    with pytest.raises(ValueError, match="protected"):
        module().finalize(path, protected)
    assert not protected.exists()


@pytest.mark.parametrize("bad", [None, "", "A" * 64, "a" * 63, 123])
def test_required_record_pins_fail_before_referenced_metadata_read(evidence, monkeypatch, bad):
    path, target, request, _ = evidence
    request["a_scores"][0]["sha256"] = bad
    write(path, request)
    m, read = module(), Path.read_bytes

    def request_only(p):
        if p.resolve() not in {
            path.resolve(),
            Path(m.__file__).resolve(),
            Path(m.__file__).with_name("assemble_grid.py").resolve(),
        }:
            pytest.fail("invalid required record pin reached a referenced input")
        return read(p)

    monkeypatch.setattr(Path, "read_bytes", request_only)
    with pytest.raises(ValueError, match="SHA256"):
        m.finalize(path, target)
    assert not target.exists()
