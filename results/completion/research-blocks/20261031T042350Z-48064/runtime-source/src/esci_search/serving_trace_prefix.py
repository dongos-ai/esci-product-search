"""Checked full-dev pre-CE prefixes of one frozen maximum-K serving trace.

No engine or model is loaded here. The existing student gate scores each selected prefix
as its own actual query batch; previously scored maximum-K predictions are never truncated.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

import polars as pl
from filelock import FileLock

from esci_search import config, student, text

COLUMNS = ["query_id", "query_norm", "query", "product_id", "doc", "rank", "upstream_score"]
SCHEMA = [pl.Int64, pl.String, pl.String, pl.String, pl.String, pl.Int32, pl.Float64]
PREFIX_FORMAT = "esci-serving-trace-prefix-v1"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _source_sha():
    return student._sha256(Path(__file__))


def _prepared_path():
    return (config.prepared_dir() / "us_train_dev.parquet").resolve()


def _dev_queries():
    # Projection avoids decoding relevance labels in the shared prepared file.
    return (
        pl.scan_parquet(_prepared_path())
        .filter(pl.col("role") == "dev")
        .select("query_id", "query", "query_norm")
        .unique()
        .sort("query_id")
        .collect()
    )


def _refuse(message):
    raise student.MismatchError(message)


def _merge(snapshots, added):
    if any(path in snapshots and snapshots[path] != digest for path, digest in added.items()):
        _refuse("source bytes changed between validated snapshots")
    snapshots.update(added)


def _read(directory):
    """Capture, hash and parse identical buffers, then require the frozen reader agrees."""
    directory = Path(directory).resolve()
    manifest_path, pairs_path = directory / "trace.json", directory / "pairs.parquet"
    raw_manifest, raw_pairs = manifest_path.read_bytes(), pairs_path.read_bytes()
    metadata = json.loads(raw_manifest)
    contract = metadata.get("contract", {})
    if metadata.get("format") != "esci-serving-trace-v1" or contract.get("split") != "dev":
        _refuse("only checked dev serving traces are accepted")
    if contract.get("runtime_identity") != student.trace_runtime_identity():
        _refuse("serving trace upstream code/runtime identity changed")
    source_root = Path(student.__file__).resolve().parent
    source_snapshots = {}
    for name, digest in contract["runtime_identity"].get("sources_sha256", {}).items():
        path = (source_root / name).resolve()
        if path.parent != source_root or student._sha256(path) != digest:
            _refuse("frozen runtime source path/hash differs from the trace")
        source_snapshots[str(path)] = digest
    if (
        student._digest(contract) != metadata.get("identity")
        or _sha(raw_pairs) != metadata.get("pairs_sha256")
    ):
        _refuse("serving trace identity or pairs checksum mismatch")
    frame = pl.read_parquet(io.BytesIO(raw_pairs))
    if (
        frame.columns != COLUMNS
        or frame.dtypes != SCHEMA
        or frame.null_count().sum_horizontal().item()
    ):
        _refuse("pre-CE trace column names/types or null values are invalid")
    if (
        not frame["query_id"].dtype.is_integer()
        or not frame["rank"].dtype.is_integer()
        or not frame["upstream_score"].is_finite().all()
        or frame.height != metadata.get("n_pairs")
        or frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item()
        or not frame.equals(frame.sort("query_id", "rank"))
    ):
        _refuse("pre-CE trace row count, candidate keys or order/ranks are invalid")
    prepared = _prepared_path()
    prepared_sha = student._sha256(prepared)
    queries = _dev_queries()
    ids = queries["query_id"].to_list()
    if (
        not ids
        or len(set(ids)) != len(ids)
        or queries.null_count().sum_horizontal().item()
        or contract.get("scope") != "full-dev"
        or contract.get("query_ids") != ids
        or contract.get("n_queries") != len(ids)
        or contract.get("full_dev_queries") != len(ids)
        or contract.get("query_sha256") != student._digest(queries.to_dicts())
    ):
        _refuse("serving trace must preserve the exact complete full-dev query population")
    k = contract.get("k_override")
    if type(k) is not int or k < 1:
        _refuse("an explicit positive maximum/selected trace K is required")
    empty = metadata.get("empty_queries", [])
    nonempty = set(frame["query_id"].to_list())
    if (
        not isinstance(empty, list)
        or any(type(qid) is not int for qid in empty)
        or empty != sorted(set(empty))
        or nonempty & set(empty)
        or nonempty | set(empty) != set(ids)
    ):
        _refuse("trace nonempty/empty query population coverage differs")
    expected_queries = {
        qid: (text.clean_field(query.strip()), norm) for qid, query, norm in queries.iter_rows()
    }
    for group in frame.partition_by("query_id", maintain_order=True):
        qid = group["query_id"][0]
        query, norm = expected_queries[qid]
        if group.height > k or group["rank"].to_list() != list(range(1, group.height + 1)):
            _refuse("trace query order/ranks are not consecutive within its explicit K")
        if group["query"].unique().to_list() != [query] or group["query_norm"].unique().to_list() != [
            norm
        ]:
            _refuse("trace query text/normalization differs from the full-dev population")
    bundle_manifest = Path(contract["bundle_path"]) / "manifest.json"
    bundle_bytes = bundle_manifest.read_bytes()
    bundle = json.loads(bundle_bytes)
    if (
        _sha(bundle_bytes) != contract.get("bundle_manifest_sha256")
        or bundle.get("bundle_id") != metadata.get("bundle_id")
        or k > bundle.get("settings", {}).get("fuse_k", 200)
    ):
        _refuse("trace bundle manifest/identity or fused-pool K changed")
    existing_frame, existing_metadata = student.load_serving_trace(directory)
    if existing_metadata != metadata or not existing_frame.equals(frame):
        _refuse("trace changed between captured bytes and the existing student reader")
    snapshots = {
        str(manifest_path): _sha(raw_manifest),
        str(pairs_path): _sha(raw_pairs),
        str(bundle_manifest): _sha(bundle_bytes),
        str(Path(__file__)): _source_sha(),
        str(prepared): prepared_sha,
        **source_snapshots,
    }
    return frame, metadata, snapshots


def _lineage(parent, metadata, snapshots, k):
    parent = Path(parent).resolve()
    return {
        "format": PREFIX_FORMAT,
        "parent_path": str(parent),
        "parent_manifest_sha256": snapshots[str(parent / "trace.json")],
        "parent_pairs_sha256": metadata["pairs_sha256"],
        "parent_identity": metadata["identity"],
        "parent_k": metadata["contract"]["k_override"],
        "selected_k": k,
        "document_template": _document_template(metadata, snapshots),
        "producer_sha256": _source_sha(),
    }


def _document_template(metadata, snapshots):
    """Read only the checked bundle's document-format metadata, never its engine."""
    from esci_search import serving

    root = Path(metadata["contract"]["bundle_path"])
    bundle_path = root / "manifest.json"
    raw = bundle_path.read_bytes()
    if _sha(raw) != snapshots[str(bundle_path)]:
        _refuse("bundle manifest changed while reading document template")
    bundle = json.loads(raw)
    scorer = bundle.get("settings", {}).get("scorer")
    template = "tbc"
    if scorer:
        relative = str(scorer).rstrip("/") + "/manifest.json"
        path = serving._safe_asset(root, relative)
        raw = path.read_bytes()
        if _sha(raw) != bundle.get("assets", {}).get(relative):
            _refuse("bundle document-template manifest is not a checked asset")
        snapshots[str(path)] = _sha(raw)
        template = json.loads(raw).get("template", "tbc")
    if template not in text.TEMPLATES:
        _refuse("bundle has an unknown document template")
    return template


def _unchanged(snapshots, query_sha):
    if any(student._sha256(Path(path)) != digest for path, digest in snapshots.items()):
        _refuse("parent/prefix/source/bundle bytes changed during this operation")
    if student._digest(_dev_queries().to_dicts()) != query_sha:
        _refuse("full-dev query population changed during this operation")


def _load(directory):
    frame, metadata, snapshots = _read(directory)
    lineage = metadata["contract"].get("prefix", {})
    if lineage.get("format") != PREFIX_FORMAT or lineage.get("producer_sha256") != _source_sha():
        _refuse("checked prefix producer source/lineage is missing or changed")
    parent = Path(lineage["parent_path"]).resolve()
    if parent == Path(directory).resolve():
        _refuse("a prefix cannot be its own parent")
    original, parent_metadata, parent_snapshots = _read(parent)
    if "prefix" in parent_metadata["contract"]:
        _refuse("prefix parent must be the original maximum-K engine trace")
    k = metadata["contract"]["k_override"]
    expected_lineage = _lineage(parent, parent_metadata, parent_snapshots, k)
    expected_contract = {**parent_metadata["contract"], "k_override": k, "prefix": expected_lineage}
    if (
        k > expected_lineage["parent_k"]
        or lineage != expected_lineage
        or metadata["contract"] != expected_contract
        or metadata["empty_queries"] != parent_metadata["empty_queries"]
        or not frame.equals(original.filter(pl.col("rank") <= k))
    ):
        _refuse("prefix differs from its exact parent rows/order/docs/population or source identity")
    _merge(snapshots, parent_snapshots)
    _unchanged(snapshots, metadata["contract"]["query_sha256"])
    return frame, metadata, snapshots


def load(directory):
    """Validate a child, its exact parent prefix and the existing frozen trace reader."""
    frame, metadata, _ = _load(directory)
    return frame, metadata


def _lock(directory):
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(directory.parent / f".{directory.name}.prefix.lock"), timeout=0)


def derive(parent, directory, *, k):
    """Publish an immutable full-dev selected-K trace without retrieval or CE scoring."""
    parent, directory = Path(parent).resolve(), Path(directory).resolve()
    if type(k) is not int or k < 1:
        raise ValueError("positive integer prefix K required")
    if parent == directory:
        _refuse("prefix output must differ from its parent")
    with _lock(directory):
        original, metadata, snapshots = _read(parent)
        if "prefix" in metadata["contract"] or k > metadata["contract"]["k_override"]:
            _refuse("prefix must use an original explicit maximum-K parent and K <= parent K")
        lineage = _lineage(parent, metadata, snapshots, k)
        if (directory / "trace.json").exists():
            _, previous = load(directory)
            if previous["contract"]["prefix"] != lineage:
                _refuse("immutable prefix output belongs to another operating point/parent")
            return True
        if directory.exists() and any(directory.iterdir()):
            _refuse("incomplete/nonempty prefix output cannot be silently overwritten")
        directory.mkdir(parents=True, exist_ok=True)
        selected = original.filter(pl.col("rank") <= k)
        path = directory / "pairs.parquet"
        temporary = path.with_suffix(".parquet.part")
        selected.write_parquet(temporary, compression="zstd")
        temporary.replace(path)
        contract = {**metadata["contract"], "k_override": k, "prefix": lineage}
        _unchanged(snapshots, contract["query_sha256"])
        student._json(
            directory / "trace.json",
            {
                "format": "esci-serving-trace-v1",
                "identity": student._digest(contract),
                "contract": contract,
                "bundle_id": metadata["bundle_id"],
                "pairs_sha256": student._sha256(path),
                "n_pairs": selected.height,
                "empty_queries": metadata["empty_queries"],
                "batching": "one query's exact selected pre-CE parent prefix per batch",
            },
        )
        load(directory)
        return True


def _gate_inputs(directory, trace, snapshots, export_sha):
    """Freeze the validated input bytes so a later source edit cannot poison score caches."""
    contract = {
        "trace_identity": trace["identity"],
        "trace_manifest_sha256": snapshots[str(directory / "trace.json")],
        "pairs_sha256": trace["pairs_sha256"],
        "export_manifest_sha256": export_sha,
    }
    identity = student._digest(contract)
    target = directory / "prefix-gate-inputs" / identity[:20]
    target.mkdir(parents=True, exist_ok=True)
    proof_path = target / "inputs.json"
    proof = {"identity": identity, "contract": contract}
    if not proof_path.exists():
        if any(target.iterdir()):
            _refuse("private gate input directory has files without its full identity proof")
        student._json(proof_path, proof)
    proof_bytes = proof_path.read_bytes()
    if json.loads(proof_bytes) != proof:
        _refuse("private gate input/export identity changed or short namespace collided")
    snapshots[str(proof_path)] = _sha(proof_bytes)
    for name in ("trace.json", "pairs.parquet"):
        source, destination = directory / name, target / name
        raw = source.read_bytes()
        if _sha(raw) != snapshots[str(source)]:
            _refuse("prefix input changed before the gate byte snapshot")
        if destination.exists():
            if destination.read_bytes() != raw:
                _refuse("immutable gate input snapshot changed; refuse its score cache")
        else:
            temporary = destination.with_name(destination.name + ".part")
            temporary.write_bytes(raw)
            temporary.replace(destination)
    _, captured, checked = _read(target)
    if captured != trace:
        _refuse("gate input snapshot differs from the validated prefix metadata")
    _merge(snapshots, checked)
    return target, identity


def _gate_export(export_dir, gate_inputs, export_bytes, snapshots):
    """Copy immutable export bytes; never hard-link the mutable original assets."""
    from esci_search import serving

    captured = json.loads(export_bytes)
    if student.validate_export(export_dir) != captured:
        _refuse("original export changed from its captured manifest before copying")
    target = gate_inputs / "export"
    target.mkdir(parents=True, exist_ok=True)
    for name, digest in captured["files"].items():
        source, destination = serving._safe_asset(export_dir, name), serving._safe_asset(target, name)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".part")
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
        _merge(snapshots, {str(source): digest, str(destination): digest})
    manifest = target / "manifest.json"
    if manifest.exists():
        if manifest.read_bytes() != export_bytes:
            _refuse("private export manifest differs from its captured source")
    else:
        temporary = manifest.with_name(manifest.name + ".part")
        temporary.write_bytes(export_bytes)
        temporary.replace(manifest)
    if student.validate_export(target) != captured:
        _refuse("private export bytes differ from the captured validated manifest")
    _merge(snapshots, {str(manifest): _sha(export_bytes)})
    return target


def quantization_gate(directory, export_dir, output, **kwargs):
    """Run the existing gate on actual selected-K batches after strong prefix validation."""
    directory, output = Path(directory).resolve(), Path(output).resolve()
    with _lock(directory):
        _, trace, snapshots = _load(directory)
        export_dir = Path(export_dir).resolve()
        export_path = export_dir / "manifest.json"
        export_bytes = export_path.read_bytes()
        export = json.loads(export_bytes)
        if export.get("template") != trace["contract"]["prefix"]["document_template"]:
            _refuse("export document template differs from the exact parent trace documents")
        if (
            export.get("format") != "esci-student-onnx-v1"
            or export.get("max_length") not in student.DEPLOYMENT_LENGTHS
            or not {"model.fp32.onnx", "model.int8.onnx"} <= set(export.get("files", {}))
        ):
            _refuse("export manifest lacks a supported length or paired model identities")
        _merge(snapshots, {str(export_path): _sha(export_bytes)})
        input_roots = (directory, Path(trace["contract"]["prefix"]["parent_path"]), export_dir)
        if output in {Path(path) for path in snapshots} or any(
            output.is_relative_to(root) for root in input_roots
        ):
            _refuse("gate output must stay outside frozen parent/prefix/export inputs and caches")
        gate_inputs, gate_identity = _gate_inputs(directory, trace, snapshots, _sha(export_bytes))
        gate_export = _gate_export(export_dir, gate_inputs, export_bytes, snapshots)
        _unchanged(snapshots, trace["contract"]["query_sha256"])
        temporary = output.with_name(output.name + ".prefix-working")
        done = student.quantization_gate(gate_inputs, gate_export, temporary, **kwargs)
        _, after, _ = _load(directory)
        _unchanged(snapshots, trace["contract"]["query_sha256"])
        if student.validate_export(export_dir) != export:
            _refuse("original export changed during quantization scoring")
        if after != trace:
            _refuse("prefix changed during quantization scoring")
        if not done:
            return False
        report = json.loads(temporary.read_bytes())
        if report.get("trace_identity") != trace["identity"]:
            _refuse("prefix or reported trace identity changed during quantization scoring")
        if (
            report.get("max_length") != export["max_length"]
            or report.get("fp32_sha256") != export["files"]["model.fp32.onnx"]
            or report.get("int8_sha256") != export["files"]["model.int8.onnx"]
        ):
            _refuse("reported models/length differ from the captured export manifest")
        report["prefix_provenance"] = trace["contract"]["prefix"]
        report["prefix_export_manifest_sha256"] = _sha(export_bytes)
        report["prefix_gate_input_path"] = str(gate_inputs)
        report["prefix_gate_input_identity"] = gate_identity
        report["prefix_gate_export_path"] = str(gate_export)
        report["dev_label_source_path"] = str(_prepared_path())
        report["dev_label_source_sha256"] = snapshots[str(_prepared_path())]
        report["operating_point"] = {
            "k": trace["contract"]["k_override"],
            "max_length": report["max_length"],
            "threads": kwargs.get("threads", 2),
            "precision_comparison": ["fp32", "int8"],
        }
        student._json(output, report)
        temporary.unlink()
        return True
