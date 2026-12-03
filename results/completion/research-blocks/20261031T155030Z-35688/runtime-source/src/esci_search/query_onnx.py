"""Local FP32 ONNX query encoders. Agent-written (2026-10-31).

Training libraries are used only by the explicit export/parity functions.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import math
import os
import re
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from esci_search import text
from esci_search.retrieval_dense import (
    DIMENSION,
    ENCODER_ID,
    ENCODER_REVISION,
    QUERY_PREFIX,
    _encoder_contract,
    _normalized,
)

FORMAT = "esci-onnx-bge-query-v1"
ASSETS = {"query.onnx", "tokenizer.json", "source-manifest.json"}
INPUTS = ("input_ids", "attention_mask", "token_type_ids")
OUTPUT = "cls_embeddings"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read(raw):
    def invalid(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    return json.loads(raw, parse_constant=invalid)


def _versions():
    return {
        name: importlib.metadata.version(name) for name in ("onnxruntime", "tokenizers", "numpy")
    }


def _hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _source_contract(source, metadata):
    # Reading these constants/functions imports no model, tokenizer or training library.
    from esci_search import dense_query

    if (
        source.get("format") != dense_query.FORMAT
        or source.get("identity") != _digest(dense_query._contract(source))
        or source.get("identity") != metadata.get("source_package_identity")
        or any(
            source.get(k) != metadata.get(k)
            for k in (
                "model_id",
                "revision",
                "source_identity",
                "query_prefix",
                "dimension",
                "max_length",
                "dtype",
                "pooling",
            )
        )
    ):
        raise ValueError("ONNX source package provenance mismatch")
    files, sizes = source["files"], metadata["source_file_sizes"]
    if (
        not isinstance(files, dict)
        or not isinstance(sizes, dict)
        or set(files) != {"model/" + name for name in sizes}
        or not set(dense_query.REQUIRED)
        <= set(sizes)
        <= set(dense_query.REQUIRED) | set(dense_query.OPTIONAL)
    ):
        raise ValueError("unsupported original source file closure")
    records = {}
    for name, size in sizes.items():
        digest = files["model/" + name]
        if type(size) is not int or size < 1 or not _hash(digest):
            raise ValueError("invalid original source file record")
        records[name] = {"sha256": digest, "bytes": size}
    if _digest(records) != metadata["source_identity"]:
        raise ValueError("original source identity does not match file records")
    if files["model/tokenizer.json"] != metadata["files"]["tokenizer.json"]:
        raise ValueError("consumed tokenizer differs from the original encoder source")
    if source["model_id"] == ENCODER_ID and source["revision"] == ENCODER_REVISION:
        contract = None
    else:
        contract = _encoder_contract(
            {
                "format": "esci-trained-bge-v1",
                "encoder_id": source["model_id"],
                "encoder_revision": source["revision"],
                "source_identity": source["source_identity"],
                "files": records,
            }
        )
    if contract != metadata.get("encoder_contract"):
        raise ValueError("ONNX package learned encoder contract mismatch")
    return contract


def _graph(raw):
    import onnx

    try:
        model = onnx.load_model_from_string(raw)
        onnx.checker.check_model(model)
    except Exception as error:
        raise ValueError("invalid self-contained ONNX query graph") from error

    def inspect(graph):
        tensors = list(graph.initializer)
        for node in graph.node:
            if node.domain not in ("", "ai.onnx"):
                raise ValueError("custom ONNX query operators are unsupported")
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.TENSOR:
                    tensors.append(attribute.t)
                elif attribute.type == onnx.AttributeProto.TENSORS:
                    tensors.extend(attribute.tensors)
                elif attribute.type == onnx.AttributeProto.GRAPH:
                    inspect(attribute.g)
                elif attribute.type == onnx.AttributeProto.GRAPHS:
                    for child in attribute.graphs:
                        inspect(child)
        if any(t.data_location == onnx.TensorProto.EXTERNAL or t.external_data for t in tensors):
            raise ValueError("query graph external tensor data is forbidden")

    inspect(model.graph)
    if (
        model.functions
        or {i.name for i in model.graph.input} != set(INPUTS)
        or [o.name for o in model.graph.output] != [OUTPUT]
    ):
        raise ValueError("ONNX query graph input/output contract mismatch")
    for value in model.graph.input:
        tensor = value.type.tensor_type
        if (
            tensor.elem_type != onnx.TensorProto.INT64
            or len(tensor.shape.dim) != 2
            or any(d.HasField("dim_value") for d in tensor.shape.dim)
        ):
            raise ValueError("query graph requires dynamic int64 batch/sequence inputs")
    output = model.graph.output[0].type.tensor_type
    if (
        output.elem_type != onnx.TensorProto.FLOAT
        or len(output.shape.dim) != 2
        or output.shape.dim[1].dim_value != DIMENSION
    ):
        raise ValueError("query graph output must be float32 batch by384")


def _validated(directory, expected_source_identity=None):
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    original = manifest_path.read_bytes()
    metadata = _read(original)
    if (
        metadata.get("format") != FORMAT
        or metadata.get("identity")
        != _digest({k: v for k, v in metadata.items() if k not in ("identity", "created_utc")})
        or metadata.get("query_prefix") != QUERY_PREFIX
        or metadata.get("dimension") != DIMENSION
        or metadata.get("max_length") != 512
        or metadata.get("dtype") != "float32"
        or metadata.get("pooling") != "CLS then L2"
        or metadata.get("input_names") != list(INPUTS)
        or metadata.get("output_name") != OUTPUT
        or metadata.get("runtime") != _versions()
        or set(metadata.get("files", {})) != ASSETS
    ):
        raise ValueError("unsupported or changed ONNX query package contract/runtime")
    if (
        expected_source_identity is not None
        and metadata["source_identity"] != expected_source_identity
    ):
        raise ValueError("ONNX query source does not match the catalog encoder")
    parity = metadata.get("parity", {})
    error, cosine = parity.get("max_absolute_error"), parity.get("minimum_cosine")
    if (
        parity.get("passed") is not True
        or parity.get("atol") != 1e-5
        or parity.get("rtol") != 1e-5
        or type(parity.get("vectors")) is not int
        or parity["vectors"] < 7
        or parity.get("dimension") != DIMENSION
        or type(error) not in (int, float)
        or not math.isfinite(error)
        or not 0 <= error <= 2e-5
        or type(cosine) not in (int, float)
        or not math.isfinite(cosine)
        or not 0.9999 <= cosine <= 1.0001
    ):
        raise ValueError("ONNX query package lacks passing fixed numerical parity")
    tokenizer = metadata.get("tokenizer", {})
    if (
        set(tokenizer) != {"pad_id", "pad_token", "padding_side", "truncation_side"}
        or type(tokenizer["pad_id"]) is not int
        or tokenizer["pad_id"] < 0
        or not isinstance(tokenizer["pad_token"], str)
        or not tokenizer["pad_token"]
        or tokenizer["padding_side"] != "right"
        or tokenizer["truncation_side"] != "right"
    ):
        raise ValueError("unsupported query tokenizer padding/truncation contract")
    entries = list(directory.rglob("*"))
    if any(p.is_symlink() for p in entries) or {
        p.relative_to(directory).as_posix() for p in entries if p.is_file()
    } != ASSETS | {"manifest.json"}:
        raise ValueError("ONNX package has untracked, missing or linked assets")
    contents = {}
    for name, expected in metadata["files"].items():
        if not _hash(expected):
            raise ValueError("invalid asset SHA256")
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"ONNX package asset checksum mismatch: {name}")
        contents[name] = raw
    _source_contract(_read(contents["source-manifest.json"]), metadata)
    _graph(contents["query.onnx"])
    if manifest_path.read_bytes() != original or any(
        hashlib.sha256((directory / n).read_bytes()).hexdigest() != h
        for n, h in metadata["files"].items()
    ):
        raise ValueError("ONNX package changed during validation")
    return metadata, contents


def validate_package(directory, *, expected_source_identity=None):
    """Validate exact captured assets/provenance without importing training libraries."""
    return _validated(directory, expected_source_identity)[0]


class OnnxQueryEncoder:
    """Local CPU FP32 query encoding from the same validated graph/tokenizer buffers."""

    def __init__(self, directory, *, threads=2, batch_size=32, expected_source_identity=None):
        if type(threads) is not int or threads < 1 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("positive integer threads and batch_size required")

        self.metadata, contents = _validated(directory, expected_source_identity)
        self._initialize(self.metadata, contents, threads, batch_size)

    def _initialize(self, metadata, contents, threads, batch_size):
        """Also used on private export buffers before their parity result is published."""
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["RAYON_NUM_THREADS"] = str(threads)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.metadata = metadata
        self.source_identity = self.metadata["source_identity"]
        self.encoder_contract = self.metadata["encoder_contract"]
        self.batch_size, self.threads, self.device = batch_size, threads, "cpu"
        self.tokenizer = Tokenizer.from_str(contents["tokenizer.json"].decode("utf-8"))
        options = self.metadata["tokenizer"]
        if self.tokenizer.token_to_id(options["pad_token"]) != options["pad_id"]:
            raise ValueError("padding token ID differs from checked tokenizer")
        self.tokenizer.enable_padding(
            direction="right", pad_id=options["pad_id"], pad_token=options["pad_token"]
        )
        self.tokenizer.enable_truncation(
            max_length=512, direction="right", strategy="longest_first"
        )
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.model = ort.InferenceSession(
            contents["query.onnx"], sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        if {i.name for i in self.model.get_inputs()} != set(INPUTS):
            raise ValueError("loaded query graph inputs disagree")
        self.cache_identity = {
            "backend": "local-onnx-fp32",
            "package_identity": self.metadata.get("identity"),
            "source_identity": self.source_identity,
            "dtype": "float32",
            "threads": threads,
            "batch_size": batch_size,
            "runtime": self.metadata["runtime"],
        }

    @contextmanager
    def session(self):
        yield self

    def encode(self, values, *, queries=False):
        import numpy as np

        if isinstance(values, str) or any(not isinstance(v, str) for v in values):
            raise TypeError("query encoder expects a sequence of strings")
        if not len(values):
            return np.empty((0, DIMENSION), dtype=np.float32)
        strings = [QUERY_PREFIX + text.clean_field(v) if queries else v for v in values]
        outputs = []
        for start in range(0, len(strings), self.batch_size):
            tokens = self.tokenizer.encode_batch(strings[start : start + self.batch_size])
            feeds = {
                "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
            }
            result = self.model.run([OUTPUT], feeds)[0]
            if result.shape != (len(tokens), DIMENSION) or result.dtype != np.float32:
                raise ValueError("query graph output shape/precision mismatch")
            outputs.append(_normalized(result, dimension=DIMENSION))
        return np.ascontiguousarray(np.concatenate(outputs), dtype=np.float32)


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    part.replace(path)


def _require_cpu_fp32():
    import torch

    if torch.is_autocast_enabled("cpu"):
        raise ValueError("query export/parity refuses an active CPU autocast context")


def _comparison(actual, expected):
    import numpy as np

    if (
        actual.shape != expected.shape
        or actual.ndim != 2
        or actual.shape[1] != DIMENSION
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise ValueError("finite matching query-vector matrices required")
    errors = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    tolerance = 1e-5 + 1e-5 * np.abs(expected)
    return {
        "passed": bool((errors <= tolerance).all()),
        "atol": 1e-5,
        "rtol": 1e-5,
        "vectors": len(actual),
        "dimension": DIMENSION,
        "max_absolute_error": float(errors.max()) if errors.size else 0.0,
        "minimum_cosine": float(np.min(np.sum(actual.astype(np.float64) * expected, axis=1)))
        if len(actual)
        else None,
        "claim": "numerical agreement at fixed tolerance, not bitwise identity or relevance equivalence",
    }


def _copy_source(source, destination, metadata):
    """Keep an exact private export input, never load weights via a mutable source path."""
    source = Path(source)
    destination.mkdir()
    original_manifest = (source / "manifest.json").read_bytes()
    if _read(original_manifest) != metadata:
        raise ValueError("source manifest changed before export snapshot")
    for name, expected in metadata["files"].items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with (source / name).open("rb") as reader, target.open("xb") as writer:
            while block := reader.read(1024 * 1024):
                digest.update(block)
                writer.write(block)
        if digest.hexdigest() != expected:
            raise ValueError("source file changed while copying export input")
    (destination / "manifest.json").write_bytes(original_manifest)
    return original_manifest


def export_package(source, output, *, threads=2):
    """Export a verified local CLS BGE model on CPU; publish only after fixed parity."""
    _require_cpu_fp32()
    from filelock import FileLock

    from esci_search import dense_query

    if type(threads) is not int or threads < 1:
        raise ValueError("positive integer threads required")
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("export output and source must be separate input/output trees")
    parent = dense_query.validate_local_package(source)
    exporter_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".export.lock", timeout=0):
        if output.exists():
            saved = validate_package(output, expected_source_identity=parent["source_identity"])
            if (
                saved["source_package_identity"] != parent["identity"]
                or saved["exporter"]["source_sha256"] != exporter_sha
                or saved.get("parity", {}).get("passed") is not True
            ):
                raise ValueError("existing export has another source/export recipe")
            return saved
        # Snapshots are retained beside exports as provenance, including on failed exports.
        # No recursive deletion or replacement of an existing model directory is performed.
        snapshot = output.parent / (".query-source-" + uuid.uuid4().hex)
        parent_raw = _copy_source(source, snapshot, parent)
        dense_query.validate_local_package(
            snapshot, expected_source_identity=parent["source_identity"]
        )
        build = output.parent / (".query-building-" + uuid.uuid4().hex)
        build.mkdir()
        import torch
        from torch.nn import functional
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        torch.set_float32_matmul_precision("highest")
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot / "model"), local_files_only=True, trust_remote_code=False
        )
        if tokenizer.padding_side != "right" or tokenizer.truncation_side != "right":
            raise ValueError("only original right-padding/right-truncation BGE is supported")
        model = (
            AutoModel.from_pretrained(
                str(snapshot / "model"),
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .cpu()
            .eval()
        )

        class Wrapper(torch.nn.Module):
            def __init__(self, encoder):
                super().__init__()
                self.encoder = encoder

            def forward(self, input_ids, attention_mask, token_type_ids):
                cls = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                ).last_hidden_state[:, 0]
                # The source package has a Normalize module; encode(normalize_embeddings=True)
                # applies L2 once more. Runtime then uses the original checked float64 norm.
                return functional.normalize(functional.normalize(cls, p=2, dim=1), p=2, dim=1)

        wrapper = Wrapper(model).eval()
        probes = [
            "",
            "red running shoes",
            "without sugar",
            "wireless headphones",
            "<b>blue</b> &amp; red",
            "tea " * 530,
        ]
        strings = [QUERY_PREFIX + text.clean_field(v) for v in probes]
        encoded = tokenizer(
            strings[:2],
            padding=True,
            truncation="longest_first",
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            torch.onnx.export(
                wrapper,
                tuple(encoded[n] for n in INPUTS),
                str(build / "query.onnx"),
                input_names=list(INPUTS),
                output_names=[OUTPUT],
                dynamic_axes={
                    **{n: {0: "batch", 1: "sequence"} for n in INPUTS},
                    OUTPUT: {0: "batch"},
                },
                opset_version=17,
                dynamo=False,
                external_data=False,
            )
        import onnx

        graph = onnx.load(str(build / "query.onnx"), load_external_data=False)
        # Legacy export leaves Normalize's known feature dimension symbolic. BERT's
        # checked hidden size fixes it at384; expose that interface without changing ops.
        feature = graph.graph.output[0].type.tensor_type.shape.dim[1]
        feature.ClearField("dim_param")
        feature.dim_value = DIMENSION
        onnx.checker.check_model(graph)
        onnx.save_model(graph, str(build / "query.onnx"))
        (build / "tokenizer.json").write_bytes((snapshot / "model/tokenizer.json").read_bytes())
        (build / "source-manifest.json").write_bytes(parent_raw)
        sizes = {n.removeprefix("model/"): (snapshot / n).stat().st_size for n in parent["files"]}
        records = {
            n: {"sha256": parent["files"]["model/" + n], "bytes": size} for n, size in sizes.items()
        }
        contract = (
            None
            if (parent["model_id"], parent["revision"]) == (ENCODER_ID, ENCODER_REVISION)
            else _encoder_contract(
                {
                    "format": "esci-trained-bge-v1",
                    "encoder_id": parent["model_id"],
                    "encoder_revision": parent["revision"],
                    "source_identity": parent["source_identity"],
                    "files": records,
                }
            )
        )
        metadata = {
            **{
                k: parent[k]
                for k in (
                    "model_id",
                    "revision",
                    "source_identity",
                    "query_prefix",
                    "dimension",
                    "max_length",
                    "dtype",
                    "pooling",
                )
            },
            "format": FORMAT,
            "source_package_identity": parent["identity"],
            "source_file_sizes": sizes,
            "encoder_contract": contract,
            "input_names": list(INPUTS),
            "output_name": OUTPUT,
            "tokenizer": {
                "pad_id": tokenizer.pad_token_id,
                "pad_token": tokenizer.pad_token,
                "padding_side": "right",
                "truncation_side": "right",
            },
            "runtime": _versions(),
            "exporter": {
                "source_sha256": exporter_sha,
                "opset": 17,
                "precision": "fp32",
                "torch": torch.__version__,
                "source_snapshot": str(snapshot),
            },
        }
        contents = {n: (build / n).read_bytes() for n in ASSETS}
        trial = object.__new__(OnnxQueryEncoder)
        trial._initialize(metadata, contents, threads, 32)
        expected = []
        with torch.inference_mode():
            for count in (1, len(probes)):
                feed = tokenizer(
                    strings[:count],
                    padding=True,
                    truncation="longest_first",
                    max_length=512,
                    return_tensors="pt",
                )
                expected.append(
                    _normalized(
                        wrapper(**{k: feed[k] for k in INPUTS}).numpy(), dimension=DIMENSION
                    )
                )
        import numpy as np

        actual = np.concatenate(
            [trial.encode(probes[:1], queries=True), trial.encode(probes, queries=True)]
        )
        metadata["parity"] = _comparison(actual, np.concatenate(expected))
        if not metadata["parity"]["passed"]:
            _write(build / "failed-parity.json", metadata["parity"])
            raise ValueError("ONNX query export failed fixed numerical parity")
        dense_query.validate_local_package(
            snapshot, expected_source_identity=parent["source_identity"]
        )
        if dense_query.validate_local_package(source) != parent:
            raise ValueError("original source changed during export")
        metadata["files"] = {n: hashlib.sha256(raw).hexdigest() for n, raw in contents.items()}
        metadata["created_utc"] = datetime.now(UTC).isoformat()
        metadata["identity"] = _digest({k: v for k, v in metadata.items() if k != "created_utc"})
        _write(build / "manifest.json", metadata)
        validate_package(build, expected_source_identity=parent["source_identity"])
        build.rename(output)
        return metadata


def parity_report(source, package, values, output, *, threads=2, query_provenance=None):
    """Compare actual local Sentence Transformer vectors; no relevance labels or CUDA."""
    _require_cpu_fp32()
    import numpy as np
    from filelock import FileLock

    from esci_search import dense_query

    output, source, package = (
        Path(output).resolve(),
        Path(source).resolve(),
        Path(package).resolve(),
    )
    if output.is_relative_to(source) or output.is_relative_to(package):
        raise ValueError("parity output cannot overwrite input trees")
    values = list(values)
    if not values or any(not isinstance(v, str) for v in values):
        raise ValueError("nonempty string query sample required")
    parent = dense_query.validate_local_package(source)
    metadata = validate_package(package, expected_source_identity=parent["source_identity"])
    contract = {
        "source_package_identity": parent["identity"],
        "onnx_package_identity": metadata["identity"],
        "queries_sha256": _digest(values),
        "threads": threads,
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "query_provenance": query_provenance,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    proof = output.with_name(output.name + ".vectors.npz")
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists():
            saved = _read(output.read_bytes())
            if saved.get("contract") != contract:
                raise ValueError("existing query parity report has different inputs")
            record = saved.get("vector_proof", {})
            if record.get("file") != proof.name:
                raise ValueError("query parity proof filename mismatch")
            raw = proof.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record.get("sha256"):
                raise ValueError("query parity proof checksum mismatch")
            with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                if set(arrays.files) != {"actual", "reference"} or len(arrays.files) != 2:
                    raise ValueError("query parity proof arrays mismatch")
                actual, expected = arrays["actual"], arrays["reference"]
            if (
                actual.dtype != np.float32
                or expected.dtype != np.float32
                or actual.shape != (len(values), DIMENSION)
            ):
                raise ValueError("query parity proof population/precision mismatch")
            comparison = _comparison(actual, expected)
            if any(saved.get(k) != value for k, value in comparison.items()) or saved.get(
                "queries"
            ) != len(values):
                raise ValueError("query parity report differs from checked vector proof")
            return saved
        snapshot = package.parent / (".query-parity-source-" + uuid.uuid4().hex)
        _copy_source(source, snapshot, parent)
        dense_query.validate_local_package(
            snapshot, expected_source_identity=parent["source_identity"]
        )
        reference = dense_query.LocalBGEEncoder(snapshot, threads=threads, batch_size=32)
        encoder = OnnxQueryEncoder(package, threads=threads, batch_size=32)
        if encoder.metadata != metadata:
            raise ValueError("query package changed between validation and load")
        actual = encoder.encode(values, queries=True)
        expected = reference.encode(values, queries=True)
        report = {
            **_comparison(actual, expected),
            "contract": contract,
            "queries": len(values),
            "input_snapshot": str(snapshot),
            "scope": "query-vector numeric parity only; no relevance evaluation or ANN recall claim",
            "created_utc": datetime.now(UTC).isoformat(),
        }
        if (
            dense_query.validate_local_package(source) != parent
            or validate_package(package) != metadata
        ):
            raise ValueError("query parity inputs changed while scoring")
        temporary = proof.with_name(proof.name + ".part")
        with temporary.open("wb") as handle:
            np.savez(handle, actual=actual, reference=expected)
        os.replace(temporary, proof)
        report["vector_proof"] = {
            "file": proof.name,
            "sha256": hashlib.sha256(proof.read_bytes()).hexdigest(),
        }
        _write(output, report)
        return report
