"""Immutable, local-only query encoder packages. Agent-written (2026-10-30)."""

from __future__ import annotations

import gc
import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path

from esci_search.retrieval_dense import (
    DIMENSION,
    ENCODER_ID,
    ENCODER_REVISION,
    QUERY_PREFIX,
    BGEEncoder,
    _identity,
    _json,
    _sha,
    _versions,
)

FORMAT = "esci-local-bge-query-v1"
REQUIRED = (
    "config.json",
    "model.safetensors",
    "modules.json",
    "1_Pooling/config.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
OPTIONAL = ("special_tokens_map.json", "README.md")
MODULES = (
    "sentence_transformers.models.Transformer",
    "sentence_transformers.models.Pooling",
    "sentence_transformers.models.Normalize",
)
CURRENT_MODULES = (
    "sentence_transformers.base.modules.transformer.Transformer",
    "sentence_transformers.sentence_transformer.modules.pooling.Pooling",
    "sentence_transformers.base.modules.normalize.Normalize",
)


def _check_architecture(source: Path) -> None:
    modules = json.loads((source / "modules.json").read_text(encoding="utf-8"))
    if tuple(m.get("type") for m in modules) not in (MODULES, CURRENT_MODULES):
        raise ValueError(
            "query encoder must use only the registered Transformer/CLS/Normalize modules"
        )
    if tuple(m.get("path") for m in modules) != ("", "1_Pooling", "2_Normalize"):
        raise ValueError("query encoder module paths differ from the supported local layout")
    configuration = json.loads((source / "config.json").read_text(encoding="utf-8"))
    pooling = json.loads((source / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    if (
        configuration.get("model_type") != "bert"
        or configuration.get("hidden_size") != DIMENSION
        or configuration.get("auto_map")
    ):
        raise ValueError("query encoder must be a local 384-dimensional BERT without custom code")
    legacy_cls = (
        pooling.get("word_embedding_dimension") == DIMENSION
        and pooling.get("pooling_mode_cls_token") is True
        and not any(
            value
            for key, value in pooling.items()
            if key.startswith("pooling_mode_") and key != "pooling_mode_cls_token"
        )
    )
    current_cls = (
        pooling.get("embedding_dimension") == DIMENSION
        and pooling.get("pooling_mode") == "cls"
        and pooling.get("include_prompt") is True
        and set(pooling) == {"embedding_dimension", "pooling_mode", "include_prompt"}
    )
    if not (legacy_cls or current_cls):
        raise ValueError("query encoder must use CLS pooling only")


def _contract(manifest: dict) -> dict:
    return {
        name: manifest[name]
        for name in (
            "format",
            "model_id",
            "revision",
            "source_identity",
            "query_prefix",
            "dimension",
            "max_length",
            "dtype",
            "pooling",
            "libraries",
        )
    }


def validate_local_package(directory: Path, *, expected_source_identity: str | None = None) -> dict:
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("format") != FORMAT
        or manifest.get("query_prefix") != QUERY_PREFIX
        or manifest.get("dimension") != DIMENSION
        or manifest.get("max_length") != 512
        or manifest.get("dtype") != "float32"
        or manifest.get("pooling") != "CLS then L2"
    ):
        raise ValueError("unsupported local query encoder contract")
    if manifest.get("identity") != _identity(_contract(manifest)):
        raise ValueError("query encoder manifest identity mismatch")
    if (
        expected_source_identity is not None
        and manifest["source_identity"] != expected_source_identity
    ):
        raise ValueError("query encoder source identity does not match the catalog encoder")
    if manifest["libraries"] != _versions():
        raise ValueError("query encoder runtime libraries differ from the frozen package")
    actual = {
        p.relative_to(directory).as_posix()
        for p in directory.rglob("*")
        if p.is_file() and p != directory / "manifest.json"
    }
    if actual != set(manifest["files"]):
        raise ValueError("local query encoder has missing or untracked files")
    source_records = {}
    for relative, checksum in manifest["files"].items():
        path = directory / relative
        if (
            Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or path.is_symlink()
            or not path.resolve().is_relative_to(directory)
        ):
            raise ValueError("unsafe local query encoder file path")
        if _sha(path) != checksum:
            raise ValueError(f"local query encoder checksum mismatch: {relative}")
        if not relative.startswith("model/"):
            raise ValueError("local query encoder files must stay under model/")
        source_records[relative.removeprefix("model/")] = {
            "sha256": checksum,
            "bytes": path.stat().st_size,
        }
    if _identity(source_records) != manifest["source_identity"]:
        raise ValueError("local query encoder source-file identity mismatch")
    if not set(REQUIRED) <= set(source_records):
        raise ValueError("local query encoder is missing required model/tokenizer files")
    _check_architecture(directory / "model")
    return manifest


class LocalBGEEncoder(BGEEncoder):
    """The existing fp32 BGE math, loading only hash-verified bundled files on CPU.

    Eager initialization makes missing/broken weights a load-time error rather than a first
    request network attempt. An explicit local path, local_files_only and trust_remote_code=False
    are used at every model/tokenizer boundary. No external HF cache is consumed.
    """

    def __init__(
        self,
        directory: Path,
        *,
        threads: int = 2,
        batch_size: int = 32,
        expected_source_identity: str | None = None,
    ):
        self.directory = Path(directory).resolve()
        self.metadata = validate_local_package(
            self.directory, expected_source_identity=expected_source_identity
        )
        self.source_identity = self.metadata["source_identity"]
        super().__init__(
            device="cpu", threads=threads, batch_size=batch_size, local_files_only=True
        )
        import torch
        from sentence_transformers import SentenceTransformer
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(self.threads)
        torch.set_float32_matmul_precision("highest")
        with threadpool_limits(limits=self.threads):
            self.model = SentenceTransformer(
                str(self.directory / "model"),
                device="cpu",
                local_files_only=True,
                trust_remote_code=False,
            )
            self.model.max_seq_length = 512
            self.model.eval()
        self.cache_identity = {
            "backend": "local-sentence-transformers",
            "package_identity": self.metadata["identity"],
            "source_identity": self.source_identity,
            "dtype": "float32",
            "threads": threads,
            "batch_size": batch_size,
        }


def package_local_encoder(
    output: Path,
    *,
    snapshot: Path | None = None,
    model_id: str = ENCODER_ID,
    revision: str = ENCODER_REVISION,
) -> dict:
    """Copy and validate consumed weights/tokenizer bytes; atomically publish an immutable package.

    The default resolves only the pinned local HF cache. Explicit snapshots support local
    fine-tuned encoders, whose caller must supply honest model_id/revision provenance.
    Unused upstream ONNX/pickle alternatives and executable module files are not copied.
    """
    if snapshot is None:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json", revision=revision)
        if not isinstance(cached, str):
            raise FileNotFoundError("the pinned query encoder is absent from the local HF cache")
        snapshot = Path(cached).parent
    snapshot = Path(snapshot).resolve()
    for name in REQUIRED:
        if not (snapshot / name).is_file():
            raise ValueError(f"local source is missing required query encoder file: {name}")
    _check_architecture(snapshot)
    names = [*REQUIRED, *[name for name in OPTIONAL if (snapshot / name).is_file()]]
    records = {
        name: {"sha256": _sha(snapshot / name), "bytes": (snapshot / name).stat().st_size}
        for name in sorted(names)
    }
    source_identity = _identity(records)
    output = Path(output)
    if output.exists():
        return validate_local_package(output, expected_source_identity=source_identity)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / (".query-stage-" + uuid.uuid4().hex)
    temporary.mkdir()
    for name in names:
        target = temporary / "model" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snapshot / name, target)
    manifest = {
        "format": FORMAT,
        "model_id": model_id,
        "revision": revision,
        "source_identity": source_identity,
        "query_prefix": QUERY_PREFIX,
        "dimension": DIMENSION,
        "max_length": 512,
        "dtype": "float32",
        "pooling": "CLS then L2",
        "libraries": _versions(),
        "files": {"model/" + name: record["sha256"] for name, record in records.items()},
        "created_utc": datetime.now(UTC).isoformat(),
        "provenance": "agent-packaged local query encoder; no remote code or runtime network",
    }
    manifest["identity"] = _identity(_contract(manifest))
    _json(temporary / "manifest.json", manifest)
    encoder = LocalBGEEncoder(temporary)
    probe = encoder.encode(["water bottle"], queries=True)
    if probe.shape != (1, DIMENSION):
        raise ValueError("local query encoder returned the wrong dimension")
    del probe, encoder
    gc.collect()
    temporary.rename(output)
    return manifest
