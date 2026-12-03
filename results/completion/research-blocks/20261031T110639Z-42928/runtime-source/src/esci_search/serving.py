"""Immutable local bundles, bounded CPU search and timing. Agent-written (2026-10-30).

No query text is logged. HTTP queueing and deployment costs require a separate load test.
"""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from esci_search import config, text


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _safe_asset(root: Path, relative: str) -> Path:
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"unsafe asset path: {relative}")
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError(f"unsafe asset path: {relative}")
    return path


def verify_bundle(root: Path) -> dict:
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or not manifest.get("assets"):
        raise ValueError("invalid bundle manifest")
    for relative, expected in manifest["assets"].items():
        path = _safe_asset(root, relative)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"bundle checksum mismatch: {relative}")
    actual_files = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != root / "manifest.json"
    }
    if actual_files != set(manifest["assets"]):
        raise ValueError("bundle contains unlisted or missing assets")
    expected_id = bundle_identity(manifest["assets"], manifest.get("settings", {}))
    if manifest.get("bundle_id") != expected_id:
        raise ValueError("bundle identity does not match assets and settings")
    if (
        len(root.name) == 24
        and all(c in "0123456789abcdef" for c in root.name)
        and root.name != expected_id
    ):
        raise ValueError("bundle directory identity mismatch")
    for key in (
        "lexical",
        "products",
        "dense",
        "ltr",
        "scorer",
        "clusters",
        "fusion_selection",
        "query_encoder",
    ):
        if manifest.get("settings", {}).get(key):
            relative = manifest["settings"][key]
            path = _safe_asset(root, relative)
            covered = (
                relative in manifest["assets"]
                if path.is_file()
                else any(name.startswith(relative.rstrip("/") + "/") for name in manifest["assets"])
            )
            if not path.exists() or not covered:
                raise ValueError(f"bundle setting is not a checked asset: {key}")
    return manifest


def bundle_identity(assets: dict, settings: dict) -> str:
    payload = json.dumps({"assets": assets, "settings": settings}, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def _query_package(package, *, expected_source_identity=None):
    """Dispatch checked package formats; the ONNX branch imports no training runtime."""
    package = Path(package)
    metadata = json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    from esci_search import query_onnx

    if metadata.get("format") == query_onnx.FORMAT:
        return query_onnx.validate_package(
            package, expected_source_identity=expected_source_identity
        )
    from esci_search.dense_query import validate_local_package

    return validate_local_package(package, expected_source_identity=expected_source_identity)


def _query_source(metadata, source_record):
    """Bind converted queries to a checked parent or the historical base snapshot."""
    from esci_search import query_onnx

    if metadata.get("format") != query_onnx.FORMAT:
        return
    if "query_package_identity" in source_record:
        if metadata["source_package_identity"] == source_record["query_package_identity"]:
            return
        raise ValueError("ONNX query encoder parent package differs from the dense source record")
    # The original zero-shot index predates local query packaging. It captured all
    # model/tokenizer file hashes and sizes, rather than a later package identity.
    # Learned indexes always require their exact parent package; this exception is
    # restricted to the pinned base encoder and reconstructs the original identity.
    files = source_record.get("files")
    if (
        metadata.get("encoder_contract") is not None
        or source_record.get("encoder_contract") is not None
        or not isinstance(files, dict)
        or not files
        or source_record.get("encoder_id") != metadata["model_id"]
        or source_record.get("revision") != metadata["revision"]
        or source_record.get("files_identity") != metadata["source_identity"]
        or query_onnx._digest(files) != metadata["source_identity"]
    ):
        raise ValueError("ONNX query encoder differs from the historical base source snapshot")


def _load_query_encoder(package, *, expected_source_identity):
    metadata = _query_package(package, expected_source_identity=expected_source_identity)
    from esci_search import query_onnx

    if metadata.get("format") == query_onnx.FORMAT:
        return query_onnx.OnnxQueryEncoder(
            package, threads=2, expected_source_identity=expected_source_identity
        )
    from esci_search.dense_query import LocalBGEEncoder

    return LocalBGEEncoder(package, threads=2, expected_source_identity=expected_source_identity)


def _query_encoder_contract(dense_manifest, package):
    """Derive a learned index expectation from verified consumed local model bytes."""
    if dense_manifest["key"].get("encoder_contract") is None:
        return None
    if package is None:
        raise ValueError("learned dense index requires its local query encoder package")
    from esci_search import query_onnx
    from esci_search.retrieval_dense import _encoder_contract

    package = Path(package)
    metadata = _query_package(package)
    if metadata.get("format") == query_onnx.FORMAT:
        contract = metadata["encoder_contract"]
    else:
        contract = _encoder_contract(
            {
                "format": "esci-trained-bge-v1",
                "encoder_id": metadata["model_id"],
                "encoder_revision": metadata["revision"],
                "source_identity": metadata["source_identity"],
                "files": {
                    name.removeprefix("model/"): {
                        "sha256": digest,
                        "bytes": (package / name).stat().st_size,
                    }
                    for name, digest in metadata["files"].items()
                },
            }
        )
    if contract != dense_manifest["key"]["encoder_contract"]:
        raise ValueError("learned dense index differs from its actual local query encoder")
    return contract


def build_bundle(
    *,
    lexical: Path | None = None,
    ltr_model: Path | None = None,
    scorer: Path | None = None,
    dense: Path | None = None,
    output: Path | None = None,
    retrieve_k=500,
    fuse_k=200,
    rerank_k=20,
    fusion: Path | None = None,
    quantized: bool = True,
    query_encoder: Path | None = None,
) -> Path:
    """Copy assets, hash them, then atomically publish a new content-addressed directory."""
    from esci_search import retrieval_lexical as lex

    if (
        any(isinstance(v, bool) or not isinstance(v, int) for v in (retrieve_k, fuse_k, rerank_k))
        or not 1 <= rerank_k <= fuse_k <= retrieve_k <= 1000
    ):
        raise ValueError("require integer 1 <= rerank_k <= fuse_k <= retrieve_k <= 1000")
    template = "tbc"
    if not isinstance(quantized, bool):
        raise TypeError("scorer precision must be explicitly boolean")
    if query_encoder is not None and dense is None:
        raise ValueError("a query encoder requires its dense index")
    if scorer is not None:
        from esci_search.student import validate_export

        template = validate_export(Path(scorer)).get("template", "tbc")
    if template not in text.TEMPLATES:
        raise ValueError("unknown exported field template")
    if lexical is None:
        lexical = lex.index_dir(*lex.selected_config())
    parent = Path(output) if output else config.bundles_dir()
    parent.mkdir(parents=True, exist_ok=True)
    temp = parent / (".building-" + uuid.uuid4().hex)
    temp.mkdir()
    settings = {
        "lexical": "lexical",
        "products": "products.parquet",
        "threads": 2,
        "retrieve_k": retrieve_k,
        "fuse_k": fuse_k,
        "rerank_k": rerank_k,
        "template": template,
        "cleaning_sha256": text.cleaning_fingerprint(),
        "tokenizer_sha256": lex.tokenizer_fingerprint(),
    }
    try:
        if dense is not None:
            dense_manifest = json.loads((Path(dense) / "manifest.json").read_text(encoding="utf-8"))
            _query_encoder_contract(dense_manifest, query_encoder)
            source_path = Path(dense) / "encoder-source.json"
            needs_encoder = (
                source_path.is_file()
                or dense_manifest["key"].get("encoder_contract") is not None
                or dense_manifest["key"].get("encoder_backend")
                == "esci_search.retrieval_dense.BGEEncoder"
            )
            if needs_encoder and (query_encoder is None or not source_path.is_file()):
                raise ValueError(
                    "dense serving requires its checked local query-encoder package and source record"
                )
            if query_encoder is not None:
                source_record = json.loads(source_path.read_text(encoding="utf-8"))
                if source_record["index_id"] != dense_manifest["index_id"]:
                    raise ValueError("query-encoder source record belongs to another dense index")
                # The loader repeats this after copy; no model or tokenizer is fetched at request time.
                query_metadata = _query_package(
                    query_encoder, expected_source_identity=source_record["files_identity"]
                )
                _query_source(query_metadata, source_record)
                from esci_search import query_onnx

                if query_metadata.get("format") == query_onnx.FORMAT:
                    settings["query_encoder_runtime_sha256"] = sha256(Path(query_onnx.__file__))
                if query_metadata.get("identity"):
                    settings["query_encoder_package_identity"] = query_metadata["identity"]
                settings["query_source_identity"] = source_record["files_identity"]
        if scorer is not None:
            settings["scorer_quantized"] = quantized
        if fusion is not None:
            if dense is None:
                raise ValueError("selected fusion requires a dense index")
            selection = json.loads(Path(fusion).read_text(encoding="utf-8"))
            selected = selection.get("selected", {})
            if (
                not selection.get("done")
                or selection.get("split") != "dev"
                or selection.get("gain_table") != "linear_corrected"
                or selected.get("candidate_k") != retrieve_k
                or selected.get("fuse_k") != fuse_k
            ):
                raise ValueError("fusion selection is incomplete or candidate cutoffs differ")
            settings["fusion_params"] = {
                key: selected[key]
                for key in ("weights", "rrf_k", "deduplicate", "ef_search", "template")
            }
            settings["fusion_params"]["dense_index_id"] = selection["source"]["dense_index_id"]
            settings["fusion_selection"] = "fusion-selection.json"
            shutil.copy2(fusion, temp / settings["fusion_selection"])
            if selected["deduplicate"]:
                cluster_path = config.artifacts_dir() / "catalog" / "dup_clusters.parquet"
                cluster_bytes = cluster_path.read_bytes()
                if (
                    hashlib.sha256(cluster_bytes).hexdigest()
                    != selection["source"]["clusters_sha256"]
                ):
                    raise ValueError("duplicate clusters differ from the frozen fusion selection")
                settings["clusters"] = "clusters.parquet"
                (temp / settings["clusters"]).write_bytes(cluster_bytes)
        lexical_manifest = json.loads((Path(lexical) / "manifest.json").read_text(encoding="utf-8"))
        catalog = lex._fresh_catalog()
        if (
            lexical_manifest.get("catalog_source_sha256") != catalog["source_sha256"]
            or lexical_manifest.get("cleaning_sha256") != catalog["cleaning_sha256"]
        ):
            raise ValueError(
                "lexical index and current catalog snapshots differ; rebuild the index"
            )
        settings["catalog_source_sha256"] = catalog["source_sha256"]
        shutil.copytree(lexical, temp / "lexical")
        fields = list(
            dict.fromkeys(
                ("product_id", "title", "brand", "color", "bullets", *text.TEMPLATES[template])
            )
        )
        products = text.product_frame(columns=fields)
        products.write_parquet(temp / "products.parquet", compression="zstd")
        for name, source in (
            ("ltr", ltr_model),
            ("scorer", scorer),
            ("dense", dense),
            ("query_encoder", query_encoder),
        ):
            if source is None:
                continue
            source = Path(source)
            relative = name if source.is_dir() else f"{name}/{source.name}"
            target = temp / relative
            if source.is_dir():
                if name == "dense":
                    # Rebuild shards stay outside deployment. Only these files are consumed.
                    target.mkdir()
                    dm = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
                    names = ["manifest.json", dm["index"]["file"], dm["product_ids"]["file"]]
                    if (source / "encoder-source.json").is_file():
                        names.append("encoder-source.json")
                    for filename in names:
                        shutil.copy2(_safe_asset(source, filename), target / filename)
                else:
                    shutil.copytree(source, target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                sidecar = source.with_suffix(".json")
                if sidecar.is_file():
                    shutil.copy2(sidecar, target.with_suffix(".json"))
            settings[name] = relative
        assets = {
            p.relative_to(temp).as_posix(): sha256(p)
            for p in sorted(temp.rglob("*"))
            if p.is_file()
        }
        bundle_id = bundle_identity(assets, settings)
        manifest = {
            "schema_version": 1,
            "bundle_id": bundle_id,
            "assets": assets,
            "settings": settings,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "provenance": "agent-built; local CPU bundle",
        }
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        verify_bundle(temp)
        # Exercise all component loaders and schema/version checks before atomic publication.
        load_engine(temp)
        final = parent / bundle_id
        if final.exists():
            verify_bundle(final)
            # The staging directory is task-created and always inside the checked parent.
            if temp.resolve().is_relative_to(parent.resolve()):
                shutil.rmtree(temp)
        else:
            temp.rename(final)
        return final
    except Exception as error:
        error.add_note(f"Unpublished staging assets retained for diagnosis: {temp}")
        raise


class SearchEngine:
    def __init__(
        self,
        lexical,
        products,
        *,
        dense=None,
        ltr_model=None,
        scorer=None,
        bundle_id="development",
        retrieve_k=500,
        fuse_k=200,
        rerank_k=20,
        fusion_weights=(1.0, 1.0),
        rrf_k=60.0,
        clusters=None,
    ):
        if not 1 <= rerank_k <= fuse_k <= retrieve_k <= 1000:
            raise ValueError("require 1 <= rerank_k <= fuse_k <= retrieve_k <= 1000")
        if products["product_id"].n_unique() != products.height:
            raise ValueError("duplicate catalog product ids")
        weights = np.asarray(fusion_weights, dtype=float)
        if (
            weights.shape != (2,)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or not weights.any()
            or not np.isfinite(rrf_k)
            or rrf_k < 0
        ):
            raise ValueError(
                "fusion requires two finite nonnegative weights with positive sum and nonnegative RRF constant"
            )
        if clusters and not set(clusters) <= set(products["product_id"].to_list()):
            raise ValueError("duplicate-cluster map contains unknown catalog products")
        self.fusion_weights, self.rrf_k, self.clusters = weights.tolist(), float(rrf_k), clusters
        self.lexical, self.products = lexical, products
        self.dense, self.ltr_model, self.scorer = dense, ltr_model, scorer
        self.ce_template = getattr(scorer, "metadata", {}).get("template", "tbc")
        if self.ce_template not in text.TEMPLATES:
            raise ValueError("unknown cross-encoder field template")
        if not set(text.TEMPLATES[self.ce_template]) <= set(products.columns):
            raise ValueError("catalog lacks fields required by cross-encoder template")
        self.bundle_id = bundle_id
        self.retrieve_k, self.fuse_k, self.rerank_k = retrieve_k, fuse_k, rerank_k
        self._catalog = {row["product_id"]: row for row in products.iter_rows(named=True)}

    def rerank_candidates(self, query: str, k: int | None = None) -> list[dict]:
        """Exact pre-CE candidates/docs/order for offline serving-batch evaluation.

        This takes the identical retrieval and LTR path as search, without invoking the CE.
        k defaults to this bundle's rerank_k; a sweep may inspect up to fuse_k candidates.
        """
        count = self.rerank_k if k is None else k
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= self.fuse_k:
            raise ValueError("trace k must be an integer within the bundle's fused pool")
        return self.search(query, k=1, _trace_k=count)["trace"]

    def rank_for_evaluation(self, query: str) -> dict:
        """Actual serving path with the whole CE head retained for tie-aware offline metrics.

        The ordinary response returns at most ten products. Retaining every reranked member
        here preserves ties crossing that cutoff, with no CE/LTR score-space mixing.
        """
        return self.search(query, k=1, _evaluation=True)

    def search(
        self, query: str, k: int = 10, *, _trace_k: int | None = None, _evaluation: bool = False
    ) -> dict:
        import polars as pl

        if not isinstance(query, str) or not query.strip() or len(query) > 256:
            raise ValueError("query must contain 1 to 256 characters")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= min(10, self.rerank_k):
            raise ValueError("k must be an integer from 1 to 10 within rerank_k")
        start = time.perf_counter()
        query = text.clean_field(query.strip())
        if not query:
            raise ValueError("query is empty after text cleaning")
        timings, fallbacks = {}, []
        t = time.perf_counter()
        ids, scores, _ = self.lexical.search_ids(
            self.lexical.token_ids(text.tokenize(query)), self.retrieve_k
        )
        ranked = [(str(self.lexical.product_ids[int(i)]), float(s)) for i, s in zip(ids, scores)]
        timings["lexical"] = (time.perf_counter() - t) * 1000
        if self.dense is not None:
            from esci_search.retrieval_dense import weighted_rrf

            t = time.perf_counter()
            try:
                local_encoder = getattr(self.dense, "_text_encoder", None)
                dense = (
                    self.dense.search_text(query, k=self.retrieve_k, encoder=local_encoder)
                    if local_encoder is not None
                    else self.dense.search_text(query, k=self.retrieve_k)
                )
                ranked = weighted_rrf(
                    [ranked, dense],
                    weights=self.fusion_weights,
                    rrf_k=self.rrf_k,
                    k=self.fuse_k,
                    clusters=self.clusters,
                )
            except (RuntimeError, OSError) as error:
                fallbacks.append(f"dense unavailable ({type(error).__name__}); lexical retrieval")
            timings["dense_and_fusion"] = (time.perf_counter() - t) * 1000
        ranked = ranked[: self.fuse_k]
        if any(pid not in self._catalog for pid, _ in ranked):
            raise ValueError("index/catalog product mismatch")
        if self.ltr_model is not None and ranked:
            from esci_search import ltr

            t = time.perf_counter()
            pairs = pl.DataFrame(
                {
                    "query_id": [0] * len(ranked),
                    "product_id": [r[0] for r in ranked],
                    "query": [query] * len(ranked),
                }
            )
            hydrated = pl.DataFrame([self._catalog[pid] for pid, _ in ranked])
            timings["hydration"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            features = ltr.build_features(pairs, hydrated)
            timings["features"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            predictions = np.asarray(self.ltr_model.predict(features), dtype=float)
            if predictions.shape != (len(ranked),) or not np.isfinite(predictions).all():
                raise ValueError("invalid LTR predictions")
            ranked = sorted(
                [(row[0], float(s)) for row, s in zip(ranked, predictions)],
                key=lambda item: (-item[1], item[0]),
            )
            timings["ltr"] = (time.perf_counter() - t) * 1000
        if _trace_k is not None:
            timings["total"] = (time.perf_counter() - start) * 1000
            trace = [
                {
                    "query": query,
                    "product_id": pid,
                    "doc": text.doc_text(self._catalog[pid], self.ce_template),
                    "score": score,
                }
                for pid, score in ranked[:_trace_k]
            ]
            return {
                "bundle_id": self.bundle_id,
                "trace": trace,
                "timing_ms": timings,
                "fallbacks": fallbacks,
            }
        if self.scorer is not None and ranked:
            t = time.perf_counter()
            head = ranked[: self.rerank_k]
            docs = [text.doc_text(self._catalog[pid], self.ce_template) for pid, _ in head]
            predictions = np.asarray(
                self.scorer.score_pairs([query] * len(head), docs, batch_size=self.rerank_k)
            )
            if predictions.shape != (len(head),) or not np.isfinite(predictions).all():
                raise ValueError("invalid reranker predictions")
            ranked = (
                sorted(
                    [(row[0], float(s)) for row, s in zip(head, predictions)],
                    key=lambda item: (-item[1], item[0]),
                )
                + ranked[self.rerank_k :]
            )
            timings["cross_encoder"] = (time.perf_counter() - t) * 1000
        if _evaluation:
            head = ranked[: self.rerank_k] if self.scorer is not None else ranked
            timings["total"] = (time.perf_counter() - start) * 1000
            return {
                "bundle_id": self.bundle_id,
                "ranked": [{"product_id": pid, "score": score} for pid, score in head],
                "timing_ms": timings,
                "fallbacks": fallbacks,
                "candidates": len(ranked),
            }
        results = [
            {
                "rank": rank,
                "product_id": pid,
                "title": self._catalog[pid]["title"],
                "brand": self._catalog[pid]["brand"],
                "color": self._catalog[pid]["color"],
                "score": score,
            }
            for rank, (pid, score) in enumerate(ranked[:k], 1)
        ]
        timings["total"] = (time.perf_counter() - start) * 1000
        return {
            "bundle_id": self.bundle_id,
            "results": results,
            "timing_ms": timings,
            "candidates": len(ranked),
            "fallbacks": fallbacks,
        }


def load_engine(bundle: Path) -> SearchEngine:
    import polars as pl

    from esci_search.retrieval_lexical import LexicalIndex, tokenizer_fingerprint

    bundle = Path(bundle)
    manifest = verify_bundle(bundle)
    settings = manifest["settings"]
    lexical_manifest = json.loads(
        (bundle / settings["lexical"] / "manifest.json").read_text(encoding="utf-8")
    )
    if settings.get("catalog_source_sha256") != lexical_manifest.get("catalog_source_sha256"):
        raise ValueError("lexical index and bundled catalog snapshots differ")
    if settings.get("cleaning_sha256") != text.cleaning_fingerprint():
        raise ValueError("bundle text cleaning does not match this implementation")
    if settings.get("tokenizer_sha256") != tokenizer_fingerprint():
        raise ValueError("bundle tokenizer does not match this implementation")
    kwargs = {
        key: settings.get(key, default)
        for key, default in (("retrieve_k", 500), ("fuse_k", 200), ("rerank_k", 20))
    }
    if settings.get("dense"):
        from esci_search.retrieval_dense import DenseIndex

        dense_directory = bundle / settings["dense"]
        dense_manifest = json.loads((dense_directory / "manifest.json").read_text(encoding="utf-8"))
        contract = _query_encoder_contract(
            dense_manifest,
            bundle / settings["query_encoder"] if settings.get("query_encoder") else None,
        )
        kwargs["dense"] = DenseIndex.load(
            dense_directory, threads=2, validate_catalog=False, expected_encoder=contract
        )
        dense_key = kwargs["dense"].meta["key"]
        if dense_key.get("source_sha256") != settings.get("catalog_source_sha256") or dense_key.get(
            "cleaning_sha256"
        ) != settings.get("cleaning_sha256"):
            raise ValueError("dense index and bundled catalog snapshots differ")
        source_path = bundle / settings["dense"] / "encoder-source.json"
        if (
            source_path.is_file()
            or dense_key.get("encoder_contract") is not None
            or dense_key.get("encoder_backend") == "esci_search.retrieval_dense.BGEEncoder"
        ):
            if not settings.get("query_encoder") or not source_path.is_file():
                raise ValueError("dense serving lacks its checked local query encoder")
            source_record = json.loads(source_path.read_text(encoding="utf-8"))
            if source_record["index_id"] != kwargs["dense"].meta["index_id"] or source_record[
                "files_identity"
            ] != settings.get("query_source_identity"):
                raise ValueError("query encoder source record differs from dense index/settings")
            query_metadata = _query_package(
                bundle / settings["query_encoder"],
                expected_source_identity=source_record["files_identity"],
            )
            _query_source(query_metadata, source_record)
            from esci_search import query_onnx

            if query_metadata.get("format") == query_onnx.FORMAT and (
                settings.get("query_encoder_runtime_sha256") != sha256(Path(query_onnx.__file__))
            ):
                raise ValueError("query encoder runtime differs from the frozen bundle")
            kwargs["dense"]._text_encoder = _load_query_encoder(
                bundle / settings["query_encoder"],
                expected_source_identity=source_record["files_identity"],
            )
            if settings.get("query_encoder_package_identity") and (
                kwargs["dense"]._text_encoder.metadata.get("identity")
                != settings["query_encoder_package_identity"]
            ):
                raise ValueError("loaded query encoder package differs from frozen bundle settings")
        if settings.get("fusion_params"):
            params = settings["fusion_params"]
            if (
                kwargs["dense"].meta["index_id"] != params["dense_index_id"]
                or dense_key["template"] != params["template"]
            ):
                raise ValueError("dense index differs from the selected fusion experiment")
            ef = params["ef_search"]
            if (
                isinstance(ef, bool)
                or not isinstance(ef, int)
                or ef < settings.get("retrieve_k", 500)
            ):
                raise ValueError("invalid selected ANN search breadth")
            kwargs["dense"].index.hnsw.efSearch = ef
            kwargs["fusion_weights"], kwargs["rrf_k"] = params["weights"], params["rrf_k"]
            if params["deduplicate"]:
                if not settings.get("clusters"):
                    raise ValueError("selected duplicate merging lacks its frozen cluster map")
                clusters = pl.read_parquet(bundle / settings["clusters"])
                if (
                    clusters["product_id"].n_unique() != clusters.height
                    or clusters.select(pl.any_horizontal(pl.all().is_null()).any()).item()
                ):
                    raise ValueError("invalid frozen duplicate-cluster map")
                if "cluster_size" in clusters.columns:
                    clusters = clusters.filter(pl.col("cluster_size") > 1)
                kwargs["clusters"] = dict(clusters.select("product_id", "cluster_id").iter_rows())
    if settings.get("ltr"):
        from esci_search.ltr import load_model

        kwargs["ltr_model"] = load_model(bundle / settings["ltr"])
        metadata = kwargs["ltr_model"].metadata
        pair_keys = {"paired_dense_index_id", "paired_fusion_params"}
        if (pair_keys | {"paired_clusters_sha256"}) & metadata.keys():
            if (
                not pair_keys <= metadata.keys()
                or "dense" not in kwargs
                or not isinstance(metadata.get("paired_fusion_params"), dict)
            ):
                raise ValueError("paired ranker requires its declared dense index and fusion")
            if metadata["paired_dense_index_id"] != kwargs["dense"].meta["index_id"]:
                raise ValueError("paired ranker and dense index identities differ")
            if metadata["paired_fusion_params"] != settings.get("fusion_params"):
                raise ValueError("paired ranker and fusion settings differ")
            if settings["fusion_params"]["deduplicate"]:
                selection = json.loads(
                    (bundle / settings["fusion_selection"]).read_text(encoding="utf-8")
                )
                expected = metadata.get("paired_clusters_sha256")
                if (
                    not expected
                    or expected != selection["source"].get("clusters_sha256")
                    or expected != sha256(bundle / settings["clusters"])
                ):
                    raise ValueError("paired ranker and duplicate-cluster sources differ")
    if settings.get("scorer"):
        from esci_search.student import OnnxScorer

        quantized = settings.get("scorer_quantized", True)
        if not isinstance(quantized, bool):
            raise ValueError("invalid frozen scorer precision")
        kwargs["scorer"] = OnnxScorer(bundle / settings["scorer"], threads=2, quantized=quantized)
    lexical = LexicalIndex.load(bundle / settings["lexical"])
    products = pl.read_parquet(bundle / settings["products"])
    if (
        lexical.num_docs != products.height
        or products.select("product_id")
        .join(lexical.product_ids.to_frame(), on="product_id", how="anti")
        .height
    ):
        raise ValueError("lexical index and product snapshot have different ids")
    return SearchEngine(lexical, products, bundle_id=manifest["bundle_id"], **kwargs)


def benchmark(engine, queries: list[str], *, warmup=10, repeats=1) -> dict:
    if not queries or repeats < 1 or warmup < 0:
        raise ValueError("nonempty queries, positive repeats and nonnegative warmup required")
    for i in range(warmup):
        engine.search(queries[i % len(queries)])
    times, stages, empty = [], {}, 0
    cpu_start, wall_start = time.process_time(), time.perf_counter()
    for _ in range(repeats):
        for query in queries:
            response = engine.search(query)
            times.append(response["timing_ms"]["total"])
            empty += not bool(response["results"])
            for key, value in response["timing_ms"].items():
                stages.setdefault(key, []).append(value)
    cpu_seconds, wall_seconds = time.process_time() - cpu_start, time.perf_counter() - wall_start
    return {
        "bundle_id": engine.bundle_id,
        "requests": len(times),
        "empty_results": empty,
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "p99_ms": float(np.percentile(times, 99)),
        "cpu_ms_per_query": cpu_seconds * 1000 / len(times),
        "reserved_2vcpu_ms_per_query": 2 * wall_seconds * 1000 / len(times),
        "stage_p95_ms": {key: float(np.percentile(values, 95)) for key, values in stages.items()},
        "scope": "in-process; no HTTP, queueing or cloud cost",
        "cpu_affinity_enforced": False,
        "host": platform.node(),
        "processor": platform.processor(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def create_app(engine: SearchEngine):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, ConfigDict, Field

    app = FastAPI(
        title="ESCI product search", description="Local research demo; ranked product search."
    )
    gate = threading.BoundedSemaphore(1)
    counters = {"requests": 0, "errors": 0, "busy": 0, "empty_results": 0, "total_ms": 0.0}

    class SearchRequest(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        query: str = Field(min_length=1, max_length=256)
        k: int = Field(default=10, ge=1, le=10)

    # With postponed annotations FastAPI needs this local request model in module globals.
    globals()["SearchRequest"] = SearchRequest

    @app.get("/health")
    def health():
        return {"status": "ready", "bundle_id": engine.bundle_id}

    @app.get("/metrics")
    def metrics():
        return {"bundle_id": engine.bundle_id, **counters}

    @app.post("/search")
    def search(request: SearchRequest):
        if not gate.acquire(blocking=False):
            counters["busy"] += 1
            raise HTTPException(status_code=429, detail="search capacity busy; retry later")
        try:
            counters["requests"] += 1
            response = engine.search(request.query, k=request.k)
            counters["total_ms"] += response["timing_ms"]["total"]
            counters["empty_results"] += not bool(response["results"])
            return response
        except ValueError as error:
            counters["errors"] += 1
            raise HTTPException(status_code=400, detail=str(error)) from error
        finally:
            gate.release()

    return app
