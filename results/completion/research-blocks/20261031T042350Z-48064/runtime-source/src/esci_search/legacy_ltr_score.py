"""Bounded label-free A scoring for immutable original L5 models.

No frozen ltr/text/augmented_ltr implementation changes. Feature values and predictions use
the original functions directly, while candidate/product dictionaries remain query-sharded.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import platform
from pathlib import Path

import polars as pl

from esci_search import config, jobs, leakage, ltr, reporting, runs, text


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _read_cached(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("legacy cached prediction checksum mismatch")
    return pl.read_parquet(io.BytesIO(raw))


def score(
    *,
    split="test",
    variant="lexical",
    seeds=(1, 2, 3),
    query_shard_size=50,
    max_minutes=None,
    log=print,
):
    """Keep exact A coverage; never read labels or generate missing cosine sources."""
    if split not in ("dev", "test") or variant not in ("lexical", "noneg", "cosine"):
        raise ValueError("legacy scoring accepts dev/test and lexical/noneg/cosine")
    if type(query_shard_size) is not int or query_shard_size < 1 or not seeds:
        raise ValueError("positive query shard size and nonempty seeds required")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    with_negation, include_cosines = variant != "noneg", variant == "cosine"
    expected = [
        n
        for n in ltr.FEATURE_NAMES
        if with_negation or (not n.startswith("neg_term_") and n != "query_has_negation")
    ]
    if include_cosines:
        expected += sorted(ltr.COSINE_SYSTEMS)
    models, model_hashes, model_manifest_hashes = {}, {}, {}
    for seed in seeds:
        path = ltr.model_path(
            seed=seed, with_negation=with_negation, include_cosines=include_cosines
        )
        model = ltr.load_model(path)
        manifest_bytes = path.with_suffix(".json").read_bytes()
        observed_model_sha = ltr._sha(path)
        if model.metadata.get("model_sha256") != observed_model_sha or model.metadata != json.loads(
            manifest_bytes
        ):
            raise ValueError(
                "loaded legacy model provenance differs from current immutable artifacts"
            )
        if leakage.check_feature_columns(model.feature_names) != expected:
            raise ValueError("legacy model differs from the frozen serving-feature allowlist")
        models[seed] = model
        model_hashes[str(seed)] = observed_model_sha
        model_manifest_hashes[str(seed)] = hashlib.sha256(manifest_bytes).hexdigest()
    prepared = config.prepared_dir() / (
        "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    )
    prepared_sha = ltr._sha(prepared)
    scan = pl.scan_parquet(prepared)
    if split == "dev":
        scan = scan.filter(pl.col("role") == "dev")
    pairs = scan.select(*ltr.KEYS, "query").collect()
    ltr._validate_pairs(pairs)
    if not pairs.height:
        raise ValueError("empty legacy candidate population")
    population = pairs.select("query_id", "query").unique().sort("query_id")
    cosines, cosine_hashes = {}, {}
    if include_cosines:
        for name, system in ltr.COSINE_SYSTEMS.items():
            path = runs.run_path("A", split, system)
            if not path.is_file() or not path.with_suffix(".json").is_file():
                raise ValueError(f"registered zero-shot cosine source is missing: {system}")
            frame, digest = reporting.read_run_bytes(path)
            if (
                json.loads(path.with_suffix(".json").read_text(encoding="utf-8")).get("sha256")
                != digest
            ):
                raise ValueError("registered cosine source checksum mismatch")
            cosines[name], cosine_hashes[name] = frame, digest
    catalog_sha = ltr._sha(text.products_clean_path())
    contract = {
        "split": split,
        "variant": variant,
        "feature_signature": ltr.feature_signature(),
        "source_sha256": prepared_sha,
        "catalog_sha256": catalog_sha,
        "model_sha256": model_hashes,
        "model_manifest_sha256": model_manifest_hashes,
        "cosine_sha256": cosine_hashes,
        "query_shard_size": query_shard_size,
        "scorer_source_sha256": ltr._sha(Path(__file__)),
        "runtime": {
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ("numpy", "polars", "lightgbm", "PyStemmer")
            },
        },
    }
    identity = _digest(contract)
    cache = config.artifacts_dir() / "ltr" / "legacy-score" / identity[:24]
    progress = cache / "progress.json"
    state = (
        json.loads(progress.read_text(encoding="utf-8"))
        if progress.exists()
        else {"contract": contract, "identity": identity, "parts": {}}
    )
    if state.get("identity") != identity or state.get("contract") != contract:
        raise ValueError("legacy scoring cache source identity mismatch")
    expected_parts = {
        f"s{seed}-{offset:06d}.parquet"
        for seed in seeds
        for offset in range(0, population.height, query_shard_size)
    }
    if set(state["parts"]) - expected_parts:
        raise ValueError("legacy scoring cache contains unknown parts")
    products = None
    for offset in range(0, population.height, query_shard_size):
        missing = []
        for seed in seeds:
            name = f"s{seed}-{offset:06d}.parquet"
            if name in state["parts"]:
                _read_cached(cache / name, state["parts"][name])
            else:
                missing.append((seed, name))
        if not missing:
            continue
        if budget.expired():
            return False
        if products is None:
            products = text.product_frame(columns=ltr.FIELDS)
        ids = population.slice(offset, query_shard_size)["query_id"].to_list()
        block = pairs.filter(pl.col("query_id").is_in(ids))
        selected = products.filter(
            pl.col("product_id").is_in(block["product_id"].unique().to_list())
        )
        block_cosines = {
            name: frame.filter(pl.col("query_id").is_in(ids)) for name, frame in cosines.items()
        }
        features = ltr.build_features(block, selected, zero_shot_scores=block_cosines)
        for seed, name in missing:
            frame = features.select(ltr.KEYS).with_columns(
                pl.Series("score", models[seed].predict(features))
            )
            output = cache / name
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_suffix(".part")
            frame.write_parquet(temporary, compression="zstd")
            temporary.replace(output)
            state["parts"][name] = ltr._sha(output)
            _write(progress, state)
        log(
            f"[legacy L5 {variant}/{split}] {min(offset + query_shard_size, population.height)}/{population.height}",
            flush=True,
        )
    if set(state["parts"]) != expected_parts:
        raise ValueError("legacy prediction coverage is incomplete")
    if ltr._sha(prepared) != prepared_sha or ltr._sha(text.products_clean_path()) != catalog_sha:
        raise ValueError("legacy candidate/catalog input changed during scoring")
    for name, system in ltr.COSINE_SYSTEMS.items() if include_cosines else []:
        if ltr._sha(runs.run_path("A", split, system)) != cosine_hashes[name]:
            raise ValueError("registered cosine source changed during scoring")
    for seed in seeds:
        path = ltr.model_path(
            seed=seed, with_negation=with_negation, include_cosines=include_cosines
        )
        if (
            ltr._sha(path) != model_hashes[str(seed)]
            or ltr._sha(path.with_suffix(".json")) != model_manifest_hashes[str(seed)]
        ):
            raise ValueError("legacy model changed during scoring")
        frames = []
        for name in sorted(state["parts"]):
            if name.startswith(f"s{seed}-"):
                frames.append(_read_cached(cache / name, state["parts"][name]))
        result = pl.concat(frames)
        runs.write_run(
            result,
            protocol="A",
            split=split,
            system=ltr.system_name(
                seed, with_negation=with_negation, include_cosines=include_cosines
            ),
            meta={
                "rung": "L5",
                "seed": seed,
                "model_sha256": model_hashes[str(seed)],
                "feature_signature": contract["feature_signature"],
                "config": contract,
                "query_population": population.height,
                "complete": True,
                "labels_read": False if split == "test" else None,
                "labels_used_for_predictions": False,
                "label_io_scope": "test candidates contain no labels"
                if split == "test"
                else "input projection excludes labels; frozen A coverage validator decodes the shared train/dev file",
                "scoring": "frozen build_features/predict in bounded query shards",
            },
        )
    return True
