"""Fused-candidate LambdaMART with explicit assumed negatives and bounded feature shards.

Agent-written (2026-10-30). The projected reader duplicates only student.load_pool's immutable
format/split/hash/identity/row-count contract; it never materializes doc/teacher_doc strings.
Human grades retain weight1; unjudged products are explicitly assumed gain0 with weight0.1.
Only the frozen inference-available lexical features enter LightGBM. No teacher scores, ranks,
labels, IDs or candidate-source metadata enter its feature matrix. Existing LTR source is intact.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["POLARS_MAX_THREADS"] = "2"
import numpy as np
import polars as pl

from esci_search import config, jobs, leakage, ltr, runs, text

POOL_COLUMNS = [*ltr.KEYS, "query", "query_norm", "label_gain", "label_weight", "label_origin"]
ASSUMPTION = {"gain": 0.0, "weight": 0.1, "origin": "assumed_irrelevant; not a human judgment"}


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _memory():
    if os.name == "nt":
        from esci_search.loadtest import memory_usage

        return memory_usage()
    return {"scope": "Windows process counters unavailable"}


def _metadata(directory):
    directory = Path(directory)
    metadata = json.loads((directory / "pool.json").read_text(encoding="utf-8"))
    if metadata.get("format") != "esci-student-pool-v1" or metadata.get("split") != "train":
        raise ValueError("unsupported or non-train augmented candidate pool")
    if ltr._sha(directory / "pairs.parquet") != metadata.get("pairs_sha256"):
        raise ValueError("augmented pool parquet checksum mismatch")
    if _digest(metadata["contract"]) != metadata["identity"]:
        raise ValueError("augmented pool manifest identity mismatch")
    return metadata


def load_projected_pool(directory):
    """Same immutable student.load_pool contract, document-free Parquet column projection."""
    directory = Path(directory)
    metadata = _metadata(directory)
    frame = pl.scan_parquet(directory / "pairs.parquet").select(POOL_COLUMNS).collect()
    if frame.height != metadata["n_pairs"]:
        raise ValueError("augmented pool manifest row count mismatch")
    if ltr._sha(directory / "pairs.parquet") != metadata["pairs_sha256"]:
        raise ValueError("augmented pool parquet changed during projected read")
    return frame, metadata


def training_targets(frame):
    """Preserve exact input key order; confidence is a target weight, never a feature."""
    if {*ltr.KEYS, "label_gain", "label_origin", "label_weight"} - set(frame.columns):
        raise ValueError("training target columns missing")
    if frame.select(pl.any_horizontal(pl.all().is_null()).any()).item():
        raise ValueError("null training pool values")
    origin = frame["label_origin"]
    # Student pools prescribe float32 targets. Map their canonical stored gains to integer
    # classes instead of comparing float32 .1/.01 to unequal float64 representations.
    gain = frame["label_gain"].cast(pl.Float32).to_numpy()
    weight = frame["label_weight"].cast(pl.Float32).to_numpy()
    human = (origin == "human").to_numpy()
    assumed = (origin == "assumed_irrelevant").to_numpy()
    if not (human | assumed).all() or not np.isfinite(gain).all() or not np.isfinite(weight).all():
        raise ValueError("unknown label origin or non-finite target/weight")
    canonical = np.asarray(ltr.LABEL_GAIN, dtype=np.float32)
    if not np.isin(gain[human], canonical).all() or not (weight[human] == np.float32(1.0)).all():
        raise ValueError("human grades must be four corrected gains at weight1")
    if not (gain[assumed] == 0).all() or not (weight[assumed] == np.float32(0.1)).all():
        raise ValueError("assumed irrelevant rows require gain0 and explicit weight0.1")
    indices = np.full(frame.height, -1, dtype=np.int32)
    for index, value in enumerate(canonical):
        indices[gain == value] = index
    return frame.select(ltr.KEYS).with_columns(
        pl.Series("label_index", indices), pl.Series("sample_weight", weight)
    )


def validate_training_pool(frame, metadata, train_queries, human_labels):
    if metadata.get("split") != "train" or metadata["contract"].get("top_k") != 200:
        raise ValueError("fused LTR requires a train-only retrieved top200 union")
    assumption = metadata["contract"].get("unjudged_label_assumption", {})
    if assumption.get("gain") != 0 or assumption.get("weight") != 0.1:
        raise ValueError("frozen assumed-negative policy differs from gain0/weight0.1")
    ltr._validate_pairs(frame)
    targets = training_targets(frame)
    scope = frame.select("query_id", "query", "query_norm").unique()
    train_queries = train_queries.select("query_id", "query", "query_norm").unique()
    leakage.assert_train_only(
        scope["query_norm"].to_list(),
        train_queries=train_queries["query_norm"].to_list(),
        what="fused LTR pool",
    )
    if (
        scope.height != train_queries.height
        or scope.join(train_queries, on=scope.columns, how="anti").height
    ):
        raise ValueError("pool must preserve exact full train query IDs/text/normalization")
    if human_labels.select(pl.struct(ltr.KEYS).is_duplicated().any()).item():
        raise ValueError("duplicate human judgments")
    observed = targets.filter(frame["label_origin"] == "human").select(*ltr.KEYS, "label_index")
    expected = human_labels.select(
        *ltr.KEYS,
        pl.col("esci_label")
        .replace_strict(ltr.LABEL_INDEX, return_dtype=pl.Int32)
        .alias("label_index"),
    )
    if (
        observed.height != expected.height
        or observed.join(expected, on=observed.columns, how="anti").height
    ):
        raise ValueError("pool human judgment coverage or grades differ from current train labels")


def pair_features(frame, products):
    return ltr.build_features(frame.select(*ltr.KEYS, "query"), products).select(
        *ltr.KEYS, *ltr.FEATURE_NAMES
    )


def _contract(directory, shard_rows):
    metadata = _metadata(directory)
    source = runs.run_path("B", "train", metadata["contract"]["system"])
    if ltr._sha(source) != metadata["contract"]["source_sha256"]:
        raise ValueError("pool frozen retrieval source hash changed")
    return {
        "pool_identity": metadata["identity"],
        "pool_sha256": metadata["pairs_sha256"],
        "pool_metadata_sha256": ltr._sha(Path(directory) / "pool.json"),
        "training_data_sha256": ltr._sha(config.prepared_dir() / "us_train_dev.parquet"),
        "catalog_sha256": ltr._sha(text.products_clean_path()),
        "augmentation_source_sha256": ltr._sha(Path(__file__)),
        "feature_signature": ltr.feature_signature(),
        "feature_names": list(ltr.FEATURE_NAMES),
        "dtype": "float32",
        "shard_rows": shard_rows,
        "histogram_binning_seed": 0,
        "unjudged_assumption": ASSUMPTION,
    }


def _checked_shards(cache, manifest):
    for shard in manifest["shards"]:
        if ltr._sha(cache / shard["file"]) != shard["sha256"]:
            raise ValueError("fused LTR feature shard checksum mismatch")


def prepare_features(directory, *, shard_rows=8192, max_minutes=None, log=print):
    """Cache bounded tokenization dictionaries; never create all-pool Python row records."""
    if isinstance(shard_rows, bool) or not isinstance(shard_rows, int) or shard_rows < 1:
        raise ValueError("positive integer shard_rows required")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return None
    directory = Path(directory)
    contract = _contract(directory, shard_rows)
    cache = config.artifacts_dir() / "augmented_ltr" / "features" / _digest(contract)[:20]
    path = cache / "features.json"
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if state:
        if state["contract"] != contract:
            raise ValueError("fused feature cache belongs to another source contract")
        _checked_shards(cache, state)
        if state["complete"]:
            return cache
    frame, metadata = load_projected_pool(directory)
    frame = frame.sort(ltr.KEYS)
    queries = runs.candidates("train").select("query_id", "query", "query_norm").unique()
    validate_training_pool(frame, metadata, queries, runs.labels("train"))
    cache.mkdir(parents=True, exist_ok=True)
    groups = (
        frame.group_by("query_id", maintain_order=True).len()["len"].to_numpy().astype(np.int32)
    )
    group_path = cache / "groups.npy"
    if not group_path.exists():
        with group_path.open("wb") as stream:
            np.save(stream, groups)
    if not np.array_equal(np.load(group_path), groups):
        raise ValueError("cached training groups differ from exact pool order")
    if state is None:
        state = {
            "complete": False,
            "pool_directory": str(directory.resolve()),
            "contract": contract,
            "n_rows": frame.height,
            "n_queries": len(groups),
            "groups_sha256": ltr._sha(group_path),
            "n_human": frame.filter(pl.col("label_origin") == "human").height,
            "n_assumed_irrelevant": frame.filter(
                pl.col("label_origin") == "assumed_irrelevant"
            ).height,
            "shards": [],
            "memory_start": _memory(),
        }
        _write(path, state)
    products = None
    completed = {s["offset"]: s for s in state["shards"]}
    for offset in range(0, frame.height, shard_rows):
        block = frame.slice(offset, shard_rows)
        if offset in completed:
            saved = pl.read_parquet(cache / completed[offset]["file"], columns=ltr.KEYS)
            if not saved.equals(block.select(ltr.KEYS)):
                raise ValueError("cached shard key/order coverage differs from training targets")
            continue
        if budget.expired():
            return None
        if products is None:
            products = text.product_frame(columns=ltr.FIELDS)
        selected = products.filter(
            pl.col("product_id").is_in(block["product_id"].unique().to_list())
        )
        features = pair_features(block, selected).with_columns(
            pl.col(ltr.FEATURE_NAMES).cast(pl.Float32)
        )
        targets = training_targets(block)
        if not features.select(ltr.KEYS).equals(targets.select(ltr.KEYS)):
            raise ValueError("feature/target/weight key order differs")
        table = features.with_columns(targets["label_index"], targets["sample_weight"])
        output = cache / f"{offset:09d}.parquet"
        temporary = output.with_suffix(".part")
        table.write_parquet(temporary, compression="zstd")
        temporary.replace(output)
        state["shards"].append(
            {
                "file": output.name,
                "offset": offset,
                "rows": block.height,
                "sha256": ltr._sha(output),
            }
        )
        state["memory_latest"] = _memory()
        _write(path, state)
        log(
            f"[fused LTR features] {min(offset + shard_rows, frame.height):,}/{frame.height:,}",
            flush=True,
        )
    state["complete"] = True
    state["memory_complete"] = _memory()
    _write(path, state)
    return cache


def _load_features(cache):
    cache = Path(cache)
    manifest = json.loads((cache / "features.json").read_text(encoding="utf-8"))
    if not manifest["complete"]:
        raise ValueError("fused LTR training features are incomplete")
    if (
        _contract(manifest["pool_directory"], manifest["contract"]["shard_rows"])
        != manifest["contract"]
    ):
        raise ValueError("fused LTR feature/pool/source implementation changed")
    _checked_shards(cache, manifest)
    if ltr._sha(cache / "groups.npy") != manifest["groups_sha256"]:
        raise ValueError("training group checksum mismatch")
    return manifest


def model_path(*, seed=1):
    return config.models_dir() / "L5-fused" / f"lexical-s{seed}.txt"


def _dataset(cache, manifest):
    import lightgbm as lgb

    binary = cache / "dataset.bin"
    sidecar = binary.with_suffix(".json")
    identity = ltr._sha(cache / "features.json")
    if binary.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        if meta["features_sha256"] != identity or meta["sha256"] != ltr._sha(binary):
            raise ValueError("cached LightGBM binary source/checksum mismatch")
        return lgb.Dataset(
            str(binary),
            params={"feature_pre_filter": False, "data_random_seed": 0},
            free_raw_data=True,
        )
    n, names = manifest["n_rows"], manifest["contract"]["feature_names"]
    x = np.lib.format.open_memmap(
        cache / "matrix.npy", mode="w+", dtype=np.float32, shape=(n, len(names))
    )
    y = np.lib.format.open_memmap(cache / "labels.npy", mode="w+", dtype=np.int32, shape=(n,))
    weight = np.lib.format.open_memmap(
        cache / "weights.npy", mode="w+", dtype=np.float32, shape=(n,)
    )
    expected_offset = 0
    for shard in sorted(manifest["shards"], key=lambda s: s["offset"]):
        if shard["offset"] != expected_offset:
            raise ValueError("feature shards do not cover consecutive training rows")
        block = pl.read_parquet(cache / shard["file"])
        end = expected_offset + block.height
        x[expected_offset:end] = block.select(names).to_numpy()
        y[expected_offset:end] = block["label_index"].to_numpy()
        weight[expected_offset:end] = block["sample_weight"].to_numpy()
        expected_offset = end
    if expected_offset != n:
        raise ValueError("feature shards do not cover full training pool")
    x.flush()
    y.flush()
    weight.flush()
    dataset = lgb.Dataset(
        x,
        label=y,
        weight=weight,
        group=np.load(cache / "groups.npy"),
        feature_name=names,
        params={"num_threads": 2, "feature_pre_filter": False, "data_random_seed": 0},
        free_raw_data=True,
    )
    dataset.construct()
    temporary = binary.with_suffix(".part")
    temporary.unlink(missing_ok=True)
    dataset.save_binary(str(temporary))
    temporary.replace(binary)
    _write(sidecar, {"features_sha256": identity, "sha256": ltr._sha(binary), "memory": _memory()})
    del x, y, weight
    gc.collect()
    return dataset


def load_model(*, seed=1):
    model = ltr.load_model(model_path(seed=seed))
    if model.metadata.get("augmentation_source_sha256") != ltr._sha(Path(__file__)):
        raise ValueError("fused LTR training implementation changed")
    if model.feature_names != list(ltr.FEATURE_NAMES):
        raise ValueError("fused LTR requires the frozen lexical-only serving feature schema")
    return model


def train(cache, *, seeds=(1, 2, 3), iterations=160, max_minutes=None):
    """Train complete fixed-budget seeds; time budget is checked between fits, never early-stops."""
    import lightgbm as lgb

    if (
        iterations < 1
        or not seeds
        or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds)
    ):
        raise ValueError("positive iterations and integer seeds required")
    budget, cache = jobs.Budget(max_minutes), Path(cache)
    manifest = _load_features(cache)
    outputs, dataset = [], None
    for seed in seeds:
        identity = {
            **manifest["contract"],
            "seed": seed,
            "iterations": iterations,
            "feature_manifest_sha256": ltr._sha(cache / "features.json"),
        }
        path = model_path(seed=seed)
        if path.exists():
            model = load_model(seed=seed)
            if model.metadata.get("training_contract") != identity:
                raise ValueError("existing fused model has another training contract")
            outputs.append({"seed": seed, "path": str(path), "complete": True, "reused": True})
            continue
        if budget.expired():
            outputs.append({"seed": seed, "complete": False})
            break
        if dataset is None:
            dataset = _dataset(cache, manifest)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "label_gain": ltr.LABEL_GAIN,
            "lambdarank_truncation_level": 50,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 20,
            "lambda_l2": 1.0,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "seed": seed,
            "feature_fraction_seed": seed,
            "bagging_seed": seed,
            "data_random_seed": 0,
            "num_threads": 2,
            "deterministic": True,
            "force_col_wise": True,
            "feature_pre_filter": False,
            "verbosity": -1,
        }
        started = time.perf_counter()
        booster = lgb.train(params, dataset, num_boost_round=iterations)
        model = ltr.Ranker(
            booster,
            list(ltr.FEATURE_NAMES),
            {
                "training_contract": identity,
                "augmentation_source_sha256": ltr._sha(Path(__file__)),
                "seed": seed,
                "iterations": iterations,
                "training_split": "train",
                "training_rows": manifest["n_rows"],
                "training_queries": manifest["n_queries"],
                "human_rows": manifest["n_human"],
                "assumed_irrelevant_rows": manifest["n_assumed_irrelevant"],
                "label_gain": ltr.LABEL_GAIN,
                "truncation_level": 50,
                "num_threads": 2,
                "unjudged_assumption": ASSUMPTION,
                "with_negation": True,
                "include_cosines": False,
                "fit_seconds": time.perf_counter() - started,
                "memory_after_fit": _memory(),
                "budget_scope": f"checked between complete fixed{iterations}-iteration fits; no dev early stopping",
                "seed_scope": "tree/feature/bagging seeds vary; one shared seed0 histogram binning cache",
            },
        )
        model.save(path)
        outputs.append(
            {
                "seed": seed,
                "path": str(path),
                "complete": True,
                "reused": False,
                "seconds": model.metadata["fit_seconds"],
                "memory": model.metadata["memory_after_fit"],
            }
        )
        print(f"[fused LTR train] seed{seed} complete", flush=True)
    return outputs


def score(
    *,
    split="dev",
    seeds=(1, 2, 3),
    protocol="A",
    input_system="B-hybrid-rrf",
    input_k=200,
    output_k=50,
    max_minutes=None,
    query_shard_size=50,
):
    """Score complete judged lists or actual fused pools; never read sealed labels."""
    from esci_search import reporting

    if split not in ("dev", "test"):
        raise ValueError("only dev/test score export; train scores require cross-fitting")
    if protocol not in ("A", "B") or not 0 < output_k <= input_k or query_shard_size < 1:
        raise ValueError("valid protocol and positive bounded cutoffs required")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    models = {seed: load_model(seed=seed) for seed in seeds}
    candidates = runs.candidates(split).select(*ltr.KEYS, "query")
    ltr._validate_pairs(candidates)
    queries = candidates.select("query_id", "query").unique().sort("query_id")
    if protocol == "A":
        pool = candidates.select(ltr.KEYS)
        source = config.prepared_dir() / (
            "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
        )
        source_sha = ltr._sha(source)
    else:
        source = runs.run_path("B", split, input_system)
        source_metadata = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        source_frame, source_sha = reporting.read_run_bytes(source)
        if source_sha != source_metadata.get("sha256"):
            raise ValueError("fused input run checksum mismatch")
        runs._validate(source_frame, "B", split)
        if (
            not source_frame["rank"].dtype.is_integer()
            or (source_frame["rank"] <= 0).any()
            or source_frame.select(pl.struct("query_id", "rank").is_duplicated().any()).item()
        ):
            raise ValueError("fused input ranks must be positive unique integers")
        rank_groups = source_frame.group_by("query_id").agg(
            pl.len().alias("n"),
            pl.col("rank").min().alias("first"),
            pl.col("rank").max().alias("last"),
        )
        if rank_groups.filter((pl.col("first") != 1) | (pl.col("last") != pl.col("n"))).height:
            raise ValueError("fused input ranks must be consecutive from one")
        if source_frame.join(queries, on="query_id", how="anti").height:
            raise ValueError("fused reranking input contains unknown query IDs")
        pool = source_frame.filter(pl.col("rank") <= input_k).select(*ltr.KEYS)
        del source_frame
    del candidates
    identity = {
        "protocol": protocol,
        "source_sha256": source_sha,
        "feature_signature": ltr.feature_signature(),
        "module_sha256": ltr._sha(Path(__file__)),
        "catalog_sha256": ltr._sha(text.products_clean_path()),
        "queries_sha256": _digest(queries.to_dicts()),
        "input_k": input_k if protocol == "B" else None,
        "output_k": output_k if protocol == "B" else None,
        "query_shard_size": query_shard_size,
        "models": {str(seed): ltr._sha(model_path(seed=seed)) for seed in seeds},
    }
    cache = config.artifacts_dir() / "augmented_ltr" / "scores" / _digest(identity)[:20]
    progress = cache / "progress.json"
    state = (
        json.loads(progress.read_text())
        if progress.exists()
        else {"identity": identity, "parts": {}}
    )
    if state["identity"] != identity:
        raise ValueError("fused score cache source identity mismatch")
    products = None
    for offset in range(0, queries.height, query_shard_size):
        missing = []
        for seed in seeds:
            name = f"s{seed}-{offset:06d}.parquet"
            if name in state["parts"]:
                if ltr._sha(cache / name) != state["parts"][name]:
                    raise ValueError("fused score shard checksum mismatch")
            else:
                missing.append((seed, name))
        if not missing:
            continue
        if budget.expired():
            return False
        if products is None:
            products = text.product_frame(columns=ltr.FIELDS)
        q = queries.slice(offset, query_shard_size)
        pairs = pool.filter(pl.col("query_id").is_in(q["query_id"].to_list())).join(
            q, on="query_id"
        )
        selected = products.filter(
            pl.col("product_id").is_in(pairs["product_id"].unique().to_list())
        )
        features = pair_features(pairs, selected)
        for seed, name in missing:
            frame = (
                features.select(ltr.KEYS)
                .with_columns(pl.Series("score", models[seed].predict(features)))
                .sort(["query_id", "score", "product_id"], descending=[False, True, False])
                .with_columns(
                    pl.col("product_id").cum_count().over("query_id").cast(pl.Int32).alias("rank")
                )
            )
            if protocol == "B":
                frame = frame.filter(pl.col("rank") <= output_k)
            cache.mkdir(parents=True, exist_ok=True)
            temporary = (cache / name).with_suffix(".part")
            frame.write_parquet(temporary, compression="zstd")
            temporary.replace(cache / name)
            state["parts"][name] = ltr._sha(cache / name)
            state["memory_latest"] = _memory()
            _write(progress, state)
        print(
            f"[fused LTR {protocol}/{split}] {min(offset + query_shard_size, queries.height)}/{queries.height}",
            flush=True,
        )
    for seed in seeds:
        parts = [
            pl.read_parquet(cache / name)
            for name in sorted(state["parts"])
            if name.startswith(f"s{seed}-")
        ]
        frame = (
            pl.concat(parts)
            if parts
            else pl.DataFrame(
                schema={
                    "query_id": pl.Int64,
                    "product_id": pl.String,
                    "score": pl.Float64,
                    "rank": pl.Int32,
                }
            )
        )
        runs.write_run(
            frame,
            protocol=protocol,
            split=split,
            system=f"B-fused-ltr-s{seed}" if protocol == "B" else f"L5-fused-lambdamart-s{seed}",
            meta={
                "rung": "L5",
                "seed": seed,
                "config": identity,
                "training_unjudged_policy": ASSUMPTION,
                "input_system": input_system if protocol == "B" else None,
                "input_k": input_k if protocol == "B" else None,
                "output_k": output_k if protocol == "B" else None,
                "memory": state.get("memory_latest"),
            },
        )
    return True
