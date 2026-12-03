"""Separate fold1 LambdaMART paired with the fold0 learned retriever.

This is not a full-train student pool. Frozen lexical feature/target/Dataset primitives are
reused without editing their source. No teacher, label, retrieval score/rank or ID is a feature.
"""

from __future__ import annotations

import gc
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
from filelock import FileLock

from esci_search import augmented_ltr as base
from esci_search import config, jobs, leakage, ltr, runs, text
from esci_search.data import normalize_query
from esci_search.retrieval_dense import _identity as query_digest

FORMAT = "esci-train-b-ltr-pool-v1"
PROSPECTIVE_ID = "50db943a2dc2d00a1dc5df5a74e1be623f457e3300e61c7583e2dc0049f18fd8"
ASSUMPTION = base.ASSUMPTION
training_targets = base.training_targets
pair_features = base.pair_features
_digest, _write, _memory = base._digest, base._write, base._memory


def _json(path, guards=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    if guards is not None:
        guards[str(path)] = _sha_bytes(raw)
    return json.loads(raw)


def _sha_bytes(raw):
    import hashlib

    return hashlib.sha256(raw).hexdigest()


def _table(path, expected=None, columns=None, guards=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = _sha_bytes(raw)
    if expected is not None and digest != expected:
        raise ValueError("train-B parquet/shard checksum mismatch")
    if guards is not None:
        guards[str(path)] = digest
    return pl.read_parquet(io.BytesIO(raw), columns=columns)


def _guard(guards):
    if any(ltr._sha(Path(path)) != digest for path, digest in guards.items()):
        raise ValueError("train-B source/model/catalog bytes changed")


def _artifact(directory, name):
    root = Path(directory).resolve()
    path = root / name
    if Path(name).name != name or path.is_symlink() or path.resolve().parent != root:
        raise ValueError("train-B shard path must stay within its artifact root")
    return path


def _check_shards(cache, state):
    for record in state["shards"]:
        if ltr._sha(_artifact(cache, record["file"])) != record["sha256"]:
            raise ValueError("train-B feature shard checksum mismatch")


def _source_guards():
    return {str(Path(path).resolve()): ltr._sha(Path(path)) for path in (__file__, base.__file__)}


def _prepared(split, guards, *, labels=False):
    if split not in ("train", "dev", "test") or (labels and split != "train"):
        raise ValueError("training labels are train-only; inference uses candidate columns")
    path = config.prepared_dir() / (
        "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    )
    columns = [*ltr.KEYS, "query", "query_norm"]
    if split != "test":
        columns += ["role"]
    if labels:
        columns += ["esci_label"]
    frame = _table(path, columns=columns, guards=guards)
    if split != "test":
        frame = frame.filter(pl.col("role") == split).drop("role")
    ltr._validate_pairs(frame)
    queries = frame.select("query_id", "query", "query_norm").unique().sort("query_id")
    if (
        not queries.height
        or queries["query_id"].n_unique() != queries.height
        or queries.null_count().sum_horizontal().item()
        or queries["query_norm"].to_list() != [normalize_query(q) for q in queries["query"]]
    ):
        raise ValueError("nonempty unambiguous candidate query population required")
    return frame, queries


def _pairing(metadata):
    recipe = metadata.get("config", {})
    params, fit = recipe.get("paired_fusion_params", {}), recipe.get("fit", {})
    expected_keys = {"weights", "rrf_k", "deduplicate", "ef_search", "template", "dense_index_id"}
    index = recipe.get("paired_dense_index_id")
    if (
        set(params) != expected_keys
        or not isinstance(index, str)
        or not index
        or params.get("dense_index_id") != index
        or params.get("weights") != [1.0, 0.5]
        or params.get("rrf_k") != 60
        or params.get("deduplicate") is not True
        or params.get("template") != "tbc"
        or type(params.get("ef_search")) is not int
        or params["ef_search"] < 500
        or recipe.get("lexical_template") != "tbcb"
        or fit.get("plan_identity") != PROSPECTIVE_ID
        or fit.get("arm") not in ("in-batch", "labeled-i", "mined")
        or fit.get("seed") not in (1, 2, 3)
        or fit.get("dense_index_id") != index
        or fit.get("dense_ef_search") != params["ef_search"]
        or any(
            not fit.get(k)
            for k in ("training_fingerprint", "checkpoint_identity", "calibration_sha256")
        )
        or not recipe.get("clusters_sha256")
    ):
        raise ValueError("learned fixed-fusion/encoder-index pairing is missing or inconsistent")
    return {
        "paired_dense_index_id": index,
        "paired_fusion_params": params,
        "paired_clusters_sha256": recipe["clusters_sha256"],
        "encoder_context": fit,
        "lexical_template": "tbcb",
    }


def _registration(guards):
    path = config.results_dir() / "retriever_prospective_selection.json"
    plan = _json(path, guards)
    if (
        plan.get("identity") != PROSPECTIVE_ID
        or query_digest({k: v for k, v in plan.items() if k != "identity"}) != PROSPECTIVE_ID
        or plan["training"].get("train_fold") != 0
        or plan["training"].get("fold_salt") != runs.FOLD_SALT
        or plan["downstream"].get("ltr_train_fold") != 1
    ):
        raise ValueError("learned encoder registration/fold source changed")
    return plan["training_preparation"]["data_sources"]


def _run_path(source, split):
    path = (
        Path(source)
        if isinstance(source, Path) or str(source).endswith(".parquet")
        else runs.run_path("B", split, source)
    ).resolve()
    if path.parent != (config.runs_dir() / "B" / split).resolve() or path.suffix != ".parquet":
        raise ValueError(
            "learned candidate source must stay within its registered train/dev/test split"
        )
    return path


def _run(source, split, queries, guards):
    path = _run_path(source, split)
    metadata = _json(path.with_suffix(".json"), guards)
    if metadata.get("protocol") != "B" or metadata.get("split") != split:
        raise ValueError("learned candidate source has the wrong train/dev/test split")
    if not metadata.get("system", "").startswith("B-trained-hybrid-"):
        raise ValueError("train-B requires the separate learned fixed-fusion run namespace")
    pairing = _pairing(metadata)
    frame = _table(
        path, metadata.get("sha256"), columns=[*ltr.KEYS, "score", "rank"], guards=guards
    )
    runs._validate(frame, "B", split)
    ids = queries["query_id"].to_list()
    recipe = metadata["config"]
    if (
        metadata.get("n_rows") != frame.height
        or metadata.get("n_queries") != frame["query_id"].n_unique()
        or recipe.get("query_count") != len(ids)
        or recipe.get("queries_without_rows") != len(ids) - frame["query_id"].n_unique()
        or recipe.get("query_sha256") != query_digest(queries.select("query_id", "query").rows())
        or frame.filter(~pl.col("query_id").is_in(ids)).height
        or not frame["rank"].dtype.is_integer()
    ):
        raise ValueError("learned candidate source query population/row count/ranks differ")
    for group in frame.partition_by("query_id"):
        if sorted(group["rank"].to_list()) != list(range(1, group.height + 1)):
            raise ValueError("learned candidate ranks must be consecutive from one")
    return frame, metadata, pairing


def _context(source, query_shard_size):
    guards = _source_guards()
    registered = _registration(guards)
    human, all_queries = _prepared("train", guards, labels=True)
    if (
        guards[str((config.prepared_dir() / "us_train_dev.parquet").resolve())]
        != registered["train_dev_sha256"]
    ):
        raise ValueError("ranker dataset differs from the encoder registered preparation source")
    ranked, run, pairing = _run(source, "train", all_queries, guards)
    cluster_path = config.artifacts_dir() / "catalog/dup_clusters.parquet"
    guards[str(cluster_path.resolve())] = ltr._sha(cluster_path)
    if (
        guards[str(cluster_path.resolve())] != pairing["paired_clusters_sha256"]
        or pairing["paired_clusters_sha256"] != registered["clusters_sha256"]
    ):
        raise ValueError("learned fusion source duplicate-cluster hash changed")
    guards[str(text.products_clean_path().resolve())] = ltr._sha(text.products_clean_path())
    if guards[str(text.products_clean_path().resolve())] != registered["catalog"]["catalog_sha256"]:
        raise ValueError("ranker catalog differs from the encoder registered source")
    queries = all_queries.filter(
        pl.col("query_norm").map_elements(lambda q: runs.fold_of(q) == 1, return_dtype=pl.Boolean)
    )
    if not queries.height:
        raise ValueError("train-B contains no normalized-query fold1 queries")
    human = human.filter(pl.col("query_id").is_in(queries["query_id"].to_list()))
    if any(label not in ltr.LABEL_INDEX for label in human["esci_label"]):
        raise ValueError("unknown train-B human grade")
    contract = {
        **pairing,
        "catalog_sha256": guards[str(text.products_clean_path().resolve())],
        "source_system": run["system"],
        "source_run_path": str(_run_path(source, "train")),
        "source_run_sha256": run["sha256"],
        "source_sidecar_sha256": guards[str(_run_path(source, "train").with_suffix(".json"))],
        "source_producer_sha256": run["config"].get("code_sha256"),
        "source_hashes": guards,
        "encoder_training_fold": 0,
        "ranker_train_fold": 1,
        "fold_salt": runs.FOLD_SALT,
        "query_sha256": _digest(queries.to_dicts()),
        "query_ids": queries["query_id"].to_list(),
        "top_k": 200,
        "unjudged_assumption": ASSUMPTION,
        "feature_signature": ltr.feature_signature(),
        "feature_names": list(ltr.FEATURE_NAMES),
        "query_shard_size": query_shard_size,
    }
    return contract, human, queries, ranked


def _union(human, queries, ranked):
    keys = ltr.KEYS
    judged = human.select(*keys, "query", "query_norm").with_columns(
        pl.Series(
            "label_gain",
            [ltr.LABEL_GAIN[ltr.LABEL_INDEX[v]] for v in human["esci_label"]],
            dtype=pl.Float32,
        ),
        pl.lit(1.0, dtype=pl.Float32).alias("label_weight"),
        pl.lit("human").alias("label_origin"),
    )
    unknown = (
        ranked.filter(pl.col("rank") <= 200)
        .select(keys)
        .join(judged.select(keys), on=keys, how="anti")
        .join(queries, on="query_id", how="inner")
        .with_columns(
            pl.lit(0.0, dtype=pl.Float32).alias("label_gain"),
            pl.lit(0.1, dtype=pl.Float32).alias("label_weight"),
            pl.lit("assumed_irrelevant").alias("label_origin"),
        )
    )
    frame = pl.concat([judged.select(base.POOL_COLUMNS), unknown.select(base.POOL_COLUMNS)]).sort(
        keys
    )
    training_targets(frame)
    return frame


def _pool_metadata(directory):
    directory = Path(directory).resolve()
    meta = _json(directory / "pool.json")
    if (
        meta.get("format") != FORMAT
        or meta.get("split") != "train-B"
        or meta.get("complete") is not True
    ):
        raise ValueError("only complete, separate train-B LTR pools are accepted")
    if _digest(meta["contract"]) != meta.get("identity"):
        raise ValueError("train-B pool contract identity mismatch")
    source = _run_path(meta["contract"]["source_system"], "train")
    expected = {
        *list(_source_guards()),
        str(source),
        str(source.with_suffix(".json")),
        str((config.prepared_dir() / "us_train_dev.parquet").resolve()),
        str(text.products_clean_path().resolve()),
        str((config.artifacts_dir() / "catalog/dup_clusters.parquet").resolve()),
        str((config.results_dir() / "retriever_prospective_selection.json").resolve()),
    }
    if (
        meta["contract"].get("source_run_path") != str(source)
        or set(meta["contract"]["source_hashes"]) != expected
    ):
        raise ValueError("train-B pool source paths differ from the fixed source boundary")
    _guard(meta["contract"]["source_hashes"])
    return meta


def pool_blocks(directory):
    directory = Path(directory).resolve()
    meta = _pool_metadata(directory)
    for record in meta["shards"]:
        yield _table(_artifact(directory, record["file"]), record["sha256"])


def validate_pool(directory):
    directory = Path(directory).resolve()
    meta = _pool_metadata(directory)
    c, human, queries, ranked = _context(
        Path(meta["contract"]["source_run_path"]), meta["contract"]["query_shard_size"]
    )
    if c != meta["contract"]:
        raise ValueError("train-B pool source/pairing/query contract differs")
    records, total, humans = meta["shards"], 0, 0
    starts = list(range(0, queries.height, c["query_shard_size"]))
    if len(records) != len(starts):
        raise ValueError("train-B pool query-shard coverage differs")
    for start, record in zip(starts, records, strict=True):
        q = queries.slice(start, c["query_shard_size"])
        ids = q["query_id"].to_list()
        expected = _union(
            human.filter(pl.col("query_id").is_in(ids)),
            q,
            ranked.filter(pl.col("query_id").is_in(ids)),
        )
        observed = _table(_artifact(directory, record["file"]), record["sha256"])
        if (
            record["start"] != start
            or record["query_ids"] != ids
            or record["rows"] != expected.height
            or not observed.equals(expected)
        ):
            raise ValueError(
                "train-B pool exact human/assumed target coverage or query order differs"
            )
        total += observed.height
        humans += observed.filter(pl.col("label_origin") == "human").height
    if (total, humans, queries.height) != (
        meta["n_pairs"],
        meta["n_human"],
        meta["n_queries"],
    ) or total - humans != meta["n_assumed_irrelevant"]:
        raise ValueError("train-B pool aggregate counts differ")
    _guard(c["source_hashes"])
    return meta


def prepare_pool(source, directory=None, *, query_shard_size=50, max_minutes=None):
    if type(query_shard_size) is not int or query_shard_size < 1:
        raise ValueError("positive whole-query shard size required")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return None
    c, human, queries, ranked = _context(source, query_shard_size)
    identity = _digest(c)
    directory = (
        (config.artifacts_dir() / "train-b-ltr/pools" / identity[:20])
        if directory is None
        else Path(directory)
    )
    directory = directory.resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock", timeout=0):
        if (directory / "pool.json").exists():
            previous = validate_pool(directory)
            if previous["identity"] != identity:
                raise ValueError("immutable train-B pool belongs to another source")
            return directory
        directory.mkdir(parents=True, exist_ok=True)
        progress = directory / "progress.json"
        state = (
            _json(progress)
            if progress.exists()
            else {"identity": identity, "contract": c, "shards": []}
        )
        if state["identity"] != identity or state["contract"] != c:
            raise ValueError("partial train-B pool has another source")
        for index, start in enumerate(range(0, queries.height, query_shard_size)):
            q = queries.slice(start, query_shard_size)
            ids = q["query_id"].to_list()
            table = _union(
                human.filter(pl.col("query_id").is_in(ids)),
                q,
                ranked.filter(pl.col("query_id").is_in(ids)),
            )
            if index < len(state["shards"]):
                record = state["shards"][index]
                if record["start"] != start or not _table(
                    _artifact(directory, record["file"]), record["sha256"]
                ).equals(table):
                    raise ValueError("partial train-B pool shard differs from exact source union")
                continue
            if budget.expired():
                _guard(c["source_hashes"])
                return None
            path = directory / f"queries-{start:06d}.parquet"
            temporary = path.with_suffix(".part")
            table.write_parquet(temporary, compression="zstd")
            temporary.replace(path)
            state["shards"].append(
                {
                    "file": path.name,
                    "start": start,
                    "query_ids": ids,
                    "rows": table.height,
                    "sha256": ltr._sha(path),
                    "n_human": table.filter(pl.col("label_origin") == "human").height,
                }
            )
            _write(progress, state)
        _guard(c["source_hashes"])
        n = sum(r["rows"] for r in state["shards"])
        nh = sum(r["n_human"] for r in state["shards"])
        _write(
            directory / "pool.json",
            {
                "format": FORMAT,
                "split": "train-B",
                "complete": True,
                **state,
                "n_pairs": n,
                "n_queries": queries.height,
                "n_human": nh,
                "n_assumed_irrelevant": n - nh,
                "memory": _memory(),
            },
        )
        validate_pool(directory)
        return directory


def _feature_contract(pool, shard_rows, *, validated=None):
    meta = validate_pool(pool) if validated is None else validated
    return {
        "pool_identity": meta["identity"],
        "pool_manifest_sha256": ltr._sha(Path(pool) / "pool.json"),
        "pool_contract": meta["contract"],
        "feature_signature": ltr.feature_signature(),
        "feature_names": list(ltr.FEATURE_NAMES),
        "module_sha256": ltr._sha(Path(__file__)),
        "base_source_sha256": ltr._sha(Path(base.__file__)),
        "shard_rows": shard_rows,
        "histogram_binning_seed": 0,
        "dtype": "float32",
    }


def prepare_features(pool, *, shard_rows=8192, max_minutes=None):
    if type(shard_rows) is not int or shard_rows < 1:
        raise ValueError("positive numeric feature shard size required")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return None
    pool = Path(pool).resolve()
    meta = validate_pool(pool)
    c = _feature_contract(pool, shard_rows, validated=meta)
    cache = config.artifacts_dir() / "train-b-ltr/features" / _digest(c)[:20]
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache) + ".lock", timeout=0):
        path = cache / "features.json"
        state = (
            _json(path)
            if path.exists()
            else {
                "complete": False,
                "contract": c,
                "pool_directory": str(pool),
                "n_rows": meta["n_pairs"],
                "n_queries": meta["n_queries"],
                "n_human": meta["n_human"],
                "n_assumed_irrelevant": meta["n_assumed_irrelevant"],
                "shards": [],
            }
        )
        if state["contract"] != c:
            raise ValueError("train-B feature cache source differs")
        _check_shards(cache, state)
        if state["complete"]:
            _features(cache, validated_pool=meta)
            return cache
        products, groups, offset = None, [], 0
        completed = {v["offset"]: v for v in state["shards"]}
        for pool_record in meta["shards"]:
            whole = _table(_artifact(pool, pool_record["file"]), pool_record["sha256"])
            groups.extend(whole.group_by("query_id", maintain_order=True).len()["len"].to_list())
            for start in range(0, whole.height, shard_rows):
                block = whole.slice(start, shard_rows)
                targets = training_targets(block)
                if offset in completed:
                    saved = _table(
                        _artifact(cache, completed[offset]["file"]), completed[offset]["sha256"]
                    )
                    if not saved.select(*ltr.KEYS, "label_index", "sample_weight").equals(targets):
                        raise ValueError(
                            "train-B cached feature key/target/weight alignment differs"
                        )
                else:
                    if budget.expired():
                        _guard(meta["contract"]["source_hashes"])
                        return None
                    if products is None:
                        products = text.product_frame(columns=ltr.FIELDS)
                        _guard(meta["contract"]["source_hashes"])
                    selected = products.filter(
                        pl.col("product_id").is_in(block["product_id"].unique().to_list())
                    )
                    features = pair_features(block, selected).with_columns(
                        pl.col(ltr.FEATURE_NAMES).cast(pl.Float32)
                    )
                    if not features.select(ltr.KEYS).equals(targets.select(ltr.KEYS)):
                        raise ValueError("train-B feature/target/weight key alignment differs")
                    table = features.with_columns(targets["label_index"], targets["sample_weight"])
                    output = cache / f"{offset:09d}.parquet"
                    temporary = output.with_suffix(".part")
                    table.write_parquet(temporary, compression="zstd")
                    temporary.replace(output)
                    state["shards"].append(
                        {
                            "file": output.name,
                            "offset": offset,
                            "rows": table.height,
                            "sha256": ltr._sha(output),
                        }
                    )
                    _write(path, state)
                offset += block.height
        if offset != meta["n_pairs"] or len(groups) != meta["n_queries"]:
            raise ValueError("train-B feature/group coverage differs")
        with (cache / "groups.npy").open("wb") as stream:
            np.save(stream, np.asarray(groups, dtype=np.int32))
        _guard(meta["contract"]["source_hashes"])
        state.update(complete=True, groups_sha256=ltr._sha(cache / "groups.npy"), memory=_memory())
        _write(path, state)
        return cache


def _features(cache, *, validated_pool=None):
    cache = Path(cache)
    state = _json(Path(cache) / "features.json")
    pool = Path(state["pool_directory"])
    meta = validate_pool(pool) if validated_pool is None else validated_pool
    if not state["complete"] or state["contract"] != _feature_contract(
        pool, state["contract"]["shard_rows"], validated=meta
    ):
        raise ValueError("train-B feature pool/source is incomplete or changed")
    _check_shards(cache, state)
    raw_groups = (cache / "groups.npy").read_bytes()
    if _sha_bytes(raw_groups) != state["groups_sha256"]:
        raise ValueError("train-B query group checksum mismatch")
    expected_groups, offset, index = [], 0, 0
    records = sorted(state["shards"], key=lambda r: r["offset"])
    for record in meta["shards"]:
        whole = _table(_artifact(pool, record["file"]), record["sha256"])
        expected_groups.extend(
            whole.group_by("query_id", maintain_order=True).len()["len"].to_list()
        )
        for start in range(0, whole.height, state["contract"]["shard_rows"]):
            block = whole.slice(start, state["contract"]["shard_rows"])
            if index >= len(records):
                raise ValueError("train-B feature target alignment has missing shards")
            feature_record = records[index]
            table = _table(_artifact(cache, feature_record["file"]), feature_record["sha256"])
            if (
                feature_record["offset"] != offset
                or feature_record["rows"] != block.height
                or not table.select(*ltr.KEYS, "label_index", "sample_weight").equals(
                    training_targets(block)
                )
            ):
                raise ValueError("train-B exact feature key/target/weight alignment differs")
            offset += block.height
            index += 1
    if index != len(records) or offset != state["n_rows"]:
        raise ValueError("train-B feature target alignment has extra/missing rows")
    groups = np.load(io.BytesIO(raw_groups), allow_pickle=False)
    if not np.array_equal(groups, np.asarray(expected_groups, dtype=np.int32)):
        raise ValueError("train-B query group boundaries differ from ordered pool keys")
    return state


def model_directory(pairing_identity):
    return config.models_dir() / "L5-train-b" / pairing_identity[:20]


def model_path(directory, *, seed=1):
    return Path(directory) / f"lexical-s{seed}.txt"


def _seeds(seeds):
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(s) is not int or s not in (1, 2, 3) for s in seeds)
    ):
        raise ValueError("unique fixed seeds1,2,3 required")


def load_model(directory, *, seed=1):
    import lightgbm as lgb

    path = model_path(directory, seed=seed)
    metadata = _json(path.with_suffix(".json"))
    if metadata.get("seed") != seed or metadata.get("training_contract", {}).get("seed") != seed:
        raise ValueError("train-B requested seed differs from the model and training contract")
    raw = path.read_bytes()
    names = leakage.check_feature_columns(metadata["feature_names"])
    if (
        metadata.get("model_sha256") != _sha_bytes(raw)
        or metadata.get("feature_signature") != ltr.feature_signature()
        or metadata.get("train_b_source_sha256") != ltr._sha(Path(__file__))
        or names != list(ltr.FEATURE_NAMES)
        or metadata.get("training_fold") != 1
        or metadata.get("encoder_training_fold") != 0
    ):
        raise ValueError("train-B model source/features/fold/hash mismatch")
    booster = lgb.Booster(model_str=raw.decode("utf-8"))
    if booster.feature_name() != names:
        raise ValueError("train-B model feature schema differs")
    return ltr.Ranker(booster, names, metadata)


def _params(seed):
    return {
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


def train(cache, *, seeds=(1, 2, 3), max_minutes=None):
    import lightgbm as lgb

    _seeds(seeds)
    cache, budget = Path(cache), jobs.Budget(max_minutes)
    manifest = _features(cache)
    pool = manifest["contract"]["pool_contract"]
    identity = manifest["contract"]["pool_identity"]
    directory = model_directory(identity)
    directory.mkdir(parents=True, exist_ok=True)
    outputs, dataset = [], None
    with FileLock(str(directory) + ".lock", timeout=0):
        for seed in seeds:
            contract = {
                **manifest["contract"],
                "seed": seed,
                "iterations": 160,
                "feature_manifest_sha256": ltr._sha(cache / "features.json"),
            }
            path = model_path(directory, seed=seed)
            if path.exists():
                model = load_model(directory, seed=seed)
                if model.metadata["training_contract"] != contract:
                    raise ValueError("immutable train-B model has another training contract")
            else:
                if budget.expired():
                    outputs.append({"seed": seed, "complete": False})
                    break
                if dataset is None:
                    dataset = base._dataset(cache, manifest)
                started = time.perf_counter()
                booster = lgb.train(_params(seed), dataset, num_boost_round=160)
                metadata = {
                    "training_contract": contract,
                    "train_b_source_sha256": ltr._sha(Path(__file__)),
                    "training_split": "train-B",
                    "training_fold": 1,
                    "encoder_training_fold": 0,
                    "training_rows": manifest["n_rows"],
                    "training_queries": manifest["n_queries"],
                    "human_rows": manifest["n_human"],
                    "assumed_irrelevant_rows": manifest["n_assumed_irrelevant"],
                    "pairing_identity": identity,
                    "catalog_sha256": pool["catalog_sha256"],
                    **{
                        k: pool[k]
                        for k in (
                            "paired_dense_index_id",
                            "paired_fusion_params",
                            "paired_clusters_sha256",
                            "encoder_context",
                        )
                    },
                    "seed": seed,
                    "iterations": 160,
                    "actual_iterations": booster.current_iteration(),
                    "label_gain": ltr.LABEL_GAIN,
                    "truncation_level": 50,
                    "num_threads": 2,
                    "with_negation": True,
                    "include_cosines": False,
                    "unjudged_assumption": ASSUMPTION,
                    "fit_seconds": time.perf_counter() - started,
                    "memory_after_fit": _memory(),
                    "seed_scope": "tree/feature/bagging seeds vary; shared seed0 histogram bins",
                    "median_rule": "median unrounded dev A/full-list nDCG; exact median-value ties use lower seed",
                    "attribution": "fixed-v1 student plus learned retriever and freshly trained train-B ranker; not pure encoder attribution",
                }
                ltr.Ranker(booster, list(ltr.FEATURE_NAMES), metadata).save(path)
            outputs.append({"seed": seed, "path": path, "complete": True})
    return outputs


def median_dev_seed(values):
    if set(values) != {1, 2, 3} or any(not math.isfinite(v) for v in values.values()):
        raise ValueError("all three finite unrounded dev metrics required")
    median = sorted(values.values())[1]
    return min(seed for seed, value in values.items() if value == median)


def system_name(identity, seed, protocol):
    return f"{'L5' if protocol == 'A' else 'B'}-train-b-ltr-{identity[:20]}-s{seed}"


def _check_output(frame, expected, protocol, output_k):
    if not frame["score"].is_finite().all() or frame["score"].null_count():
        raise ValueError("train-B score shard must contain finite nonnull scores")
    if protocol == "B":
        runs._validate(frame, "B", "dev")
    if protocol == "A":
        if (
            not frame.select(ltr.KEYS)
            .sort(ltr.KEYS)
            .equals(expected.select(ltr.KEYS).sort(ltr.KEYS))
        ):
            raise ValueError("train-B A score shard candidate coverage differs")
    else:
        if frame.join(expected.select(ltr.KEYS), on=ltr.KEYS, how="anti").height:
            raise ValueError("train-B B score shard contains unprovided candidates")
        wanted = (
            expected.group_by("query_id")
            .len()
            .with_columns(pl.col("len").clip(upper_bound=output_k))
        )
        actual = frame.group_by("query_id").len()
        if not wanted.sort("query_id").equals(actual.sort("query_id")):
            raise ValueError("train-B B score shard cutoff/query coverage differs")


def score(
    directory,
    *,
    split="dev",
    protocol="A",
    input_system=None,
    seeds=(1, 2, 3),
    input_k=200,
    output_k=50,
    query_shard_size=50,
    max_minutes=None,
):
    _seeds(seeds)
    if (
        split not in ("dev", "test")
        or protocol not in ("A", "B")
        or input_k != 200
        or not 0 < output_k <= input_k
        or query_shard_size < 1
    ):
        raise ValueError("valid dev/test A/B scope, input200 and positive bounded cutoffs required")
    budget, guards = jobs.Budget(max_minutes), _source_guards()
    if budget.expired():
        return False
    models = {s: load_model(directory, seed=s) for s in seeds}
    first = models[seeds[0]].metadata
    for seed, model in models.items():
        path = model_path(directory, seed=seed)
        guards[str(path.resolve())] = model.metadata["model_sha256"]
        raw = path.with_suffix(".json").read_bytes()
        if (
            json.loads(raw) != model.metadata
            or model.metadata["pairing_identity"] != first["pairing_identity"]
        ):
            raise ValueError("loaded train-B model/manifest or seed pairing differs")
        guards[str(path.with_suffix(".json").resolve())] = _sha_bytes(raw)
    pairs, queries = _prepared(split, guards)
    if protocol == "B":
        if input_system is None:
            raise ValueError("B inference requires actual learned fixed-fusion candidates")
        incoming, _meta, pairing = _run(input_system, split, queries, guards)
        if any(
            pairing[k] != first[k]
            for k in (
                "paired_dense_index_id",
                "paired_fusion_params",
                "paired_clusters_sha256",
                "encoder_context",
            )
        ):
            raise ValueError(
                "B inference learned encoder/index/fusion pairing differs from the ranker"
            )
        pairs = (
            incoming.filter(pl.col("rank") <= input_k)
            .select(ltr.KEYS)
            .join(queries.select("query_id", "query"), on="query_id", how="inner")
        )
        del incoming
    catalog_sha = ltr._sha(text.products_clean_path())
    if catalog_sha != first["catalog_sha256"]:
        raise ValueError("train-B inference catalog differs from its paired training snapshot")
    guards[str(text.products_clean_path().resolve())] = catalog_sha
    contract = {
        "split": split,
        "protocol": protocol,
        "pairing_identity": first["pairing_identity"],
        "source_hashes": guards,
        "query_sha256": _digest(queries.to_dicts()),
        "input_k": input_k if protocol == "B" else None,
        "output_k": output_k if protocol == "B" else None,
        "query_shard_size": query_shard_size,
    }
    cache = config.artifacts_dir() / "train-b-ltr/scores" / _digest(contract)[:20]
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(str(cache) + ".lock", timeout=0):
        progress = cache / "progress.json"
        state = _json(progress) if progress.exists() else {"contract": contract, "parts": {}}
        if state["contract"] != contract:
            raise ValueError("train-B score cache source identity differs")
        expected_parts = {
            f"s{s}-{i:06d}.parquet"
            for s in seeds
            for i in range(0, queries.height, query_shard_size)
        }
        if set(state["parts"]) - expected_parts:
            raise ValueError("train-B score cache has unknown parts")
        products = None
        for offset in range(0, queries.height, query_shard_size):
            ids = queries.slice(offset, query_shard_size)["query_id"].to_list()
            block = pairs.filter(pl.col("query_id").is_in(ids))
            missing = []
            for seed in seeds:
                name = f"s{seed}-{offset:06d}.parquet"
                if name in state["parts"]:
                    _check_output(
                        _table(cache / name, state["parts"][name]), block, protocol, output_k
                    )
                else:
                    missing.append((seed, name))
            if not missing:
                continue
            if budget.expired():
                _guard(guards)
                return False
            if products is None:
                products = text.product_frame(columns=ltr.FIELDS)
                _guard(guards)
            selected = products.filter(
                pl.col("product_id").is_in(block["product_id"].unique().to_list())
            )
            features = pair_features(block, selected)
            for seed, name in missing:
                result = features.select(ltr.KEYS).with_columns(
                    pl.Series("score", models[seed].predict(features))
                )
                if protocol == "B":
                    result = (
                        result.sort(
                            ["query_id", "score", "product_id"], descending=[False, True, False]
                        )
                        .with_columns(
                            pl.col("product_id")
                            .cum_count()
                            .over("query_id")
                            .cast(pl.Int32)
                            .alias("rank")
                        )
                        .filter(pl.col("rank") <= output_k)
                    )
                _check_output(result, block, protocol, output_k)
                output = cache / name
                temporary = output.with_suffix(".part")
                result.write_parquet(temporary, compression="zstd")
                temporary.replace(output)
                state["parts"][name] = ltr._sha(output)
                _write(progress, state)
        _guard(guards)
        for seed in seeds:
            frame = pl.concat(
                [
                    _table(cache / name, digest)
                    for name, digest in sorted(state["parts"].items())
                    if name.startswith(f"s{seed}-")
                ]
            )
            runs.write_run(
                frame,
                protocol=protocol,
                split=split,
                system=system_name(first["pairing_identity"], seed, protocol),
                meta={
                    "rung": "L5-train-B",
                    "seed": seed,
                    "config": contract,
                    "training_split": "train-B",
                    "training_fold": 1,
                    "encoder_training_fold": 0,
                    **{
                        k: first[k]
                        for k in (
                            "paired_dense_index_id",
                            "paired_fusion_params",
                            "paired_clusters_sha256",
                            "encoder_context",
                        )
                    },
                    "query_population": queries.height,
                    "query_ids": queries["query_id"].to_list(),
                    "empty_queries": sorted(
                        set(queries["query_id"].to_list()) - set(frame["query_id"].to_list())
                    ),
                    "labels_used_for_predictions": False,
                    "label_io_scope": "only candidate columns decoded for prediction; frozen A/dev writer coverage validation decodes the shared train/dev file"
                    if protocol == "A" and split == "dev"
                    else "label-free candidate input",
                    "input_k": input_k if protocol == "B" else None,
                    "output_k": output_k if protocol == "B" else None,
                    "memory": _memory(),
                },
            )
    gc.collect()
    return True
