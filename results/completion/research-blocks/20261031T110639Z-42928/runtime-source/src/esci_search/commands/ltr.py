"""Train-only LambdaMART and candidate reranking. Agent-written (2026-10-30)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def _seeds(value):
    try:
        seeds = tuple(dict.fromkeys(int(s) for s in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integer seeds") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def register(subparsers):
    parser = subparsers.add_parser("ltr", help="L5 train-only LambdaMART with corrected ESCI gains")
    actions = parser.add_subparsers(dest="ltr_action", required=True)
    for action in ("train", "score"):
        p = actions.add_parser(action)
        p.add_argument("--seeds", type=_seeds, default=(1, 2, 3))
        p.add_argument("--no-negation", action="store_true", help="matched feature ablation")
        p.add_argument(
            "--cosines", action="store_true", help="Protocol A zero-shot raw-title L2 cosines"
        )
        if action == "train":
            p.add_argument("--iterations", type=int, default=160)
            p.add_argument("--force", action="store_true")
            p.set_defaults(func=_train)
        else:
            p.add_argument("--split", choices=("dev", "test"), default="dev")
            p.add_argument("--protocol", choices=("A", "B"), default="A")
            p.add_argument("--input-system", default=None, help="Protocol B pool to rerank")
            p.add_argument("--input-k", type=int, default=200, help="B retrieval cutoff before LTR")
            p.add_argument("--output-k", type=int, default=50, help="B items retained after LTR")
            p.add_argument(
                "--max-minutes",
                type=float,
                default=None,
                help="B: stop cleanly and resume completed query shards",
            )
            p.set_defaults(func=_score)


def _train(args):
    from esci_search import ltr

    print(
        json.dumps(
            ltr.train(
                seeds=args.seeds,
                iterations=args.iterations,
                with_negation=not args.no_negation,
                include_cosines=args.cosines,
                force=args.force,
            ),
            indent=2,
        )
    )
    return 0


def _score(args):
    from esci_search import jobs, ltr

    if args.protocol == "B":
        if args.cosines:
            raise ValueError("B reranking cannot substitute A raw-title cosine features")
        done = score_bounded(
            split=args.split,
            seeds=args.seeds,
            input_system=args.input_system,
            with_negation=not args.no_negation,
            input_k=args.input_k,
            output_k=args.output_k,
            max_minutes=args.max_minutes,
        )
        return jobs.report(done, "bounded Protocol B LambdaMART")

    print(
        json.dumps(
            ltr.score(
                split=args.split,
                seeds=args.seeds,
                with_negation=not args.no_negation,
                include_cosines=args.cosines,
                protocol=args.protocol,
                input_system=args.input_system,
            ),
            indent=2,
        )
    )
    return 0


def score_bounded(
    *,
    split="dev",
    seeds=(1, 2, 3),
    input_system=None,
    input_k=200,
    output_k=50,
    with_negation=True,
    max_minutes=None,
    log=print,
):
    """Resumable B retrieval -> bounded LTR -> output pool, without reading any labels.

    Query shards include only a hundred queries so tokenized product dictionaries stay bounded.
    Input/catalog/query/model/code checksums identify the cache. Every completed shard is
    checksummed; no partial run is exported or confused with a finished result.
    """
    import polars as pl

    from esci_search import config, jobs, ltr, runs, text

    if not (isinstance(input_k, int) and isinstance(output_k, int) and 0 < output_k <= input_k):
        raise ValueError("cutoffs require 0 < output_k <= input_k")
    if split not in ("dev", "test") or not seeds or not input_system:
        raise ValueError("B reranking requires dev/test, seeds and an input_system")
    if max_minutes is not None and not math.isfinite(max_minutes):
        raise ValueError("max_minutes must be finite")
    budget = jobs.Budget(max_minutes)
    if budget.expired():
        return False
    source_path = runs.run_path("B", split, input_system)
    source_sha = ltr._sha(source_path)
    source_meta = json.loads(source_path.with_suffix(".json").read_text(encoding="utf-8"))
    if source_meta.get("sha256") != source_sha:
        raise ValueError("B input run hash differs from its sidecar")
    pool = runs.read_run("B", split, input_system)
    if pool["rank"].null_count() or (pool["rank"] < 1).any():
        raise ValueError("B input has invalid ranks")
    pool = pool.filter(pl.col("rank") <= input_k)
    queries = runs.candidates(split).select("query_id", "query").unique().sort("query_id")
    if pool.join(queries, on="query_id", how="anti").height:
        raise ValueError("B input contains unknown query ids")
    query_path = config.prepared_dir() / (
        "us_test_candidates.parquet" if split == "test" else "us_train_dev.parquet"
    )
    common_identity = {
        "source": input_system,
        "source_sha256": source_sha,
        "query_sha256": ltr._sha(query_path),
        "catalog_sha256": ltr._sha(text.products_clean_path()),
        "feature_signature": ltr.feature_signature(),
        "input_k": input_k,
        "output_k": output_k,
        "command_sha256": ltr._sha(Path(__file__)),
        "query_shard_size": 100,
    }
    products = None
    for seed in seeds:
        if budget.expired():
            return False
        model_path = ltr.model_path(seed=seed, with_negation=with_negation)
        model = ltr.load_model(model_path)
        identity = {
            **common_identity,
            "model_sha256": ltr._sha(model_path),
            "seed": seed,
            "with_negation": with_negation,
        }
        identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = config.artifacts_dir() / "ltr" / "bounded" / identity_sha[:16]
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "identity.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
        outputs = []
        for offset in range(0, queries.height, 100):
            path = cache / f"{offset:06d}.parquet"
            sidecar = path.with_suffix(".json")
            if path.exists() and sidecar.exists():
                metadata = json.loads(sidecar.read_text(encoding="utf-8"))
                if metadata.get("sha256") != ltr._sha(path):
                    raise ValueError("B LTR cached shard checksum mismatch")
                frame = pl.read_parquet(path)
            else:
                if budget.expired():
                    return False
                if products is None:
                    products = text.product_frame(columns=list(ltr.FIELDS))
                query_chunk = queries.slice(offset, 100)
                pairs = (
                    pool.filter(pl.col("query_id").is_in(query_chunk["query_id"].to_list()))
                    .select(*ltr.KEYS)
                    .join(query_chunk, on="query_id", how="left")
                )
                selected = products.filter(
                    pl.col("product_id").is_in(pairs["product_id"].unique().to_list())
                )
                features = ltr.build_features(pairs, selected)
                frame = features.select(*ltr.KEYS).with_columns(
                    pl.Series("score", model.predict(features))
                )
                frame = (
                    frame.sort(["query_id", "score", "product_id"], descending=[False, True, False])
                    .with_columns(
                        pl.col("product_id")
                        .cum_count()
                        .over("query_id")
                        .cast(pl.Int32)
                        .alias("rank")
                    )
                    .filter(pl.col("rank") <= output_k)
                )
                temporary = path.with_suffix(".part")
                frame.write_parquet(temporary, compression="zstd")
                temporary.replace(path)
                temporary_sidecar = sidecar.with_suffix(".part")
                temporary_sidecar.write_text(
                    json.dumps({"sha256": ltr._sha(path)}), encoding="utf-8"
                )
                temporary_sidecar.replace(sidecar)
            outputs.append(frame)
            log(
                f"[ltr B] s{seed} queries {min(offset + 100, queries.height)}/{queries.height}",
                flush=True,
            )
        frame = (
            pl.concat(outputs)
            if outputs
            else pl.DataFrame(
                schema={
                    "query_id": pl.Int64,
                    "product_id": pl.String,
                    "score": pl.Float64,
                    "rank": pl.Int32,
                }
            )
        )
        system = f"B-ltr-lexical{'-noneg' if not with_negation else ''}-s{seed}"
        path = runs.write_run(
            frame,
            protocol="B",
            split=split,
            system=system,
            meta={
                "rung": "L5",
                "seed": seed,
                "model_sha256": identity["model_sha256"],
                "feature_signature": identity["feature_signature"],
                "description": f"train-only lexical LambdaMART reranks top{input_k}, retains top{output_k}",
                "config": {
                    **identity,
                    "unjudged_training_policy": "not used; A judged-only training",
                },
                "input_rows": pool.height,
                "query_population": queries.height,
                "dev_configs": 1,
            },
        )
        log(json.dumps({"system": system, "path": str(path), "rows": frame.height}))
    return True
