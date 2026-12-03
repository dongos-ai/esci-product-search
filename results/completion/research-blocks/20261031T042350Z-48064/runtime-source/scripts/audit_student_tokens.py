"""Stream train-pool field tokenization with the pinned local MiniLM tokenizer, no model.

Each <=8-minute invocation commits bounded batches and resumes the same recipe. Only
query/product IDs, query text and stored TBC text are read from the pool; labels are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

TEMPLATES = ("tbc", "tbcb", "tbcd")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sources(pool, catalog, tokenizer_directory):
    from esci_search import student, text

    tokenizer_directory = Path(tokenizer_directory)
    names = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "added_tokens.json",
    )
    files = {
        name: {
            "sha256": sha(tokenizer_directory / name),
            "bytes": (tokenizer_directory / name).stat().st_size,
        }
        for name in names
        if (tokenizer_directory / name).is_file()
    }
    if not {"tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError("local tokenizer JSON/config bytes are required")
    manifest = Path(pool).with_name("pool.json")
    pool_meta = json.loads(manifest.read_bytes()) if manifest.is_file() else None
    pool_sha = sha(pool)
    if pool_meta is not None and (
        pool_meta.get("format") != "esci-student-pool-v1"
        or pool_meta.get("split") != "train"
        or pool_meta.get("pairs_sha256") != pool_sha
        or student._digest(pool_meta["contract"]) != pool_meta.get("identity")
    ):
        raise ValueError("train-pool metadata identity or bytes changed")
    return {
        "pool_sha256": pool_sha,
        "pool_manifest_sha256": sha(manifest) if pool_meta is not None else None,
        "pool_identity": pool_meta.get("identity") if pool_meta is not None else None,
        "catalog_sha256": sha(catalog),
        "tokenizer_files": files,
        "source_sha256": {
            str(path.resolve()): sha(path)
            for path in (Path(__file__), Path(student.__file__), Path(text.__file__))
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("transformers", "tokenizers", "polars", "pyarrow")
        },
    }


def batch_metrics(tokenizer, queries, docs, max_length):
    """Use the actual tokenizer pair implementation for both uncapped and capped inputs."""
    common = {
        "padding": False,
        "return_attention_mask": False,
        "return_token_type_ids": False,
        "verbose": False,
    }
    full = tokenizer(queries, docs, truncation=False, return_length=True, **common)
    pair_lengths = full["length"]
    document_lengths = [encoding.sequence_ids.count(1) for encoding in full.encodings]
    counters = {
        "rows": len(queries),
        "pair_tokens": sum(pair_lengths),
        "pair_max": max(pair_lengths, default=0),
        "document_tokens": sum(document_lengths),
        "document_max": max(document_lengths, default=0),
        "truncated_rows": sum(length > max_length for length in pair_lengths),
    }
    del full
    capped = tokenizer(queries, docs, max_length=max_length, truncation="longest_first", **common)[
        "input_ids"
    ]
    return counters, capped


def summarize(counters):
    n = counters["rows"]
    return {
        "rows": n,
        "untruncated_pair_mean_tokens": counters["pair_tokens"] / n if n else None,
        "untruncated_pair_max_tokens": counters["pair_max"],
        "untruncated_document_mean_tokens": counters["document_tokens"] / n if n else None,
        "untruncated_document_max_tokens": counters["document_max"],
        "truncated_rows": counters["truncated_rows"],
        "truncated_fraction": counters["truncated_rows"] / n if n else None,
        "capped_input_ids_differ_from_tbc_rows": counters["different_rows"],
        "capped_input_ids_differ_from_tbc_fraction": counters["different_rows"] / n if n else None,
    }


def audit(
    *,
    pool,
    catalog,
    tokenizer_directory,
    output,
    batch_size=2048,
    max_length=64,
    budget=None,
    tokenizer_model_id="explicit local tokenizer",
    tokenizer_revision=None,
):
    import polars as pl
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from esci_search import loadtest, text

    if type(batch_size) is not int or batch_size < 1 or max_length != 64:
        raise ValueError("positive batch size and the frozen max64 input recipe are required")
    pool, catalog, output = Path(pool), Path(catalog), Path(output)
    started = time.perf_counter()
    source = sources(pool, catalog, tokenizer_directory)
    recipe = {
        "format": "esci-student-token-audit-v1",
        "sources": source,
        "batch_size": batch_size,
        "max_length": max_length,
        "truncation": "longest_first",
        "pair_special_tokens": True,
        "padding": False,
        "templates": list(TEMPLATES),
        "tokenizer_model_id": tokenizer_model_id,
        "tokenizer_revision": tokenizer_revision,
    }
    recipe_id = identity(recipe)
    output.mkdir(parents=True, exist_ok=True)
    key = output / "recipe.json"
    if key.is_file() and json.loads(key.read_bytes()) != {"recipe": recipe, "identity": recipe_id}:
        raise ValueError("token audit source/recipe changed; use another output directory")
    write_json(key, {"recipe": recipe, "identity": recipe_id})
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_directory), local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if not tokenizer.is_fast:
        raise ValueError("the checked local fast tokenizer is required")
    rows = pq.ParquetFile(pool).metadata.num_rows
    counters = {
        template: {
            key: 0
            for key in (
                "rows",
                "pair_tokens",
                "pair_max",
                "document_tokens",
                "document_max",
                "truncated_rows",
                "different_rows",
            )
        }
        for template in TEMPLATES
    }
    complete = True
    for template in TEMPLATES:
        if budget is not None and budget.expired():
            complete = False
            break
        # One rendered catalog template at a time bounds memory; labels never enter the join.
        products = (
            pl.scan_parquet(catalog)
            .select("product_id", text.doc_text_expr(template).alias("audit_doc"))
            .collect(engine="streaming")
        )
        offset = 0
        for batch in pq.ParquetFile(pool).iter_batches(
            batch_size=batch_size, columns=["query_id", "product_id", "query", "doc"]
        ):
            frame = pl.from_arrow(batch)
            part = output / "parts" / template / f"batch-{offset:09d}.json"
            keys_sha = identity(frame.select("query_id", "product_id").rows())
            expected = {
                "recipe_id": recipe_id,
                "template": template,
                "start": offset,
                "stop": offset + frame.height,
                "keys_sha256": keys_sha,
            }
            if part.is_file():
                record = json.loads(part.read_bytes())
                if any(record.get(key) != value for key, value in expected.items()) or record.get(
                    "identity"
                ) != identity({key: value for key, value in record.items() if key != "identity"}):
                    raise ValueError("token audit checkpoint identity or row alignment changed")
                if (
                    template == "tbc"
                    and sha(part.with_suffix(".parquet")) != record["capped_ids_sha256"]
                ):
                    raise ValueError("baseline capped-token checkpoint checksum changed")
            else:
                if budget is not None and budget.expired():
                    complete = False
                    break
                frame = frame.join(
                    products, on="product_id", how="left", maintain_order="left", validate="m:1"
                )
                if frame["audit_doc"].null_count():
                    raise ValueError("pool products are missing from the checked catalog")
                if template == "tbc" and not frame["doc"].equals(
                    frame["audit_doc"], null_equal=True
                ):
                    raise ValueError("shared tbc expression differs from the stored training input")
                counts, capped = batch_metrics(
                    tokenizer, frame["query"].to_list(), frame["audit_doc"].to_list(), max_length
                )
                record = {**expected, "counters": counts}
                part.parent.mkdir(parents=True, exist_ok=True)
                if template == "tbc":
                    temporary = part.with_suffix(".parquet.part")
                    pl.DataFrame(
                        {"input_ids": pl.Series(capped, dtype=pl.List(pl.UInt32))}
                    ).write_parquet(temporary)
                    temporary.replace(part.with_suffix(".parquet"))
                    record["capped_ids_sha256"] = sha(part.with_suffix(".parquet"))
                    counts["different_rows"] = 0
                else:
                    baseline = output / "parts/tbc" / part.name
                    base_record = json.loads(baseline.read_bytes())
                    if (
                        base_record["keys_sha256"] != keys_sha
                        or sha(baseline.with_suffix(".parquet")) != base_record["capped_ids_sha256"]
                    ):
                        raise ValueError("baseline token checkpoint row order or bytes changed")
                    base_ids = pl.read_parquet(baseline.with_suffix(".parquet"))[
                        "input_ids"
                    ].to_list()
                    counts["different_rows"] = sum(
                        left != right for left, right in zip(capped, base_ids, strict=True)
                    )
                record["identity"] = identity(record)
                write_json(part, record)
            for name, value in record["counters"].items():
                if name.endswith("_max"):
                    counters[template][name] = max(counters[template][name], value)
                else:
                    counters[template][name] += value
            offset += frame.height
            if offset % (batch_size * 32) == 0:
                print(f"[token audit] {template}: {offset}/{rows}", flush=True)
        del products
        if not complete:
            break
    if sources(pool, catalog, tokenizer_directory) != source:
        raise ValueError("token audit sources changed during execution; result not published")
    complete = complete and all(value["rows"] == rows for value in counters.values())
    result = {
        "format": "esci-student-token-audit-v1",
        "complete": complete,
        "recipe_id": recipe_id,
        "recipe": recipe,
        "rows": rows,
        "templates": {name: summarize(value) for name, value in counters.items()},
        "invocation_wall_seconds": time.perf_counter() - started,
        "memory": loadtest.memory_usage(),
        "scope": "Unpadded query-document input IDs with special tokens; max64 longest_first. Document lengths exclude special/query tokens. Train pool only, labels excluded. MiniLM tokenizer evidence only; not teacher ModernBERT tokens, model efficacy, or measured training memory.",
    }
    result["identity"] = identity(result)
    write_json(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-minutes", type=float, default=8)
    args = parser.parse_args()
    for name in (
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[name] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    from esci_search import config, jobs, loadtest, student, text

    loadtest.cap_memory(3)
    if not 0 < args.max_minutes <= 8:
        raise ValueError("each token-audit invocation must be bounded to at most8minutes")
    budget = jobs.Budget(args.max_minutes)
    pool = args.pool or config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200/pairs.parquet"
    output = args.output or config.artifacts_dir() / "student/token-audit/minilm-l6-max64"
    status = text.catalog_cache_status()
    metadata = json.loads(pool.with_name("pool.json").read_bytes())
    if (
        not status["fresh"]
        or metadata["preparation"]["catalog_key"] != status["key"]
        or metadata["preparation"]["catalog_sha256"] != sha(text.products_clean_path())
    ):
        raise ValueError("token audit catalog differs from the frozen training pool")
    tokenizer_directory = student._resolve_source(student.MODEL_ID)
    config_record = json.loads((tokenizer_directory / "config.json").read_bytes())
    if (
        config_record.get("num_hidden_layers") != 6
        or tokenizer_directory.name != student.MODEL_REVISION
    ):
        raise ValueError("token audit requires the pinned local MiniLM-L6 snapshot")
    result = audit(
        pool=pool,
        catalog=text.products_clean_path(),
        tokenizer_directory=tokenizer_directory,
        output=output,
        batch_size=args.batch_size,
        budget=budget,
        tokenizer_model_id=student.MODEL_ID,
        tokenizer_revision=student.MODEL_REVISION,
    )
    print(json.dumps(result, indent=2), flush=True)
    return jobs.report(result["complete"], "MiniLM train-pool field token audit")


if __name__ == "__main__":
    raise SystemExit(main())
