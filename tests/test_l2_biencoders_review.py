"""Review tests for the L2 bi-encoder run files: coverage, recipe, ties and an fp32 recompute.

Agent-written (2026-10-28), by the adversarial fidelity review of l2-biencoders. Every test reads
the Protocol A run files on disk and checks them with code that avoids zeroshot.py's scoring path:
its own join of the prepared tables, its own tokenizer call, its own encode call and its own
cosine. The tests check exact coverage of the judged candidates and the current recipe, exact ties
only between identical model inputs, and an fp32 CPU recompute that pins the recipe: raw query and
raw title, cosine, and BGE's instruction on queries only. They never open sealed/. After the
review fixes they also check the sidecar's description, test exposure, shard-cache salt and
cache-hit counts.
"""

from __future__ import annotations

import functools
import hashlib
import json

import numpy as np
import polars as pl
import pytest

from esci_search import config, runs, zeroshot

KEYS = sorted(zeroshot.BIENCODERS)

# -------------------------------------------------------------------------- run-file checks

have_prepared = (config.prepared_dir() / "us_products.parquet").exists()


def _run_path_or_skip(spec: zeroshot.BiEncoder, split: str):
    path = runs.run_path("A", split, spec.system)
    if not path.exists():
        pytest.skip(f"{spec.system} {split}: run file not written yet")
    return path


def _sidecar(path) -> dict:
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


@functools.cache
def _raw_rows(split: str) -> pl.DataFrame:
    """(query_id, product_id, query, product_title) joined here, not by zeroshot.candidate_texts."""
    prep = config.prepared_dir()
    if split == "test":
        cols = ["query_id", "product_id", "query"]
        rows = pl.read_parquet(prep / "us_test_candidates.parquet", columns=cols)
    else:
        rows = (
            pl.read_parquet(
                prep / "us_train_dev.parquet", columns=["query_id", "product_id", "query", "role"]
            )
            .filter(pl.col("role") == split)
            .drop("role")
        )
    products = pl.read_parquet(
        prep / "us_products.parquet", columns=["product_id", "product_title"]
    )
    assert products["product_id"].is_unique().all()
    return rows.join(products, on="product_id", how="left").with_columns(
        pl.col("product_title").fill_null("")
    )


@pytest.mark.parametrize("split", runs.SPLITS)
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.data
@pytest.mark.skipif(not have_prepared, reason="prepared ESCI tables missing")
def test_run_file_scores_exactly_the_judged_candidates_with_the_current_recipe(key, split):
    spec = zeroshot.BIENCODERS[key]
    path = _run_path_or_skip(spec, split)
    run, sidecar = pl.read_parquet(path), _sidecar(path)
    judged = runs.candidates(split).select("query_id", "product_id")

    assert dict(run.schema) == {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    assert run.height == judged.height == sidecar["n_rows"]
    assert run["query_id"].n_unique() == judged["query_id"].n_unique() == sidecar["n_queries"]
    assert run.join(judged, on=["query_id", "product_id"], how="anti").height == 0
    assert judged.join(run, on=["query_id", "product_id"], how="anti").height == 0
    assert run.null_count().sum_horizontal().item() == 0
    assert run["score"].is_finite().all()
    assert run["score"].abs().max() <= 1 + 1e-9  # a cosine
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sidecar["sha256"]
    # Written by the code under review, in plain fp32 (no TF32), from the pinned commit.
    assert sidecar["config"]["recipe"] == spec.recipe()
    assert sidecar["config"]["model"]["float32_matmul_precision"] == "highest"
    assert sidecar["model_revisions"] == {spec.model_id: spec.revision}
    # The description comes from the spec (bge's names its query instruction and its test
    # exposure), and the shard-cache salt is exactly the settings the sidecar records, so any
    # embedding read from the cache was made under them. Cache hits are counted, not hidden.
    cfg = sidecar["config"]
    assert sidecar["description"] == spec.description()
    assert cfg["test_exposure"] == spec.test_exposure
    assert cfg["cache_salt"] == zeroshot.cache_salt(
        spec, cfg["model"], cfg["device_facts"], cfg["batch_size"]
    )
    for kind in ("query", "doc"):
        assert 0 <= cfg["stats"][f"n_cached_{kind}_shards"] <= cfg["stats"][f"n_{kind}_shards"]


@functools.cache
def _tokenizer(model_id: str, revision: str):
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=True
        )
    except OSError:
        pytest.skip(f"{model_id}@{revision[:12]} tokenizer is not in the local HF cache")


@pytest.mark.parametrize("split", ["dev", "test"])
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.data
@pytest.mark.skipif(not have_prepared, reason="prepared ESCI tables missing")
def test_exact_ties_are_exactly_the_identical_model_inputs(key, split):
    """Within a query, two rows tie exactly if and only if their titles are one token sequence."""
    spec = zeroshot.BIENCODERS[key]
    path = _run_path_or_skip(spec, split)
    tok = _tokenizer(spec.model_id, spec.revision)
    max_len = _sidecar(path)["config"]["model"]["max_seq_length"]

    frame = _raw_rows(split).join(pl.read_parquet(path), on=["query_id", "product_id"])
    titles = frame["product_title"].unique().to_list()
    ids = tok([spec.doc_prefix + t for t in titles], truncation=True, max_length=max_len)
    token_key = pl.DataFrame(
        {
            "product_title": titles,
            "tokens": [np.asarray(x, dtype=np.int32).tobytes() for x in ids["input_ids"]],
        },
        schema={"product_title": pl.String, "tokens": pl.Binary},
    )
    frame = frame.join(token_key, on="product_title")

    ties = (
        frame.group_by("query_id", "score")
        .agg(pl.len().alias("n"), pl.col("tokens").n_unique().alias("inputs"))
        .filter(pl.col("n") > 1)
    )
    assert ties.filter(pl.col("inputs") > 1).height == 0, "ties between different model inputs"
    same_input = (
        frame.group_by("query_id", "tokens")
        .agg(pl.len().alias("n"), pl.col("score").n_unique().alias("scores"))
        .filter(pl.col("n") > 1)
    )
    assert same_input.filter(pl.col("scores") > 1).height == 0, "identical inputs not tied"


@functools.cache
def _cpu_model(model_id: str, revision: str):
    pytest.importorskip("sentence_transformers")
    hub = pytest.importorskip("huggingface_hub")
    if not isinstance(hub.try_to_load_from_cache(model_id, "config.json", revision=revision), str):
        pytest.skip(f"{model_id}@{revision[:12]} is not in the local HF cache")
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_float32_matmul_precision("highest")
    model = SentenceTransformer(model_id, revision=revision, device="cpu", local_files_only=True)
    return model.float().eval()


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


@pytest.mark.parametrize("split", ["dev", "test"])
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.data
@pytest.mark.skipif(not have_prepared, reason="prepared ESCI tables missing")
def test_scores_match_an_independent_fp32_cpu_recompute(key, split):
    """SQID's recipe (raw query + raw title, cosine) and, for BGE, the instruction on queries only.

    GPU (CUDA, fp32) vs CPU fp32 differ by at most ~5e-7 here; bf16 embeddings or a missing or
    misplaced prefix move scores by 1e-3 or more, and a one-row misalignment by ~0.4.
    """
    spec = zeroshot.BIENCODERS[key]
    path = _run_path_or_skip(spec, split)
    model = _cpu_model(spec.model_id, spec.revision)

    rows = _raw_rows(split).join(pl.read_parquet(path), on=["query_id", "product_id"])
    rows = rows.sort("query_id", "product_id").sample(n=min(150, rows.height), seed=0)
    queries, titles = rows["query"].to_list(), rows["product_title"].to_list()
    target = rows["score"].to_numpy()

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False)

    q = encode([spec.query_prefix + t for t in queries])
    d = encode([spec.doc_prefix + t for t in titles])
    assert np.abs(_cos(q, d) - target).max() < 1e-5
    # The comparison has power: pairing each query with the next row's title is far off.
    assert np.median(np.abs(_cos(q, np.roll(d, 1, axis=0)) - target)) > 0.05
    if spec.query_prefix:
        # The instruction really is on the queries, and really is not on the titles.
        assert np.median(np.abs(_cos(encode(queries), d) - target)) > 1e-3
        on_titles = encode([spec.query_prefix + t for t in titles])
        assert np.median(np.abs(_cos(q, on_titles) - target)) > 1e-3
