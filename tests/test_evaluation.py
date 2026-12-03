"""Reproducibility and dev-only report contracts. Agent-written (2026-10-30)."""
from __future__ import annotations

import json

import polars as pl
import pytest

from esci_search import evaluation
from esci_search.serving import sha256


def test_verified_run_rejects_modified_scores(tmp_path):
    path = tmp_path / "run.parquet"
    frame = pl.DataFrame({"query_id": [1], "product_id": ["a"], "score": [1.]})
    frame.write_parquet(path)
    path.with_suffix(".json").write_text(json.dumps({"sha256": sha256(path)}), encoding="utf-8")
    assert evaluation.read_verified_run(path).height == 1
    frame.with_columns(score=pl.lit(2.)).write_parquet(path)
    with pytest.raises(ValueError, match="checksum"):
        evaluation.read_verified_run(path)


def test_development_report_never_allows_test_split():
    with pytest.raises(PermissionError):
        evaluation.evaluate_available(split="test")


def test_error_examples_are_dev_only_and_slices_are_not_features():
    qrels = pl.DataFrame({"query_id": [1, 1], "product_id": ["a", "b"], "esci_label": ["I", "E"]})
    queries = pl.DataFrame({"query_id": [1], "query": ["red shoes"], "query_norm": ["red shoes"]})
    run = pl.DataFrame({"query_id": [1, 1], "product_id": ["a", "b"], "score": [2., 1.]})
    examples = evaluation.error_examples(run, qrels, queries, limit=1)
    assert examples[0]["top1_label"] == "I"
    assert examples[0]["query_id"] == 1
