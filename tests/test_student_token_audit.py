"""Actual tokenizer evidence, independently of any model fit or relevance label."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import polars as pl
import pytest


def audit_module():
    path = Path(__file__).resolve().parents[1] / "scripts/audit_student_tokens.py"
    assert path.is_file(), "bounded token audit is missing"
    spec = importlib.util.spec_from_file_location("audit_student_tokens", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def token_inputs(tmp_path):
    from transformers import BertTokenizerFast

    from esci_search import text

    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "title",
        "brand",
        "color",
        "bullets",
        "description",
        ":",
        "find",
        "apple",
        "red",
        "tea",
        "water",
    ]
    (tokenizer / "vocab.txt").write_text("\n".join(words))
    BertTokenizerFast(vocab=str(tokenizer / "vocab.txt"), do_lower_case=True).save_pretrained(
        tokenizer
    )
    products = pl.DataFrame(
        {
            "product_id": ["long", "short"],
            "title": [" ".join(["red"] * 80), "apple"],
            "brand": [""] * 2,
            "color": [""] * 2,
            "bullets": ["tea", "tea"],
            "description": ["water", "water"],
        }
    )
    catalog = tmp_path / "products.parquet"
    products.write_parquet(catalog)
    pool = tmp_path / "pool.parquet"
    products.select("product_id", text.doc_text_expr("tbc").alias("doc")).with_columns(
        pl.Series("query_id", [1, 2]), pl.lit("find apple").alias("query")
    ).write_parquet(pool)
    return pool, catalog, tokenizer


def test_extra_fields_can_be_equal_after_cap_or_change_short_actual_pair_inputs(
    tmp_path, token_inputs
):
    pool, catalog, tokenizer = token_inputs
    result = audit_module().audit(
        pool=pool,
        catalog=catalog,
        tokenizer_directory=tokenizer,
        output=tmp_path / "audit",
        batch_size=1,
        max_length=64,
    )
    assert result["complete"] and result["rows"] == 2
    assert result["templates"]["tbc"]["truncated_fraction"] == 0.5
    assert result["templates"]["tbc"]["capped_input_ids_differ_from_tbc_fraction"] == 0
    for template in ("tbcb", "tbcd"):
        assert result["templates"][template]["capped_input_ids_differ_from_tbc_fraction"] == 0.5
        assert result["templates"][template]["untruncated_pair_max_tokens"] > 64
        assert (
            result["templates"][template]["untruncated_document_mean_tokens"]
            > result["templates"]["tbc"]["untruncated_document_mean_tokens"]
        )


def test_budget_resume_matches_uninterrupted_and_source_change_refuses(tmp_path, token_inputs):
    pool, catalog, tokenizer = token_inputs
    module = audit_module()
    first = tmp_path / "resumed/parts/tbc/batch-000000000.json"

    class OneBatch:
        def expired(self):
            return first.is_file()

    kwargs = {
        "pool": pool,
        "catalog": catalog,
        "tokenizer_directory": tokenizer,
        "batch_size": 1,
        "max_length": 64,
    }
    partial = module.audit(**kwargs, output=tmp_path / "resumed", budget=OneBatch())
    assert not partial["complete"]
    original = first.read_bytes()
    resumed = module.audit(**kwargs, output=tmp_path / "resumed")
    full = module.audit(**kwargs, output=tmp_path / "full")
    assert first.read_bytes() == original
    assert resumed["templates"] == full["templates"]
    pl.read_parquet(catalog).with_columns(pl.lit("different").alias("bullets")).write_parquet(
        catalog
    )
    with pytest.raises(ValueError, match="source|recipe"):
        module.audit(**kwargs, output=tmp_path / "resumed")


def test_changed_tokenizer_bytes_or_bad_tbc_pool_text_refuse(tmp_path, token_inputs):
    pool, catalog, tokenizer = token_inputs
    module = audit_module()
    kwargs = {
        "pool": pool,
        "catalog": catalog,
        "tokenizer_directory": tokenizer,
        "output": tmp_path / "audit",
        "batch_size": 2,
        "max_length": 64,
    }
    module.audit(**kwargs)
    (tokenizer / "tokenizer_config.json").write_text(
        (tokenizer / "tokenizer_config.json").read_text() + " "
    )
    with pytest.raises(ValueError, match="source|recipe"):
        module.audit(**kwargs)
    changed = tmp_path / "changed-pool.parquet"
    pl.read_parquet(pool).with_columns(
        pl.lit("incorrect stored training input").alias("doc")
    ).write_parquet(changed)
    with pytest.raises(ValueError, match="tbc|training"):
        module.audit(**{**kwargs, "pool": changed, "output": tmp_path / "other"})
