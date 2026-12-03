"""Checks on the downloaded files. The data tests skip until `uv run esci data download` has run."""

import pytest

from esci_search import config, data

have_data = all((config.raw_dir() / f.name).exists() for f in data.FILES)
needs_data = pytest.mark.skipif(not have_data, reason="ESCI files not downloaded (uv run esci data download)")


@pytest.mark.data
@needs_data
def test_files_are_valid():
    assert data.verify_files() == []


@pytest.mark.data
@needs_data
def test_readme_counts():
    assert data.count_table() == data.EXPECTED


@pytest.mark.data
@needs_data
def test_no_broken_joins_or_split_leaks():
    assert data.integrity() == {
        "us_small_rows_without_product": 0,
        "duplicate_product_keys": 0,
        "query_ids_in_both_splits": 0,
    }


def test_normalize_query():
    assert data.normalize_query("  Gluten-FREE   Bread ") == "gluten-free bread"
    assert data.normalize_query("ｗｉｒｅｌｅｓｓ mouse") == "wireless mouse"  # NFKC folds full-width


def test_dev_bucket_is_deterministic_and_in_range():
    buckets = [data.dev_bucket(f"query {i}") for i in range(2000)]
    assert buckets == [data.dev_bucket(f"query {i}") for i in range(2000)]
    assert min(buckets) >= 0 and max(buckets) <= 99
    share = sum(b < data.DEV_PERCENT for b in buckets) / len(buckets)
    assert 0.17 < share < 0.23
