import numpy as np
import polars as pl
import pytest

from esci_search.ablation_report import seed_effects


def test_query_interval_does_not_replace_training_seed_evidence():
    base = pl.DataFrame({"query_id": list(range(12)), "ndcg": [0.5] * 12})
    frames = {
        seed: (base.with_columns((pl.col("ndcg") + delta).alias("ndcg")), base)
        for seed, delta in enumerate((-0.01, 0.01, 0.01), start=1)
    }
    result = seed_effects(frames, np.array([f"q{i}" for i in range(12)]), B=1000)
    assert result["conditional_query_interval_for_three_fit_mean"]["ci_low"] > 0
    assert not result["seed_summary"]["sign_consistent"]
    assert not result["procedure_effect_supported_by_seed_rule"]
    assert result["n_training_seeds"] == 3


def test_seed_analysis_rejects_missing_fit_or_misaligned_query_population():
    base = pl.DataFrame({"query_id": [1, 2], "ndcg": [0.5, 0.6]})
    with pytest.raises(ValueError, match="three"):
        seed_effects({1: (base, base), 2: (base, base)}, np.array(["a", "b"]), B=1000)
    frames = {seed: (base, base) for seed in (1, 2, 3)}
    frames[3] = (base.reverse(), base)
    with pytest.raises(ValueError, match="query"):
        seed_effects(frames, np.array(["a", "b"]), B=1000)
