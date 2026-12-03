"""Explicit loss/win sampling and analyst provenance. Agent-written 2026-10-30."""
import polars as pl
import pytest

from esci_search import error_analysis as audit


def test_loss_win_sampling_is_seeded_and_uses_actual_delta():
    pairs = pl.DataFrame({"query_id": [1,1,2,2,3,3,4,4], "product_id": list("abcdefgh")})
    qrels = pairs.with_columns(pl.Series("esci_label", ["E","I"] * 4))
    new = pairs.with_columns(pl.Series("score", [0.,1.,1.,0.,0.,1.,1.,0.]))
    old = pairs.with_columns(pl.Series("score", [1.,0.,0.,1.,1.,0.,0.,1.]))
    queries = pl.DataFrame({"query_id": [1,2,3,4],"query": ["one","two","three","four"],
                            "query_norm": ["one","two","three","four"]})
    products = pl.DataFrame({"product_id": list("abcdefgh"),"title": list("ABCDEFGH"),
                             "brand":[""]*8,"color":[""]*8,"bullets":[""]*8})
    sample = audit.sample_cases(new, old, qrels, queries, products, losses=1, wins=1, seed=0)
    assert sample == audit.sample_cases(new, old, qrels, queries, products, losses=1, wins=1, seed=0)
    assert len(sample) == 2
    assert {row["stratum"] for row in sample} == {"loss", "win"}
    assert all((row["delta_ndcg"] < 0) == (row["stratum"] == "loss") for row in sample)
    assert all(row["cause"] is None and row["review_note"] is None for row in sample)
    assert all(row["most_harmed"] or row["most_helped"] for row in sample)


def test_unreviewed_and_false_human_claims_cannot_be_summarized():
    sample = [{"query_id":1,"stratum":"loss","cause":None,"review_note":None}]
    with pytest.raises(ValueError, match="review"):
        audit.summarize_review(sample, analyst="assistant", independent_human=False)
    sample[0].update(cause=["brand"],review_note="The reference product matches the named brand.")
    result = audit.summarize_review(sample, analyst="assistant", independent_human=False)
    assert result["cause_counts"]["brand"] == 1
    assert result["independent_human_annotation"] is False
    with pytest.raises(ValueError, match="human"):
        audit.summarize_review(sample, analyst="assistant", independent_human=True)
    with pytest.raises(ValueError, match="empty"):
        audit.summarize_review([], analyst="assistant", independent_human=False)


def test_numerical_ties_are_not_a_loss_or_win():
    frame=pl.DataFrame({"query_id":[1,2,3,4],"a":[.5,.6,.5,.3],"b":[.5,.5,.5,.5],
                        "delta":[1e-16,.1,-1e-16,-.2]})
    selected=audit.select_deltas(frame,losses=1,wins=1,seed=0)
    assert {row["query_id"] for row in selected} == {2,4}
    assert all(abs(row["delta"]) > 1e-12 for row in selected)
