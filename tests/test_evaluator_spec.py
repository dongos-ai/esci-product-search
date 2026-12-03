"""Spec for evaluator.py. Agent-scaffolded: the expected values were computed independently.

Re-derive the hand cases (discount, dcg, reversed, tie, judged IDCG) on paper before you trust
them. Every test fails with NotImplementedError until you write evaluator.py. That is the point.
"""

import random

import pytest

from esci_search import evaluator as ev

LIST_20 = ["E"] * 9 + ["S"] * 7 + ["C"] + ["I"] * 3


def gains(labels, table=ev.GAINS["linear_corrected"]):
    return [table[label] for label in labels]


def test_gain_tables():
    assert ev.GAINS["linear_corrected"] == {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
    assert ev.GAINS["linear_swapped"]["S"] == 0.01
    assert ev.GAINS["exp_corrected"]["S"] == pytest.approx(0.071773, abs=1e-6)
    assert ev.GAINS["exp_corrected"]["C"] == pytest.approx(0.006956, abs=1e-6)


def test_discount():
    assert ev.discount(1) == pytest.approx(1.0)
    assert ev.discount(3) == pytest.approx(0.5)


def test_dcg_by_hand():
    # 1/log2(2) + 0.1/log2(3) + 0/log2(4)
    assert ev.dcg([1.0, 0.1, 0.0]) == pytest.approx(1.063093, abs=1e-6)
    assert ev.dcg([1.0, 0.1, 0.0], k=1) == pytest.approx(1.0)


def test_ndcg_perfect_and_reversed():
    g = [1.0, 0.1, 0.0]
    assert ev.ndcg([3, 2, 1], g) == pytest.approx(1.0)
    # (0.1/log2(3) + 1/log2(4)) / (1 + 0.1/log2(3))
    assert ev.ndcg([1, 2, 3], g) == pytest.approx(0.529674, abs=1e-6)


def test_ties_score_the_expected_ordering():
    # Two tied items with gains 1 and 0: the mean of both orderings, (1 + 1/log2(3)) / 2.
    assert ev.ndcg([5.0, 5.0], [1.0, 0.0]) == pytest.approx(0.815465, abs=1e-6)


def test_idcg_counts_every_judged_gain():
    # The run returned two of three judged items; IDCG still counts the Exact it missed.
    assert ev.ndcg([2, 1], [1.0, 0.0], judged_gains=[1.0, 1.0, 0.0]) == pytest.approx(
        0.613147, abs=1e-6
    )


def test_zero_idcg_scores_zero():
    assert ev.ndcg([1, 2], [0.0, 0.0]) == 0.0


@pytest.mark.parametrize(
    ("variant", "full_list", "at_10"),
    [
        ("linear_corrected", 0.769477, 0.514988),
        ("linear_swapped", 0.750441, 0.486348),
        ("exp_corrected", 0.762676, 0.505309),
        ("exp_swapped", 0.748762, 0.484643),
    ],
)
def test_closed_form_random(variant, full_list, at_10):
    g = gains(LIST_20, ev.GAINS[variant])
    assert ev.expected_random_ndcg(g) == pytest.approx(full_list, abs=1e-6)
    assert ev.expected_random_ndcg(g, k=10) == pytest.approx(at_10, abs=1e-6)


def test_all_tied_equals_closed_form_random():
    g = gains(LIST_20)
    assert ev.ndcg([0.0] * len(g), g) == pytest.approx(ev.expected_random_ndcg(g), abs=1e-12)


def test_monte_carlo_random_matches_closed_form():
    # Distinct scores exercise the sorting path, which the closed form never touches.
    g = gains(LIST_20)
    rng = random.Random(0)
    draws = 20_000
    total = 0.0
    for _ in range(draws):
        scores = list(range(len(g)))
        rng.shuffle(scores)
        total += ev.ndcg(scores, g)
    assert total / draws == pytest.approx(ev.expected_random_ndcg(g), abs=2e-3)


def test_precision_and_irrelevant_with_a_straddling_tie():
    # Rank 1 is an Exact; ranks 2-3 are a tie between an Irrelevant and an Exact.
    scores, labels = [3.0, 2.0, 2.0, 1.0], ["E", "I", "E", "E"]
    assert ev.exact_precision_at_k(scores, labels, k=2) == pytest.approx(0.75)
    assert ev.irrelevant_at_k(scores, labels, k=1) == pytest.approx(0.0)
    assert ev.irrelevant_at_k(scores, labels, k=2) == pytest.approx(0.5)
    assert ev.irrelevant_at_k(scores, labels, k=3) == pytest.approx(1.0)


def test_pool_recall():
    assert ev.pool_recall_at_k(["a", "b", "c"], {"a", "c", "z"}, k=2) == pytest.approx(1 / 3)


def test_evaluate_per_query():
    qrels = {"q1": {"a": "E", "b": "S", "c": "I"}, "q2": {"d": "S", "e": "I"}}
    run = {"q1": {"a": 0.9, "b": 0.5, "c": 0.1}, "q2": {"d": 0.2, "e": 0.8}}
    out = ev.evaluate(run, qrels, cutoff=2)
    assert out["q1"] == pytest.approx({"ndcg": 1.0, "exact_p@2": 0.5, "irrelevant@2": 0.0})
    # q2 has no judged Exact, so it gets no Exact-based entry. nDCG = (0.1/log2(3)) / 0.1.
    assert out["q2"] == pytest.approx({"ndcg": 0.630930, "irrelevant@2": 1.0}, abs=1e-6)
