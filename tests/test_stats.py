"""Tests for stats.py. Agent-written (2026-10-28), extended the same day with the review fixes.

Hand-worked cases pin the formulas (Holm, the MDD multipliers, the sample size, Clopper-Pearson).
Property tests pin the guarantees: every verdict agrees with its p-value and its interval, a
simultaneous CI that clears its null is a Holm rejection, results carry no draw-ordered data.
Literal loops pin the joint estimands (slice minus overall, ratios). Seeded simulations pin the
behaviour: CI coverage and p-values under the null, the cluster bootstrap's extra width, the
decision rules, the delta method and the block bootstrap. docs/study/stats.md explains each
expected number; tests/test_stats_review*.py hold the two reviews' tests.
"""

import dataclasses
import math
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest

from esci_search import stats

Z = NormalDist()


def exact_mean_sd(n, mean, sd, seed):
    """Differences with exactly this mean and sample SD, so every CI is known in advance."""
    z = np.random.default_rng(seed).normal(size=n)
    return mean + sd * (z - z.mean()) / z.std(ddof=1)


def clustered_null(rng, k, rho, max_size=4):
    """k clusters of 1..max_size queries; per-query differences with mean 0 and ICC rho."""
    codes = np.repeat(np.arange(k), rng.integers(1, max_size + 1, k))
    d = rng.normal(0, math.sqrt(rho), k)[codes] + rng.normal(0, math.sqrt(1 - rho), codes.size)
    return d, codes


def designs(seed, count):
    """Per-query differences of every shape the gates meet: normal with clusters, skewed (rare
    large losses), heavy-tailed and symmetric (a close pair), and sparse 0/1 (Irrelevant@4 with a
    handful of discordant queries)."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        n = int(rng.integers(60, 400))
        shape = i % 4
        codes = None
        if shape == 0:
            codes = np.repeat(np.arange(n), rng.integers(1, 4, n))
            d = rng.normal(0, 0.05, n)[codes] + rng.normal(rng.normal(0, 0.01), 0.05, codes.size)
        elif shape == 1:
            d = np.where(rng.random(n) < 0.05, -0.3, 0.016) + rng.normal(0, 0.002, n)
        elif shape == 2:
            u = rng.random(n)
            d = np.where(u < 0.16, 0.0, np.where(u < 0.95, rng.normal(0, 0.02, n), 0.15))
            d *= rng.choice([-1.0, 1.0], n)
        else:
            d = np.zeros(n)
            d[rng.choice(n, int(rng.integers(2, 12)), replace=False)] = rng.choice([-1.0, 1.0])
            d[: int(rng.integers(0, 3))] *= -1
        yield d, codes


def ks_to_uniform(p):
    p = np.sort(p)
    i = np.arange(1, p.size + 1)
    return max(np.max(i / p.size - p), np.max(p - (i - 1) / p.size))


# ---------------------------------------------------------------------------------------------
# Holm
# ---------------------------------------------------------------------------------------------


def test_holm_hand_worked():
    # Sorted: 0.005, 0.01, 0.03, 0.04, times 4, 3, 2, 1 -> 0.02, 0.03, 0.06, 0.04. The running
    # max lifts the last to 0.06. At alpha = 0.05 the step-down rejects H4 (0.005 <= 0.05/4) and
    # H1 (0.01 <= 0.05/3), then stops at H3 (0.03 > 0.05/2), so H2 survives without being tested.
    adjusted = stats.holm([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert list(adjusted <= 0.05) == [True, False, False, True]


def test_holm_caps_at_one_and_keeps_the_raw_order():
    # 3 * 0.02 = 0.06; 2 * 0.5 = 1.0; 1 * 0.6 = 0.6 is lifted to 1.0 by the running max.
    assert stats.holm([0.5, 0.6, 0.02]) == pytest.approx([1.0, 1.0, 0.06])
    assert stats.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])  # 2 * 0.8 = 1.6, capped
    assert stats.holm([0.02, 0.02, 0.5]) == pytest.approx([0.06, 0.06, 0.5])  # ties stay tied
    assert stats.holm([0.03]) == pytest.approx([0.03])
    assert stats.holm([]).size == 0


def _step_down(p, alpha):
    """Holm's procedure as written in the paper: walk up the sorted p-values until one fails."""
    rejected = set()
    for j, i in enumerate(np.argsort(p)):
        if p[i] > alpha / (len(p) - j):
            break
        rejected.add(int(i))
    return rejected


def test_holm_agrees_with_the_step_down_procedure():
    rng = np.random.default_rng(0)
    for _ in range(500):
        m = int(rng.integers(1, 12))
        p = rng.uniform(0, 0.1, m) ** rng.uniform(0.5, 2)
        adjusted = stats.holm(p)
        for alpha in (0.01, 0.05, 0.10):
            assert set(np.flatnonzero(adjusted <= alpha)) == _step_down(p, alpha)
        assert np.all(adjusted >= p)
        assert np.all(adjusted <= np.minimum(1, m * p) + 1e-15)  # never worse than Bonferroni


def test_holm_rejects_values_that_are_not_p_values():
    with pytest.raises(ValueError):
        stats.holm([0.1, 1.2])
    with pytest.raises(ValueError):
        stats.holm([0.1, float("nan")])


# ---------------------------------------------------------------------------------------------
# MDD, margins, simultaneous level
# ---------------------------------------------------------------------------------------------


def test_mdd_multipliers_match_the_plan():
    # Plan 2.6: ~3.58 for family 1 (m = 8), ~3.24 for m = 3, 2.80 unadjusted.
    assert stats.mdd_multiplier(1) == pytest.approx(1.959964 + 0.841621, abs=1e-6)
    assert stats.mdd_multiplier(3) == pytest.approx(2.393980 + 0.841621, abs=1e-6)
    assert stats.mdd_multiplier(8) == pytest.approx(2.734369 + 0.841621, abs=1e-6)
    assert [round(stats.mdd_multiplier(m), 2) for m in (1, 3, 8)] == [2.80, 3.24, 3.58]


def test_mdd_and_margins_reproduce_the_plan_numbers():
    n = 8956
    # DIGEST: about 0.0015 at SD_d = 0.05 and 0.003 at SD_d = 0.10.
    assert stats.mdd(0.05, n) == pytest.approx(0.0014802, abs=1e-7)
    assert stats.mdd(0.10, n) == pytest.approx(0.0029604, abs=1e-7)
    assert stats.mdd(0.05, n, m=8) == pytest.approx(3.575990 * 0.05 / math.sqrt(n), rel=1e-6)
    # Plan 2.5: the smallest resolvable non-inferiority margin is ~0.0013 at SD_d = 0.05.
    assert round(stats.smallest_ni_margin(0.05, n), 4) == 0.0013
    assert stats.simultaneous_ci_level(8) == pytest.approx(0.99375)
    assert stats.simultaneous_ci_level(8, 2 * 0.05) == pytest.approx(0.9875)  # NI/TOST rows


def test_power_formulas_deliver_the_stated_power():
    # With se = sd / sqrt(n), each margin gives exactly the requested power under normality.
    sd, n, m, alpha = 0.05, 8956, 8, 0.05
    se = sd / math.sqrt(n)
    z_ni = Z.inv_cdf(1 - alpha / m)
    ni = stats.smallest_ni_margin(sd, n, m=m)  # true diff 0: P(mean - z se > -margin)
    assert Z.cdf(ni / se - z_ni) == pytest.approx(0.8, abs=1e-9)
    eq = stats.smallest_tost_margin(sd, n, m=m)  # P(|mean| < margin - z se)
    assert 2 * Z.cdf(eq / se - z_ni) - 1 == pytest.approx(0.8, abs=1e-9)
    z2 = Z.inv_cdf(1 - alpha / (2 * m))
    delta = stats.mdd(sd, n, m=m)  # true diff = MDD, two-sided test at alpha / m
    assert Z.cdf(delta / se - z2) + Z.cdf(-delta / se - z2) == pytest.approx(0.8, abs=1e-6)


# ---------------------------------------------------------------------------------------------
# The paired cluster bootstrap
# ---------------------------------------------------------------------------------------------


def test_identical_systems_have_no_difference_and_p_one():
    a = np.linspace(0.5, 1.0, 101)
    r = stats.cluster_paired_bootstrap(a, a.copy(), None, B=500)
    assert (r.diff, r.se, r.ci_low, r.ci_high, r.p_value) == (0.0, 0.0, 0.0, 0.0, 1.0)


def test_constant_difference_gets_the_smallest_possible_p():
    # The two-sided floor is 2 / (B + 1): the studentized half doubles its one tail. A one-sided
    # p-value's floor is 1 / (B + 1).
    r = stats.cluster_paired_bootstrap(np.full(50, 0.8), np.full(50, 0.7), None, B=999)
    assert r.diff == pytest.approx(0.1)
    assert r.se == pytest.approx(0.0, abs=1e-12)
    assert (r.ci_low, r.ci_high) == pytest.approx((0.1, 0.1))
    assert r.p_value == pytest.approx(2 / 1000)
    ni = stats.noninferiority(np.full(50, 0.8), np.full(50, 0.7), 0.01, None, B=999)
    assert ni.p_value == pytest.approx(1 / 1000) and ni.passed


def test_iid_bootstrap_matches_normal_theory():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.6, 0.95, 5000)
    d = rng.normal(0.01, 0.05, 5000)
    r = stats.cluster_paired_bootstrap(base + d, base, None)
    plug_in = d.std(ddof=0) / math.sqrt(d.size)  # what resampling n of n reproduces
    assert r.diff == pytest.approx(d.mean())
    # Monte Carlo error at B = 10,000: ~0.7% on the SE, ~0.03 SE on each 2.5% endpoint.
    assert r.se == pytest.approx(plug_in, rel=0.03)
    assert r.ci_low == pytest.approx(d.mean() - 1.959964 * plug_in, abs=0.1 * plug_in)
    assert r.ci_high == pytest.approx(d.mean() + 1.959964 * plug_in, abs=0.1 * plug_in)
    assert r.sd_d == pytest.approx(d.std(ddof=1))
    assert (r.mean_a, r.mean_b) == pytest.approx(((base + d).mean(), base.mean()))
    assert (r.n, r.n_clusters, r.level) == (5000, 5000, 0.95)
    assert abs(r.skewness) < 0.2  # normal differences: skewness ~ N(0, 6 / n)


def test_reproducible_and_free_of_chunking_row_order_and_label_type(monkeypatch):
    rng = np.random.default_rng(2)
    n = 600
    clusters = rng.integers(0, 400, n)
    a, b = rng.normal(size=n), rng.normal(size=n)

    def draws(a, b, clusters, seed=3):
        est, _, dev, ses = stats._paired_draws(a, b, clusters, 777, seed)
        return np.concatenate([est + dev, ses])  # replicate means and their own SEs, in order

    first = draws(a, b, clusters)
    assert np.array_equal(first, draws(a, b, clusters))
    assert not np.array_equal(first, draws(a, b, clusters, seed=4))

    with monkeypatch.context() as patch:
        patch.setattr(stats, "_CHUNK", 1000)  # two or three replicates per chunk
        assert np.array_equal(first, draws(a, b, clusters))

    perm = rng.permutation(n)
    shuffled = draws(a[perm], b[perm], clusters[perm])
    assert np.allclose(shuffled, first, rtol=0, atol=1e-12)  # only the summation order moved

    labels = [f"q{c:04d}" for c in clusters]  # strings that sort like the integers
    for as_labels in (np.array(labels), pl.Series(labels)):
        assert np.array_equal(draws(pl.Series(a), pl.Series(b), as_labels), first)


def test_bootstrap_targets_the_query_weighted_mean():
    # 100 singleton clusters at 0 and 100 clusters of 9 queries near 1: the query-level mean is
    # 0.9, the mean of cluster means 0.5. Replicates must centre on the reported 0.9, so each
    # one is a ratio of resampled sums, never an average of cluster means.
    rng = np.random.default_rng(12)
    codes = np.concatenate([np.arange(100), np.repeat(np.arange(100, 200), 9)])
    d = np.where(codes < 100, 0.0, 1.0) + rng.normal(0, 0.01, codes.size)
    r = stats.cluster_paired_bootstrap(d, np.zeros_like(d), codes, B=2000)
    assert r.diff == pytest.approx(0.9, abs=0.01)
    assert r.ci_low < r.diff < r.ci_high
    est, _, dev, _ = stats._paired_draws(d, np.zeros_like(d), codes, 2000, 0)
    assert (est + dev).mean() == pytest.approx(r.diff, abs=0.005)


def test_cluster_bootstrap_mean_matches_the_cluster_robust_se():
    rng = np.random.default_rng(3)
    k = 3000
    codes = np.repeat(np.arange(k), rng.integers(1, 4, k))
    x = np.clip(0.8 + rng.normal(0, 0.08, k)[codes] + rng.normal(0, 0.08, codes.size), 0, 1)
    r = stats.cluster_bootstrap_mean(x, codes)
    assert r.mean == pytest.approx(x.mean())
    assert r.ci_low < r.mean < r.ci_high
    assert r.se == pytest.approx(stats.effective_sd(x, codes) / math.sqrt(x.size), rel=0.04)
    wide = r.ci(0.99)
    assert wide[0] < r.ci_low and r.ci_high < wide[1]
    assert r.n_clusters == k


@pytest.mark.parametrize("kind", ["iid", "clustered"])
def test_null_coverage_is_95_percent_and_p_values_are_uniform(kind):
    # 2,000 datasets with no true difference; the Monte Carlo SE of the coverage is 0.5 points.
    # With a few hundred clusters the percentile interval runs about half a point short (94.5%
    # over 6,000 datasets at 400 clusters); at 1,600 clusters it measured 95.0%.
    rng = np.random.default_rng({"iid": 11, "clustered": 12}[kind])
    reps, covered, pvals = 2000, 0, []
    for _ in range(reps):
        if kind == "iid":
            d, clusters = rng.normal(0, 1, 300), None
        else:
            d, clusters = clustered_null(rng, k=400, rho=0.5)
        base = rng.uniform(0.6, 0.9, d.size)
        r = stats.cluster_paired_bootstrap(base + d, base, clusters, B=999)
        covered += r.ci_low <= 0 <= r.ci_high
        pvals.append(r.p_value)
    pvals = np.array(pvals)
    assert abs(covered / reps - 0.95) <= 0.02
    assert 0.035 <= np.mean(pvals <= 0.05) <= 0.065
    assert ks_to_uniform(pvals) < 0.04  # the 5% critical value at 2,000 draws is 0.030


def test_cluster_bootstrap_is_wider_when_queries_in_a_cluster_correlate():
    # Clusters of 4 with ICC 0.6: variance inflates by design_effect(4, 0.6) = 2.8, so the SE
    # by sqrt(2.8) = 1.67, and the naive interval covers only P(|Z| < 1.96 / 1.67) ~ 76%.
    rng = np.random.default_rng(5)
    k, size, rho = 200, 4, 0.6
    codes = np.repeat(np.arange(k), size)
    ratios, cover_cluster, cover_naive, reps = [], 0, 0, 300
    for _ in range(reps):
        d = rng.normal(0, math.sqrt(rho), k)[codes] + rng.normal(0, math.sqrt(1 - rho), k * size)
        clustered = stats.cluster_paired_bootstrap(d, np.zeros_like(d), codes, B=499)
        naive = stats.cluster_paired_bootstrap(d, np.zeros_like(d), None, B=499)
        ratios.append(clustered.se / naive.se)
        cover_cluster += clustered.ci_low <= 0 <= clustered.ci_high
        cover_naive += naive.ci_low <= 0 <= naive.ci_high
    assert np.median(ratios) == pytest.approx(math.sqrt(stats.design_effect(size, rho)), rel=0.1)
    assert cover_naive / reps < 0.85
    assert cover_cluster / reps > cover_naive / reps + 0.1


def test_effective_sd():
    rng = np.random.default_rng(6)
    d = rng.normal(size=1000)
    assert stats.effective_sd(d, None) == pytest.approx(d.std(ddof=1))
    # Equal clusters of 4 with ICC 0.5: variance inflation ~ design_effect(4, 0.5) = 2.5.
    k = 2000
    codes = np.repeat(np.arange(k), 4)
    d = rng.normal(0, math.sqrt(0.5), k)[codes] + rng.normal(0, math.sqrt(0.5), 4 * k)
    inflation = (stats.effective_sd(d, codes) / d.std(ddof=1)) ** 2
    assert inflation == pytest.approx(stats.design_effect(4, 0.5), rel=0.1)
    boot = stats.cluster_paired_bootstrap(d, np.zeros_like(d), codes, B=4000)
    assert boot.sd_d == pytest.approx(stats.effective_sd(d, codes))
    assert boot.se == pytest.approx(boot.sd_d / math.sqrt(d.size), rel=0.04)


def test_simultaneous_ci_comes_from_the_same_draws():
    rng = np.random.default_rng(4)
    d = rng.normal(0.002, 0.05, 8956)
    r = stats.cluster_paired_bootstrap(d, np.zeros_like(d), None)
    assert r.ci(0.95) == (r.ci_low, r.ci_high)
    lo, hi = r.ci(stats.simultaneous_ci_level(8))
    # Half-width ratio ~ z_.996875 / z_.975 = 2.734 / 1.960; each tail rests on ~31 draws.
    ratio = (hi - lo) / (r.ci_high - r.ci_low)
    assert ratio == pytest.approx(2.734369 / 1.959964, rel=0.06)


# ---------------------------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("true_diff", "superior", "ni_002", "ni_006", "tost_002", "tost_006", "tost_0003"),
    [
        (+0.004, True, True, True, False, True, False),  # better
        (0.0, False, True, True, True, True, False),  # tied
        (-0.004, False, False, True, False, True, False),  # worse
    ],
)
def test_decisions_on_constructed_cases(
    true_diff, superior, ni_002, ni_006, tost_002, tost_006, tost_0003
):
    # n = 4,000 and SD 0.02, so se = 0.000316: the 95% CI is diff +- 0.00062, the 90% +- 0.00052.
    d = exact_mean_sd(4000, true_diff, 0.02, seed=1)
    base = np.random.default_rng(2).uniform(0.6, 0.9, d.size)
    a, b = base + d, base

    sup = stats.superiority(a, b, None)
    assert sup.passed is superior
    assert sup.ci_level == 0.95 and sup.diff == pytest.approx(true_diff, abs=1e-12)
    assert sup.passed == (sup.p_value <= 0.05 and sup.diff > 0)

    for margin, expected in ((0.002, ni_002), (0.006, ni_006)):
        ni = stats.noninferiority(a, b, margin, None)
        assert ni.passed is expected and ni.test == "noninferiority"
        assert ni.ci_level == pytest.approx(0.90)
        assert ni.passed == (ni.p_value <= 0.05)

    for margin, expected in ((0.002, tost_002), (0.006, tost_006), (0.0003, tost_0003)):
        eq = stats.tost(a, b, margin, None)
        assert eq.passed is expected and eq.test == "equivalence"
        assert eq.ci_level == pytest.approx(0.90)
        assert eq.passed == (eq.p_value <= 0.05)


def test_each_decision_reads_its_documented_ci_level():
    # se = 0.001. NI and TOST at alpha read the 90% CI (+-0.00164), superiority the 95% (+-0.00196).
    n = 4000
    tied = exact_mean_sd(n, 0.0, 0.001 * math.sqrt(n), seed=3)
    zero = np.zeros(n)
    assert stats.noninferiority(tied, zero, 0.0018, None).passed  # -0.00164 > -0.0018
    assert not stats.noninferiority(tied, zero, 0.0018, None, alpha=0.025).passed  # 95%: -0.00196
    assert stats.tost(tied, zero, 0.0018, None).passed
    assert not stats.tost(tied, zero, 0.0018, None, alpha=0.025).passed

    ahead = exact_mean_sd(n, 0.0018, 0.001 * math.sqrt(n), seed=3)
    assert not stats.superiority(ahead, zero, None).passed  # 95% lower bound ~ -0.00016
    assert stats.superiority(ahead, zero, None, alpha=0.10).passed  # 90% lower bound ~ +0.00016


def test_lower_is_better_metrics_flip_the_side_but_not_the_units():
    # An Irrelevant@4 rate: a is 0.004 lower than b, so a is the better system.
    d = exact_mean_sd(4000, -0.004, 0.02, seed=5)
    rate_b = np.random.default_rng(6).uniform(0.2, 0.4, d.size)
    rate_a = rate_b + d
    sup = stats.superiority(rate_a, rate_b, None, higher_is_better=False)
    assert sup.passed and sup.diff == pytest.approx(-0.004) and sup.ci_high < 0
    assert sup.ci_low < sup.diff < sup.ci_high
    assert stats.noninferiority(rate_a, rate_b, 0.002, None, higher_is_better=False).passed
    # The same rates read as higher-is-better: a is now the worse system.
    assert not stats.superiority(rate_a, rate_b, None).passed
    assert not stats.noninferiority(rate_a, rate_b, 0.002, None).passed
    # Flipping the direction negates the metric: the same draws, mirrored.
    mirrored = stats.superiority(-rate_a, -rate_b, None)
    assert (sup.diff, sup.ci_low, sup.ci_high) == pytest.approx(
        (-mirrored.diff, -mirrored.ci_high, -mirrored.ci_low)
    )
    assert sup.p_value == mirrored.p_value


def test_decisions_reject_bad_arguments():
    a, b = np.zeros(10), np.ones(10)
    with pytest.raises(ValueError):
        stats.noninferiority(a, b, 0.0, None)  # a margin must be positive
    with pytest.raises(ValueError):
        stats.tost(a, b, 0.01, None, alpha=0.5)  # a 1 - 2 alpha CI needs alpha < 0.5
    with pytest.raises(ValueError):
        stats.cluster_paired_bootstrap(a, b[:9], None)
    with pytest.raises(ValueError):
        stats.cluster_paired_bootstrap(np.r_[a[:9], np.nan], b, None)
    with pytest.raises(ValueError):
        stats.cluster_paired_bootstrap(a, b, np.zeros(10))  # one cluster: no variance to estimate
    with pytest.raises(ValueError):
        stats.cluster_paired_bootstrap(a, b, None, B=0)


# ---------------------------------------------------------------------------------------------
# The guarantees the review fix added
# ---------------------------------------------------------------------------------------------


def test_every_verdict_agrees_with_its_p_value_and_its_interval():
    # Holm consumes p-values while the README prints intervals, so the two must never disagree
    # (review 1, issue 1; review 2, issue 1). Checked on every shape of difference, both
    # orientations, two alphas and three margins, and at other levels through .ci().
    for d, codes in designs(seed=70, count=24):
        zero = np.zeros(d.size)
        for alpha in (0.05, 0.10):
            for better in (True, False):
                sup = stats.superiority(d, zero, codes, alpha, higher_is_better=better, B=499)
                good = sup.diff > 0 if better else sup.diff < 0
                clears = sup.ci_low > 0 if better else sup.ci_high < 0
                assert sup.passed == (sup.p_value <= alpha and good) == clears
                for level in (0.80, 0.90, 0.99):
                    lo, hi = sup.ci(level)
                    assert (lo > 0 or hi < 0) == (sup.p_value <= 1 - level)
            sd = max(float(np.std(d)), 1e-3) / math.sqrt(d.size)
            for margin in (0.5 * sd, 2 * sd, 4 * sd):
                for better in (True, False):
                    ni = stats.noninferiority(
                        d, zero, margin, codes, alpha, higher_is_better=better, B=499
                    )
                    clears = ni.ci_low > -margin if better else ni.ci_high < margin
                    assert ni.passed == (ni.p_value <= alpha) == clears
                    lo, hi = ni.ci(0.98)
                    assert (lo > -margin if better else hi < margin) == (ni.p_value <= 0.01)
                eq = stats.tost(d, zero, margin, codes, alpha, B=499)
                inside = -margin < eq.ci_low and eq.ci_high < margin
                assert eq.passed == (eq.p_value <= alpha) == inside


def test_exact_ties_on_a_discrete_metric_count_as_hits():
    # A 0/1 metric puts replicates exactly on the shift test's threshold. With F discordant
    # queries, all a-wins, a replicate that draws none of them or 2F of them deviates from the
    # estimate by exactly the estimate, and rounding used to drop such replicates at random
    # (p = 0.044 instead of 0.069 for 4 of 8,956 queries; the exact McNemar p is 0.125). Here f,
    # the number of discordant queries each replicate drew, is counted in integers from the same
    # generator. The studentized half is about 0.006 here, so the shift half decides.
    n, F, B = 2000, 4, 1999
    a = np.zeros(n)
    a[:F] = 1.0
    r = stats.superiority(a, np.zeros(n), None, B=B)
    f = (np.random.default_rng(0).integers(0, n, size=(B, n)) < F).sum(axis=1)
    hits = int(np.sum(np.abs(f - F) >= F))  # f = 0 or f >= 2F
    assert r.p_value == pytest.approx((1 + hits) / (B + 1), abs=1e-15)
    assert r.p_value > 0.05 and not r.passed and r.ci_low <= 0


def test_a_simultaneous_ci_that_clears_its_null_is_a_holm_rejection():
    # Plan 2.6: "Holm-consistent simultaneous CIs (99.4% for m = 8)". A family shaped like
    # family 1: superiority rows, two NI rows, a TOST row and two-sided rows, every one reported at
    # simultaneous_ci_level(8) (stats.md section 5). Any row whose interval clears its own null
    # must be rejected by Holm; the converse may fail.
    rng = np.random.default_rng(71)
    n = 2000
    zero = np.zeros(n)
    checked = 0
    kw = {"B": 1999}  # resolves 99.375%: 6 draws in each studentized tail
    for _ in range(12):
        shifts = rng.uniform(0, 4, 8) / math.sqrt(n)  # 0 to 4 SEs of a unit-SD difference
        diffs = [rng.normal(s, 1.0, n) * 0.05 for s in shifts]
        margin = 0.006  # 5.4 SEs
        rows = [
            ("sup", stats.superiority(diffs[0], zero, None, higher_is_better=False, **kw)),
            ("sup", stats.superiority(diffs[1], zero, None, **kw)),
            ("sup", stats.superiority(diffs[2], zero, None, **kw)),
            ("ni", stats.noninferiority(diffs[3] - margin, zero, margin, None, **kw)),
            ("ni", stats.noninferiority(diffs[4] - margin, zero, margin, None, **kw)),
            ("two", stats.cluster_paired_bootstrap(diffs[5], zero, None, **kw)),
            ("tost", stats.tost(diffs[6] * 0.1, zero, margin, None, **kw)),
            ("two", stats.cluster_paired_bootstrap(diffs[7], zero, None, **kw)),
        ]
        adjusted = stats.holm([r.p_value for _, r in rows])
        level = stats.simultaneous_ci_level(8)
        for (kind, r), p_adj in zip(rows, adjusted, strict=True):
            lo, hi = r.ci(level)
            clears = {
                "sup": lo > 0 or hi < 0,
                "two": lo > 0 or hi < 0,
                "ni": lo > -margin,
                "tost": -margin < lo and hi < margin,
            }[kind]
            if clears:
                checked += 1
                assert p_adj <= 0.05, (kind, lo, hi, r.p_value, p_adj)
    assert checked >= 20  # the property was exercised, not vacuous


def test_results_carry_no_per_draw_data():
    # Review 1: with the seed and the cluster labels, B >= K replicates in draw order invert to
    # the per-cluster sums, which on test are sealed per-query outputs. No result exposes draws,
    # dataclasses.asdict (what a family read would print or save) holds scalars only, and the
    # private draws behind .ci() are sorted, so their draw order is gone.
    rng = np.random.default_rng(72)
    n = 200
    a, b = rng.random(n), rng.random(n)
    q = np.arange(n) // 2
    results = [
        stats.cluster_paired_bootstrap(a, b, q, B=999),
        stats.cluster_bootstrap_mean(a, q, B=999),
        stats.superiority(a, b, q, B=999),
        stats.noninferiority(a, b, 0.05, q, B=999),
        stats.tost(a, b, 0.05, q, B=999),
        stats.slice_minus_overall(a - b, a > 0.5, q, B=999),
        stats.paired_ratio(a + 0.3, b, a + 0.5, b, q, B=999),
    ]
    for r in results:
        assert not hasattr(r, "replicates")
        assert all(np.ndim(v) == 0 for v in dataclasses.asdict(r).values()), type(r).__name__
        assert "_draws" not in repr(r)
        draws = r._draws
        for arr in (draws,) if isinstance(draws, np.ndarray) else (draws.dev, draws.piv):
            assert np.all(np.diff(arr) >= 0)


def test_slice_minus_overall_is_one_joint_bootstrap():
    # Plan 2.6: "slice-minus-overall differences with CIs". Each replicate is the slice mean minus
    # the overall mean over the same resampled queries; rebuilt here by a literal loop.
    rng = np.random.default_rng(73)
    k = 120
    cluster = np.repeat(np.arange(k), rng.integers(1, 4, k))
    x = rng.normal(0.8, 0.1, cluster.size)
    inside = rng.random(cluster.size) < 0.3  # a slice that splits some clusters
    B, seed = 73, 4
    codes, kk = stats._cluster_codes(cluster, cluster.size)
    est, se, dev, ses = stats._slice_draws(x, inside, codes, kk, B, seed)
    members = [np.flatnonzero(codes == c) for c in range(kk)]

    def literal_se(drawn):
        """Cluster-robust SE of the linearized slice-minus-overall over the drawn clusters."""
        rows = np.concatenate([members[c] for c in drawn])
        mu_s, mu, n_s = x[rows][inside[rows]].mean(), x[rows].mean(), inside[rows].sum()
        resid = [
            ((x[m] - mu_s) * inside[m]).sum() / n_s - (x[m] - mu).sum() / rows.size
            for m in (members[c] for c in drawn)
        ]
        return math.sqrt(kk / (kk - 1) * sum(e * e for e in resid))

    for b, drawn in enumerate(np.random.default_rng(seed).integers(0, kk, size=(B, kk))):
        rows = np.concatenate([members[c] for c in drawn])
        literal = x[rows][inside[rows]].mean() - x[rows].mean()
        assert est + dev[b] == pytest.approx(literal, abs=1e-12)
        assert ses[b] == pytest.approx(literal_se(drawn), rel=1e-9)
    assert est == pytest.approx(x[inside].mean() - x.mean(), abs=1e-14)
    assert se == pytest.approx(literal_se(np.arange(kk)), rel=1e-9)

    r = stats.slice_minus_overall(x, inside, cluster, B=B, seed=seed)
    assert (r.diff, r.n_slice, r.n, r.n_clusters) == (est, int(inside.sum()), x.size, k)
    assert (r.mean_slice, r.mean_overall) == pytest.approx((x[inside].mean(), x.mean()))
    assert r.ci_low < r.diff < r.ci_high


def test_slice_minus_overall_has_the_joint_se_not_the_sum_of_two():
    # iid values, a slice holding a share f of the queries: mean_slice - mean = (1 - f) times the
    # slice-minus-rest gap, so its SE is sigma sqrt((1 - f) / (f n)). Two separate bootstraps
    # would add the variances instead and give sigma sqrt((1 + f) / (f n)), too large by
    # sqrt((1 + f) / (1 - f)) (1.26 for the 23% hard slice).
    rng = np.random.default_rng(74)
    n, f = 6000, 0.23
    x = rng.normal(0, 1, n)
    inside = np.arange(n) < int(f * n)
    r = stats.slice_minus_overall(x, inside, None, B=4000)
    assert r.se == pytest.approx(math.sqrt((1 - f) / (f * n)), rel=0.05)
    assert r.p_value > 0.01 and r.ci_low < 0 < r.ci_high  # no true difference
    shifted = stats.slice_minus_overall(x + 0.2 * inside, inside, None, B=4000)
    assert shifted.diff == pytest.approx(r.diff + 0.2 * (1 - f), abs=1e-9)
    assert shifted.p_value < 0.001 and shifted.ci_low > 0


def test_slice_minus_overall_refuses_what_it_cannot_bootstrap():
    x = np.random.default_rng(75).random(100)
    with pytest.raises(ValueError):
        stats.slice_minus_overall(x, (x > 0.5).astype(int), None)  # a mask must be boolean
    with pytest.raises(ValueError):
        stats.slice_minus_overall(x, np.ones(100, bool), None)  # the whole set is no slice
    with pytest.raises(ValueError):
        stats.slice_minus_overall(x, np.arange(100) < 15, None)  # 15 clusters: too few


def test_paired_ratio_is_one_joint_bootstrap_and_gives_the_retained_gain():
    # Plan 2.5: retained gain (L7 - L1) / (L6 - L1), both differences from the same draws.
    rng = np.random.default_rng(76)
    k = 90
    cluster = np.repeat(np.arange(k), rng.integers(1, 3, k))
    n = cluster.size
    l1 = rng.uniform(0.6, 0.8, n)
    l6 = l1 + rng.normal(0.06, 0.05, n)
    l7 = l1 + 0.9 * (l6 - l1) + rng.normal(0, 0.01, n)
    B, seed = 61, 2
    codes, kk = stats._cluster_codes(cluster, n)
    est, _, dev, _ = stats._ratio_draws(l7 - l1, l6 - l1, codes, kk, B, seed)
    members = [np.flatnonzero(codes == c) for c in range(kk)]
    for b, drawn in enumerate(np.random.default_rng(seed).integers(0, kk, size=(B, kk))):
        rows = np.concatenate([members[c] for c in drawn])
        literal = (l7[rows] - l1[rows]).mean() / (l6[rows] - l1[rows]).mean()
        assert est + dev[b] == pytest.approx(literal, rel=1e-12)

    r = stats.paired_ratio(l7, l1, l6, l1, cluster, B=4000)
    assert r.ratio == pytest.approx((l7 - l1).mean() / (l6 - l1).mean(), rel=1e-12)
    assert r.ci_low < 0.9 < r.ci_high and r.den_z > 4
    delta = stats.delta_method_ratio(l7 - l1, l6 - l1, cluster)  # the same linearization
    assert r.se == pytest.approx(delta.se, rel=0.1)
    with pytest.raises(ValueError):  # a denominator within 4 SEs of 0: unbounded (Fieller)
        stats.paired_ratio(l7, l1, l1 + rng.normal(0, 0.05, n), l1, cluster)


def test_inputs_that_would_mislead_are_refused():
    rng = np.random.default_rng(77)
    a, b = rng.random(60), rng.random(60)
    for labels in (
        np.r_[np.full(10, np.nan), np.arange(50.0)],  # NaN would pool 10 queries into one cluster
        np.array([None] * 5 + [f"q{i}" for i in range(55)], dtype=object),
        pl.Series([None] * 5 + [f"q{i}" for i in range(55)]),
        np.array([1] * 30 + ["q"] * 30, dtype=object),  # labels that cannot be sorted together
    ):
        with pytest.raises(ValueError):
            stats.cluster_paired_bootstrap(a, b, labels, B=99)
    small = stats.cluster_paired_bootstrap(a, b, None, B=99)
    with pytest.raises(ValueError):
        small.ci(0.99375)  # 100 * 0.003125 / 2 < 1: no draw is that extreme
    with pytest.raises(ValueError):
        stats.cluster_bootstrap_mean(a, None, B=99).ci(0.99375)
    with pytest.raises(ValueError):
        stats.superiority(a, b, None, B=19)  # 2 / 20 > 0.05: the gate could never pass
    with pytest.raises(ValueError):
        stats.noninferiority(a, b, 0.1, None, B=99).ci(0.995)
    for bad in (lambda: stats.mdd(math.inf, 100), lambda: stats.smallest_tost_margin(-1, 100)):
        with pytest.raises(ValueError):
            bad()


def test_the_rule_holds_its_level_with_few_unequal_clusters():
    # Review 2: 20 clusters with geometric sizes (mean 5) at ICC 0.5 rejected 9.7% of nulls under
    # the shift test alone; the studentized half fixes it (5.6% over 3,000 such nulls).
    rng = np.random.default_rng(78)
    reps, k = 800, 20
    rejected = 0
    for _ in range(reps):
        codes = np.repeat(np.arange(k), rng.geometric(1 / 5, k))
        d = rng.normal(0, math.sqrt(0.5), k)[codes] + rng.normal(0, math.sqrt(0.5), codes.size)
        r = stats.cluster_paired_bootstrap(
            d, np.zeros_like(d), codes, B=499, seed=int(rng.integers(1 << 30))
        )
        rejected += r.p_value <= 0.05
    assert rejected / reps <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps)


# ---------------------------------------------------------------------------------------------
# Seeds, shrinkage, latency
# ---------------------------------------------------------------------------------------------


def test_seed_summary_applies_the_claim_rule():
    s = stats.seed_summary([0.010, 0.012, 0.011])
    assert (s.mean, s.sd, s.k) == pytest.approx((0.011, 0.001, 3))
    assert s.se == pytest.approx(0.001 / math.sqrt(3))
    assert s.sign_consistent and s.claim
    assert stats.seed_summary([-0.010, -0.012, -0.011]).claim  # sign, not direction
    flipped = stats.seed_summary([0.010, -0.002, 0.012])
    assert not flipped.sign_consistent and not flipped.claim
    # Same sign, but mean 0.0072 < 2 * se = 0.0128.
    noisy = stats.seed_summary([0.001, 0.020, 0.0005])
    assert noisy.sign_consistent and not noisy.claim
    assert not stats.seed_summary([0.0, 0.01, 0.02]).sign_consistent  # a zero has no sign
    with pytest.raises(ValueError):
        stats.seed_summary([0.01])


def test_two_seeds_describe_but_never_claim():
    # Plan 2.6: ">= 3 seeds per arm for every procedure-level claim". Two seeds still get a mean
    # and SD; on pure noise |t_1| > 2 would fire 1 - 2 atan(2) / pi = 29.5% of the time.
    two = stats.seed_summary([0.010, 0.011])
    assert (two.k, two.sign_consistent, two.claim) == (2, True, False)
    assert two.mean / two.se == pytest.approx(21.0)
    assert stats.seed_summary([0.010, 0.011, 0.0105]).claim


def test_with_three_seeds_the_sign_rule_is_implied_by_two_ses():
    # One seed of the opposite sign caps |t| at k - 1 = 2, so at k = 3 the rule is |t| > 2.
    rng = np.random.default_rng(10)
    for values in rng.normal(0.3, 1.0, (2000, 3)):
        s = stats.seed_summary(values)
        assert s.claim == (abs(s.mean) > 2 * s.se)
    # At k = 5 the sign condition does bite: |t| = 3.5 with one seed below zero.
    five = stats.seed_summary([0.012, 0.010, 0.011, 0.013, -0.001])
    assert abs(five.mean) > 2 * five.se and not five.claim


def test_shrinkage():
    assert stats.shrinkage(0.861, 0.850) == pytest.approx(0.011)
    assert stats.shrinkage([0.04, 0.02], [0.03, 0.025]) == pytest.approx([0.01, -0.005])
    # Gains over a reference that selected nothing: a 0.04 dev gain kept 0.03, losing 25%.
    assert stats.shrinkage(0.04, 0.03) / 0.04 == pytest.approx(0.25)
    with pytest.raises(ValueError):
        stats.shrinkage([0.04, 0.02, 0.01], [0.03])  # never broadcast one test value


def ar1_latencies(rng, series, n, phi):
    """Log-normal latencies whose log follows a stationary AR(1)."""
    shocks = rng.normal(0, math.sqrt(1 - phi**2), (series, n))
    y = np.empty((series, n))
    y[:, 0] = rng.normal(0, 1, series)
    for t in range(1, n):
        y[:, t] = phi * y[:, t - 1] + shocks[:, t]
    return np.exp(3 + 0.4 * y)


def test_moving_block_bootstrap_basics():
    x = np.random.default_rng(7).lognormal(3, 0.4, 1000)
    r = stats.moving_block_bootstrap_quantile(x, 0.95, B=500)
    assert r.block == 10  # round(1000 ** (1/3))
    assert r.estimate == np.quantile(x, 0.95)
    assert r.ci_low < r.estimate < r.ci_high and r.se > 0
    assert r.n_eff == pytest.approx(1000, rel=0.15)  # independent samples: no information lost
    again = stats.moving_block_bootstrap_quantile(x, 0.95, B=500)
    assert (again.ci_low, again.ci_high) == (r.ci_low, r.ci_high)
    assert stats.moving_block_bootstrap_quantile(x, 0.95, block=100, B=50).block == 100
    for bad in ({"block": 0}, {"block": 101}, {"block": 12.5}, {"B": 1}):
        with pytest.raises(ValueError):  # 101 leaves fewer than 10 blocks; 12.5 is not a length
            stats.moving_block_bootstrap_quantile(x, 0.95, **bad)
    for q in (0.0, 1.0):
        with pytest.raises(ValueError):
            stats.moving_block_bootstrap_quantile(x, q)
    with pytest.raises(ValueError):
        stats.moving_block_bootstrap_quantile(x[:9], 0.5)  # fewer than 10 samples


@pytest.mark.parametrize("q", [0.95, 0.99])
def test_latency_ci_covers_on_independent_requests(q):
    # The plan's 1,000 requests per load level. Review 2 measured the old percentile interval
    # missing low on p99 in 6.1% of runs (nominal 2.5%); Woodruff's interval measured 2.75%
    # below and 95.3% coverage over 800 runs.
    rng = np.random.default_rng(80)
    runs, n = 300, 1000
    truth = math.exp(3 + 0.4 * Z.inv_cdf(q))
    below = covered = 0
    for x in rng.lognormal(3, 0.4, (runs, n)):
        r = stats.moving_block_bootstrap_quantile(x, q, B=500, seed=int(rng.integers(1 << 30)))
        below += r.ci_high < truth
        covered += r.ci_low <= truth <= r.ci_high
    limit = 0.025 + 3 * math.sqrt(0.025 * 0.975 / runs)
    assert below / runs <= limit and covered / runs >= 0.95 - 3 * math.sqrt(0.0475 / runs)


def test_moving_block_bootstrap_tracks_autocorrelated_latency():
    # AR(1) with phi = 0.8 in log latency. The true SD of the sample p95 comes from 2,000
    # independent series; each bootstrap SE is averaged over 20 series (+-4.5% noise). Over 150
    # series the ratios to the truth were 0.49 (iid), 0.87 (default block 13), 0.93 (block 50).
    rng = np.random.default_rng(8)
    n = 2000
    truth = np.quantile(ar1_latencies(rng, 2000, n, 0.8), 0.95, axis=1).std(ddof=1)
    series = ar1_latencies(rng, 20, n, 0.8)

    def mean_se(block):
        ses = [stats.moving_block_bootstrap_quantile(x, 0.95, block, B=400).se for x in series]
        return np.mean(ses)

    iid, default, long_block = mean_se(1), mean_se(None), mean_se(50)
    assert iid < 0.65 * truth  # independent resampling misses the dependence
    assert 0.8 * truth < long_block < 1.1 * truth  # blocks longer than the memory
    assert iid < default < long_block * 1.05  # n^(1/3) = 13 helps but is short for phi = 0.8


# ---------------------------------------------------------------------------------------------
# Online-experiment sizing
# ---------------------------------------------------------------------------------------------


def test_design_effect():
    assert stats.design_effect(1, 0.3) == 1.0  # singletons never inflate
    assert stats.design_effect(5, 0.1) == pytest.approx(1.4)
    assert stats.design_effect(4, 0.0) == 1.0
    assert stats.design_effect(4, -1 / 3) == pytest.approx(0.0)  # the most negative ICC possible
    for m_bar, rho in ((0.5, 0.1), (4, 1.5), (4, -0.5), (math.nan, 0.1)):
        with pytest.raises(ValueError):
            stats.design_effect(m_bar, rho)


def test_delta_method_matches_simulation_and_naive_ses_are_too_small():
    # 1,000 users with 1 + Poisson(3) sessions each and a persistent conversion propensity
    # ~ Beta(0.25, 2.25) (mean 0.1, ICC 0.29). The metric is conversions per session.
    rng = np.random.default_rng(9)
    reps = 4000
    ratios, delta_se, naive_se = np.empty(reps), np.empty(reps), np.empty(reps)
    for r in range(reps):
        users = np.repeat(np.arange(1000), 1 + rng.poisson(3, 1000))
        converted = (rng.random(users.size) < rng.beta(0.25, 2.25, 1000)[users]).astype(float)
        est = stats.delta_method_ratio(converted, np.ones_like(converted), users)
        ratios[r], delta_se[r] = est.ratio, est.se
        naive_se[r] = math.sqrt(est.ratio * (1 - est.ratio) / users.size)  # sessions as iid
    truth = ratios.std(ddof=1)
    assert np.sqrt(np.mean(delta_se**2)) == pytest.approx(truth, rel=0.05)
    assert naive_se.mean() < 0.8 * truth
    # A/A: pair the simulated arms. The delta method holds the 5% false-positive rate.
    z_delta = (ratios[0::2] - ratios[1::2]) / np.hypot(delta_se[0::2], delta_se[1::2])
    z_naive = (ratios[0::2] - ratios[1::2]) / np.hypot(naive_se[0::2], naive_se[1::2])
    assert 0.03 <= np.mean(np.abs(z_delta) > 1.959964) <= 0.07
    assert np.mean(np.abs(z_naive) > 1.959964) > 0.10


def test_delta_method_on_a_hand_example():
    # Two users: (num, den) totals (3, 4) and (1, 4). R = 4 / 8 = 0.5.
    # X - R Y = (1, -1): var(ddof=1) = 2, so Var(R) = 2 / (K * mean(Y)^2) = 2 / (2 * 16).
    est = stats.delta_method_ratio([1, 2, 0, 1, 0], [2, 2, 1, 1, 2], ["u1", "u1", "u2", "u2", "u2"])
    assert (est.ratio, est.var, est.n_clusters) == pytest.approx((0.5, 2 / 32, 2))


def test_sample_size_two_proportions():
    # (z_.975 + z_.8)^2 * (0.05 * 0.95 + 0.051 * 0.949) / 0.001^2 = 752,699.7
    assert stats.sample_size_two_proportions(0.05, 0.02) == 752_700
    assert stats.sample_size_two_proportions(0.05, 0.05) == 122_121
    # Lehr's 16 p(1 - p) / delta^2, which the plan quotes as ~760,000 and ~121,600.
    assert stats.sample_size_two_proportions(0.05, 0.02) == pytest.approx(760_000, rel=0.01)
    assert stats.sample_size_two_proportions(0.05, 0.05) == pytest.approx(121_600, rel=0.01)
    # Sessions clustered within users: the plan's ~2.9x design effect gives ~2.2M per arm.
    assert stats.sample_size_two_proportions(0.05, 0.02, deff=2.9) == math.ceil(752_699.7176 * 2.9)
    with pytest.raises(ValueError):
        stats.sample_size_two_proportions(0.05, 0.0)


def binomial_tail(n, k, p, upper):
    """P(X >= k) (upper) or P(X <= k) for X ~ Binomial(n, p), term by term with math.lgamma."""
    terms = range(k, n + 1) if upper else range(k + 1)
    log_c = math.lgamma(n + 1)
    return sum(
        math.exp(
            log_c
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            + j * math.log(p)
            + (n - j) * math.log1p(-p)
        )
        for j in terms
    )


@pytest.mark.parametrize(("k", "n"), [(5, 100), (0, 10), (10, 10), (100, 2000), (1, 7)])
def test_binomial_ci_is_clopper_pearson(k, n):
    # Each bound leaves exactly 2.5% in its tail (Clopper and Pearson 1934); R's binom.test gives
    # (0.01643, 0.11283) for 5 of 100 and (0, 0.30850) for 0 of 10.
    lo, hi = stats.binomial_ci(k, n)
    if k > 0:
        assert binomial_tail(n, k, lo, upper=True) == pytest.approx(0.025, rel=1e-6)
    else:
        assert lo == 0.0
    if k < n:
        assert binomial_tail(n, k, hi, upper=False) == pytest.approx(0.025, rel=1e-6)
    else:
        assert hi == 1.0
    assert lo <= k / n <= hi


def test_binomial_ci_checks_an_a_a_rate():
    # Week 9 exit gate: 2,000 A/A replicates at alpha 0.05; 113 false positives (5.65%) is within
    # the interval, 130 (6.5%) is not.
    assert stats.binomial_ci(5, 100) == pytest.approx((0.01643, 0.11283), abs=1e-5)
    lo, hi = stats.binomial_ci(113, 2000)
    assert lo < 0.05 < hi
    assert not stats.binomial_ci(130, 2000)[0] < 0.05
    for bad in ((11, 10), (-1, 10), (2.5, 10), (1, 0)):
        with pytest.raises(ValueError):
            stats.binomial_ci(*bad)
