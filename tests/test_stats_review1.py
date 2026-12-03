"""Adversarial review 1 of stats.py, statistical theory: rebuilds every formula by brute force from
its textbook definition, and runs counterexamples against the module's and the study guide's claims.

Agent-written (2026-10-28). Nothing here reuses stats.py's helpers. Normal quantiles come from
bisection on math.erfc, binomial tails from math.lgamma, percentile intervals from a hand-written
order statistic, and replicates from a literal loop over the drawn clusters. The only things shared
with the module are its documented conventions: cluster codes from sorted labels, and one generator
stream consumed in order.

The passing tests pin the formulas. The failing tests are the defects this review found, and each
asserts only the property, so any valid fix makes it pass:
- Gates read the percentile interval, but the p-values Holm consumes are duals of a different
  (shifted, symmetric) interval. On a sparse metric the two disagree by a wide margin, not "within
  Monte Carlo error of the boundary" (stats.md 3.3). For the same reason, a Bonferroni interval that
  excludes 0 does not imply a Holm rejection (simultaneous_ci_level's docstring, stats.md 3.6).
- On a 400-query slice with skewed per-query differences, the superiority and NI gates fire 1.8x
  and 1.5x their nominal rate under the null, computed exactly. stats.md only warns about the
  percentile interval below about 100 queries.
- seed_summary claims an effect from two seeds; the plan requires at least three.
- B >= K replicates are an invertible image of the per-cluster sums, so a PairedBootstrap that is
  stored or printed from a family read leaks per-query test outputs.
- Inputs accepted without an error: NaN cluster labels, CI levels finer than B can resolve,
  impossible ICCs, misaligned shrinkage inputs, fractional block lengths, and alpha >= 0.5 (or a
  NaN SD) in the power helpers.
Defects that live only in prose, such as the family-1 interval recipe in stats.md section 5, are
reported with their arithmetic rather than tested. Nothing is marked xfail.

Changed with the fix (2026-10-28, stats owner). The defect tests are unchanged and now pass.
Three tests that pinned the old definitions follow the new ones, with their intent kept:
- the literal-bootstrap test reads the draws through stats._paired_draws, because results no
  longer carry draw-ordered replicates (the leak fix), and also rebuilds each replicate's SE;
- the recount test recounts the two-test rule (HandRule) instead of the percentile interval;
- the block-bootstrap test rebuilds the Woodruff interval that replaced the percentile one.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from esci_search import stats

# ---------------------------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------------------------


def phi(x: float) -> float:
    """Standard normal CDF from math.erfc. stats.py uses statistics.NormalDist instead."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def z(p: float) -> float:
    """Standard normal quantile, found by bisection on phi."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def binom_pmf(n: int, k: int, p: float) -> float:
    if k < 0 or k > n:
        return 0.0
    if p == 0.0:
        return float(k == 0)
    log = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(log + k * math.log(p) + (n - k) * math.log1p(-p))


def binom_cdf(n: int, k: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    return min(1.0, sum(binom_pmf(n, j, p) for j in range(min(k, n) + 1)))


def sorted_label_codes(labels):
    """Cluster codes as stats.py documents them, built with Python's sort instead of np.unique."""
    labels = list(labels)
    index = {label: i for i, label in enumerate(sorted(set(labels)))}
    return np.array([index[label] for label in labels]), len(index)


def zero_one_systems(n: int, a_only: int, b_only: int, seed: int = 0):
    """Two systems' per-query 0/1 metric (an Irrelevant@4 indicator, say) that agree everywhere
    except on a_only queries where only a scores 1 and b_only queries where only b does."""
    shared = (np.random.default_rng(seed).random(n) < 0.2).astype(float)
    a, b = shared.copy(), shared.copy()
    a[:a_only], b[:a_only] = 1.0, 0.0
    a[a_only : a_only + b_only], b[a_only : a_only + b_only] = 0.0, 1.0
    return a, b


# ---------------------------------------------------------------------------------------------
# The bootstrap, rebuilt by hand
# ---------------------------------------------------------------------------------------------


def test_replicates_are_a_literal_cluster_bootstrap_of_the_query_mean(monkeypatch):
    # An odd K and odd chunk sizes exercise the generator's 32-bit buffering across chunks.
    # Results no longer carry draw-ordered replicates (the leak fix below), so the draws are read
    # through the module's private test hook. Each replicate's own cluster-robust SE, which the
    # studentized half of the rule divides by, is rebuilt from the same drawn rows.
    rng = np.random.default_rng(101)
    k = 37
    cluster = np.repeat(np.arange(k), rng.integers(1, 5, k))
    labels = np.array([f"q{c:03d}" for c in rng.permutation(k)])[cluster]  # not in code order
    a, b = rng.normal(0.8, 0.1, cluster.size), rng.normal(0.78, 0.1, cluster.size)
    B, seed = 61, 5
    r = stats.cluster_paired_bootstrap(a, b, labels, B=B, seed=seed)
    est, _, dev, ses = stats._paired_draws(a, b, labels, B, seed)
    reps = est + dev

    codes, kk = sorted_label_codes(labels)
    members = [np.flatnonzero(codes == c) for c in range(kk)]
    expected, expected_se = [], []
    for drawn in np.random.default_rng(seed).integers(0, kk, size=(B, kk)):
        rows = np.concatenate([members[c] for c in drawn])
        mean = (a[rows] - b[rows]).mean()  # the mean over the resampled queries
        resid = [sum(a[i] - b[i] - mean for i in members[c]) for c in drawn]
        expected.append(mean)
        expected_se.append(math.sqrt(kk / (kk - 1) * sum(e * e for e in resid)) / rows.size)
    np.testing.assert_allclose(reps, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ses, expected_se, rtol=1e-10, atol=0)
    assert r.n_clusters == kk and r.n == cluster.size

    for chunk in (3 * k, 5 * k + 1, 7):  # 3, 5 and 1 replicates per chunk
        monkeypatch.setattr(stats, "_CHUNK", chunk)
        again = stats._paired_draws(a, b, labels, B, seed)
        assert np.array_equal(again[2], dev) and np.array_equal(again[3], ses)


class HandRule:
    """The module's documented two-test rule, rebuilt from draw-ordered draws with plain counting
    and sorting (stats.py's docstring and stats.md 3.3): a p-value is the larger of the shift
    test's and the studentized test's, and an interval is the set of nulls that are not rejected
    by both, read at the order statistics where the counts cross. Near-ties count as hits, within
    1e-10 of the widest deviation and 1e-9 on the pivot scale; the bounds move out by as much."""

    TIE = 1e-9

    def __init__(self, est, se, dev, ses):
        assert np.all(ses > 0)  # no degenerate replicate in these designs
        self.est, self.se, self.B = est, se, len(dev)
        self.dev = np.asarray(dev, dtype=float)
        self.piv = self.dev / np.asarray(ses, dtype=float)
        self.tol = 1e-10 * max(abs(v) for v in self.dev)

    def _p(self, hits, factor=1):
        return min(1.0, factor * (1 + hits) / (self.B + 1))

    def p_two(self, null):
        reach, t = abs(self.est - null) - self.tol, (self.est - null) / self.se
        shift = self.B if reach <= 0 else int(np.sum(np.abs(self.dev) >= reach))
        student = min(int(np.sum(self.piv >= t - self.TIE)), int(np.sum(self.piv <= t + self.TIE)))
        return max(self._p(shift), self._p(student, 2))

    def p_greater(self, null):  # H0: theta <= null
        t = (self.est - null) / self.se
        shift = int(np.sum(self.dev >= self.est - null - self.tol))
        return max(self._p(shift), self._p(int(np.sum(self.piv >= t - self.TIE))))

    def p_less(self, null):  # H0: theta >= null
        t = (self.est - null) / self.se
        shift = int(np.sum(self.dev <= self.est - null + self.tol))
        return max(self._p(shift), self._p(int(np.sum(self.piv <= t + self.TIE))))

    def rank(self, tail, factor=1):
        return max(j for j in range(self.B + 1) if factor * j / (self.B + 1) <= tail)

    def lower(self, tail):
        j = self.rank(tail)
        dev, piv = sorted(self.dev, reverse=True), sorted(self.piv, reverse=True)
        return min(self.est - dev[j - 1] - self.tol, self.est - self.se * (piv[j - 1] + self.TIE))

    def upper(self, tail):
        j = self.rank(tail)
        dev, piv = sorted(self.dev), sorted(self.piv)
        return max(self.est - dev[j - 1] + self.tol, self.est - self.se * (piv[j - 1] - self.TIE))

    def two_sided(self, tail):
        j, j2 = self.rank(tail), self.rank(tail, 2)
        reach = sorted(np.abs(self.dev), reverse=True)[j - 1] + self.tol
        piv = sorted(self.piv)
        lo = min(self.est - reach, self.est - self.se * (piv[self.B - j2] + self.TIE))
        hi = max(self.est + reach, self.est - self.se * (piv[j2 - 1] - self.TIE))
        return lo, hi


def test_p_values_intervals_and_verdicts_recount_from_the_draws():
    # Skewed differences, so the shift and studentized halves of the rule disagree. Rewritten with
    # the fix for the gate/p-value defect below: each gate now reads the interval that is the dual
    # of its own p-value, and this test recounts both by hand from the same draws (seed 0, the
    # gates' default). It used to recount the percentile interval and the shift p-value.
    rng = np.random.default_rng(102)
    n, B = 300, 999
    d = rng.gamma(0.5, 0.02, n) - 0.0085
    a, b = 0.7 + d, np.full(n, 0.7)
    hand = HandRule(*stats._paired_draws(a, b, None, B, 0))

    sup = stats.superiority(a, b, None, B=B)
    assert sup.p_value == hand.p_two(0.0)
    lo, hi = hand.two_sided(0.05)
    assert (sup.ci_low, sup.ci_high) == pytest.approx((lo, hi), abs=1e-14)
    assert sup.passed == (sup.p_value <= 0.05 and hand.est > 0) == (lo > 0)
    pb = stats.cluster_paired_bootstrap(a, b, None, B=B)
    assert (pb.p_value, pb.ci_low, pb.ci_high) == (sup.p_value, sup.ci_low, sup.ci_high)

    for margin in (0.0005, 0.001, 0.002, 0.004):
        lo90, hi90 = hand.lower(0.05), hand.upper(0.05)
        ni = stats.noninferiority(a, b, margin, None, B=B)
        p_ni = hand.p_greater(-margin)
        assert ni.p_value == p_ni
        assert (ni.ci_low, ni.ci_high) == pytest.approx((lo90, hi90), abs=1e-14)
        assert ni.passed == (p_ni <= 0.05) == (lo90 > -margin)
        eq = stats.tost(a, b, margin, None, B=B)
        p_eq = max(p_ni, hand.p_less(margin))
        assert eq.p_value == p_eq
        assert eq.passed == (p_eq <= 0.05) == (-margin < lo90 and hi90 < margin)


def test_effective_sd_is_the_cr1_cluster_robust_sd():
    rng = np.random.default_rng(103)
    k = 90
    cluster = np.repeat(np.arange(k), rng.integers(1, 6, k))
    labels = [f"c{c}" for c in cluster]
    d = rng.normal(0, 0.05, k)[cluster] + rng.normal(0, 0.05, cluster.size)
    n = d.size
    mean = sum(d) / n
    resid: dict[str, float] = {}
    for label, value in zip(labels, d, strict=True):
        resid[label] = resid.get(label, 0.0) + (value - mean)
    var_of_mean = k / (k - 1) * sum(r * r for r in resid.values()) / n**2  # CR1 sandwich
    assert stats.effective_sd(d, labels) == pytest.approx(math.sqrt(n * var_of_mean), rel=1e-12)
    singletons = [str(i) for i in range(n)]
    assert stats.effective_sd(d, singletons) == pytest.approx(np.std(d, ddof=1), rel=1e-12)


def test_delta_method_equals_the_expanded_deng_formula():
    rng = np.random.default_rng(104)
    users = np.repeat(np.arange(60), 1 + rng.poisson(2, 60))
    clicks = rng.poisson(0.4, users.size).astype(float)
    searches = (1 + rng.poisson(1.0, users.size)).astype(float)
    est = stats.delta_method_ratio(clicks, searches, users)

    totals_x = [clicks[users == u].sum() for u in range(60)]
    totals_y = [searches[users == u].sum() for u in range(60)]
    k = len(totals_x)
    mx, my = sum(totals_x) / k, sum(totals_y) / k
    r = mx / my
    vx = sum((x - mx) ** 2 for x in totals_x) / (k - 1)
    vy = sum((y - my) ** 2 for y in totals_y) / (k - 1)
    cxy = sum((x - mx) * (y - my) for x, y in zip(totals_x, totals_y, strict=True)) / (k - 1)
    assert est.ratio == pytest.approx(clicks.sum() / searches.sum(), rel=1e-12)
    assert est.var == pytest.approx((vx - 2 * r * cxy + r * r * vy) / (k * my**2), rel=1e-10)
    assert est.n_clusters == k


def linear_quantile(x, p: float) -> float:
    """Sample quantile at p by linear interpolation between order statistics (Hyndman and Fan
    type 7, numpy's default), written out by hand."""
    s = np.sort(np.asarray(x, dtype=float))
    h = (s.size - 1) * p
    j = math.floor(h)
    return float(s[j] if j + 1 >= s.size else s[j] + (h - j) * (s[j + 1] - s[j]))


def test_moving_block_bootstrap_equals_a_literal_block_loop():
    # Rewritten with the fix for review 2's coverage defect: the CI is now Woodruff's, an interval
    # q +- z se_F for the CDF at the estimate, mapped back through the sample quantile function,
    # with se_F from the same literal block loop as before (the fraction of each block-resampled
    # series at or below the estimate). It used to pin the percentile interval of resampled
    # quantiles.
    rng = np.random.default_rng(105)
    x = rng.lognormal(3, 0.5, 503)
    n, block, B, q = x.size, 13, 157, 0.95  # 39 blocks per replicate: an odd draw count
    r = stats.moving_block_bootstrap_quantile(x, q, block, B=B, seed=4)
    estimate = linear_quantile(x, q)
    draw = np.random.default_rng(4)
    n_blocks = math.ceil(n / block)
    fractions = []
    for _ in range(B):
        starts = draw.integers(0, n - block + 1, size=n_blocks)
        series = np.concatenate([x[s : s + block] for s in starts])[:n]
        fractions.append(np.mean(series <= estimate))
    se_cdf = float(np.std(fractions, ddof=1))
    zz = z(0.975)
    expected = (linear_quantile(x, q - zz * se_cdf), linear_quantile(x, q + zz * se_cdf))
    assert r.estimate == pytest.approx(estimate, rel=1e-14) and r.block == block and r.n == n
    assert (r.ci_low, r.ci_high) == pytest.approx(expected, rel=1e-12)
    assert r.se == pytest.approx((expected[1] - expected[0]) / (2 * zz), rel=1e-9)
    assert r.n_eff == pytest.approx(q * (1 - q) / se_cdf**2, rel=1e-9)


def test_tost_is_two_noninferiority_tests_and_lower_is_better_mirrors_exactly():
    rng = np.random.default_rng(106)
    for shift in (0.0, 0.001, 0.002, 0.004):
        base = rng.uniform(0.6, 0.9, 250)
        a, b = base + rng.normal(shift, 0.02, 250), base
        margin = 0.003
        eq = stats.tost(a, b, margin, None, B=999)
        up = stats.noninferiority(a, b, margin, None, B=999)
        down = stats.noninferiority(b, a, margin, None, B=999)
        assert eq.passed == (up.passed and down.passed)
        assert eq.p_value == max(up.p_value, down.p_value)
        lower = stats.noninferiority(a, b, margin, None, higher_is_better=False, B=999)
        negated = stats.noninferiority(-a, -b, margin, None, B=999)
        assert (lower.passed, lower.p_value) == (negated.passed, negated.p_value)
        assert (lower.diff, lower.ci_low, lower.ci_high) == pytest.approx(
            (-negated.diff, -negated.ci_high, -negated.ci_low), abs=1e-15
        )


# ---------------------------------------------------------------------------------------------
# Holm, the MDD, the margins, the seed rule, the sample size
# ---------------------------------------------------------------------------------------------


def holm_by_definition(p):
    """Adjusted p_i as the smallest alpha at which Holm's step-down, run literally, rejects H_i."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    candidates = sorted({min(1.0, (m - j) * p[i]) for j, i in enumerate(order)} | {1.0})
    adjusted = [1.0] * m
    for i in range(m):
        for alpha in candidates:
            rejected = set()
            for j, idx in enumerate(order):
                if (m - j) * p[idx] > alpha:  # p > alpha / (m - j), without dividing back
                    break
                rejected.add(idx)
            if i in rejected:
                adjusted[i] = alpha
                break
    return adjusted


def test_holm_is_the_smallest_alpha_at_which_the_step_down_rejects():
    rng = np.random.default_rng(107)
    for _ in range(400):
        m = int(rng.integers(1, 11))
        p = list(rng.uniform(0, 0.2, m) ** rng.uniform(0.5, 3))
        if m > 2 and rng.random() < 0.4:
            p[1] = p[0]  # exact ties
        if rng.random() < 0.2:
            p[-1] = float(rng.choice([0.0, 1.0]))
        assert list(stats.holm(p)) == pytest.approx(holm_by_definition(p), rel=1e-12, abs=0)


def test_holm_is_monotone_permutation_equivariant_and_between_raw_and_bonferroni():
    rng = np.random.default_rng(108)
    for _ in range(300):
        m = int(rng.integers(1, 12))
        p = rng.uniform(0, 0.3, m) ** 2
        adjusted = stats.holm(p)
        for i in range(m):
            for j in range(m):
                if p[i] < p[j]:
                    assert adjusted[i] <= adjusted[j]
        perm = rng.permutation(m)
        assert np.array_equal(stats.holm(p[perm]), adjusted[perm])
        assert np.all(p <= adjusted) and np.all(adjusted <= np.minimum(1.0, m * p))


def test_mdd_and_margins_from_independent_normal_quantiles():
    sd, n = 0.05, 8956
    se = sd / math.sqrt(n)
    for m in (1, 2, 3, 5, 8, 12):
        for alpha in (0.01, 0.05, 0.10):
            for power in (0.8, 0.9):
                z2, z1 = z(1 - alpha / (2 * m)), z(1 - alpha / m)
                assert stats.mdd_multiplier(m, alpha, power) == pytest.approx(
                    z2 + z(power), abs=1e-10
                )
                delta = stats.mdd(sd, n, m, alpha, power)
                ni = stats.smallest_ni_margin(sd, n, m, alpha, power)
                eq = stats.smallest_tost_margin(sd, n, m, alpha, power)
                # Two-sided test at alpha/m at the MDD: the near tail gives the power exactly, and
                # the dropped far tail adds at most 2e-5 (m = 1, alpha = 0.10). One-sided NI at
                # alpha/m; TOST's two tests.
                assert phi(delta / se - z2) == pytest.approx(power, abs=1e-10)
                assert 0 <= phi(-delta / se - z2) < 2e-5
                assert phi(ni / se - z1) == pytest.approx(power, abs=1e-10)
                assert 2 * phi(eq / se - z1) - 1 == pytest.approx(power, abs=1e-10)
    assert [round(stats.mdd_multiplier(m), 2) for m in (1, 3, 8)] == [2.80, 3.24, 3.58]
    assert stats.simultaneous_ci_level(8) == pytest.approx(0.99375)


def test_an_opposite_sign_seed_caps_t_at_k_minus_one():
    # stats.md 3.8: with one seed on the other side of 0, |t| <= k - 1. Cauchy-Schwarz on the
    # other k - 1 deviations gives s^2 >= k (mean - v)^2 / (k - 1)^2 >= k mean^2 / (k - 1)^2.
    rng = np.random.default_rng(109)
    for _ in range(3000):
        k = int(rng.integers(3, 10))
        values = np.abs(rng.normal(1, 1, k))
        values[0] = -abs(rng.normal(0, 0.3))
        s = stats.seed_summary(values)
        assert not s.sign_consistent and not (k == 3 and s.claim)
        if s.mean > 0:
            assert s.mean / s.se <= k - 1 + 1e-9
    tight = stats.seed_summary([0.0, 0.01, 0.01])  # the bound is attained, and fails the rule
    assert tight.mean / tight.se == pytest.approx(2.0) and not tight.claim


@pytest.mark.parametrize(
    ("p", "rel", "deff"),
    [(0.05, 0.02, 1.0), (0.05, 0.05, 1.0), (0.10, -0.03, 1.0), (0.05, 0.02, 2.9)],
)
def test_sample_size_is_the_smallest_n_with_the_requested_power(p, rel, deff):
    n = stats.sample_size_two_proportions(p, rel, deff=deff)
    p2 = p * (1 + rel)
    sd = math.sqrt(p * (1 - p) + p2 * (1 - p2))

    def power(units):
        return phi(abs(p2 - p) * math.sqrt(units / deff) / sd - z(0.975))

    assert power(n) >= 0.8 > power(n - 1)


# ---------------------------------------------------------------------------------------------
# Defects: the gates read one interval, Holm reads the p-values of another
# ---------------------------------------------------------------------------------------------


def test_superiority_gate_agrees_with_the_p_value_holm_reads():
    # stats.md 3.3: "p <= alpha" and "the CI excludes 0" agree "except within Monte Carlo error of
    # the boundary". Irrelevant@4 on the 8,956 test queries, where L7 clears the Irrelevant from 4
    # queries' top 4 and adds none. The resampled count of those queries is F* ~ Bin(n, 4/n).
    # Percentile 95% CI: P(F* = 0) = 0.018 < 0.025, so the interval stops at one query's cut.
    # Shifted two-sided p: P(F* = 0) + P(F* >= 8) = 0.069, 12 Monte Carlo SEs above 0.05.
    n = 8956
    l7, l1 = zero_one_systems(n, a_only=0, b_only=4)
    sup = stats.superiority(l7, l1, None, higher_is_better=False)
    shifted = binom_pmf(n, 0, 4 / n) + 1 - binom_cdf(n, 7, 4 / n)
    adjusted = stats.holm([sup.p_value])[0]  # a family of one
    assert sup.passed == (adjusted <= 0.05), (
        f"superiority passed={sup.passed} with CI ({sup.ci_low * n:.2f}/n, {sup.ci_high * n:.2f}/n)"
        f", but its p-value is {sup.p_value:.4f} (exact {shifted:.4f}): the gate and Holm disagree"
    )


def test_noninferiority_and_tost_gates_agree_with_their_p_values():
    # The opposite direction: the gate fails while the p-value passes. b wins on 5 queries of 8,956
    # and a on none, so V* ~ Bin(n, 5/n), and the margin is 8.5 queries' worth. The 90% percentile
    # lower bound is the 95th percentile of V*, 9 queries, beyond the margin (P(V* >= 9) = 0.068).
    # The shifted one-sided p is P(V* <= 2 * 5 - 8.5) = P(V* <= 1) = 0.040.
    n = 8956
    a, b = zero_one_systems(n, a_only=0, b_only=5)
    margin = 8.5 / n
    ni = stats.noninferiority(a, b, margin, None)
    eq = stats.tost(a, b, margin, None)
    shifted = binom_cdf(n, 1, 5 / n)
    assert (ni.passed, eq.passed) == (ni.p_value <= 0.05, eq.p_value <= 0.05), (
        f"NI passed={ni.passed} and TOST passed={eq.passed} (90% CI lower bound "
        f"{ni.ci_low * n:.1f}/n against a margin of 8.5/n), but their p-values are "
        f"{ni.p_value:.4f} and {eq.p_value:.4f} (exact {shifted:.4f})"
    )


def test_a_bonferroni_interval_that_excludes_zero_implies_a_holm_rejection():
    # simultaneous_ci_level's docstring and stats.md 3.6 / Q6: "If one excludes 0, Holm rejects
    # that hypothesis too". a wins on 7 of 8,956 queries and loses on none; the other seven
    # family-1 rows are nulls with p = 0.5. P(F* = 0) = 0.0009 < 0.003125, so the 99.375%
    # percentile interval starts at one query, while the shifted p is P(F* = 0) + P(F* >= 14).
    n, m = 8956, 8
    a, b = zero_one_systems(n, a_only=7, b_only=0)
    r = stats.cluster_paired_bootstrap(a, b, None)
    lo, hi = r.ci(stats.simultaneous_ci_level(m))
    shifted = binom_pmf(n, 0, 7 / n) + 1 - binom_cdf(n, 13, 7 / n)
    adjusted = stats.holm([r.p_value] + [0.5] * (m - 1))[0]
    assert lo <= 0 or adjusted <= 0.05, (
        f"the 99.375% CI ({lo * n:.2f}/n, {hi * n:.2f}/n) excludes 0, yet p = {r.p_value:.4f} "
        f"(exact {shifted:.4f}) > alpha/m = 0.00625 and Holm's adjusted p is {adjusted:.3f}"
    )


def test_slice_gates_hold_their_size_when_per_query_differences_are_skewed():
    # stats.md 3.2 trusts the percentile interval above about 100 queries. On a 400-query slice,
    # 4.875% of queries lose 0.3 and the rest gain 0.015375, so the true mean is exactly 0 and the
    # skewness is -4.2: rare large losses, the failure NI exists to catch. Each sample is fixed by
    # its failure count F ~ Bin(400, 0.04875), so summing the gates' verdicts over F gives their
    # exact null rejection rates. For reference, at B = infinity the percentile rule rejects
    # when P(F* >= 20) < tail for F* ~ Bin(400, F/400) (a replicate is negative exactly when F*
    # reaches 20). An exact studentized bootstrap holds 1.24% and 4.48% on the same slice.
    n, c = 400, 19.5
    p0 = c / n
    loss = 0.3
    gain = loss * p0 / (1 - p0)
    delta, B = 0.01, 9999
    size_sup = size_ni = size_sup_p = size_ni_p = ideal_sup = ideal_ni = 0.0
    for f in range(n + 1):
        weight = binom_pmf(n, f, p0)
        if weight < 1e-7:
            continue
        d = np.full(n, gain)
        d[:f] = -loss
        sup = stats.superiority(d, np.zeros(n), None, B=B)
        ni = stats.noninferiority(d - delta, np.zeros(n), delta, None, B=B)  # truth on H0's edge
        size_sup += weight * sup.passed
        size_ni += weight * ni.passed
        size_sup_p += weight * (sup.p_value <= 0.05 and sup.diff > 0)
        size_ni_p += weight * (ni.p_value <= 0.05)
        tail = 1 - binom_cdf(n, 19, f / n)
        ideal_sup += weight * (tail < 0.025)
        ideal_ni += weight * (tail < 0.05)
    assert size_sup <= 0.03 and size_ni <= 0.06, (
        f"exact null rejection rates on a skewed 400-query slice: superiority gate {size_sup:.4f} "
        f"(nominal 0.025; percentile rule at B = inf {ideal_sup:.4f}; its p-value {size_sup_p:.4f})"
        f", NI gate {size_ni:.4f} (nominal 0.05; B = inf {ideal_ni:.4f}; p-value {size_ni_p:.4f})"
    )


# ---------------------------------------------------------------------------------------------
# Defects: plan rules and sealing
# ---------------------------------------------------------------------------------------------


def test_seed_claim_rule_requires_three_seeds():
    # Plan 2.6: ">= 3 seeds per arm for every procedure-level claim". With two seeds, |t| > 2 on
    # 1 degree of freedom fires on pure noise 1 - 2 atan(2) / pi = 29.5% of the time.
    try:
        s = stats.seed_summary([0.010, 0.011])
    except ValueError:
        return
    assert not s.claim, f"claim={s.claim} from k={s.k} seeds (t = {s.mean / s.se:.1f})"


def test_bootstrap_replicates_do_not_reveal_per_query_test_outputs():
    # architecture.md: a family read prints only aggregates, and per-query outputs stay sealed
    # until family 2. A PairedBootstrap carries its replicates. Given seed 0 (the documented
    # default) and the normalized queries (public with the test candidates), B >= K replicates
    # are an invertible linear image of the per-cluster sums: R_b * sum_c W_bc n_c = sum_c W_bc S_c.
    rng = np.random.default_rng(110)
    k = 150
    cluster = np.repeat(np.arange(k), rng.integers(1, 4, k))
    labels = np.array([f"query {c:04d}" for c in rng.permutation(k)])[cluster]
    l7 = (rng.random(cluster.size) < 0.15).astype(float)  # sealed per-query Irrelevant@4
    l1 = (rng.random(cluster.size) < 0.25).astype(float)
    B = 400  # family reads use B = 10,000 against about 8,800 clusters
    r = stats.cluster_paired_bootstrap(l7, l1, labels, B=B)
    replicates = getattr(r, "replicates", None)
    if replicates is None:
        return
    codes, kk = sorted_label_codes(labels)
    sizes = np.bincount(codes, minlength=kk).astype(float)
    counts = np.array(
        [
            np.bincount(row, minlength=kk)
            for row in np.random.default_rng(0).integers(0, kk, (B, kk))
        ],
        dtype=float,
    )
    sums, *_ = np.linalg.lstsq(counts, np.asarray(replicates) * (counts @ sizes), rcond=None)
    truth = np.bincount(codes, weights=l7 - l1, minlength=kk)
    error = float(np.max(np.abs(sums - truth)))
    assert error > 0.25, (
        f"all {kk} clusters' sealed Irrelevant@4 differences recovered to {error:.1e} from the "
        f"{B} replicates of one PairedBootstrap"
    )


# ---------------------------------------------------------------------------------------------
# Defects: inputs accepted without an error
# ---------------------------------------------------------------------------------------------


def test_nan_cluster_labels_are_refused_not_pooled():
    rng = np.random.default_rng(111)
    n = 80
    a, b = rng.normal(size=n), rng.normal(size=n)
    labels = np.arange(n, dtype=float)
    labels[:30] = np.nan  # 30 queries whose normalized string went missing
    try:
        r = stats.cluster_paired_bootstrap(a, b, labels, B=50)
    except ValueError:
        return
    pytest.fail(f"30 unlabelled queries were pooled into one cluster: K = {r.n_clusters} for {n}")


def test_a_ci_level_finer_than_b_resolves_is_refused():
    # (B + 1) * (1 - 0.99375) / 2 = 0.31 < 1 at B = 99, so no order statistic lies that far out
    # and the "99.375%" interval comes back as [min, max] of the replicates.
    d = np.random.default_rng(112).normal(size=400)
    r = stats.cluster_paired_bootstrap(d, np.zeros(d.size), None, B=99)
    with pytest.raises(ValueError):
        r.ci(stats.simultaneous_ci_level(8))


@pytest.mark.parametrize("rho", [1.5, -0.5])
def test_design_effect_refuses_an_impossible_icc(rho):
    # With clusters of 4 an ICC lies in [-1/3, 1]; design_effect(4, -0.5) is -0.5, a negative
    # variance inflation.
    with pytest.raises(ValueError):
        stats.design_effect(4, rho)


def test_shrinkage_refuses_misaligned_inputs():
    # Three systems' dev numbers against one test number broadcast instead of raising.
    with pytest.raises(ValueError):
        stats.shrinkage([0.04, 0.02, 0.01], [0.03])


def test_a_fractional_block_length_is_refused():
    x = np.random.default_rng(113).lognormal(3, 0.4, 300)
    with pytest.raises(ValueError):
        stats.moving_block_bootstrap_quantile(x, 0.95, block=12.5, B=20)  # silently 12


@pytest.mark.parametrize(
    "call",
    [
        lambda: stats.smallest_ni_margin(0.05, 8956, alpha=0.6),
        lambda: stats.smallest_tost_margin(0.05, 8956, alpha=0.6),
        lambda: stats.mdd(float("nan"), 8956),
    ],
    ids=["ni-margin-alpha-0.6", "tost-margin-alpha-0.6", "mdd-nan-sd"],
)
def test_power_helpers_refuse_inputs_the_gates_refuse(call):
    # noninferiority and tost refuse alpha >= 0.5. The margin helpers return a number for it, and
    # mdd turns a NaN SD into a NaN MDD that would land in the power table.
    with pytest.raises(ValueError):
        call()
