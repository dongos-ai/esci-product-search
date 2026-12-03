"""Adversarial review 2 of stats.py: calibration by simulation, plus brute force and edge cases.

Agent-written (2026-10-28). Every simulation is seeded, so each verdict below is a property of the
code at that seed, and every limit is the nominal rate plus three Monte Carlo standard errors.

The passing tests show the machinery computes what it says (replicates rebuilt one at a time,
chunking with odd shapes, p-values and verdicts recounted by hand, production-size runtime) and
that it is calibrated where the study guide says it is: iid and clustered nulls, NI and TOST size
at the margin, the planning margins' 80% power, the seed rule's null rate.

The failing tests are the defects this review found:
- The gates read the percentile interval, but the p-values are the duals of other intervals. On
  per-query differences shaped like a real close pair (two L4 seeds on dev: 16% exact ties,
  excess kurtosis 31.5), a 100-query slice's 95% CI excludes 0 in about 7% of null datasets
  while the module's own p-value rejects in about 4.5%. On a 200-query slice the 99.375%
  simultaneous CI clears 0 while Holm's adjusted p is 0.122, and `passed` is True with p = 0.063.
- The study guide calls the two-sided p-value the dual of the basic interval; it is the dual of
  the symmetric interval.
- The moving block bootstrap's 95% CI for latency quantiles misses low far more often than 2.5%
  at the plan's 1,000 requests per level: about 6% for p99 on independent requests, 9-11% for
  p95 on AR(1) latencies, and a longer block (the docstring's remedy) does not fix it.
- Two seeds can make a claim, though the plan requires at least three.
- A block length of n (a zero-width "95%" CI) and fractional blocks are accepted, NaN cluster
  labels are pooled into one cluster, and a CI level finer than B resolves comes back as the
  extreme replicates.

Changed with the fix (2026-10-28, stats owner). The defect tests pass unchanged, except the one
that asserted the study guide's false basic-interval claim, which now asserts the corrected claim
(the reported interval is the dual of the p-value). Tests that read draw-ordered replicates use
stats._paired_draws (results no longer carry them), the recounts follow the new two-test rule
(hand_rule), and the clustered-null check separates validity from calibration, since the new
p-value is conservative by construction (the test's comment has the numbers).
"""

from __future__ import annotations

import math
import time
import tracemalloc
from statistics import NormalDist

import numpy as np
import pytest

from esci_search import stats

Z = NormalDist()


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def limit(rate, reps):
    """The nominal rate plus three Monte Carlo standard errors."""
    return rate + 3 * math.sqrt(rate * (1 - rate) / reps)


def reference_replicates(d, codes, k, B, seed):
    """One replicate at a time from the same generator: draw k cluster ids, count them
    (multinomial weights W), and return sum_c W_c S_c / sum_c W_c n_c and the replicate's own
    cluster-robust SE, sqrt(k / (k - 1) * sum_c W_c (S_c - n_c rep)^2) / sum_c W_c n_c."""
    sums = np.bincount(codes, weights=d, minlength=k)
    sizes = np.bincount(codes, minlength=k)
    rng = np.random.default_rng(seed)
    out, ses = np.empty(B), np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, k, size=k), minlength=k)
        out[i] = (w @ sums) / (w @ sizes)
        ses[i] = math.sqrt(k / (k - 1) * (w @ (sums - sizes * out[i]) ** 2)) / (w @ sizes)
    return out, ses


def hand_rule(est, se, dev, ses):
    """The module's two-test rule recounted from draw-ordered draws (stats.md 3.3): returns the
    two-sided p-value at 0, the one-sided p-values at a null, and the bounds at a tail. Near-ties
    count as hits (within tol of the widest deviation's 1e-10, or 1e-9 on the pivot scale), and
    the bounds move out by as much."""
    B, dev = len(dev), np.asarray(dev)
    piv = dev / np.asarray(ses)
    tol, tie = 1e-10 * np.max(np.abs(dev)), 1e-9

    def p(hits, factor=1):
        return min(1.0, factor * (1 + hits) / (B + 1))

    def rank(tail, factor=1):
        return max(j for j in range(B + 1) if factor * j / (B + 1) <= tail)

    def p_two():
        shift = int(np.sum(np.abs(dev) >= abs(est) - tol))
        t = est / se
        student = min(int(np.sum(piv >= t - tie)), int(np.sum(piv <= t + tie)))
        return max(p(shift), p(student, 2))

    def p_up(null):  # H0: theta <= null
        t = (est - null) / se
        return max(p(int(np.sum(dev >= est - null - tol))), p(int(np.sum(piv >= t - tie))))

    def p_down(null):  # H0: theta >= null
        t = (est - null) / se
        return max(p(int(np.sum(dev <= est - null + tol))), p(int(np.sum(piv <= t + tie))))

    def bounds(tail):  # one-sided (1 - tail) lower and upper bounds
        j, d_sorted, p_sorted = rank(tail), np.sort(dev), np.sort(piv)
        lower = min(est - d_sorted[B - j] - tol, est - se * (p_sorted[B - j] + tie))
        upper = max(est - d_sorted[j - 1] + tol, est - se * (p_sorted[j - 1] - tie))
        return lower, upper

    def two_sided(tail):
        j, j2 = rank(tail), rank(tail, 2)
        reach = np.sort(np.abs(dev))[B - j] + tol
        p_sorted = np.sort(piv)
        lo = min(est - reach, est - se * (p_sorted[B - j2] + tie))
        hi = max(est + reach, est - se * (p_sorted[j2 - 1] - tie))
        return lo, hi

    return p_two, p_up, p_down, bounds, two_sided


def random_design(rng, max_k=300):
    """Random clusters of 1 to 5 queries in shuffled rows, and paired metrics with a cluster
    effect of random strength."""
    k = int(rng.integers(2, max_k))
    codes = np.repeat(rng.permutation(k), rng.integers(1, 6, k))
    codes = codes[rng.permutation(codes.size)]
    effect = rng.normal(0, rng.uniform(0, 1), k)
    a = rng.uniform(0.5, 1.0, codes.size)
    b = a - 0.01 * rng.normal() - 0.05 * effect[codes] - rng.normal(0, 0.05, codes.size)
    return a, b, codes, k


def clustered_null(rng, k, rho, max_size):
    """k clusters of 1..max_size queries; differences with mean 0, variance 1 and ICC rho."""
    codes = np.repeat(np.arange(k), rng.integers(1, max_size + 1, k))
    shared = rng.normal(0, 1, k)[codes]
    own = rng.normal(0, 1, codes.size)
    return math.sqrt(rho) * shared + math.sqrt(1 - rho) * own, codes


def close_pair(rng, n):
    """Per-query nDCG differences between two near-identical rankers. Shaped like L4-readme-s2
    minus L4-readme-s3 on the 4,068 dev queries (agent-measured 2026-10-28: SD 0.043, 16% exact
    ties, excess kurtosis 31.5): 16% ties, 79% small moves N(0, 0.02^2), 5% large moves
    N(0, 0.15^2), for SD 0.038 and excess kurtosis 34. Symmetric, so the two systems are
    exchangeable and the null holds exactly."""
    u = rng.random(n)
    small, large = rng.normal(0, 0.02, n), rng.normal(0, 0.15, n)
    return np.where(u < 0.16, 0.0, np.where(u < 0.95, small, large))


def ar1_latencies(rng, series, n, phi):
    """Log-normal latencies whose log is a stationary AR(1) with unit variance, so the true
    q-quantile is exp(3 + 0.4 z_q)."""
    shocks = rng.normal(0, math.sqrt(1 - phi**2), (series, n))
    y = np.empty((series, n))
    y[:, 0] = rng.normal(0, 1, series)
    for t in range(1, n):
        y[:, t] = phi * y[:, t - 1] + shocks[:, t]
    return np.exp(3 + 0.4 * y)


def ks_to_uniform(p):
    p = np.sort(p)
    i = np.arange(1, p.size + 1)
    return max(np.max(i / p.size - p), np.max(p - (i - 1) / p.size))


def heavy_tailed_slice():
    """A 200-query close-pair slice whose sample happens to be right-skewed (seed 48 of
    close_pair: sample skewness 7.2), centred so its mean difference is 0. Skew like this is not
    rare: 200-query resamples of the real dev L4 seed-pair differences exceed |skewness| 3 in
    11-21% of draws and 5 in 0.6-4.4%."""
    d = close_pair(np.random.default_rng(48), 200)
    return d - d.mean()


# ---------------------------------------------------------------------------------------------
# The machinery computes what it says
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_replicates_equal_a_one_replicate_at_a_time_multinomial_reference(seed):
    # Results no longer carry draw-ordered replicates (the leak fix), so the draws come from the
    # module's private test hook; the replicate SEs the studentized test divides by are checked too.
    rng = np.random.default_rng(100 + seed)
    a, b, codes, k = random_design(rng)
    labels = np.array([f"q{c}" for c in codes])  # strings sort differently from the integers
    r = stats.cluster_paired_bootstrap(a, b, labels, B=211, seed=seed)
    est, _, dev, ses = stats._paired_draws(a, b, labels, 211, seed)
    _, sorted_codes = np.unique(labels, return_inverse=True)
    ref, ref_se = reference_replicates(a - b, sorted_codes.ravel(), k, 211, seed)
    np.testing.assert_allclose(est + dev, ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ses, ref_se, rtol=1e-9, atol=1e-15)
    assert (r.n, r.n_clusters) == (codes.size, k)


def test_chunking_never_changes_the_draws_even_when_a_chunk_has_an_odd_number_of_draws(
    monkeypatch,
):
    # The builder's test used k = 400, so every chunk drew an even number of integers. Odd
    # counts are where a generator that buffers half of a 64-bit word could drift; PCG64 keeps
    # the half in its state, so the stream must not move.
    rng = np.random.default_rng(31)
    for k in (401, 777):
        codes = rng.permutation(np.repeat(np.arange(k), rng.integers(1, 3, k)))
        d = rng.normal(size=codes.size)
        first = stats._paired_draws(d, np.zeros_like(d), codes, 1001, 5)
        with monkeypatch.context() as patch:
            patch.setattr(stats, "_CHUNK", 3 * k)  # 3 replicates, 3k draws per chunk
            again = stats._paired_draws(d, np.zeros_like(d), codes, 1001, 5)
        assert np.array_equal(first[2], again[2]) and np.array_equal(first[3], again[3])
    x = rng.lognormal(3, 0.4, 1001)  # block 10, 101 blocks: 303 starts per 3-replicate chunk
    first = stats.moving_block_bootstrap_quantile(x, 0.95, B=1001)
    with monkeypatch.context() as patch:
        patch.setattr(stats, "_CHUNK", 3 * 1010)
        again = stats.moving_block_bootstrap_quantile(x, 0.95, B=1001)
    assert (again.ci_low, again.ci_high, again.se) == (first.ci_low, first.ci_high, first.se)


def test_p_values_cis_and_verdicts_recounted_by_hand():
    # Rewritten with the fix for the gate/p-value defect: the gates now read the dual of their own
    # p-value under the two-test rule, so the recount follows that rule (hand_rule) instead of
    # the percentile interval and the shift p-value it used to recount.
    rng = np.random.default_rng(21)
    for trial in range(20):
        a, b, codes, _ = random_design(rng)
        margin = float(rng.uniform(0.001, 0.05))
        kw = {"B": 399, "seed": trial}
        est, se, dev, ses = stats._paired_draws(a, b, codes, 399, trial)
        p_two, p_up, p_down, bounds, two_sided = hand_rule(est, se, dev, ses)
        pb = stats.cluster_paired_bootstrap(a, b, codes, **kw)
        assert pb.p_value == p_two()
        sup = stats.superiority(a, b, codes, **kw)
        lo95, hi95 = two_sided(0.05)
        assert (sup.ci_low, sup.ci_high) == pytest.approx((lo95, hi95), abs=1e-14)
        assert sup.passed == (lo95 > 0) == (p_two() <= 0.05 and est > 0)
        lo90, hi90 = bounds(0.05)
        ni = stats.noninferiority(a, b, margin, codes, **kw)
        assert ni.p_value == p_up(-margin) and ni.passed == (lo90 > -margin)
        assert (ni.ci_low, ni.ci_high) == pytest.approx((lo90, hi90), abs=1e-14)
        eq = stats.tost(a, b, margin, codes, **kw)
        assert eq.p_value == max(p_up(-margin), p_down(margin))
        assert eq.passed == (-margin < lo90 and hi90 < margin)


def test_two_sided_p_value_is_the_dual_of_the_symmetric_interval():
    # Rewritten with the fix. The shift half of the two-sided p-value is still the dual of the
    # symmetric interval estimate +- the (m + 1)-th largest |replicate - estimate|,
    # m = floor(alpha (B + 1) - 1), as this test first showed; the reported p-value is now the
    # larger of that and the studentized one, and the reported CI is the dual of it, at the
    # gate's level and at any other.
    rng = np.random.default_rng(22)
    B = 999
    m = math.floor(0.05 * (B + 1) - 1)
    for trial in range(40):
        a, b, codes, _ = random_design(rng)
        pb = stats.cluster_paired_bootstrap(a, b, codes, B=B, seed=trial)
        _, _, dev, _ = stats._paired_draws(a, b, codes, B, trial)
        deviation = np.sort(np.abs(dev))[::-1]
        p_shift = (1 + np.sum(np.abs(dev) >= abs(pb.diff))) / (B + 1)
        assert (p_shift <= 0.05) == (abs(pb.diff) > deviation[m])
        assert pb.p_value >= p_shift
        assert (pb.p_value <= 0.05) == (pb.ci_low > 0 or pb.ci_high < 0)
        for level in (0.90, 0.99):
            lo, hi = pb.ci(level)
            assert (pb.p_value <= 1 - level) == (lo > 0 or hi < 0)


def test_production_shape_runtime_and_memory():
    # A family read: 8,956 queries in 8,800 normalized-query clusters, string labels, B = 10,000.
    # Measured on DONG with other agents' jobs running: 0.44-0.60 s wall on a lightly loaded CPU,
    # 0.9-1.2 s CPU (1-2 s wall) at 100% load; 16 MiB peak; a family of 8 decisions 4.6 s;
    # B = 100,000 5.7 s (the study guide estimates 4.5 s, untimed). CPU time, not wall time, so
    # the bound survives a busy machine; rng.multinomial weights would take 3.1 s of CPU.
    rng = np.random.default_rng(0)
    k, n = 8800, 8956
    codes = np.repeat(rng.permutation(k), np.r_[np.full(n - k, 2), np.ones(2 * k - n, int)])
    labels = np.array([f"query {c:05d}" for c in codes])
    a = rng.uniform(0.6, 0.95, n)
    b = a - rng.normal(0.002, 0.05, n)
    times = []
    for _ in range(2):
        start = time.process_time()
        r = stats.cluster_paired_bootstrap(a, b, labels)
        times.append(time.process_time() - start)
    tracemalloc.start()
    stats.cluster_paired_bootstrap(a, b, labels)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert (r.n, r.n_clusters) == (8956, 8800)
    assert r._draws.B == 10_000  # results keep sorted draws only (the leak fix)
    assert min(times) < 5.0
    assert peak < 64 * 2**20


# ---------------------------------------------------------------------------------------------
# Calibration where the module holds
# ---------------------------------------------------------------------------------------------


def test_iid_null_two_sided_coverage_both_one_sided_errors_and_uniform_p_values():
    # Normal differences, 300 queries. The gates are one-sided, so each tail is checked on its
    # own, not only the two-sided coverage the builder's tests measure.
    rng = np.random.default_rng(41)
    reps, n = 1500, 300
    covered = above = below = 0
    pvals = []
    for _ in range(reps):
        d = rng.normal(0, 1, n)
        r = stats.cluster_paired_bootstrap(
            d, np.zeros(n), None, B=999, seed=int(rng.integers(1 << 30))
        )
        covered += r.ci_low <= 0 <= r.ci_high
        above += r.ci_low > 0
        below += r.ci_high < 0
        pvals.append(r.p_value)
    pvals = np.array(pvals)
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(covered / reps - 0.95) <= 3 * se
    assert above / reps <= limit(0.025, reps) and below / reps <= limit(0.025, reps)
    assert abs(np.mean(pvals <= 0.05) - 0.05) <= 3 * se
    assert ks_to_uniform(pvals) < 1.36 / math.sqrt(reps)  # the real 5% critical value


def test_clustered_null_at_a_few_hundred_clusters():
    # 300 clusters of 1-4 queries, ICC 0.5. Over 3,000 datasets at 400 clusters this design
    # measured 94.3% coverage and P(p <= 0.05) = 5.8%; with geometric sizes (mean 5) at 100
    # clusters 93.8% and 6.1%, at 50 clusters 92.8% and 7.9%, at 20 clusters 91.1% and 9.7%.
    #
    # Changed with the fix. The p-value is now the larger of two p-values (shift and studentized),
    # an intersection-union rule that is conservative by construction, so the two-sided KS
    # distance to the uniform, which also counts conservative deviations, is the wrong criterion:
    # this check now separates validity (no liberal deviation) from calibration (track an exact
    # reference on the same datasets, which cancels the stream's own luck). Measured on this
    # stream: the rule's liberal deviation is 0.0097 against a 5% critical value of 0.0393; its
    # conservative one is 0.0393 (it failed the old check by 0.00007, a twelfth of one dataset),
    # but the normal-theory z-test with the same cluster-robust SE already deviates 0.0331 the
    # same way here, and the rule's p-value distribution stays within 0.021 of the z-test's.
    rng = np.random.default_rng(42)
    reps = 1200
    covered = 0
    pvals, zvals = [], []
    for _ in range(reps):
        d, codes = clustered_null(rng, 300, 0.5, 4)
        r = stats.cluster_paired_bootstrap(
            d, np.zeros_like(d), codes, B=999, seed=int(rng.integers(1 << 30))
        )
        covered += r.ci_low <= 0 <= r.ci_high
        pvals.append(r.p_value)
        zvals.append(2 * (1 - Z.cdf(abs(r.diff) / (r.sd_d / math.sqrt(r.n)))))
    pvals, zvals = np.sort(pvals), np.sort(zvals)
    se = math.sqrt(0.05 * 0.95 / reps)
    assert abs(covered / reps - 0.95) <= 3 * se
    assert np.mean(pvals <= 0.05) <= limit(0.05, reps)
    liberal = np.max(np.arange(1, reps + 1) / reps - pvals)  # how far P(p <= u) exceeds u
    assert liberal < 1.36 / math.sqrt(reps)
    grid = np.concatenate([pvals, zvals])
    gap = np.max(
        np.abs(np.searchsorted(pvals, grid, "right") - np.searchsorted(zvals, grid, "right"))
    )
    assert gap / reps < 0.03, f"the p-values' distribution is {gap / reps:.4f} from the z-test's"


def test_noninferiority_and_tost_track_an_exact_test_at_the_margin():
    # iid N(0, 1) differences on 200 queries: the variance is known, so the z-test is exact. The
    # true difference sits on a null boundary (NI at -margin, TOST at +margin), so every pass is
    # a false claim. Each gate is compared with the exact test on the same datasets, which
    # cancels the data's own luck: this stream's exact test itself rejects 7.1% at the TOST
    # boundary (the gate 7.2%) and 4.7% at the NI one (the gate 5.1%). Over 8,000 other datasets
    # NI's size measured 5.25% in each tail.
    rng = np.random.default_rng(51)
    reps, n = 1500, 200
    margin = 3 / math.sqrt(n)
    z_crit = Z.inv_cdf(0.95)
    gate = {"NI": 0, "TOST": 0}
    exact = {"NI": 0, "TOST": 0}
    for _ in range(reps):
        d = rng.normal(0, 1, n)
        zero = np.zeros(n)
        kw = {"B": 999, "seed": int(rng.integers(1 << 30))}
        gate["NI"] += stats.noninferiority(d - margin, zero, margin, None, **kw).passed
        gate["TOST"] += stats.tost(d + margin, zero, margin, None, **kw).passed
        z = d.mean() * math.sqrt(n)
        exact["NI"] += z > z_crit
        exact["TOST"] += z < -z_crit  # TOST's other bound sits 6 SEs away and never binds
    rates = {name: (gate[name] / reps, exact[name] / reps) for name in gate}
    assert all(g <= e + 0.01 for g, e in rates.values()), rates  # (gate, exact) per test


def test_noninferiority_and_tost_hold_their_size_on_clustered_data():
    # 150 clusters of 1-3 queries at ICC 0.5, true difference on the boundary: the lower-is-better
    # NI orientation at +margin and TOST at -margin.
    rng = np.random.default_rng(52)
    reps, k, rho = 1000, 150, 0.5
    # Sizes 1..3: E[m] = 2, E[m^2] = 14/3, so Var(S_c) = 2 (1 - rho) + 14/3 rho on average and
    # Var(mean) = Var(S_c) / (4 k).
    margin = 3 * math.sqrt((2 * (1 - rho) + 14 / 3 * rho) / (4 * k))
    ni_passes = tost_passes = 0
    for _ in range(reps):
        d, codes = clustered_null(rng, k, rho, 3)
        zero = np.zeros_like(d)
        kw = {"B": 999, "seed": int(rng.integers(1 << 30))}
        ni_passes += stats.noninferiority(
            d + margin, zero, margin, codes, higher_is_better=False, **kw
        ).passed
        tost_passes += stats.tost(d - margin, zero, margin, codes, **kw).passed
    rates = {"NI lower-is-better": ni_passes / reps, "TOST": tost_passes / reps}
    assert all(rate <= limit(0.05, reps) for rate in rates.values()), rates


def test_planning_formulas_deliver_their_power_through_the_gates():
    # mdd, smallest_ni_margin and smallest_tost_margin each promise 80% power; run the real gate
    # at each formula's operating point. The clustered row plans with sqrt(design effect), the
    # effective SD of unit-variance differences in clusters of 3 at ICC 0.5.
    rng = np.random.default_rng(61)
    reps, n = 400, 300
    zero = np.zeros(n)
    delta = stats.mdd(1.0, n)
    ni_margin = stats.smallest_ni_margin(1.0, n)
    eq_margin = stats.smallest_tost_margin(1.0, n)
    k, size, rho = 200, 3, 0.5
    codes = np.repeat(np.arange(k), size)
    clustered_delta = stats.mdd(math.sqrt(stats.design_effect(size, rho)), k * size)
    power = {"superiority": 0, "NI": 0, "TOST": 0, "clustered superiority": 0}
    for _ in range(reps):
        d = rng.normal(0, 1, n)
        kw = {"B": 999, "seed": int(rng.integers(1 << 30))}
        power["superiority"] += stats.superiority(d + delta, zero, None, **kw).passed
        power["NI"] += stats.noninferiority(d, zero, ni_margin, None, **kw).passed
        power["TOST"] += stats.tost(d, zero, eq_margin, None, **kw).passed
        shared = rng.normal(0, 1, k)[codes]
        c = math.sqrt(rho) * shared + math.sqrt(1 - rho) * rng.normal(0, 1, k * size)
        power["clustered superiority"] += stats.superiority(
            c + clustered_delta, np.zeros(k * size), codes, **kw
        ).passed
    se = math.sqrt(0.8 * 0.2 / reps)
    rates = {name: count / reps for name, count in power.items()}
    assert all(abs(rate - 0.8) <= 3 * se for rate in rates.values()), rates


def test_seed_rule_fires_on_pure_noise_at_the_t_distribution_rate():
    # With 3 seeds the rule is |t_2| > 2 (the sign condition is implied), so on noise it fires
    # with probability 1 - 2 / sqrt(6) = 0.1835, the study guide's 18.4%.
    rng = np.random.default_rng(81)
    rate = np.mean([stats.seed_summary(v).claim for v in rng.normal(0, 1, (20_000, 3))])
    assert rate == pytest.approx(1 - 2 / math.sqrt(6), abs=3 * math.sqrt(0.18 * 0.82 / 20_000))


# ---------------------------------------------------------------------------------------------
# Defect: the gates read the percentile interval, the p-values are duals of other intervals
# ---------------------------------------------------------------------------------------------


def test_superiority_gate_holds_its_level_on_heavy_tailed_close_pair_slices():
    # 100-query slices (dev's behavioral slice has 104 queries) of differences shaped like two
    # seeds of one recipe. The null holds exactly. The module's own two-sided p-value rejects at
    # about the nominal 5%; the 95% CI the gate reads excludes 0 in about 7% of datasets, and
    # the two disagree on about 2.5% of them. Over 4,000 slices per size, the one-sided gate
    # fired 3.3-3.6% at 100 queries, 2.9-3.4% at 200 and 2.8-3.0% at 300, against 2.5%; NI at
    # its margin passed 6.2%, 6.1% and 6.0% against 5%, where its own p-value gave 4.1-5.0%.
    # Resampling the real dev differences (L4 seed pairs, sign-symmetrized, 3,000 slices of 100)
    # gave the same picture: the CI excluded 0 in 7.6% and 7.0%, p <= 0.05 in 5.4% and 5.0%.
    # The study guide says the percentile interval only needs replacing below ~100 queries, by a
    # studentized one; on this data the studentized interval covered 91%, worse than 93.6%.
    rng = np.random.default_rng(2026)
    n, reps = 100, 6000
    excluded = rejected = one_sided = disagree = 0
    for _ in range(reps):
        d = close_pair(rng, n)
        r = stats.superiority(d, np.zeros(n), None, B=999, seed=int(rng.integers(1 << 30)))
        out = r.ci_low > 0 or r.ci_high < 0
        excluded += out
        rejected += r.p_value <= 0.05
        one_sided += r.passed
        disagree += out != (r.p_value <= 0.05)
    assert rejected / reps <= limit(0.05, reps)  # the p-value holds its level
    assert excluded / reps <= limit(0.05, reps), (
        f"under an exact null the 95% CI excludes 0 in {excluded / reps:.4f} of {reps} slices "
        f"(limit {limit(0.05, reps):.4f}); p <= 0.05 in {rejected / reps:.4f}; the one-sided "
        f"gate fired {one_sided / reps:.4f} (nominal 0.025); CI and p disagree on "
        f"{disagree / reps:.4f}"
    )


def test_superiority_verdict_agrees_with_its_own_p_value_on_a_heavy_tailed_slice():
    # Decision.passed comes from the percentile CI, Decision.p_value from the shift test. On a
    # right-skewed 200-query slice with the estimate 1.8 bootstrap SEs above 0 they disagree:
    # measured passed=True from the CI (0.00036, 0.01319), p = 0.063.
    d = heavy_tailed_slice()
    se = stats.cluster_paired_bootstrap(d, np.zeros(d.size), None).se
    dec = stats.superiority(d + 1.8 * se, np.zeros(d.size), None)
    assert dec.passed == (dec.p_value <= dec.alpha and dec.diff > 0), (
        f"passed={dec.passed} from the 95% CI ({dec.ci_low:.5f}, {dec.ci_high:.5f}), "
        f"but the decision's own p-value is {dec.p_value:.4f}"
    )


def test_a_simultaneous_ci_that_excludes_zero_means_holm_rejects_on_a_heavy_tailed_slice():
    # simultaneous_ci_level's docstring and study guide 3.6: "If one excludes 0, Holm rejects
    # that hypothesis too." The same slice, shifted so the 99.375% lower bound clears 0 by 15% of
    # its distance from the estimate; the other seven family rows are null (p = 0.5). Measured:
    # lower bound 0.0011, raw p 0.0153, Holm-adjusted 0.122; at B = 100,000 (two other seeds)
    # p 0.0149-0.0152 and Holm 0.119-0.122, so this is not Monte Carlo error.
    d = heavy_tailed_slice()
    level = stats.simultaneous_ci_level(8)
    low_at_zero, _ = stats.cluster_paired_bootstrap(d, np.zeros(d.size), None).ci(level)
    shifted = d - 1.15 * low_at_zero
    pb = stats.cluster_paired_bootstrap(shifted, np.zeros(d.size), None)
    low, _ = pb.ci(level)
    assert low > 0
    adjusted = stats.holm([pb.p_value] + [0.5] * 7)[0]
    assert adjusted <= 0.05, (
        f"99.375% CI lower bound {low:.5f} > 0, but raw p {pb.p_value:.4f} and Holm-adjusted "
        f"p {adjusted:.4f}"
    )


def test_two_sided_p_value_is_the_dual_of_the_reported_interval_as_the_study_guide_says():
    # Study guide 3.3 used to say: "The shifted p-value is the exact dual of the basic interval
    # [2d - q_hi, 2d - q_lo]". That was false for the two-sided p-value (measured at 2 SEs on
    # this slice: p = 0.040 while the basic interval (-0.00061, 0.01222) held 0), and this test
    # asserted it. The guide now says what the fix makes true: the reported two-sided interval,
    # the hull of the shift test's symmetric interval and the equal-tailed studentized one, is the
    # dual of the reported p-value. On this right-skewed slice that interval is asymmetric, so its
    # basic reflection is not the dual, and the test checks the guide's corrected claim instead.
    d = heavy_tailed_slice()
    se = stats.cluster_paired_bootstrap(d, np.zeros(d.size), None).se
    for shift in (1.5, 2.0, 2.5, 3.0, 4.0):
        pb = stats.cluster_paired_bootstrap(d + shift * se, np.zeros(d.size), None)
        for level in (0.90, 0.95, 0.99):
            lo, hi = pb.ci(level)
            assert (lo > 0 or hi < 0) == (pb.p_value <= 1 - level), (
                f"{level:.0%} interval ({lo:.5f}, {hi:.5f}), two-sided p = {pb.p_value:.4f}"
            )


# ---------------------------------------------------------------------------------------------
# Defect: moving-block CIs for latency quantiles miss low at the plan's 1,000 requests
# ---------------------------------------------------------------------------------------------


def test_moving_block_ci_for_p99_misses_low_too_often_on_independent_latencies():
    # Plan 2.7: p50/p95/p99 with moving-block CIs, at least 1,000 requests per load level. With
    # independent requests the 95% CI for p99 lies entirely below the true p99 in about 6% of
    # runs, against 2.5%: the interval is optimistic in the direction an SLO cares about.
    # Measured over 1,000 runs: 5.7% at B = 2,000 (the default), 6.2% at B = 1,000; p95 is
    # close to nominal (94.3-94.4% coverage). At 5,000 requests p99 still covered 93.2% with
    # 4.8% below. The study guide calls the p99 CI "wide".
    rng = np.random.default_rng(11)
    series, n = 800, 1000
    truth = math.exp(3 + 0.4 * Z.inv_cdf(0.99))
    low = covered = 0
    for x in rng.lognormal(3, 0.4, (series, n)):
        r = stats.moving_block_bootstrap_quantile(x, 0.99, B=1000, seed=int(rng.integers(1 << 30)))
        low += r.ci_high < truth
        covered += r.ci_low <= truth <= r.ci_high
    assert low / series <= limit(0.025, series), (
        f"CI below the true p99 in {low / series:.4f} of {series} runs (limit "
        f"{limit(0.025, series):.4f}); coverage {covered / series:.4f}; block {r.block}"
    )


@pytest.mark.parametrize("block", [None, 50])
def test_moving_block_ci_for_p95_on_autocorrelated_latency(block):
    # AR(1) with phi = 0.8 in log latency (the builder's own scenario), n = 1,000. The docstring:
    # "If the autocorrelation lasts longer than that, pass a longer block." Block 50 is far past
    # where the autocorrelation dies out (0.8^50 ~ 1e-5), and it still misses low about 4 times
    # as often as nominal. Measured coverage over 1,000 runs at B = 2,000: 88.1% (default block
    # 10) and 86.7% (block 100); at phi = 0.5, 92.4% and 89.3%, so lengthening made it worse;
    # p99 at phi = 0.8: 85.4% and 82.9%.
    rng = np.random.default_rng(12)
    series, n = 400, 1000
    truth = math.exp(3 + 0.4 * Z.inv_cdf(0.95))
    low = covered = 0
    for x in ar1_latencies(rng, series, n, 0.8):
        r = stats.moving_block_bootstrap_quantile(
            x, 0.95, block, B=1000, seed=int(rng.integers(1 << 30))
        )
        low += r.ci_high < truth
        covered += r.ci_low <= truth <= r.ci_high
    assert low / series <= limit(0.025, series), (
        f"block {r.block}: CI below the true p95 in {low / series:.4f} of {series} runs "
        f"(limit {limit(0.025, series):.4f}); coverage {covered / series:.4f}"
    )


# ---------------------------------------------------------------------------------------------
# Defects: plan rules and inputs accepted silently
# ---------------------------------------------------------------------------------------------


def test_two_seeds_cannot_support_a_claim():
    # Plan 2.6: ">= 3 seeds per arm for every procedure-level claim". seed_summary's `claim` is
    # "the plan's claim rule", yet two seeds can claim, and on pure noise they do so with
    # probability P(|t_1| > 2) = 1 - (2 / pi) atan(2) = 0.295.
    noise = np.random.default_rng(83).normal(0, 1, (20_000, 2))
    rate = np.mean([stats.seed_summary(v).claim for v in noise])
    try:
        two = stats.seed_summary([0.010, 0.011])
    except ValueError:
        return
    assert not two.claim, f"claim from k = 2 seeds; on pure noise k = 2 claims {rate:.3f}"


def test_a_block_as_long_as_the_series_is_refused():
    # block = n leaves one possible start, so every replicate is the series itself: se 0 and a
    # zero-width "95%" CI. Long blocks degrade well before that: on independent latencies
    # (n = 1,000, 300 runs) the p50 CI covered 89.7% at block 100, 80.7% at 250, 59.7% at 500 and
    # 32.3% at 900, and the docstring's advice is to lengthen the block.
    x = np.random.default_rng(1).lognormal(3, 0.4, 1000)
    try:
        r = stats.moving_block_bootstrap_quantile(x, 0.5, block=1000, B=200)
    except ValueError:
        return
    assert r.ci_high > r.ci_low, f"block = n: se {r.se:.1e}, CI ({r.ci_low}, {r.ci_high})"


def test_a_fractional_block_length_is_refused_like_a_fractional_b():
    x = np.random.default_rng(2).lognormal(3, 0.4, 500)
    with pytest.raises(ValueError):
        stats.moving_block_bootstrap_quantile(x, 0.95, B=7.5)  # B is checked
    with pytest.raises(ValueError):
        stats.moving_block_bootstrap_quantile(x, 0.95, block=7.9, B=100)  # block becomes 7


def test_nan_cluster_labels_are_refused_not_pooled_into_one_cluster():
    # np.unique merges NaNs, so three unrelated queries with a missing key become one cluster.
    clusters = np.array([np.nan, np.nan, np.nan, 1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        stats.cluster_paired_bootstrap(np.linspace(0, 1, 6), np.zeros(6), clusters, B=50)


def test_a_ci_level_beyond_what_b_resolves_is_refused():
    # (B + 1) * 0.003125 = 0.31 < 1: no order statistic exists, and numpy clamps to the extreme
    # replicates. The [min, max] of 99 draws is not a 99.375% interval.
    r = stats.cluster_paired_bootstrap(
        np.random.default_rng(0).normal(size=200), np.zeros(200), None, B=99
    )
    with pytest.raises(ValueError):
        r.ci(stats.simultaneous_ci_level(8))
