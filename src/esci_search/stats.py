"""Statistics for comparing ranking systems: the paired cluster bootstrap and its gates
(superiority, non-inferiority, TOST), Holm, the MDD and the smallest resolvable margins, the seed
rule, slice-minus-overall and ratio CIs, latency-quantile CIs, and the design doc's sizing formulas.

Agent-written (2026-10-28), and revised the same day after two adversarial reviews. The plan's
section 2.6 is the spec, and docs/study/stats.md derives each formula and lists the questions it has
to survive. docs/architecture.md makes this the only implementation of the bootstrap, Holm, the MDD
and TOST/NI, so every interval in the README comes from the same code.

Conventions:
- Per-query inputs are aligned 1-D arrays: a[i], b[i] and clusters[i] describe the same query.
- The resampling unit is the cluster, the normalized query, because two queries that normalize
  to the same string are not independent draws. clusters=None makes each query its own cluster.
- B = 10,000 and seed 0 unless stated. A seed gives the same draws on every run, and when
  clusters are given the draws do not depend on row order.
- A comparison runs two bootstrap tests on the same draws and rejects only when both reject: the
  shift test (Hall & Wilson's first guideline), which ignores skewness, and the studentized test
  (bootstrap-t, their second guideline), which corrects for skewness but over-corrects when heavy
  tails turn the sample's skewness into noise. Each fails where the other holds (stats.md 3.3).
- Every reported interval is the dual of its own p-value: the hull of the two tests' intervals,
  which excludes a value exactly when both tests reject it. So a gate's verdict, its p-value and
  its CI agree, and a simultaneous CI that clears the null is always a Holm rejection.
- p-values count (1 + hits) / (B + 1), so none is ever 0. B sets the Monte Carlo error only.
- Results carry summaries and sorted draws, never draws in draw order. Given the seed and the
  cluster labels, B >= K replicates in draw order invert to the per-cluster sums, which on the
  test set are sealed per-query outputs.
- "Higher is better" unless a function takes higher_is_better. Differences are mean(a) - mean(b).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import ArrayLike

B_DEFAULT = 10_000
SEED_DEFAULT = 0

# Cluster draws per chunk: 512 KB of int64 indices, so a chunk's gathers stay in cache (2^20 ran
# 2.5x slower at K = 8,800). The loop runs over chunks, never over single replicates, and the
# generator's stream is consumed in order, so chunking never changes a result.
_CHUNK = 1 << 16

# A replicate whose own SE is below this fraction of the estimate's SE drew only clusters with
# identical residuals. Its pivot is infinite, not a ratio of two rounding errors.
_DEGENERATE = 1e-12

# Pivots within this distance of a test's threshold count as ties, and ties count as hits (see
# _Draws.tol). Pivots are O(1); rounding moves them by about 1e-15.
_PIVOT_TIE = 1e-9

# A slice must span this many clusters, so that no resample of ~10,000 misses it entirely
# (P = e^-20 per replicate).
_MIN_SLICE_CLUSTERS = 20


def _z(p: float) -> float:
    """Standard normal quantile. The stdlib's NormalDist keeps scipy out of the core install."""
    return NormalDist().inv_cdf(p)


# ---------------------------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------------------------


def _metric(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} has NaN or infinite values")
    return arr


def _pair(a: ArrayLike, b: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    a, b = _metric(a, "a"), _metric(b, "b")
    if a.shape != b.shape:
        raise ValueError(f"a and b must be aligned per query: {a.shape} vs {b.shape}")
    return a, b


def _alpha(alpha: float, upper: float = 1.0) -> float:
    if not 0 < alpha < upper:
        raise ValueError(f"alpha must be in (0, {upper}), got {alpha}")
    return float(alpha)


def _margin(margin: float) -> float:
    if not (margin > 0 and math.isfinite(margin)):
        raise ValueError(f"margin must be positive and finite, got {margin}")
    return float(margin)


def _whole(value, name: str, smallest: int = 1) -> int:
    """An integer count such as B or a block length. 7.5 is refused, not truncated to 7."""
    try:
        ok = not isinstance(value, bool) and int(value) == value and value >= smallest
    except (TypeError, ValueError, OverflowError):
        ok = False
    if not ok:
        raise ValueError(f"{name} must be an integer >= {smallest}, got {value!r}")
    return int(value)


def _level(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError(f"CI level must be in (0, 1), got {level}")
    return float(level)


def _finite_sd(sd_d: float) -> float:
    if not (math.isfinite(sd_d) and sd_d >= 0):
        raise ValueError(f"sd_d must be finite and >= 0, got {sd_d}")
    return float(sd_d)


def _cluster_codes(clusters: ArrayLike | None, n: int) -> tuple[np.ndarray, int]:
    """Cluster labels to codes 0..K-1 in sorted-label order, plus K. None: every row is a cluster.

    Sorting the labels, not reading them in row order, is what makes the bootstrap independent
    of row order. A missing label is refused: np.unique would pool every NaN into one cluster,
    merging unrelated queries.
    """
    if clusters is None:
        codes, k = np.arange(n), n
    else:
        labels = np.asarray(clusters)
        if labels.shape != (n,):
            raise ValueError(f"clusters has shape {labels.shape}, expected ({n},)")
        if labels.dtype.kind == "f" and np.isnan(labels).any():
            raise ValueError("cluster labels contain NaN; give every query its normalized query")
        if labels.dtype.kind == "O" and any(
            v is None or (isinstance(v, float) and math.isnan(v)) for v in labels.tolist()
        ):
            raise ValueError("cluster labels contain missing values (None or NaN)")
        try:
            _, codes = np.unique(labels, return_inverse=True)
        except TypeError as err:
            raise ValueError("cluster labels must be mutually comparable (one type)") from err
        codes = codes.ravel()
        k = int(codes.max()) + 1
    if k < 2:
        raise ValueError("need at least 2 clusters: one cluster has no between-cluster variance")
    return codes, k


# ---------------------------------------------------------------------------------------------
# Draws. Each *_draws function returns the estimate, its cluster-robust SE, and per replicate, in
# draw order, the deviation rep - estimate and the replicate's own SE. Only _Draws (sorted) leaves
# this section; tests read the draw-ordered arrays to rebuild them by hand.
# ---------------------------------------------------------------------------------------------


def _chunks(k: int, B: int, seed: int):
    """Cluster ids for B replicates of k draws each, a chunk at a time, from one generator."""
    rng = np.random.default_rng(seed)
    step = max(1, _CHUNK // k)
    for start in range(0, B, step):
        m = min(step, B - start)
        yield slice(start, start + m), rng.integers(0, k, size=(m, k))


def _mean_draws(x: np.ndarray, codes: np.ndarray, k: int, B: int, seed: int, need_se: bool = True):
    """The query-level mean of x and its bootstrap.

    One replicate draws k clusters uniformly with replacement and averages every query in them:
    sum_j S_cj / sum_j n_cj over the drawn ids c_1..c_k, a ratio of sums, so queries keep equal
    weight. (Counting the draws gives multinomial weights W and sum_c W_c S_c / sum_c W_c n_c; the
    gather computes that directly and benchmarked faster.) The replicate's SE is the estimate's
    formula, sqrt(K/(K-1) sum_j (S_cj - n_cj rep)^2) / sum_j n_cj, applied to the drawn clusters,
    which is what studentizing needs. Sums are taken of x - mean, so neither loses digits.
    """
    B = _whole(B, "B")
    n = x.size
    est = float(x[0]) if np.ptp(x) == 0 else float(x.mean())  # exact residuals if x is constant
    sums = np.bincount(codes, weights=x - est, minlength=k)  # S_c - n_c * est
    sizes = np.bincount(codes, minlength=k).astype(float)
    c = k / (k - 1)
    se = math.sqrt(c * float(sums @ sums)) / n
    dev, ses = np.empty(B), np.empty(B)
    for rows, picks in _chunks(k, B, seed):
        s, w = sums[picks], sizes[picks]
        total = w.sum(axis=1)
        d = s.sum(axis=1) / total
        dev[rows] = d
        if need_se:
            r = s - w * d[:, None]
            ses[rows] = np.sqrt(c * np.einsum("ij,ij->i", r, r)) / total
    return est, se, dev, ses


def _slice_draws(x: np.ndarray, in_slice: np.ndarray, codes: np.ndarray, k: int, B: int, seed: int):
    """mean over the slice minus mean over all queries, both from each replicate's one draw.

    Per cluster: A = sum of x over its slice queries, M = their count, S = sum of x, N = size.
    The estimate is sum A / sum M - sum S / sum N. Its linearization per cluster,
    (A - mu_slice M) / sum M - (S - mu N) / sum N, gives the cluster-robust SE, the same way
    effective_sd does for a mean.
    """
    B = _whole(B, "B")
    centre = float(x[0]) if np.ptp(x) == 0 else float(x.mean())
    xt = x - centre  # the difference of means ignores a shift of x; this one keeps sums small
    inside = in_slice.astype(float)
    cols = [
        np.bincount(codes, weights=xt * inside, minlength=k),
        np.bincount(codes, weights=inside, minlength=k),
        np.bincount(codes, weights=xt, minlength=k),
        np.bincount(codes, minlength=k).astype(float),
    ]
    c = k / (k - 1)

    def statistic(a, m, s, w):
        sm, sw = m.sum(axis=-1), w.sum(axis=-1)
        mu_s, mu = a.sum(axis=-1) / sm, s.sum(axis=-1) / sw
        resid = (a - mu_s[..., None] * m) / sm[..., None] - (s - mu[..., None] * w) / sw[..., None]
        return mu_s - mu, np.sqrt(c * np.einsum("...j,...j->...", resid, resid))

    est, se = (float(value[0]) for value in statistic(*(col[None, :] for col in cols)))
    dev, ses = np.empty(B), np.empty(B)
    for rows, picks in _chunks(k, B, seed):
        gathered = [col[picks] for col in cols]
        if np.any(gathered[1].sum(axis=1) == 0):
            raise ValueError(
                "a resample drew no slice cluster; the slice is too small to bootstrap"
            )
        theta, s = statistic(*gathered)
        dev[rows], ses[rows] = theta - est, s
    return est, se, dev, ses


def _ratio_draws(u: np.ndarray, v: np.ndarray, codes: np.ndarray, k: int, B: int, seed: int):
    """sum(u) / sum(v) over each replicate's queries; the linearization (U - r V) / sum V per
    cluster gives the cluster-robust SE (the delta method, as in delta_method_ratio)."""
    B = _whole(B, "B")
    cols = [np.bincount(codes, weights=u, minlength=k), np.bincount(codes, weights=v, minlength=k)]
    c = k / (k - 1)

    def statistic(uu, vv):
        su, sv = uu.sum(axis=-1), vv.sum(axis=-1)
        r = su / sv
        resid = (uu - r[..., None] * vv) / sv[..., None]
        return r, np.sqrt(c * np.einsum("...j,...j->...", resid, resid))

    est, se = (float(value[0]) for value in statistic(*(col[None, :] for col in cols)))
    dev, ses = np.empty(B), np.empty(B)
    with np.errstate(divide="ignore", invalid="ignore"):
        for rows, picks in _chunks(k, B, seed):
            theta, s = statistic(*(col[picks] for col in cols))
            dev[rows], ses[rows] = theta - est, s
    if not (np.isfinite(dev).all() and np.isfinite(ses).all()):
        raise ValueError("a resample's denominator summed to 0; the ratio is unbounded")
    return est, se, dev, ses


def _paired_draws(a: ArrayLike, b: ArrayLike, clusters: ArrayLike | None, B: int, seed: int):
    """For tests: mean(a) - mean(b), its SE, and per replicate in draw order the deviation
    rep - est and the replicate's own SE. Replicate means are est + dev."""
    a, b = _pair(a, b)
    codes, k = _cluster_codes(clusters, a.size)
    return _mean_draws(a - b, codes, k, B, seed)


# ---------------------------------------------------------------------------------------------
# p-values and their dual intervals
# ---------------------------------------------------------------------------------------------


class _Draws:
    """One estimate's bootstrap, reduced to what p-values and intervals need: the estimate, its
    SE, and the sorted deviations rep - est and pivots (rep - est) / se_rep. Sorting removes the
    draw order, which is what kept a result from leaking per-cluster sums.

    tol is the tie tolerance for deviations. With a 0/1 metric, a replicate can sit exactly on a
    test's threshold in real arithmetic (it drew none of the discordant queries, or twice as
    many), and rounding then drops it from the count at random: on 4 discordant queries of
    8,956, that moved the p-value from 0.069 to 0.044. Near-ties count as hits, and the interval
    bounds move out by the same tolerance, so the duality stays exact. It is 1e-10 of the widest
    deviation, far below the smallest gap between distinct values (about 1 / n^2).
    """

    __slots__ = ("dev", "est", "piv", "se", "tol")

    def __init__(self, est: float, se: float, dev: np.ndarray, ses: np.ndarray):
        if not np.isfinite(dev).all():
            raise ValueError("bootstrap replicates are not finite")
        self.est, self.se = float(est), float(se)
        degenerate = ses <= _DEGENERATE * self.se
        piv = np.zeros_like(dev)
        piv[~degenerate] = dev[~degenerate] / ses[~degenerate]
        piv[degenerate & (dev > 0)] = np.inf
        piv[degenerate & (dev < 0)] = -np.inf
        self.dev, self.piv = np.sort(dev), np.sort(piv)
        self.tol = 1e-10 * float(np.max(np.abs(dev))) if dev.size else 0.0

    @property
    def B(self) -> int:
        return self.dev.size

    def sd(self) -> float:
        """The bootstrap SE: the SD of the replicates."""
        return float(self.dev.std(ddof=1)) if self.B > 1 else 0.0

    def t(self, null: float) -> float:
        gap = self.est - null
        if self.se > 0:
            return gap / self.se
        return 0.0 if gap == 0 else math.copysign(math.inf, gap)

    def bound(self, pivot: float) -> float:
        """The null at which the studentized statistic equals `pivot`."""
        return self.est if self.se == 0 else self.est - self.se * pivot


def _n_ge(sorted_x: np.ndarray, value: float) -> int:
    return int(sorted_x.size - np.searchsorted(sorted_x, value, side="left"))


def _n_le(sorted_x: np.ndarray, value: float) -> int:
    return int(np.searchsorted(sorted_x, value, side="right"))


def _p(hits: int, B: int, factor: int = 1) -> float:
    return min(1.0, factor * (1 + hits) / (B + 1))


def _p_two(dr: _Draws, null: float = 0.0) -> float:
    """H0: theta = null, two-sided. The larger of two p-values from the same draws:
    - shift: the draws re-centred on the null, (1 + #{|rep - est| >= |est - null|}) / (B + 1);
    - studentized, equal-tailed: 2 (1 + #{t* beyond t on the side t lies}) / (B + 1), with
      t = (est - null) / se and t* = (rep - est) / se_rep.
    """
    reach = abs(dr.est - null) - dr.tol
    shift = dr.B if reach <= 0 else _n_ge(dr.dev, reach) + _n_le(dr.dev, -reach)
    t = dr.t(null)
    student = min(_n_ge(dr.piv, t - _PIVOT_TIE), _n_le(dr.piv, t + _PIVOT_TIE))
    return max(_p(shift, dr.B), _p(student, dr.B, 2))


def _p_greater(dr: _Draws, null: float) -> float:
    """H0: theta <= null against theta > null: the larger of the shift and studentized p-values."""
    shift = _n_ge(dr.dev, dr.est - null - dr.tol)
    return max(_p(shift, dr.B), _p(_n_ge(dr.piv, dr.t(null) - _PIVOT_TIE), dr.B))


def _p_less(dr: _Draws, null: float) -> float:
    """H0: theta >= null against theta < null."""
    shift = _n_le(dr.dev, dr.est - null + dr.tol)
    return max(_p(shift, dr.B), _p(_n_le(dr.piv, dr.t(null) + _PIVOT_TIE), dr.B))


def _rank(tail: float, B: int, factor: int = 1) -> int:
    """The largest j with factor * j / (B + 1) <= tail. A test rejects at `tail` exactly when its
    hit count is below j, so the interval bound sits at the j-th most extreme draw."""
    j = math.floor(tail * (B + 1) / factor)
    while j > 0 and factor * j / (B + 1) > tail:
        j -= 1
    while factor * (j + 1) / (B + 1) <= tail:
        j += 1
    if j < 1:
        need = math.ceil(factor / tail) - 1
        raise ValueError(f"B = {B} draws cannot resolve a tail of {tail:.4g}; need B >= {need}")
    return j


def _lower(dr: _Draws, tail: float) -> float:
    """One-sided (1 - tail) lower bound: every null below it is rejected by both one-sided tests
    at `tail`. The shift test's bound is the basic one, est - (j-th largest rep - est)."""
    j = _rank(tail, dr.B)
    return min(dr.est - dr.dev[-j] - dr.tol, dr.bound(dr.piv[-j] + _PIVOT_TIE))


def _upper(dr: _Draws, tail: float) -> float:
    j = _rank(tail, dr.B)
    return max(dr.est - dr.dev[j - 1] + dr.tol, dr.bound(dr.piv[j - 1] - _PIVOT_TIE))


def _two_sided(dr: _Draws, tail: float) -> tuple[float, float]:
    """Two-sided (1 - tail) interval, the dual of _p_two at `tail`: the hull of est +- the j-th
    largest |rep - est| and the equal-tailed studentized interval. Both contain est (the shift one
    always, the studentized one unless more than 1 - tail/2 of its pivots share a sign), so the
    hull is their union and excludes a null exactly when both tests reject it."""
    j, j2 = _rank(tail, dr.B), _rank(tail, dr.B, 2)
    reach = float(np.sort(np.abs(dr.dev))[-j]) + dr.tol
    lo = min(dr.est - reach, dr.bound(dr.piv[-j2] + _PIVOT_TIE))
    hi = max(dr.est + reach, dr.bound(dr.piv[j2 - 1] - _PIVOT_TIE))
    return lo, hi


def _keep(result, draws):
    """Attach the sorted draws behind result.ci() as a private attribute. It is not a dataclass
    field, so it stays out of repr, ==, and dataclasses.asdict, and out of anything printed."""
    object.__setattr__(result, "_draws", draws)
    return result


def _cluster_skewness(x: np.ndarray, codes: np.ndarray, k: int) -> float:
    resid = np.bincount(codes, weights=x - x.mean(), minlength=k)
    m2 = float(np.mean(resid**2))
    return float(np.mean(resid**3)) / m2**1.5 if m2 > 0 else 0.0


# ---------------------------------------------------------------------------------------------
# The paired cluster bootstrap
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedBootstrap:
    """A paired comparison of two systems on the same queries: mean(a) - mean(b), its two-sided CI
    and its p-value for H0: no difference, all from one set of cluster draws.

    se is the bootstrap SE (the SD of the replicates). sd_d is the cluster-aware SD of the
    per-query differences (effective_sd): the realized SD_d the plan reports after each read, the
    input to mdd(), and, over sqrt(n), the SE the studentized test divides by. skewness is that of
    the per-cluster differences; |skewness| / sqrt(n_clusters) above about 0.1 is where a
    symmetric interval starts to misplace its tails (stats.md 3.2).
    """

    diff: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    level: float
    mean_a: float
    mean_b: float
    sd_d: float
    skewness: float
    n: int
    n_clusters: int

    def ci(self, level: float) -> tuple[float, float]:
        """The two-sided CI at another level from the same draws, e.g. simultaneous_ci_level(8).
        It is the dual of p_value: it excludes 0 exactly when p_value <= 1 - level."""
        return _two_sided(self._draws, 1 - _level(level))


def cluster_paired_bootstrap(
    a: ArrayLike,
    b: ArrayLike,
    clusters: ArrayLike | None,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
    alpha: float = 0.05,
) -> PairedBootstrap:
    """Paired cluster bootstrap of mean(a) - mean(b) over queries.

    Paired: a[i] and b[i] are two systems' metric on the same query, so the bootstrap resamples
    queries and keeps each pair together, and query difficulty, the largest source of variance,
    cancels in a[i] - b[i]. Clustered: it resamples whole normalized-query clusters. The statistic
    is the mean difference over the resampled queries, so queries keep equal weight.

    Returns the difference, the bootstrap SE, the two-sided (1 - alpha) CI and the two-sided
    p-value for H0: no difference (the module docstring gives the rule). The smallest possible
    p-value is 2 / (B + 1), the studentized half's floor.
    """
    a, b = _pair(a, b)
    alpha = _alpha(alpha)
    d = a - b
    codes, k = _cluster_codes(clusters, d.size)
    est, se, dev, ses = _mean_draws(d, codes, k, B, seed)
    dr = _Draws(est, se, dev, ses)
    lo, hi = _two_sided(dr, alpha)
    result = PairedBootstrap(
        diff=est,
        se=dr.sd(),
        ci_low=lo,
        ci_high=hi,
        p_value=_p_two(dr, 0.0),
        level=1 - alpha,
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        sd_d=se * math.sqrt(d.size),
        skewness=_cluster_skewness(d, codes, k),
        n=d.size,
        n_clusters=k,
    )
    return _keep(result, dr)


@dataclass(frozen=True)
class MeanBootstrap:
    """One system's mean over queries with its cluster-bootstrap percentile CI."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    level: float
    n: int
    n_clusters: int

    def ci(self, level: float) -> tuple[float, float]:
        return _percentile(self._draws, _level(level))


def _percentile(sorted_reps: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile CI read at order statistic (B + 1) * tail (numpy's "weibull"), the same B + 1
    convention as the p-values. Refused when no such order statistic exists: numpy would clamp
    to the extreme replicates and label them with the requested level."""
    tail = (1 - level) / 2
    if (sorted_reps.size + 1) * tail < 1:
        need = math.ceil(1 / tail) - 1
        raise ValueError(
            f"B = {sorted_reps.size} cannot resolve a {level:.4%} CI; need B >= {need}"
        )
    lo, hi = np.quantile(sorted_reps, [tail, 1 - tail], method="weibull")
    return float(lo), float(hi)


def cluster_bootstrap_mean(
    x: ArrayLike,
    clusters: ArrayLike | None,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
    alpha: float = 0.05,
) -> MeanBootstrap:
    """One system's mean over queries and its (1 - alpha) percentile CI, resampling clusters.

    Descriptive, for README tables, so it keeps the percentile interval: it stays inside the
    metric's range and is never unbounded, where a studentized interval for a rate of 1 in 100
    has an infinite upper end (37% of resamples hold no event and so have SE 0). There is no
    p-value: no null value of a system's mean is worth testing. Rung-to-rung claims go through
    cluster_paired_bootstrap, because two unpaired CIs that overlap say nothing about the paired
    difference.
    """
    x = _metric(x, "x")
    level = 1 - _alpha(alpha)
    codes, k = _cluster_codes(clusters, x.size)
    est, _, dev, _ = _mean_draws(x, codes, k, B, seed, need_se=False)
    reps = np.sort(est + dev)
    lo, hi = _percentile(reps, level)
    result = MeanBootstrap(
        mean=float(x.mean()),
        se=float(reps.std(ddof=1)) if reps.size > 1 else 0.0,
        ci_low=lo,
        ci_high=hi,
        level=level,
        n=x.size,
        n_clusters=k,
    )
    return _keep(result, reps)


def _effective_sd(x: np.ndarray, codes: np.ndarray, k: int) -> float:
    resid = np.bincount(codes, weights=x - x.mean(), minlength=k)  # S_c - n_c * mean
    return math.sqrt(k / (k - 1) * float(resid @ resid) / x.size)


def effective_sd(d: ArrayLike, clusters: ArrayLike | None) -> float:
    """SD_d for mdd(): sqrt(n) times the cluster-robust standard error of mean(d).

    Correlated queries in a cluster make mean(d) noisier than n independent queries with the
    same spread would, so the plain SD understates the MDD. This returns the SD an iid sample
    would need to have the same standard error:
        sd_eff^2 = K / (K - 1) * sum_c (S_c - n_c * mean)^2 / n
    with S_c and n_c cluster c's sum and size. With singleton clusters it is the ordinary
    sample SD (ddof=1); with clusters of m queries and intra-cluster correlation rho,
    sd_eff^2 / sd^2 is about design_effect(m, rho).
    """
    d = _metric(d, "d")
    codes, k = _cluster_codes(clusters, d.size)
    return _effective_sd(d, codes, k)


# ---------------------------------------------------------------------------------------------
# Decisions: superiority, non-inferiority, equivalence
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """One gate's verdict, its p-value and the interval it read, which is that p-value's dual.

    diff, ci_low and ci_high are mean(a) - mean(b) in the metric's own units, whichever direction
    is better. p_value is the test's own: two-sided for superiority, one-sided at the margin for
    non-inferiority, the larger one-sided value for TOST. `passed` is p_value <= alpha (and, for
    superiority, diff on a's side), so it agrees with the interval by construction; Holm adjusts
    the p-values across a family. skewness is as in PairedBootstrap.
    """

    test: str
    passed: bool
    diff: float
    ci_low: float
    ci_high: float
    ci_level: float
    p_value: float
    margin: float
    alpha: float
    higher_is_better: bool
    skewness: float
    n: int
    n_clusters: int

    def ci(self, level: float) -> tuple[float, float]:
        """This test's interval at another level, from the same draws. Superiority: the two-sided
        interval dual to its p-value. NI and TOST: the equal-tailed interval whose ends are the
        one-sided tests' (1 + level) / 2 bounds. At simultaneous_ci_level(m), an interval that
        clears the row's null (0; -margin for NI; both margins for TOST) means p <= alpha / m,
        Holm's strictest threshold, so Holm rejects that row too."""
        tail = 1 - _level(level)
        dr = self._draws
        if self.test == "superiority":
            lo, hi = _two_sided(dr, tail)
        else:
            lo, hi = _lower(dr, tail / 2), _upper(dr, tail / 2)
        return (lo, hi) if self.higher_is_better else (-hi, -lo)


def _oriented(a, b, clusters, higher_is_better: bool, B: int, seed: int):
    """Draws for sign * (a - b), so every rule below reads "bigger is better"."""
    a, b = _pair(a, b)
    sign = 1.0 if higher_is_better else -1.0
    d = sign * (a - b)
    codes, k = _cluster_codes(clusters, d.size)
    dr = _Draws(*_mean_draws(d, codes, k, B, seed))
    return sign, dr, d.size, k, _cluster_skewness(d, codes, k)


def _decision(test, sign, dr, lo, hi, level, p, margin, alpha, passed, n, k, skew) -> Decision:
    est = dr.est
    if sign < 0:  # back to the metric's own direction
        est, lo, hi, skew = -est, -hi, -lo, -skew
    result = Decision(
        test=test,
        passed=bool(passed),
        diff=est,
        ci_low=lo,
        ci_high=hi,
        ci_level=level,
        p_value=p,
        margin=margin,
        alpha=alpha,
        higher_is_better=sign > 0,
        skewness=skew,
        n=n,
        n_clusters=k,
    )
    return _keep(result, dr)


def superiority(
    a: ArrayLike,
    b: ArrayLike,
    clusters: ArrayLike | None,
    alpha: float = 0.05,
    *,
    higher_is_better: bool = True,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Decision:
    """Is a better than b? Passes when the two-sided p-value is <= alpha and a is ahead, which is
    exactly when the two-sided (1 - alpha) CI excludes 0 on a's side.

    alpha = 0.05 reads the 95% CI, the plan's gate "paired CI excludes 0". A two-sided interval
    that clears 0 on the good side is a one-sided claim at alpha / 2; the studentized half of the
    rule keeps that tail near alpha / 2 when the per-query differences are skewed, where a
    symmetric interval spends most of alpha on one side. In a Holm family, a row passes when its
    adjusted p <= alpha and diff is on a's side. For a lower-is-better metric (Irrelevant@4)
    pass higher_is_better=False.
    """
    alpha = _alpha(alpha)
    sign, dr, n, k, skew = _oriented(a, b, clusters, higher_is_better, B, seed)
    lo, hi = _two_sided(dr, alpha)
    p = _p_two(dr, 0.0)
    passed = p <= alpha and dr.est > 0
    return _decision("superiority", sign, dr, lo, hi, 1 - alpha, p, 0.0, alpha, passed, n, k, skew)


def noninferiority(
    a: ArrayLike,
    b: ArrayLike,
    margin: float,
    clusters: ArrayLike | None,
    alpha: float = 0.05,
    *,
    higher_is_better: bool = True,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Decision:
    """Is a worse than b by less than margin? A one-sided level-alpha test of H0: a - b <= -margin.

    Passes when the one-sided p-value at the boundary a - b = -margin is <= alpha, which is
    exactly when the one-sided (1 - alpha) lower bound clears -margin. That bound is the lower
    end of the reported equal-tailed (1 - 2 alpha) CI, so alpha = 0.05 reads the 90% CI. To hold
    NI to the same one-sided 2.5% as superiority's 95% CI (the ICH E9 convention), pass
    alpha = 0.025.
    """
    alpha, margin = _alpha(alpha, 0.5), _margin(margin)
    sign, dr, n, k, skew = _oriented(a, b, clusters, higher_is_better, B, seed)
    lo, hi = _lower(dr, alpha), _upper(dr, alpha)
    p = _p_greater(dr, -margin)
    level = 1 - 2 * alpha
    passed = p <= alpha
    return _decision(
        "noninferiority", sign, dr, lo, hi, level, p, margin, alpha, passed, n, k, skew
    )


def tost(
    a: ArrayLike,
    b: ArrayLike,
    margin: float,
    clusters: ArrayLike | None,
    alpha: float = 0.05,
    *,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> Decision:
    """Are a and b equivalent within +-margin? Two one-sided level-alpha tests (Schuirmann 1987).

    H0 is |a - b| >= margin. Both one-sided tests must reject: the p-value is the larger of the
    two, and it is <= alpha exactly when the equal-tailed (1 - 2 alpha) CI lies inside
    (-margin, margin), so alpha = 0.05 reads the 90% CI. Equivalence has no direction.
    """
    alpha, margin = _alpha(alpha, 0.5), _margin(margin)
    sign, dr, n, k, skew = _oriented(a, b, clusters, True, B, seed)
    lo, hi = _lower(dr, alpha), _upper(dr, alpha)
    p = max(_p_greater(dr, -margin), _p_less(dr, margin))
    level = 1 - 2 * alpha
    passed = p <= alpha
    return _decision("equivalence", sign, dr, lo, hi, level, p, margin, alpha, passed, n, k, skew)


# ---------------------------------------------------------------------------------------------
# Joint estimands: a slice against the whole, and a ratio of differences
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SliceDifference:
    """A slice's mean minus the mean over all queries, with its CI and p-value (H0: they are
    equal), both means taken from the same cluster draws."""

    diff: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    level: float
    mean_slice: float
    mean_overall: float
    n_slice: int
    n: int
    n_slice_clusters: int
    n_clusters: int

    def ci(self, level: float) -> tuple[float, float]:
        return _two_sided(self._draws, 1 - _level(level))


def slice_minus_overall(
    x: ArrayLike,
    in_slice: ArrayLike,
    clusters: ArrayLike | None,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
    alpha: float = 0.05,
) -> SliceDifference:
    """Slice mean minus overall mean of x, for the plan's "slice-minus-overall differences with
    CIs" (secondary slice family).

    x is a per-query value: one system's metric, or a paired difference a - b, which makes the
    estimand "the slice's effect minus the overall effect". in_slice is a boolean mask over the
    same queries. Both means come from each replicate's one draw. Two separate bootstraps cannot
    be differenced: the slice alone has its own cluster codes, so its draws are unrelated to the
    full set's, and the SE comes out too large by sqrt((1 + f) / (1 - f)) for a slice holding a
    share f of the queries. The slice must span at least 20 clusters.
    """
    x = _metric(x, "x")
    inside = np.asarray(in_slice)
    if inside.shape != x.shape or inside.dtype != bool:
        raise ValueError("in_slice must be a boolean mask aligned with x")
    n_slice = int(inside.sum())
    if not 0 < n_slice < x.size:
        raise ValueError("the slice must hold some but not all queries")
    alpha = _alpha(alpha)
    codes, k = _cluster_codes(clusters, x.size)
    k_slice = int(np.count_nonzero(np.bincount(codes, weights=inside.astype(float), minlength=k)))
    if k_slice < _MIN_SLICE_CLUSTERS:
        raise ValueError(f"the slice spans {k_slice} clusters; need {_MIN_SLICE_CLUSTERS}")
    dr = _Draws(*_slice_draws(x, inside, codes, k, B, seed))
    lo, hi = _two_sided(dr, alpha)
    result = SliceDifference(
        diff=dr.est,
        se=dr.sd(),
        ci_low=lo,
        ci_high=hi,
        p_value=_p_two(dr, 0.0),
        level=1 - alpha,
        mean_slice=float(x[inside].mean()),
        mean_overall=float(x.mean()),
        n_slice=n_slice,
        n=x.size,
        n_slice_clusters=k_slice,
        n_clusters=k,
    )
    return _keep(result, dr)


@dataclass(frozen=True)
class RatioBootstrap:
    """A ratio of two paired differences, (mean(num_a) - mean(num_b)) / (mean(den_a) - mean(den_b)),
    with its two-sided CI. den_z is the denominator's estimate over its cluster-robust SE."""

    ratio: float
    se: float
    ci_low: float
    ci_high: float
    level: float
    den_z: float
    n: int
    n_clusters: int

    def ci(self, level: float) -> tuple[float, float]:
        return _two_sided(self._draws, 1 - _level(level))


def paired_ratio(
    num_a: ArrayLike,
    num_b: ArrayLike,
    den_a: ArrayLike,
    den_b: ArrayLike,
    clusters: ArrayLike | None,
    B: int = B_DEFAULT,
    seed: int = SEED_DEFAULT,
    alpha: float = 0.05,
) -> RatioBootstrap:
    """Ratio of two paired differences on the same queries, from joint draws.

    The plan's retained gain, (L7 - L1) / (L6 - L1), is paired_ratio(l7, l1, l6, l1, q). The
    query means' common 1 / n cancels, so the ratio is sum(num_a - num_b) / sum(den_a - den_b),
    and each replicate recomputes both sums over the same resampled clusters. The CI uses the
    same two-test rule as every comparison; for a one-sided claim such as "retained gain >= 0.75
    at 5%", read the lower end of ci(0.90).

    A ratio is only bounded when its denominator is clearly away from 0 (Fieller), so this
    refuses a denominator within 4 SEs of 0; report the two differences instead.
    """
    num_a, num_b = _pair(num_a, num_b)
    den_a, den_b = _pair(den_a, den_b)
    if num_a.shape != den_a.shape:
        raise ValueError(
            f"numerator and denominator must be aligned: {num_a.shape} vs {den_a.shape}"
        )
    alpha = _alpha(alpha)
    u, v = num_a - num_b, den_a - den_b
    codes, k = _cluster_codes(clusters, u.size)
    sd_v = _effective_sd(v, codes, k)
    den_z = (
        float(v.mean()) / (sd_v / math.sqrt(v.size))
        if sd_v > 0
        else math.copysign(math.inf, float(v.mean()))
    )
    if not abs(den_z) >= 4:
        raise ValueError(
            f"the denominator is {den_z:.2f} SEs from 0; a ratio CI would be unbounded"
        )
    dr = _Draws(*_ratio_draws(u, v, codes, k, B, seed))
    lo, hi = _two_sided(dr, alpha)
    result = RatioBootstrap(
        ratio=dr.est,
        se=dr.sd(),
        ci_low=lo,
        ci_high=hi,
        level=1 - alpha,
        den_z=den_z,
        n=u.size,
        n_clusters=k,
    )
    return _keep(result, dr)


# ---------------------------------------------------------------------------------------------
# Multiple comparisons and power
# ---------------------------------------------------------------------------------------------


def holm(pvalues: ArrayLike) -> np.ndarray:
    """Holm's step-down adjusted p-values, in the input order.

    Reject H_i at family-wise error rate alpha exactly when adjusted p_i <= alpha. Sort the m
    p-values ascending; the j-th smallest (j = 1..m) is multiplied by m - j + 1; a running
    maximum keeps the adjusted values in the raw order (step-down: once one hypothesis survives,
    every larger p-value survives too); values are capped at 1.
    """
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1:
        raise ValueError("pvalues must be 1-D")
    if p.size and not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ValueError("p-values must lie in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="stable")
    stepped = (m - np.arange(m)) * p[order]
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(np.maximum.accumulate(stepped), 1.0)
    return adjusted


def simultaneous_ci_level(m: int, alpha: float = 0.05) -> float:
    """Two-sided CI level 1 - alpha / m (Bonferroni): m CIs at this level hold jointly with
    probability >= 1 - alpha. 99.375% for m = 8, the plan's "Holm-consistent simultaneous CIs".

    Pass it to .ci() on every row of a family, NI and TOST rows included. Each interval is the
    dual of its row's p-value, so one that clears the row's null means p <= alpha / m, Holm's
    strictest threshold, and Holm rejects that row too. The converse fails: Holm's later steps
    use alpha / (m - 1), alpha / (m - 2), ..., so Holm can reject a row whose simultaneous CI
    still touches the null. Report both; the adjusted p decides.
    """
    if int(m) != m or m < 1:
        raise ValueError(f"m must be a positive integer, got {m}")
    return 1 - _alpha(alpha) / m


def mdd_multiplier(m: int = 1, alpha: float = 0.05, power: float = 0.8) -> float:
    """z_{1 - alpha / (2m)} + z_power: the MDD in units of SD_d / sqrt(n).

    2.80 for m = 1, 3.24 for m = 3 and 3.58 for m = 8 at alpha 0.05 and 80% power. The alpha / m
    is Holm's strictest step, so the multiplier is conservative for every later step.
    """
    if int(m) != m or m < 1:
        raise ValueError(f"m must be a positive integer, got {m}")
    if not 0 < power < 1:
        raise ValueError(f"power must be in (0, 1), got {power}")
    return _z(1 - _alpha(alpha) / (2 * m)) + _z(power)


def mdd(sd_d: float, n: int, m: int = 1, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable difference: (z_{1 - alpha/(2m)} + z_power) * sd_d / sqrt(n).

    The true paired difference a two-sided level-alpha/m test detects with the given power. It
    decides whether a comparison is worth running; it never decides a result ("below the MDD, so
    equal" is the error TOST exists to prevent). Pass effective_sd() when queries cluster.
    """
    sd_d = _finite_sd(sd_d)
    if n < 1:
        raise ValueError(f"need n >= 1, got {n}")
    return mdd_multiplier(m, alpha, power) * sd_d / math.sqrt(n)


def _margin_inputs(sd_d: float, n: int, m: int, alpha: float, power: float) -> tuple[float, float]:
    sd_d = _finite_sd(sd_d)
    if n < 1 or int(m) != m or m < 1 or not 0 < power < 1:
        raise ValueError("need n >= 1, integer m >= 1 and power in (0, 1)")
    # The gates refuse alpha >= 0.5 for a one-sided test; so do the margins planned for them.
    return sd_d, _alpha(alpha, 0.5)


def smallest_ni_margin(
    sd_d: float, n: int, m: int = 1, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest NI margin that a one-sided level-alpha/m test passes with the given power when the
    true difference is 0: (z_{1 - alpha/m} + z_power) * sd_d / sqrt(n).

    About 0.0013 at SD_d = 0.05 and n = 8,956 (m = 1), as in the plan. A pre-registered margin
    below this is a comparison that will fail for lack of data, not for lack of quality.
    """
    sd_d, alpha = _margin_inputs(sd_d, n, m, alpha, power)
    return (_z(1 - alpha / m) + _z(power)) * sd_d / math.sqrt(n)


def smallest_tost_margin(
    sd_d: float, n: int, m: int = 1, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest equivalence margin TOST passes with the given power when the true difference is 0:
    (z_{1 - alpha/m} + z_{(1 + power)/2}) * sd_d / sqrt(n).

    Both one-sided tests must pass, so the estimate has to land within margin - z * se of 0 on
    either side: P(|Z| < margin/se - z_{1-alpha/m}) = power gives the (1 + power) / 2 quantile.
    """
    sd_d, alpha = _margin_inputs(sd_d, n, m, alpha, power)
    return (_z(1 - alpha / m) + _z((1 + power) / 2)) * sd_d / math.sqrt(n)


# ---------------------------------------------------------------------------------------------
# Seeds, shrinkage, latency
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedSummary:
    mean: float
    sd: float
    se: float
    k: int
    sign_consistent: bool
    claim: bool


def seed_summary(values: ArrayLike) -> SeedSummary:
    """One effect measured once per training seed, and the plan's claim rule.

    claim is True when there are at least 3 seeds (the plan's floor), every seed's value has the
    mean's sign, and |mean| > 2 seed-SEs, with se = sd / sqrt(k) and sd using ddof = 1. Two seeds
    still get the mean and SD, but never a claim: with one degree of freedom, pure noise passes
    |t| > 2 29.5% of the time. The rule is a screen, not a test: with 3 seeds noise passes 18% of
    the time. A seed of the opposite sign caps |t| at k - 1, so at k = 3 the sign condition adds
    nothing to |t| > 2; it starts to bite at k >= 4.
    """
    v = _metric(values, "values")
    if v.size < 2:
        raise ValueError("need at least 2 seeds to estimate a seed SD; a claim needs 3")
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(v.size)
    sign_consistent = mean != 0 and bool(np.all(np.sign(v) == np.sign(mean)))
    claim = v.size >= 3 and sign_consistent and abs(mean) > 2 * se
    return SeedSummary(mean, sd, se, v.size, sign_consistent, claim)


def shrinkage(dev: ArrayLike, test: ArrayLike) -> float | np.ndarray:
    """Dev-to-test shrinkage, dev - test: how optimistic the dev number was. Usually positive.

    Configurations were selected on dev, so their dev numbers carry selection optimism and their
    test numbers do not. Dev and test are also different query sets, so the clean column passes
    gains over a reference that selected nothing (random, or a zero-shot anchor), which cancels
    the difficulty gap: shrinkage(dev_gain, test_gain), and shrinkage / dev_gain is the share of
    the dev gain lost on test. The two inputs must have the same shape: one test number per dev
    number, never broadcast.
    """
    d, t = np.asarray(dev, dtype=float), np.asarray(test, dtype=float)
    if d.shape != t.shape:
        raise ValueError(
            f"dev and test must be aligned, one test value per dev value: {d.shape} vs {t.shape}"
        )
    out = d - t
    return float(out) if out.ndim == 0 else out


@dataclass(frozen=True)
class QuantileCI:
    q: float
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    level: float
    block: int
    n: int
    n_eff: float


def moving_block_bootstrap_quantile(
    x: ArrayLike,
    q: float,
    block: int | None = None,
    B: int = 2000,
    seed: int = SEED_DEFAULT,
    alpha: float = 0.05,
) -> QuantileCI:
    """CI for a quantile (p50, p95, p99) of time-ordered, autocorrelated samples such as latencies.

    Woodruff's (1952) interval: put a CI on the CDF at the sample quantile, q +- z * se_F, and map
    it back through the sample's own quantile function. se_F, the SE of the fraction of samples
    at or below the estimate, comes from a moving block bootstrap (Kunsch 1989) of that
    indicator. A GC pause or a noisy neighbour slows a run of consecutive requests, so each
    replicate takes ceil(n / block) runs of `block` consecutive samples, starts uniform over the
    n - block + 1 possible, truncated to n. This replaced a percentile interval of
    block-bootstrapped quantiles, whose upper end fell below the true p99 in 6% of independent
    1,000-request runs against a nominal 2.5%: resampled order statistics are lumpy in the tail,
    and the CDF scale is not.

    The default block is round(n ** (1/3)) (10 at n = 1,000), the rate for a variance (Hall,
    Horowitz & Jing 1995). Blocks are capped at n / 10, so a replicate always has 10 of them.
    Measured 95% coverage at n = 1,000 (stats.md 3.10): 95-96% on independent requests; 91-94%
    on log-AR(1) latencies with lag-1 autocorrelation 0.5; 88-91% at 0.8, where longer blocks
    and a data-driven block (Politis & White 2004) gained at most 2.5 points. So measure the
    host's autocorrelation and quote the CI with the coverage measured at it. n_eff is
    q (1 - q) / se_F^2, the number of independent requests that would pin the quantile as well.
    """
    x = _metric(x, "x")
    n = x.size
    if not 0 < q < 1:
        raise ValueError(f"q must be in (0, 1), got {q}")
    alpha = _alpha(alpha)
    B = _whole(B, "B", smallest=2)
    longest = n // 10
    if longest < 1:
        raise ValueError(f"need at least 10 samples, got {n}")
    if block is None:
        block = min(max(1, round(n ** (1 / 3))), longest)
    else:
        block = _whole(block, "block")
        if block > longest:
            raise ValueError(
                f"block must be at most n / 10 = {longest} so a replicate has 10 blocks"
            )
    estimate = float(np.quantile(x, q))
    below = (x <= estimate).astype(float)
    n_blocks = math.ceil(n / block)
    offsets = np.arange(block)
    rng = np.random.default_rng(seed)
    frac = np.empty(B)
    step = max(1, _CHUNK // (n_blocks * block))
    for start in range(0, B, step):
        m = min(step, B - start)
        starts = rng.integers(0, n - block + 1, size=(m, n_blocks))
        idx = (starts[:, :, None] + offsets).reshape(m, n_blocks * block)[:, :n]
        frac[start : start + m] = below[idx].mean(axis=1)
    se_cdf = float(frac.std(ddof=1))
    z = _z(1 - alpha / 2)
    lo, hi = np.quantile(x, [max(0.0, q - z * se_cdf), min(1.0, q + z * se_cdf)])
    n_eff = q * (1 - q) / se_cdf**2 if se_cdf > 0 else math.inf
    return QuantileCI(
        float(q),
        estimate,
        float(hi - lo) / (2 * z),
        float(lo),
        float(hi),
        1 - alpha,
        block,
        n,
        n_eff,
    )


# ---------------------------------------------------------------------------------------------
# Online-experiment sizing, for the design doc and the A/A simulation
# ---------------------------------------------------------------------------------------------


def design_effect(m_bar: float, rho: float) -> float:
    """Kish's design effect 1 + (m_bar - 1) * rho: how much clustering inflates a mean's variance.

    m_bar is the cluster size (sessions per user) and rho the intra-cluster correlation. With
    unequal sizes use the size-weighted mean, sum(m_c^2) / sum(m_c), not the plain mean.
    Multiply an iid sample size by it. An ICC lies in [-1 / (m_bar - 1), 1]; outside that range
    the "variance" would be negative or the correlation impossible, so it is refused.
    """
    if not (math.isfinite(m_bar) and m_bar >= 1):
        raise ValueError(f"m_bar must be a finite size >= 1, got {m_bar}")
    floor = -1 / (m_bar - 1) if m_bar > 1 else -1.0
    if not floor <= rho <= 1:
        raise ValueError(f"rho must be in [{floor:.4g}, 1] for clusters of {m_bar}, got {rho}")
    return 1 + (m_bar - 1) * rho


@dataclass(frozen=True)
class RatioEstimate:
    ratio: float
    var: float
    n_clusters: int

    @property
    def se(self) -> float:
        return math.sqrt(self.var)


def delta_method_ratio(num: ArrayLike, den: ArrayLike, clusters: ArrayLike | None) -> RatioEstimate:
    """A ratio metric sum(num) / sum(den) and its delta-method variance, clusters as the iid unit.

    Rows are analysis units (searches or sessions); clusters are randomization units (users).
    Rows from one user are correlated, so the variance has to come from per-user totals
    X_c = sum(num), Y_c = sum(den). Linearizing R = mean(X) / mean(Y) around the means gives
        Var(R) ~= Var(X - R * Y) / (K * mean(Y)^2),
    which expands to Deng, Knoblich & Lu's (2018)
    [Var(X) - 2 R Cov(X, Y) + R^2 Var(Y)] / (K * mean(Y)^2). Variances use ddof = 1.
    Treating rows as iid instead understates the variance whenever a user's rows correlate.
    """
    num, den = _metric(num, "num"), _metric(den, "den")
    if num.shape != den.shape:
        raise ValueError(f"num and den must be aligned: {num.shape} vs {den.shape}")
    codes, k = _cluster_codes(clusters, num.size)
    x = np.bincount(codes, weights=num, minlength=k)
    y = np.bincount(codes, weights=den, minlength=k)
    mean_y = float(y.mean())
    if mean_y == 0:
        raise ValueError("den sums to 0")
    r = float(x.mean()) / mean_y
    var = float((x - r * y).var(ddof=1)) / (k * mean_y**2)
    return RatioEstimate(r, var, k)


def sample_size_two_proportions(
    p: float, rel_mde: float, alpha: float = 0.05, power: float = 0.8, deff: float = 1.0
) -> int:
    """Units per arm for a two-sided z-test to detect p -> p * (1 + rel_mde) with the given power.

        n = (z_{1 - alpha/2} + z_power)^2 * [p1(1 - p1) + p2(1 - p2)] / (p2 - p1)^2,
    times deff when units cluster (sessions within users, from design_effect). At p = 0.05 this
    gives 752,700 for a 2% relative MDE and 122,121 for 5%. Lehr's rule of thumb
    16 p(1 - p) / delta^2, the plan's ~760,000 and ~121,600, rounds 2 * 2.80^2 = 15.7 up to 16
    and uses p1's variance in both arms.
    """
    if not 0 < p < 1 or rel_mde == 0 or not 0 < p * (1 + rel_mde) < 1:
        raise ValueError("need 0 < p < 1, rel_mde != 0 and 0 < p * (1 + rel_mde) < 1")
    if not 0 < power < 1 or not deff > 0:
        raise ValueError("need power in (0, 1) and deff > 0")
    p2 = p * (1 + rel_mde)
    var = p * (1 - p) + p2 * (1 - p2)
    n = (_z(1 - _alpha(alpha) / 2) + _z(power)) ** 2 * var / (p2 - p) ** 2
    return math.ceil(n * deff)


def binomial_ci(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson (exact) two-sided (1 - alpha) interval for a binomial proportion.

    For the week-9 A/A exit gate: a simulated false-positive rate is "within its binomial CI" when
    the nominal alpha lies inside binomial_ci(false_positives, replicates). The bounds solve
    P(X >= k; p_lo) = alpha / 2 and P(X <= k; p_hi) = alpha / 2 by bisection. It never
    undercovers, unlike the Wald interval, which near 0 or 1 can.
    """
    k, n = _whole(successes, "successes", 0), _whole(trials, "trials")
    if k > n:
        raise ValueError(f"successes ({k}) cannot exceed trials ({n})")
    tail = _alpha(alpha) / 2
    log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])

    def mass(lo: int, hi: int, p: float) -> float:
        """P(lo <= X <= hi) for X ~ Binomial(n, p), 0 < p < 1."""
        j = np.arange(lo, hi + 1)
        log_pmf = log_fact[n] - log_fact[j] - log_fact[n - j]
        log_pmf += j * math.log(p) + (n - j) * math.log1p(-p)
        return float(np.exp(log_pmf).sum())

    def solve(rising) -> float:
        """The p in (0, 1) where rising(p), which increases with p, crosses tail."""
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if mid in (lo, hi):
                break
            lo, hi = (mid, hi) if rising(mid) < tail else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: mass(k, n, p))  # P(X >= k) rises with p
    upper = 1.0 if k == n else solve(lambda p: -mass(0, k, p) + 2 * tail)  # P(X <= k) falls
    return lower, upper
