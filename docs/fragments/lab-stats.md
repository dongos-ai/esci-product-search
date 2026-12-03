## 2026-10-28: Statistics review fixes (agent-run, DONG)

### What changed

Two independent reviews of `src/esci_search/stats.py` found that the gates and the p-values disagreed, that small skewed or heavy-tailed slices ran anti-conservative, and that result objects could leak sealed per-query data. The fixes, all uncommitted at the time of these runs:

- **One rule for every comparison.**
  - Two bootstrap tests run on the same draws, and the comparison rejects only when both do. One is the shift test, which ignores skewness. The other is the equal-tailed studentized (bootstrap-t) test, which over-corrects when heavy tails make the sample's skewness noise.
  - The p-value is the larger of the two.
  - Every reported interval is that p-value's exact dual: the hull of the two tests' intervals.
  - Gates decide on the p-value, so a verdict, its p-value and its CI cannot disagree. A simultaneous CI that clears its null is always a Holm rejection.
- **Ties count as hits.** On a 0/1 metric, replicates sit exactly on a test's threshold, and rounding used to drop them at random. Near-ties now count, and the bounds move out by the same tolerance.
- **No draw-ordered replicates in results.**
  - The leak: with the seed and the cluster labels, B ≥ K replicates in draw order invert to per-cluster sums. Review 1 recovered every cluster's sealed differences to 1e-14.
  - The fix: results keep sorted draws privately, and `dataclasses.asdict` holds scalars only.
- **New functions.**
  - `slice_minus_overall`: the plan's slice-minus-overall differences, from joint draws.
  - `paired_ratio`: retained gain (L7 − L1)/(L6 − L1).
  - `binomial_ci`: Clopper–Pearson, for the week-9 A/A gate.
- **Latency CI.** `moving_block_bootstrap_quantile` now gives Woodruff's interval: q ± z·se_F on the CDF scale, with se_F from a moving block bootstrap of 1[x ≤ q̂], mapped back through the sample quantiles. It reports `n_eff`. Blocks are capped at n/10.
- **Smaller fixes.**
  - `seed_summary` never claims from fewer than 3 seeds.
  - Refused inputs: NaN, None and null cluster labels; CI levels B cannot resolve; impossible ICCs; misaligned shrinkage inputs; fractional blocks; alpha ≥ 0.5 in the margin helpers; non-finite SDs.
  - The chunk shrank from 2^20 to 2^16 draws, which keeps a chunk in cache.

### Calibration of the new rule (B = 999 unless stated)

| Setting | Datasets | Rejects at 5% | Notes |
|---|---|---|---|
| iid normal, n = 300 | 1,500 | 4.8% | coverage 95.2% |
| 100 / 400 / 1,600 clusters of 1–4, ICC 0.5 | 4,000 / 3,000 / 2,000 | 5.3% / 4.7% / 4.3% | |
| 20 / 50 / 100 clusters of geometric size (mean 5), ICC 0.5 | 3,000 each | 5.9% / 5.4% / 5.1% | the shift test alone: 9.7% / 7.9% / 6.1% (review 2) |
| Skewed 400-query slice (4.875% lose 0.3; skewness −4.2), exact over the failure count, B = 9,999 | — | superiority one side 1.24% (2.5%); NI at its margin 4.48% (5%) | old gates 4.48% and 7.58% |
| Heavy-tailed close-pair slices (16% ties, kurtosis 34), n = 100 / 200 / 300 | 4,000 each | 4.8% / 5.0% / 4.6% | old percentile CI excluded 0 in 6.95% at n = 100 |
| Dev L4 seed pairs (nDCG, sign-symmetrized), 100- and 200-query slices | 3,000 each | 4.4%–5.0% | old percentile CI excluded 0 in 5.7%–7.4% |

On the dev L4 seed pairs, the differences are over 4,068 queries:
- s1 − s2: SD 0.041, 17.2% exact ties, skewness −1.21, excess kurtosis 26.6.
- s2 − s3: SD 0.046, 17.0% exact ties, skewness 0.45, excess kurtosis 25.0.

**Sparse 0/1 cases (n = 8,956, B = 10,000):**
- 4 discordant queries, all one way: p = 0.074, and the gate fails (McNemar exact: 0.125). The old gate passed with p = 0.074 beside it. Before the tie fix, the new rule gave 0.044.
- 7 one-way wins: p = 0.0165 (exact sign test: 0.0156).
- NI with b ahead on 5 queries at a margin of 8.5/n: p = 0.126, and the gate fails.

### Latency-quantile coverage (n = 1,000, B = 2,000, 400 runs per cell; block 10 / block 50)

| Lag-1 autocorrelation of log latency | p50 | p95 | p99 |
|---|---|---|---|
| none | 96.0% / 93.0% | 95.5% / 93.2% | 94.0% / 93.2% |
| 0.5 | 95.0% / 93.5% | 93.8% / 92.2% | 91.5% / 91.0% |
| 0.8 | 86.5% / 90.5% | 87.5% / 90.0% | 89.0% / 89.7% |

On review 2's seeds, the share of intervals wholly below the truth fell:
- from 6.1% to 2.75% (p99, independent requests);
- from 11.3% / 9.5% to 4.5% / 4.0% (p95, autocorrelation 0.8).

### Runtime (n = 8,956, K = 8,800, B = 10,000, string labels; CPU, median of 5)

| Call | CPU |
|---|---|
| One paired comparison (`cluster_paired_bootstrap`, `superiority`, `noninferiority`) | 0.52–0.53 s |
| A family of 8 decisions | 4.3 s |
| B = 100,000 | 4.9 s |
| `slice_minus_overall` | 1.3 s |
| `paired_ratio` | 0.6 s |

### Tests

`uv run pytest tests/test_stats.py tests/test_stats_review1.py tests/test_stats_review2.py`: 107 passed in 65–80 s. The reviewers' defect tests pass unchanged, except one that asserted the study guide's false basic-interval claim, which now asserts the corrected claim. Tests that read draw-ordered replicates use the private hook `stats._paired_draws`, and tests that recounted the old definitions recount the new rule. `docs/study/stats.md` has the derivations and the full set of numbers.
