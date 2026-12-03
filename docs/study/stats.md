# Study guide: the statistics

`src/esci_search/stats.py` is the only implementation of the bootstrap, Holm, the MDD and TOST/NI in this project (`docs/architecture.md`). Every CI in the README, every family-read verdict and every row of the power table comes from it. Agents wrote it on 2026-10-28 at your request, which waived the plan's hand-write rule. This guide is the price of that waiver: you should be able to derive each formula on a whiteboard, say why each choice was made, and name what would break it.

The same day, two adversarial reviews broke the first version, and the module and this guide were revised. What changed:
- **Verdicts and p-values disagreed.** The gates read one interval while Holm read p-values from another. Now every interval is the dual of its own p-value (3.2, 3.3).
- **Small skewed or heavy-tailed slices ran anti-conservative.** A comparison now needs two bootstrap tests to agree (3.2).
- **Results carried replicates in draw order.** Those can be inverted to sealed per-query outputs; results now keep only sorted draws (section 4).
- **Smaller fixes.**
  - Two seeds no longer support a claim (3.8).
  - The latency CI is Woodruff's, with measured coverage (3.10).
  - Slice-minus-overall differences and ratios get joint-draw CIs (3.11).
  - Inputs that would mislead are refused (section 6).

Read it with the code open. Every number here was produced by the code or its tests (agent-run, 2026-10-28, on DONG, while other agents' jobs shared the CPU), unless it is credited to a review. Re-run them before quoting any of them.

## 1. What the module answers

| Question | Function | Plan |
|---|---|---|
| Is A better than B on the same queries, and by how much? | `cluster_paired_bootstrap`, `superiority` | 2.6, noise model and gates |
| One system's mean with a CI | `cluster_bootstrap_mean` | README tables |
| Is A worse than B by less than δ? | `noninferiority` | family 1, rows 4 and 5; the week-5 distillation gate |
| Are A and B equal within ±δ? | `tost` | family 1, row 7 (int8 vs fp32); the week-5 int8 gate |
| Which comparisons survive multiplicity? | `holm`, `simultaneous_ci_level`, `.ci()` on any result | family 1 (m = 8), family 2 (m ≤ 3), the slice family |
| How does a slice differ from the whole? | `slice_minus_overall` | 2.6, secondary slice family |
| What share of the teacher's gain does the student keep? | `paired_ratio` | 2.5, retained gain |
| Is a comparison worth running? | `mdd`, `mdd_multiplier`, `smallest_ni_margin`, `smallest_tost_margin`, `effective_sd` | the power table in `prereg.yaml` |
| Does a procedure-level effect hold across seeds? | `seed_summary` | 2.6, seeds |
| How optimistic were the dev numbers? | `shrinkage` | 2.6, reporting |
| A CI on p50/p95/p99 latency | `moving_block_bootstrap_quantile` | 2.7 |
| Design-doc sizing and the A/A check | `design_effect`, `delta_method_ratio`, `sample_size_two_proportions`, `binomial_ci` | 2.11 section 7, week 9 |

## 2. Conventions, and why

| Convention | Why |
|---|---|
| Paired: two aligned per-query arrays, resampled together | Query difficulty is the largest source of variance in per-query nDCG. It cancels in a[i] − b[i]; it does not cancel in two separate CIs |
| Resample clusters (the normalized query), not rows | Two queries with the same normalized string are one information need. Resampling them independently counts the same evidence twice and understates the variance (3.4) |
| `clusters` is a required argument; `None` means "each query is its own cluster" | The clustering decision is visible at every call site |
| The statistic is the query-weighted mean: replicate = Σ resampled sums / Σ resampled sizes | It varies the number the README reports, a mean over queries. The mean of cluster means is a different number (3.1) |
| B = 10,000 and seed 0 | Monte Carlo error is ~0.7% on the SE and ~0.0008 on a p-value near Holm's 0.00625 threshold. One comparison takes about 0.5 s of CPU at the test set's shape |
| A comparison runs two tests on the same draws and rejects only when both do | The shift test ignores skewness; the studentized test over-corrects under heavy tails. Each failed a review scenario that the other passed (3.2) |
| Every reported interval is the dual of its own p-value | A gate, its p-value and its CI cannot disagree, and a simultaneous CI that clears its null is a Holm rejection (3.3, 3.6) |
| p = (1 + hits) / (B + 1), and near-ties count as hits | p is never 0. On a 0/1 metric, replicates sit exactly on a threshold, and rounding must not decide them (3.3) |
| Gates decide on p-values; intervals are their duals | Holm needs p-values and the README prints intervals; one rule serves both |
| Rules are written once, for "higher is better"; `higher_is_better=False` mirrors them | Irrelevant@4 is lower-is-better. The difference and the CI stay in the metric's own units |
| Results hold summaries and sorted draws, never draws in draw order | Draws in order, with the seed and the cluster labels, invert to sealed per-cluster sums (section 4) |
| z quantiles from the stdlib's `statistics.NormalDist` | The core install is numpy, pyarrow and polars; scipy only arrives with the ML extras |
| Refuse rather than guess | A NaN metric is an evaluator bug. A NaN cluster label would pool unrelated queries into one cluster. A "99.375%" interval from 99 draws is just their minimum and maximum. Section 6 lists every refusal |

## 3. Derivations

### 3.1 The paired cluster bootstrap

Let d_i = a_i − b_i for query i = 1..n, and let the queries fall into K clusters. Cluster c has n_c queries and sum S_c = Σ_{i∈c} d_i. The estimate is

```
d̄ = Σ_i d_i / n = Σ_c S_c / Σ_c n_c
```

One replicate draws K cluster ids c_1..c_K uniformly with replacement and computes

```
d̄* = Σ_j S_{c_j} / Σ_j n_{c_j}
```

Let W_c be the number of times cluster c was drawn. Then W ~ Multinomial(K; 1/K, ..., 1/K) and d̄* = Σ_c W_c S_c / Σ_c W_c n_c, the textbook cluster bootstrap of a ratio-of-sums mean. The code computes the first form directly (section 4).

Each replicate also gets its own standard error: the cluster-robust formula of 3.4, applied to the drawn clusters.

```
se*² = K/(K − 1) · Σ_j (S_{c_j} − n_{c_j} d̄*)² / (Σ_j n_{c_j})²
```

The studentized test (3.2, 3.3) divides by it.

**Why pair.** Var(ā − b̄) = Var(ā) + Var(b̄) − 2 Cov(ā, b̄). Two rankers on the same queries are strongly correlated: a query that is hard for one is usually hard for the other. As an illustration (not a measurement), per-query SDs of 0.12 with correlation 0.8 give a paired SD of 0.12 · √(2 · 0.2) = 0.076. Comparing two unpaired CIs behaves like an SD of 0.12 · √2 = 0.17. Measure the correlation on dev before you quote a ratio.

**Why a ratio of sums, not a mean of cluster means.** The bootstrap has to vary the number you report, and the README reports a mean over queries. The two estimands differ whenever cluster size correlates with the metric. In `test_bootstrap_targets_the_query_weighted_mean`, the query mean is 0.90 and the mean of cluster means is 0.50. A bootstrap that averaged cluster means would centre its CI on the wrong number.

**What clustering does on this data.** On train and dev, no two queries share a normalized string: train has 16,820 queries and 16,820 distinct strings, dev 4,068 and 4,068. So on dev the cluster bootstrap is the query-level bootstrap with relabeled queries. The brief for this module says to expect about 8,800 clusters on the 8,956 test queries; I did not open the test files to check. Exact-string clustering does not merge near-duplicates such as "iphone 12 case" and "iphone 12 cases". If pushed, run a sensitivity check with a coarser key (stemmed, sorted tokens) and report whether any verdict flips.

### 3.2 Two tests, one interval

**What went wrong in the first version.** The gates read the percentile interval [q_lo, q_hi] of the replicates, while Holm read the shift p-value. Those are duals of different intervals, so they disagreed in both directions, and not within Monte Carlo error (review 1, on n = 8,956):
- L7 removes an Irrelevant result from 4 queries' top 4 and adds none. The 95% percentile CI was (−8/n, −1/n), so the superiority gate passed. But the p-value was 0.074, so Holm, even in a family of one, did not reject. McNemar's exact test gives 0.125.
- b wins on 5 queries and a on none, margin 8.5/n. Non-inferiority failed (90% lower bound −9/n), but its p-value was 0.043.

**Neither single bootstrap test holds on small slices.** Two shapes, both realistic here:
- **Skewed: rare large losses**, the failure non-inferiority exists to catch. On a 400-query slice, 4.875% of queries lose 0.3 and the rest gain 0.015, so the mean is exactly 0 and the skewness −4.2. Each sample is fixed by its failure count, so summing the gates' verdicts over the binomial count gives exact null rejection rates.
- **Heavy-tailed and symmetric: two seeds of one recipe.** 16% exact ties, 79% small moves and 5% large ones (excess kurtosis 34), shaped like the dev L4 seed-pair differences. The null holds exactly because the two systems are exchangeable.

| Rule | Skewed slice: superiority, one side (nominal 2.5%) | Skewed slice: NI at its margin (5%) | Heavy-tailed 100-query slices: two-sided (5%) |
|---|---|---|---|
| Percentile interval (the first version's gates) | 4.48% | 7.58% | 6.95% |
| Shift test (the first version's p-values) | 4.48% | 7.58% | 4.47% |
| Studentized, symmetric (Sakai's two-sided form) | 4.48% | n/a | 1.73% |
| Studentized, equal-tailed | 1.24% | 4.48% | 10.07% |
| **Both must reject (the module)** | **1.24%** | **4.48%** | **4.42%** |

Skewed-slice rates are exact, at B = 9,999. The first two rows are review 1's numbers; the rest use the same draws. Heavy-tailed rates come from review 2's stream of 6,000 slices at B = 999.

**Why each test fails.**
- **The shift test** centres the bootstrap distribution on the null and reads its tails. A slice that happens to hold few of the rare losses has a high estimate and a low bootstrap SE at the same time, because the variance comes from the losses. The test cannot see that link, so it rejects too often on the good side.
- **The studentized test** divides each replicate by its own SE, which builds that link in. This is the bootstrap-t, which is second-order accurate (Hall 1992). But it corrects for the skewness of the sample at hand. With 5 large moves among 100 queries, the signs of those 5 set the sample's skewness. When the population is symmetric that skewness is noise, and the test over-corrects: 4.88% and 5.18% in the two tails, against 2.5%.

So the module runs both tests on the same draws and rejects only when both reject: p = max(p_shift, p_studentized). Rejecting needs both, so the rule's size is at most the smaller of the two tests' sizes, whichever regime the data is in. The reported interval is the hull of the two tests' intervals. It excludes a value exactly when both tests reject it (3.3).

**The same holds on real dev data.** Take the L4 seed-pair nDCG differences on dev (4,068 queries, 17% exact ties, excess kurtosis 25 to 27), give each a random sign so the null holds exactly, and draw slices (3,000 per row, B = 999):

| Pair | Slice | The rule rejects | One side (2.5%) | Old percentile CI excluded 0 |
|---|---|---|---|---|
| s1 − s2 (skewness −1.2) | 100 queries | 4.37% | 2.37% | 6.67% |
| s1 − s2 | 200 queries | 4.43% | 1.73% | 5.67% |
| s2 − s3 (skewness 0.45) | 100 queries | 5.03% | 2.80% | 7.37% |
| s2 − s3 | 200 queries | 4.63% | 2.47% | 6.07% |

**What it costs.** Under normal data the two tests nearly agree, so taking the larger p loses little:
- **iid, 300 queries, 1,500 nulls:** coverage 95.2% (1.8% of intervals above 0, 3.0% below), P(p ≤ 0.05) = 4.8%.
- **Clusters of 1 to 4 at ICC 0.5:** coverage 94.7% at 100 clusters, 95.3% at 400 and 95.7% at 1,600.
- **Power at the planning points of 3.7** (iid, 300 queries): within 0.8 ± 0.06 for superiority, NI and TOST (review 2's test).
- **Calibration:** the p-values are a little conservative in the middle of their range. On review 2's clustered stream, their distribution sits within 0.021 of the normal-theory z-test's, never more than 0.0097 on the liberal side.

**It also fixed few clusters.** With 20 clusters of geometric size (mean 5) at ICC 0.5, the shift test alone rejected 9.7% of nulls (review 2). The rule rejects 5.9%, 5.4% at 50 clusters and 5.1% at 100 (3,000 nulls each).

**The criterion is skewness against the number of clusters, not the query count.** The first version said the percentile interval was fine above about 100 queries. That was the wrong criterion. An interval that ignores skewness misplaces each tail by an amount that scales with |γ|/√K, where γ is the skewness of the per-cluster differences. On the skewed slice, review 1 measured the first version's one-tail rate exactly; its gates and its shift p-values gave the same numbers. The rule's rate comes from the same exact computation:

| Slice size | \|γ\|/√K | First version, one tail (2.5%) | The rule |
|---|---|---|---|
| 400 | 0.21 | 4.48% | 1.24% |
| 1,000 | 0.13 | 3.43% | 2.18% |
| 2,000 | 0.09 | 2.79% | 2.15% |

Every result reports `skewness`. When |γ|/√K is above about 0.1, say so beside any one-sided claim, even though the rule holds its level in every case measured here.

**What it does not fix: a 0/1 metric with a handful of discordant queries on one side.** The bootstrap world then has no discordance of the other sign, so no bootstrap test is exact:
- 4 discordant queries of 8,956: the rule gives p = 0.074, against 0.125 from McNemar's exact test.
- 7 discordant queries: 0.0165, against 0.0156.

As a rule of thumb, report an exact sign test beside it when fewer than about 20 queries are discordant.

### 3.3 The p-values and their dual intervals

Write se = sd_d / √n for the estimate's cluster-robust SE (3.4). For replicate b, write δ_b = d̄*_b − d̄ for its deviation and t*_b = δ_b / se*_b for its pivot.

Two-sided, H0: Δ = θ0:

```
shift:        p_s = (1 + #{ |δ_b| ≥ |d̄ − θ0| }) / (B + 1)
studentized:  p_t = 2 (1 + min(#{ t*_b ≥ t }, #{ t*_b ≤ t })) / (B + 1),   t = (d̄ − θ0) / se
reported:     p   = min(1, max(p_s, p_t))
```

One-sided, H0: Δ ≤ θ0 (non-inferiority uses θ0 = −δ):

```
p = max( (1 + #{ δ_b ≥ d̄ − θ0 }) / (B + 1),  (1 + #{ t*_b ≥ t }) / (B + 1) )
```

and its mirror image for H0: Δ ≥ θ0.

**Hall & Wilson's two guidelines** (1991):
1. Resample from a world where the null holds. The shift test re-centres the draws on θ0, since d̄* − d̄ + θ0 has the estimate's spread around θ0.
2. Use a pivotal statistic. The studentized test compares t with the replicates' own t*.

The first version followed only the first guideline, and the first version of this guide wrongly called it "Sakai's IR bootstrap test in another form". Sakai (2006) follows the second: his test is studentized, two-sided and symmetric, #{|t*| ≥ |t|} on shifted data. The module's studentized half is equal-tailed instead, because the gates are one-sided claims, and the symmetric form put 4.48% in one tail of the skewed slice (3.2).

**Why the +1.** It counts the observed data as one more draw. For an exact Monte Carlo test, such as a permutation test, that makes P(p ≤ α) ≤ α hold at any B (Davison & Hinkley 1997, ch. 4). A bootstrap test is not exact: its validity is asymptotic in the number of clusters. Here the +1 does two smaller things: it keeps p above 0, and it offsets a little Monte Carlo error. The floor is 2/(B + 1) for a two-sided p-value (the studentized half doubles its tail) and 1/(B + 1) for a one-sided one. The +1 does not make a small slice valid: the skewed slice's shift test rejected 4.48% at a nominal 2.5% with the +1 in place.

**Duality.** Each p-value is a count that crosses α at an order statistic, so each test has an exact dual interval. Let j be the largest integer with j/(B + 1) ≤ α, and j2 the largest with 2·j2/(B + 1) ≤ α. The module finds both with the same floating-point comparison the p-value makes, so the two can never disagree by rounding.

| Test | Rejects θ0 at α exactly when θ0 lies outside |
|---|---|
| Shift, two-sided | d̄ ± (j-th largest \|δ_b\|): the symmetric interval |
| Shift, one-sided, H0: Δ ≤ θ0 | [d̄ − (j-th largest δ_b), ∞): the basic interval's lower end |
| Studentized, two-sided | [d̄ − se · (j2-th largest t*), d̄ − se · (j2-th smallest t*)] |
| Studentized, one-sided, H0: Δ ≤ θ0 | [d̄ − se · (j-th largest t*), ∞) |

The reported interval is the hull of the two tests' intervals. Both contain d̄: the shift interval always does, and the studentized one does unless more than 1 − α/2 of the pivots share a sign, which a mean's replicates do not do. So the hull is their union, and it excludes θ0 exactly when both tests reject θ0. The first version of this guide said the shift p-value was "the exact dual of the basic interval". That holds for the one-sided p-values only. The two-sided shift p-value is the dual of the symmetric interval; review 2 checked this on 40 designs.

**Ties.** On a 0/1 metric a replicate can sit exactly on a threshold in real arithmetic. With F discordant queries, a replicate that draws none of them deviates by exactly −d̄, and one that draws 2F deviates by exactly +d̄. Rounding then decides whether it counts. On 4 discordant queries of 8,956, that moved the two-sided p from 0.074 to 0.044 and flipped the gate. It turned up while measuring the first draft of this fix; the first version counted its hits the same way, so it was exposed in principle too. The fix:
- Near-ties count as hits: within 10⁻¹⁰ of the widest deviation, or 10⁻⁹ on the pivot scale.
- Every bound moves out by the same amount, so the duality stays exact.
- `test_exact_ties_on_a_discrete_metric_count_as_hits` counts the drawn discordant queries in integers, so floating point cannot hide a dropped replicate.

**Degenerate replicates.** A replicate that drew only clusters with identical residuals has se* = 0. Its pivot is ±∞, or 0 if its deviation is also 0; it is never a ratio of rounding errors. With few discordant queries this can make the studentized interval unbounded at a fine level, such as the 99.375% interval of a comparison with 4 discordant queries. That is the honest answer: those draws cannot bound the difference.

**Monte Carlo error.** The SE of a bootstrap p-value is about √(p(1 − p) / B). At Holm's first threshold for m = 8, 0.00625, that is 0.0008, or 13% relative. Rerun a p-value that lands within about 0.002 of a threshold at B = 100,000, which took 4.9 s of CPU. B controls only the Monte Carlo error; n sets the statistical uncertainty.

### 3.4 The cluster-aware SD_d

The MDD formula assumes SE = SD_d / √n, which holds only for independent queries. Treat clusters as the independent units instead. With n fixed, d̄ = Σ_c S_c / n, so

```
Var(d̄) = Σ_c Var(S_c) / n²   ≈   K/(K−1) · Σ_c (S_c − n_c d̄)² / n²
```

This is the cluster-robust ("sandwich") variance with the usual small-sample factor. `effective_sd` returns √n times its square root, the SD an iid sample would need to have the same SE:

```
sd_eff² = K/(K−1) · Σ_c (S_c − n_c d̄)² / n
```

Two checks:
- With singleton clusters it is exactly the sample SD (ddof = 1).
- With clusters of m queries and intra-cluster correlation ρ, Var(S_c) = m σ² (1 + (m − 1) ρ), so sd_eff² / σ² tends to 1 + (m − 1) ρ, the design effect. Measured: 2.47 against 2.5 for m = 4, ρ = 0.5.

`PairedBootstrap.sd_d` is this number: the "realized SD_d" the plan reports after each read. sd_d/√n is also the se that the studentized test divides by, and each replicate's se* is the same formula on its drawn clusters.

### 3.5 Superiority, non-inferiority, TOST

Write Δ for the true mean difference, oriented so that bigger is better.

| Test | H0 | Passes at α = 0.05 when | Read as an interval | p-value for Holm |
|---|---|---|---|---|
| `superiority` | Δ = 0 | p ≤ α and d̄ > 0 | the two-sided 95% interval clears 0 | two-sided |
| `noninferiority(δ)` | Δ ≤ −δ | p ≤ α | the one-sided 95% lower bound clears −δ; it is the low end of the reported 90% interval | one-sided, at −δ |
| `tost(δ)` | \|Δ\| ≥ δ | the larger one-sided p ≤ α | the reported 90% interval lies inside (−δ, δ) | the larger one-sided p |

**Superiority.** A two-sided 95% CI that clears 0 on the good side is a one-sided claim at 2.5%. That is the usual convention, and it is the plan's "paired CI excludes 0". The studentized half of the rule keeps that one tail near 2.5% when the differences are skewed (3.2). The p-value is two-sided, so a significant result on the wrong side is a significant loss, not a pass. In a Holm family, a superiority row passes when its adjusted p ≤ α and the difference is on a's side.

**Non-inferiority** is one-sided by nature: a is not worse than b by δ or more. A level-α one-sided test reads the one-sided (1 − α) lower bound, which is the lower end of the two-sided (1 − 2α) CI: the 90% CI at α = 0.05. Regulatory practice (ICH E9) holds NI to the same one-sided 2.5% as superiority, which reads the 95% CI; that is `noninferiority(..., alpha=0.025)`. Either is defensible. What matters is that `prereg.yaml` says which one you use.

**TOST at level α reads a (1 − 2α) CI and still has size α.** H0 is the union of H0−: Δ ≤ −δ and H0+: Δ ≥ δ, and TOST claims equivalence only when both one-sided tests reject at α. If the truth lies in H0−, a false claim needs the lower test to reject wrongly, which happens with probability at most α. The same holds in H0+. So the size is α, not 2α: TOST is an intersection-union test (Berger 1982). Each one-sided test at α is a one-sided (1 − α) bound, and the two bounds together form a (1 − 2α) interval.

**Lower-is-better metrics.** `higher_is_better=False` negates the differences, applies the same rules, then mirrors the estimate, the CI and the skewness back. In the orientation test, a 0.004 cut in the Irrelevant@4 rate reads diff = −0.004 with a CI of (−0.00462, −0.00338), and `passed=True`.

**Constructed cases from the tests** (n = 4,000 and SD 0.02, so SE = 0.000316):

| True diff | superiority, 95% CI | NI at δ = 0.002, 90% CI | TOST at δ = 0.002 |
|---|---|---|---|
| +0.004 | pass, (0.00338, 0.00462) | pass, (0.00348, 0.00451) | fail: CI outside ±0.002 |
| 0 | fail, (−0.00062, 0.00062) | pass, (−0.00052, 0.00051) | pass |
| −0.004 | fail, (−0.00462, −0.00338) | fail, (−0.00452, −0.00349) | fail |

`test_each_decision_reads_its_documented_ci_level` sets SE = 0.001 and δ = 0.0018:
- NI's 90% lower bound is −0.00162, so it passes at α = 0.05. Its 95% bound is −0.00192, so it fails at α = 0.025.
- Superiority at a true difference of 0.0018 has p = 0.070: it fails at α = 0.05 and passes at α = 0.10.

`test_every_verdict_agrees_with_its_p_value_and_its_interval` checks these readings on 24 designs:
- normal with clusters, skewed, heavy-tailed, and sparse 0/1;
- both orientations;
- two alphas and three margins;
- other levels through `.ci()`.

**Never "below the MDD, so equal."** A non-significant difference is absence of evidence. Equality is claimed only by TOST at a pre-registered margin.

### 3.6 Holm, and the simultaneous CIs

Sort the m p-values, p_(1) ≤ ... ≤ p_(m), and step down. Reject H_(1) if p_(1) ≤ α/m, then H_(2) if p_(2) ≤ α/(m − 1), and so on, stopping at the first failure. The adjusted p-values give the same verdicts through "adjusted ≤ α":

```
p̃_(j) = min(1, max_{i ≤ j} (m − i + 1) · p_(i))
```

The running max is what makes it step-down: no hypothesis can be rejected after an earlier one survived.

**Hand-worked** (`test_holm_hand_worked`), with p = (0.01, 0.04, 0.03, 0.005):
1. Sorted: 0.005, 0.01, 0.03, 0.04. Multipliers 4, 3, 2, 1. Products 0.02, 0.03, 0.06, 0.04.
2. Running max: 0.02, 0.03, 0.06, 0.06.
3. Back in input order: (0.03, 0.06, 0.06, 0.02).
4. At α = 0.05, H4 and H1 are rejected. H3 fails (0.03 > 0.05/2), so H2 is never tested.

**Why it controls the family-wise error rate, with no independence assumption.** Suppose m0 of the hypotheses are true, and take the true one with the smallest p-value. Holm can reject it only after rejecting everything sorted before it, and at most m − m0 false hypotheses can come before it. So it is tested at a threshold of at most α/m0. A false rejection therefore needs the smallest true-null p-value to be ≤ α/m0, which by the union bound has probability at most m0 · α/m0 = α.

**Why Holm and not something else:**
- Holm is uniformly more powerful than Bonferroni, under the same (absent) assumptions.
- Hochberg is more powerful still, but it needs independence or positive dependence (PRDS). Our 8 comparisons share systems and queries, and the gain would be small.
- Benjamini–Hochberg controls the false discovery rate, which is the wrong target for a launch family, where one false claim is one too many.

**Simultaneous CIs.** `simultaneous_ci_level(m) = 1 − α/m` is 99.375% for m = 8, the plan's "99.4%". Read every row's interval at that level with `.ci(level)`, NI and TOST rows included. It gives two guarantees.

**1. Joint coverage.** Each row's interval covers with probability at least 1 − α/m, so all m cover together with probability at least 1 − α (Bonferroni). The first version reported NI and TOST rows at 98.75% (1 − 2α/m). With five rows at 0.625% and three at 1.25%, the union bound then gave only 93.1%. Review 2's simulation of a family-1-shaped null measured 94.1%.

**2. Holm consistency.** Every interval is the dual of its row's p-value:
- A superiority or two-sided interval at 1 − α/m that clears 0 means p ≤ α/m.
- An NI or TOST row's interval at that level is equal-tailed, so each end is a one-sided 1 − α/(2m) bound. If it clears the margin, p ≤ α/(2m).

Either way, p is at or below Holm's strictest threshold, α/m, so Holm rejects the row. `test_a_simultaneous_ci_that_clears_its_null_is_a_holm_rejection` checks this on 96 rows. The first version made the same claim, and it was false: its intervals were percentile intervals, and review 1 found a 99.375% interval at (1/n, 15/n) beside p = 0.0165 and a Holm-adjusted 0.132.

**The converse fails.** Holm's later steps use α/(m − 1), α/(m − 2) and so on, so Holm can reject a row whose simultaneous interval still touches its null. Report both: the adjusted p decides, and the interval shows the size. Exactly Holm-compatible intervals exist (Strassburger & Bretz 2008), but for most rejected hypotheses they collapse to the bound 0.

**Resolution at B = 10,000.** Each studentized tail of a 99.375% interval rests on 31 draws, and the shift half on 62. Measured at n = 8,956, its width is 1.36 to 1.40 times the 95% width, against 1.395 from normal theory. A level that B cannot resolve raises an error: at B = 99, the 99.375% interval would be the extreme draws.

**Across both families**, family 1 at 0.05 and family 2 at 0.05 give a family-wise error of at most 0.10 by the union bound, as the plan states.

### 3.7 The MDD and the smallest resolvable margins

The MDD is the true difference that a two-sided level-α/m test detects with power 1 − β. With se = SD_d / √n, d̄ ~ N(Δ, se²), and the test rejects when |d̄| > z* · se with z* = z_{1−α/(2m)}. The power at Δ > 0 is

```
P(d̄ > z* se) + P(d̄ < −z* se) = Φ(Δ/se − z*) + Φ(−Δ/se − z*)
```

The second term is below 1e-6 at the MDD, so drop it, set Φ(Δ/se − z*) = 1 − β and solve:

```
MDD = (z_{1−α/(2m)} + z_{1−β}) · SD_d / √n
```

| m | z_{1−α/(2m)} | Multiplier at 80% power | Plan |
|---|---|---|---|
| 1 | 1.9600 | 2.8016 | 2.80 |
| 3 | 2.3940 | 3.2356 | 3.24 |
| 8 | 2.7344 | 3.5760 | 3.58 |

A "Holm-adjusted" MDD uses Holm's first and strictest step, α/m, which is Bonferroni's. Every later step is easier, so the table is conservative.

**Non-inferiority**, with true Δ = 0 and a one-sided test at α/m. The test passes when d̄ − z_{1−α/m} · se > −δ, so its power is Φ(δ/se − z_{1−α/m}). Setting that to 1 − β:

```
δ_min(NI) = (z_{1−α/m} + z_{1−β}) · SD_d / √n
```

**TOST**, with true Δ = 0. Both one-sided tests pass when |d̄| < δ − z_{1−α/m} · se, which has probability 2Φ(δ/se − z_{1−α/m}) − 1. Setting that to 1 − β gives the (1 + power)/2 quantile:

```
δ_min(TOST) = (z_{1−α/m} + z_{1−β/2}) · SD_d / √n
```

`test_power_formulas_deliver_the_stated_power` plugs each margin back into these expressions and gets 0.8 to 1e-9. These are normal-theory numbers. The bootstrap rule is a little more conservative, but review 2's planning test measured its power within 0.8 ± 0.06 at each formula's operating point.

At n = 8,956 and SD_d = 0.05, where se = 0.000528:

| m | MDD | δ_min, NI | δ_min, TOST |
|---|---|---|---|
| 1 | 0.00148 | 0.00131 | 0.00155 |
| 3 | 0.00171 | 0.00157 | 0.00180 |
| 8 | 0.00189 | 0.00176 | 0.00200 |

**What this means for the plan's margins.** Each margin is checked where the plan actually tests it. With the plan's L6 − L1 ≈ 0.06 (est.), δ_total ≈ 0.006, δ_distill ≈ 0.0045 and δ_int8 ≈ 0.0015:

| Comparison | Where it is tested | n, m | Margin | Needs SD_d ≤ |
|---|---|---|---|---|
| int8 vs fp32, TOST | week-5 dev gate | 4,068, 1 | δ_int8 | 0.0327 |
| int8 vs fp32, TOST | family 1, row 7 | 8,956, 8 | δ_int8 | 0.0376 |
| student vs teacher, NI | week-5 dev gate | 4,068, 1 | δ_distill | 0.1154 |
| L7 vs L6 and L7 vs L4, NI | family 1, rows 4 and 5 | 8,956, 8 | δ_total | 0.170 |

- The plan's "smallest resolvable NI margin ≈ 0.0013 at SD_d = 0.05" is the m = 1 value on test.
- The binding int8 constraint is the dev gate. SD_d(int8 − fp32) must be ≤ 0.033 on dev before the TOST has 80% power, tighter than family 1's 0.038. That is likely, because two copies of one model differ per query far less than two different models do, but measure it on dev before committing δ_int8.
- δ_distill only gates on dev (plan 2.8, week 5). Family 1's NI rows use δ_total.

The MDD decides whether a comparison is worth running. It never decides a result.

### 3.8 The seed rule

The plan: "≥ 3 seeds per arm for every procedure-level claim"; claim an effect only if its sign holds across seeds and |mean| > 2 seed-SEs, with se = sd/√k. `seed_summary` returns `claim=True` only with k ≥ 3. Two seeds still get a mean and an SD. The first version let two seeds claim. With one degree of freedom, pure noise passes |t| > 2 with probability 1 − 2·atan(2)/π = 29.5%; the reviews simulated 29.2% and 29.4%.

Two facts to know:
- **At k = 3 the sign condition adds nothing.** One seed of the opposite sign caps |t| = |mean|/se at k − 1, which is 2 when k = 3, so |t| > 2 already forces a consistent sign. Proof: with seed v of the opposite sign and the other two placed as favourably as possible, s² ≥ (3/4)(mean − v)² ≥ (3/4) mean², so t² = 3 mean²/s² ≤ 4. The test checks this on 2,000 random triples. At k = 5 the condition does bite: [0.012, 0.010, 0.011, 0.013, −0.001] has |t| = 3.5 and still fails.
- **It is a screen, not a test.** On pure noise with 3 seeds it fires 18.4% of the time (P(|t₂| > 2) = 0.184). With a true effect of one seed-SD it fires only 51% of the time. With 5 seeds the two rates are 5.9% and 41%. (One million simulated seed sets each.)

The seed spread is not in the test-set CI. On test the plan scores the pre-registered median-dev seed, so that CI is conditional on one checkpoint. Say so.

### 3.9 Dev-to-test shrinkage

shrinkage = dev − test. Configurations were picked on dev, so their dev numbers carry selection optimism: the best of N noisy estimates is biased upward (the winner's curse). Test numbers carry none.

Dev and test are also different query samples of different difficulty, so the raw difference mixes the two effects. The clean column uses gains over a reference that selected nothing, such as closed-form random or a zero-shot anchor. Compute shrinkage(dev_gain, test_gain); then shrinkage / dev_gain is the share of the dev gain lost on test. Report it beside the number of dev configurations tried. The two inputs must have the same shape: one test value is never broadcast against several dev values.

### 3.10 Latency quantiles: Woodruff's interval with a moving-block SE

Latency samples are autocorrelated: a GC pause, a noisy neighbour or a thermal step slows a run of consecutive requests. An iid bootstrap treats them as independent and understates the uncertainty.

**What failed.** The first version took the percentile interval of block-bootstrapped quantiles. Review 2 measured it at the plan's 1,000 requests per level:
- On independent requests, the interval fell entirely below the true p99 in 6.1% of runs, against a nominal 2.5%.
- On log-AR(1) latencies with lag-1 correlation φ = 0.8, it covered the p95 in 85% of runs with the default block and 89% with block 50.

A sample p99 from 1,000 requests rests on about 10 exceedances, so resampled quantiles are lumpy. Lengthening the block, which the first version's docstring advised, made it worse.

**The interval** (Woodruff 1952) works on the CDF scale, where the estimator is a mean:
1. q̂ = the sample quantile.
2. F̂ = the fraction of samples at or below q̂: the mean of the indicator 1[x_t ≤ q̂].
3. se_F = the moving-block bootstrap SE of that fraction (Künsch 1989). Each replicate takes ⌈n/ℓ⌉ blocks of ℓ consecutive indicators, with starts uniform over the n − ℓ + 1 possible, truncated to n, so a burst of slow requests stays together.
4. The interval is [Q(q − z·se_F), Q(q + z·se_F)], with Q the sample's quantile function.

This is the order-statistic (binomial) interval with an effective-sample-size correction. For independent requests se_F = √(q(1 − q)/n), and the interval reads off the order statistics a binomial would give. The result reports two more numbers:
- `se` = (hi − lo)/(2z).
- `n_eff` = q(1 − q)/se_F², the number of independent requests that would pin the quantile as well.

**Measured coverage** at n = 1,000 and B = 2,000, with 400 runs per cell. Latencies are log-AR(1), and φ is the lag-1 autocorrelation of log latency. Each cell gives the coverage at the default block (10) and at block 50:

| Autocorrelation | p50 | p95 | p99 | median n_eff for p95 |
|---|---|---|---|---|
| none | 96.0% / 93.0% | 95.5% / 93.2% | 94.0% / 93.2% | about 1,000 |
| φ = 0.5 | 95.0% / 93.5% | 93.8% / 92.2% | 91.5% / 91.0% | 650 |
| φ = 0.8 | 86.5% / 90.5% | 87.5% / 90.0% | 89.0% / 89.7% | 300 to 340 |

On review 2's own seeds, the share of runs whose interval lies wholly below the truth fell:
- from 6.1% to 2.75% (p99, independent requests);
- from 11.3% and 9.5% to 4.5% and 4.0% (p95, φ = 0.8, block 10 and block 50).

What to take from the table:
- **Independent or mildly correlated requests:** it holds 94% to 96%.
- **φ = 0.8:** it covers 87% to 90%, because 1,000 strongly correlated requests carry the information of about 300. A longer block helps there (block 50 gained 3 to 4 points) but costs 2 to 3 points on independent requests.
- **A data-driven block did not help.** Politis & White (2004), run on the indicator series, picked short blocks.
- **So measure φ on the host,** and quote the CI with the coverage measured at that φ. More requests per level help where blocks cannot.
- **Blocks are capped at n/10,** so every replicate has at least 10 blocks. Review 2 found that a block of n gave a zero-width "95%" interval, and on independent requests the p50 coverage fell to 32% at block 900.

**Block length and the SE.** Measured on φ = 0.8, n = 2,000 and the p95, over 60 series, as the mean reported SE over the true SD:

| Block | 1 (iid) | 13 (default) | 25 | 50 | 100 |
|---|---|---|---|---|---|
| SE / true SD | 0.48 | 0.89 | 0.95 | 0.97 | 0.96 |

**Quantile caveats.**
- The plan's 1,000 requests per load level suffice for a p95 interval on independent requests, but are thin for p99 under strong autocorrelation.
- The CI covers only this run on this host. Day-to-day variation is a separate source, and the 1-day MVP does not measure it.

### 3.11 A slice against the whole, and ratios: joint draws

**Slice minus overall.** The plan's secondary slice family reports "slice-minus-overall differences with CIs". With x per query (one system's metric, or a paired difference a − b) and S the slice:

```
θ = Σ_{i∈S} x_i / n_S − Σ_i x_i / n
```

Both means must come from the same resample. Two separate bootstraps cannot be differenced: the slice alone has its own cluster codes, so its draws are unrelated to the full set's. Take a slice holding a share f of n iid queries with variance σ²:
- **Separate bootstraps** add the variances: Var(x̄_S) + Var(x̄) = σ²(1 + f)/(f n).
- **The joint difference** is (1 − f)(x̄_S − x̄_rest), with variance σ²(1 − f)/(f n).

So the separate SE is too large by √((1 + f)/(1 − f)): 1.08 for an 8% slice the size of the negation slice, and 1.26 for a 23% slice. `test_slice_minus_overall_has_the_joint_se_not_the_sum_of_two` measures the joint one within 5%.

`slice_minus_overall` resamples clusters once per replicate and recomputes both means. Its studentized half needs each replicate's SE, which comes from the linearization per cluster c:

```
e_c = (A_c − x̄_S M_c) / Σ M  −  (S_c − x̄ N_c) / Σ N        se² = K/(K − 1) · Σ_c e_c²
```

Here A_c and M_c are cluster c's sum and count over its slice queries, and S_c and N_c over all its queries; a cluster may straddle the slice. The slice must span at least 20 clusters, because otherwise some of 10,000 resamples would miss it entirely (probability e^{−K_S} each). A literal loop over the drawn clusters rebuilds every replicate and its SE.

**Retained gain.** (L7 − L1)/(L6 − L1) is a ratio of two paired differences on the same queries: `paired_ratio(l7, l1, l6, l1, q)`.
- **Estimate.** The two means' 1/n cancels, so θ = Σu/Σv with u = l7 − l1 and v = l6 − l1, and each replicate recomputes both sums.
- **Linearization.** e_c = (U_c − θ V_c)/ΣV, the delta method of 3.12.
- **Bounded only away from 0.** A ratio is bounded only when its denominator is clearly away from 0 (Fieller 1954), so the function refuses a denominator within 4 SEs of 0. On test, with the plan's estimates L6 − L1 ≈ 0.06 and SD_d between 0.05 and 0.10 (neither measured yet), the denominator would sit 57 to 114 SEs out. `den_z` reports the real number.
- **One-sided claims.** For a claim such as "retained gain ≥ 0.75 at 5%", read the lower end of `ci(0.90)`.

### 3.12 Design-doc formulas

**Design effect (Kish).** Take n units in clusters of size m with intra-cluster correlation ρ. A cluster mean has variance σ²(1 + (m − 1)ρ)/m, so the overall mean has variance σ²(1 + (m − 1)ρ)/n, which is the iid variance times deff = 1 + (m − 1)ρ. With unequal sizes, use the size-weighted mean size, Σm²/Σm. An ICC lies in [−1/(m − 1), 1], and `design_effect` refuses anything outside that range: design_effect(4, −0.5) would be −0.5, a negative variance.

**Delta method for a ratio metric** (Deng, Knoblich & Lu 2018). Users are randomized; sessions or searches are analyzed. Per user c, let X_c = Σ num and Y_c = Σ den, so R = X̄/Ȳ. A first-order Taylor expansion around the means gives

```
R − r ≈ (X̄ − r Ȳ) / μ_Y     so     Var(R) ≈ Var(X − r Y) / (K μ_Y²)
```

which expands to [Var(X) − 2r Cov(X, Y) + r² Var(Y)] / (K μ_Y²).

I simulated 4,000 datasets of 1,000 users. Each user had 1 + Poisson(3) sessions and a persistent Beta(0.25, 2.25) conversion propensity, which gives ICC 0.286, a size-weighted mean size of 4.75 and deff = 2.07. Results:
- The delta-method RMS SE was 0.00683 against a true SD of 0.00678 (1.008×).
- The naive per-session SE was 0.699× the truth; the design effect predicts 1/√2.07 = 0.695. Deng et al. report 42% low in their own simulation.
- The A/A false-positive rate at 5% was 4.3% with the delta method and 17.3% with the naive SE, which is exactly the P(|Z| > 1.96/√2.07) = 17.3% predicted.

**Sample size for two proportions**, per arm, two-sided:

```
n = (z_{1−α/2} + z_{1−β})² · [p1(1 − p1) + p2(1 − p2)] / (p2 − p1)²,    p2 = p1 (1 + rel_mde)
```

- At p = 0.05 this gives 752,700 for a 2% relative MDE and 122,121 for 5%.
- The plan's ~760,000 and ~121,600 come from Lehr's rule, 16 p(1 − p)/Δ², which rounds 2 × 2.8016² = 15.70 up to 16 and uses p1's variance in both arms.
- With sessions clustered within users, multiply by the design effect. At 2.9 that gives 2,182,830 per arm, the plan's ~2.2M.
- CUPED multiplies the variance by (1 − ρ²), where ρ is the correlation with the pre-period covariate. Bing reported about a 50% cut.

**The A/A exit gate** (plan 2.8, week 9) says the A/A rate must be within its binomial CI. `binomial_ci(k, n)` is the Clopper–Pearson interval: each bound leaves exactly α/2 in its tail, found by bisection on the binomial tail. It never undercovers. With 2,000 replicates at α = 0.05:
- 113 false positives (5.65%) give (0.0468, 0.0675), which holds 0.05: the gate passes.
- 130 false positives (6.5%) give (0.0546, 0.0767), which excludes it.

## 4. The vectorized bootstrap, and why it matches the definition

`_mean_draws` in four steps:
1. `np.bincount(codes, weights=x − d̄)` gives every residual sum S_c − n_c d̄, and `np.bincount(codes)` every n_c.
2. For a chunk of m replicates, `rng.integers(0, K, size=(m, K))` draws the cluster ids. Row b is c_1..c_K for replicate b.
3. Gather the drawn clusters' residual sums and sizes. Per row, compute δ = Σ S̃ / Σ n, the residuals S̃ − n·δ, and their sum of squares for se*.
4. Chunks hold ⌊2^16/K⌋ replicates, 7 at K = 8,800. The loop runs over chunks, never once per replicate.

Working with x − d̄ keeps both sums free of cancellation; the per-replicate SE would otherwise subtract two large numbers.

Benchmarked at B = 10,000 and K = 8,800, in CPU seconds (the minimum of 3, with other agents' jobs running):

| Chunk | Means only (the first version) | Means and per-replicate SEs |
|---|---|---|
| 2^20 (119 replicates) | 0.42 | 0.88 |
| 2^16 (7 replicates) | 0.28 | 0.34 |
| 2^14 (1 replicate) | 0.28 | 0.38 |

The 2^20 chunk's 8 MB of indices fell out of cache; at 2^16 a chunk's arrays fit in L2. Review 2 measured the same effect, 2.5 to 3 times, on the first version. Gathering a (K, 2) table instead of two vectors took 0.84 s. End to end, `cluster_paired_bootstrap` takes 0.53 s of CPU (median of 5), including label coding, sorting and the intervals.

**Reproducibility.**
- numpy's generator consumes its stream in order, so chunking never changes the draws. Patching `_CHUNK` to small values, including chunks with an odd number of draws, gives identical replicates.
- Codes come from the sorted cluster labels, not from row order. Shuffling the rows gives the same replicates, up to the order of floating-point sums (1e-12).
- String labels and polars Series work, and give the same codes as integers that sort the same way. Missing labels (NaN, None, a polars null) and labels of mixed types are refused.

**What results hold, and why.** A result keeps its summary fields and, privately, the sorted deviations and pivots that `.ci()` needs. It never keeps replicates in draw order. Review 1 showed why it must not:
- **The arithmetic.** Replicate b satisfies d̄*_b · Σ_c W_bc n_c = Σ_c W_bc S_c, where W_bc are the multinomial counts.
- **The attack.** Anyone with the seed (0 by default) and the cluster labels (public with the test candidates) can regenerate W. With B ≥ K replicates the system is invertible.
- **The result.** From one result object, least squares recovered every cluster's sum of sealed Irrelevant@4 differences to 10⁻¹⁴.

Sorting destroys the alignment between a replicate and its row of W. `dataclasses.asdict(result)` holds scalars only, so a family read that prints or saves a result cannot leak per-query data. The draw-ordered arrays exist only inside the module and in the private hook `_paired_draws`, which the tests use to rebuild the bootstrap by hand. Never call it on test-set metrics outside `ESCI_DATA/sealed/`: draw-ordered replicates of a test comparison are per-query data.

**Common random numbers.** Two comparisons on the same queries, with the same seed and cluster labels, resample the same query sets, so family 1's eight comparisons are drawn jointly. Quantities that need joint draws are computed inside the module: `slice_minus_overall` and `paired_ratio` recompute both of their parts in every replicate. A Westfall–Young max-T interval would be added the same way, inside the module, not by exporting replicate vectors.

## 5. How family 1 runs through this module

`q` is the normalized-query array aligned with the per-query metrics.

| # | Comparison | Call | p-value for Holm |
|---|---|---|---|
| 1 | L7 vs tuned L1, Irrelevant@4 | `superiority(l7, l1, q, higher_is_better=False)` | two-sided |
| 2 | L7 vs tuned L1, nDCG | `superiority(l7, l1, q)` | two-sided |
| 3 | L6 vs best L3 | `superiority(l6, l3, q)` | two-sided |
| 4 | L7 vs L6, NI at δ_total | `noninferiority(l7, l6, delta_total, q)` | one-sided |
| 5 | L7 vs L4, NI at δ_total | `noninferiority(l7, l4, delta_total, q)` | one-sided |
| 6 | Distilled vs twin, two-sided | `cluster_paired_bootstrap(distilled, twin, q)` | two-sided |
| 7 | int8 vs fp32, TOST at δ_int8 | `tost(int8, fp32, delta_int8, q)` | larger one-sided |
| 8 | Fused vs tuned BM25, Protocol B DCG@10 lower bound | `cluster_paired_bootstrap(fused, bm25, q)` | two-sided |

Then:
1. `holm([p1, ..., p8])`. A row passes when its adjusted p ≤ 0.05, and for rows 1 to 3 when the difference is also on the right side.
2. Report every row's interval at 99.375%, NI and TOST rows included: `result.ci(simultaneous_ci_level(8))` (3.6).
3. Report the realized `sd_d`, `skewness` and `mdd(sd_d, n, m=8)` beside each row.

Holm accepts a mix of one- and two-sided p-values: it only needs each p-value to be valid for its own null.

**The secondary slice family** (plan 2.6), with Holm within the family:
- Each slice tested as non-inferior to L1 at the overall margin: `noninferiority(l7[s], l1[s], delta_total, q[s])`.
- The targeted fix on its own slice: `superiority` on that slice.
- Beside them, `slice_minus_overall(l7 − l1, in_slice, q)` gives the slice-minus-overall difference with its CI, and its `n_slice` is the slice size.

**Retained gain** (plan 2.5): `paired_ratio(l7, l1, l6, l1, q)`.

Two alignment rules belong to the caller:
- Sort both systems' per-query arrays by query_id. The functions check lengths, not order.
- For Exact-precision@4, restrict both systems to the same queries with a judged Exact, and report that n.

Result objects are safe to print or save. Draw-ordered replicates of a test comparison are not, and nothing in this module returns them (section 4).

## 6. Edge cases

| Case | Result | Where it is tested |
|---|---|---|
| a == b exactly | diff 0, se 0, CI (0, 0), p = 1 | `test_identical_systems_have_no_difference_and_p_one` |
| A constant non-zero difference c | se 0, CI (c, c), two-sided p = 2/(B + 1), one-sided p = 1/(B + 1) | `test_constant_difference_gets_the_smallest_possible_p` |
| A 0/1 metric with replicates exactly on a threshold | Counted as hits; bounds move out by the same tolerance | `test_exact_ties_on_a_discrete_metric_count_as_hits` |
| A replicate with se* = 0 | Pivot ±∞ (0 if its deviation is 0); intervals at fine levels can be unbounded | `test_every_verdict_agrees_with_its_p_value_and_its_interval` (sparse designs) |
| NaN or inf in a metric | Raise | `test_decisions_reject_bad_arguments` |
| a and b of different lengths | Raise. A wrong order cannot be detected: sort by query_id first | same |
| One cluster, or one query | Raise: no between-cluster variance | same |
| NaN, None or polars-null cluster labels, or labels of mixed types | Raise; np.unique would pool the NaNs into one cluster | `test_inputs_that_would_mislead_are_refused` |
| A CI level B cannot resolve (99.375% at B = 99) | Raise, naming the B needed | same |
| A gate that could never pass (alpha 0.05 at B = 19) | Raise | same |
| B = 0, or a fractional B | Raise | `test_decisions_reject_bad_arguments` |
| margin ≤ 0, or alpha ≥ 0.5 for NI/TOST and for their planning margins | Raise | same, and review 1 |
| A NaN or infinite SD_d in mdd and the margin helpers | Raise | `test_inputs_that_would_mislead_are_refused` |
| Rows shuffled, clusters given | Same replicates to 1e-12 | `test_reproducible_and_free_of_chunking_row_order_and_label_type` |
| clusters=None | Codes are row positions, so the draws depend on row order | (by construction) |
| Cluster size correlated with the metric | Centres on the query-weighted mean | `test_bootstrap_targets_the_query_weighted_mean` |
| Few clusters, unequal sizes (20 of geometric size) | P(p ≤ 0.05) = 5.9% (the shift test alone: 9.7%) | `test_the_rule_holds_its_level_with_few_unequal_clusters` |
| Lower-is-better metric | `higher_is_better=False`: CI and skewness mirrored, units kept | `test_lower_is_better_metrics_flip_the_side_but_not_the_units` |
| Holm: tied p-values, products above 1, empty input | Stay tied; capped at 1; empty array | `test_holm_caps_at_one_and_keeps_the_raw_order` |
| Holm: p outside [0, 1] or NaN | Raise | `test_holm_rejects_values_that_are_not_p_values` |
| Seeds: a value of exactly 0 | Not sign-consistent | `test_seed_summary_applies_the_claim_rule` |
| Seeds: k = 2 | Mean and SD, never a claim | `test_two_seeds_describe_but_never_claim` |
| Seeds: k < 2 | Raise | `test_seed_summary_applies_the_claim_rule` |
| Block bootstrap: block < 1, block > n/10, a fractional block, q outside (0, 1), fewer than 10 samples, B < 2 | Raise | `test_moving_block_bootstrap_basics` |
| Slice: not a boolean mask, empty or everything, fewer than 20 clusters | Raise | `test_slice_minus_overall_refuses_what_it_cannot_bootstrap` |
| Ratio: denominator within 4 SEs of 0 | Raise (Fieller: unbounded) | `test_paired_ratio_is_one_joint_bootstrap_and_gives_the_retained_gain` |
| Design effect: ICC outside [−1/(m − 1), 1] | Raise | `test_design_effect` |
| Shrinkage: dev and test of different shapes | Raise; never broadcast | `test_shrinkage` |
| Delta method: den sums to 0 | Raise | (by construction) |
| Sample size: rel_mde = 0 | Raise | `test_sample_size_two_proportions` |
| Binomial CI: k > n, k < 0, a fractional count, n = 0 | Raise | `test_binomial_ci_checks_an_a_a_rate` |

## 7. How the code was checked

There are 107 tests: 52 in `tests/test_stats.py`, 29 from review 1 in `tests/test_stats_review1.py`, and 26 from review 2 in `tests/test_stats_review2.py`. They take 65 to 80 s, depending on how busy other agents' jobs keep the CPU.

- **Hand cases:**
  - Holm's worked example, its cap and its ties.
  - The MDD multipliers against the plan, and the plan's 0.0015, 0.003 and 0.0013.
  - The delta method on two users worked by hand, and both sample sizes.
  - Clopper–Pearson bounds, whose tails are checked to equal 2.5%.
- **Holm by brute force:** 500 random families of 1 to 11 p-values, at α of 0.01, 0.05 and 0.10, against the step-down procedure as written in the paper. Review 1 added a literal smallest-α definition.
- **Literal loops:**
  - Replicate means and replicate SEs, rebuilt one draw at a time, by multinomial weights (review 2) and by concatenated rows (review 1).
  - The slice-minus-overall and ratio replicates, with their SEs.
  - The block bootstrap's CDF fractions and Woodruff interval.
- **Hand recounts:** both reviews rebuild the two-test rule's p-values, bounds and verdicts from the draw-ordered draws.
- **Properties:**
  - Every verdict agrees with its p-value and its interval (24 designs).
  - A simultaneous CI that clears its null is a Holm rejection (96 rows).
  - Results carry no per-draw data.
- **Calibration:**
  - Null simulations, iid and clustered.
  - The two reviews' defect scenarios: skewed slices (exact), heavy-tailed slices, sparse 0/1 differences, few unequal clusters, NI and TOST at their margins, power at the planning points.
  - Latency coverage.
- **What the reviews' tests became.** The defect tests pass unchanged, except one that asserted this guide's false basic-interval claim; it now asserts the corrected claim. Tests that read the removed `replicates` field now read the private hook `_paired_draws`. Tests that recounted the percentile interval now recount the two-test rule. One clustered-null check now separates validity from calibration, because the new p-value is conservative by construction: its liberal deviation is 0.0097 against a critical value of 0.0393. On its conservative side it missed the old two-sided check by 0.00007, while the exact z-test sits at 0.0331 on the same stream.
- **Mutation check (not committed).** Eleven planted bugs, each run in a scratch copy of the project against the full suite. The results are in the table below.

  | Planted bug | Caught | First failing tests |
  |---|---|---|
  | (filled from the run) | | |

## 8. Numbers measured (agent-run, 2026-10-28)

**Runtime** at B = 10,000, n = 8,956 and K = 8,800, with string cluster labels (CPU seconds, median of 5; wall time ran 1 to 2 times that with other agents' jobs running):

| Call | CPU |
|---|---|
| `cluster_paired_bootstrap`, `superiority`, `noninferiority` | 0.52 to 0.53 s each |
| A family of 8 decisions | 4.3 s |
| `cluster_paired_bootstrap` at B = 100,000 | 4.9 s |
| `slice_minus_overall` | 1.3 s |
| `paired_ratio` | 0.6 s |
| `cluster_bootstrap_mean` | 0.4 s |
| `moving_block_bootstrap_quantile`, n = 1,000, B = 2,000 | 0.02 s |

**Null calibration of the two-test rule** (B = 999):

| Setting | Datasets | Coverage | P(p ≤ 0.05) |
|---|---|---|---|
| iid normal, n = 300 | 1,500 | 95.2% | 4.8% |
| 100 clusters of 1 to 4, ICC 0.5 | 4,000 | 94.7% | 5.3% |
| 400 clusters, same design | 3,000 | 95.3% | 4.7% |
| 1,600 clusters, same design | 2,000 | 95.7% | 4.3% |
| 20 clusters of 1 to 4 | 3,000 | 94.2% | 5.8% |
| 20 clusters, geometric sizes (mean 5) | 3,000 | 94.1% | 5.9% |
| 50 clusters, geometric sizes | 3,000 | 94.6% | 5.4% |
| 100 clusters, geometric sizes | 3,000 | 94.9% | 5.1% |
| Heavy-tailed close pair, n = 100 | 4,000 | 95.2% | 4.8% (one side 2.3%) |
| Heavy-tailed close pair, n = 200 | 4,000 | 95.0% | 5.0% (one side 2.5%) |
| Heavy-tailed close pair, n = 300 | 4,000 | 95.4% | 4.6% (one side 2.3%) |

On the heavy-tailed pairs, NI at its margin passed 3.6%, 4.5% and 4.5% of the time at n = 100, 200 and 300 (nominal 5%). On the skewed slice, the one-sided superiority size was 1.24%, 2.18% and 2.15% at n = 400, 1,000 and 2,000, and NI's 4.48%, 4.50% and 4.54% (exact, B = 9,999).

**Clustered against naive**, for clusters of 4 at ICC 0.6, 200 clusters and 300 datasets (measured on the first version; the bootstrap SE did not change):
- The median SE ratio was 1.655, against √deff = √2.8 = 1.673.
- The naive bootstrap's percentile interval covered 75.3%; theory predicts 76%. `test_cluster_bootstrap_is_wider_when_queries_in_a_cluster_correlate` still holds the new rule's naive interval below 85%.

**Other checks:**
- effective_sd inflation: 2.47 against a design effect of 2.5.
- Simultaneous (99.375%) CI width over the 95% width: 1.36 to 1.40, against 1.395 from normal theory.
- Delta method, block bootstrap, seed rule: sections 3.12, 3.10 and 3.8.

**Cluster structure:**
- train: 16,820 queries, 16,820 normalized strings;
- dev: 4,068 queries, 4,068 normalized strings;
- test: not opened.

## 9. Questions an interviewer will drill on

**1. "Is your gain real? Walk me through the CI."**
I take the per-query difference between the two systems on the same 8,956 queries. I resample normalized-query clusters with replacement 10,000 times. Each replicate is the mean difference over the resampled queries, plus its own cluster-robust SE. Pairing cancels query difficulty, the largest source of variance. Clustering stops a repeated query from counting as independent evidence; on dev every normalized query is unique, so there it changes nothing.

The gate is a test, and the CI is its exact dual. Two bootstrap tests run on the same draws, and both must reject:
- the shift test, which ignores skewness;
- the studentized test, which corrects for it but over-corrects under heavy tails.

The reported 95% interval is the hull of their two intervals, so it excludes 0 exactly when both reject. Then three more things: the realized SD_d and MDD; Holm across the 8 pre-registered comparisons; and the seed spread, which the test CI does not include because it is conditional on one checkpoint. One comparison takes about half a second.

**2. "How do you get a p-value from a bootstrap? Why not a t-test or a randomization test?"**
The bootstrap distribution is centred on my estimate, not on 0, so I shift it onto the null: that is Hall & Wilson's first guideline. Their second is to use a pivot, the studentized statistic, which is what Sakai's IR bootstrap test does. I compute both from the same draws and report the larger p. The reason is that each fails somewhere the other holds:
- On a skewed 400-query slice, the shift test put 4.5% in a 2.5% tail, and the studentized one 1.2%.
- On heavy-tailed 100-query slices, the studentized test rejected 10% at 5%, and the shift test 4.5%.

The count is (1 + hits)/(B + 1). The +1 keeps p above 0; it does not make a bootstrap exact, whose validity is asymptotic in the number of clusters. At n ≈ 9,000 a cluster-robust paired t-test would agree, and so would a sign-flip randomization test, which is IR's usual choice (Smucker, Allan & Carterette 2007 found the three agree on TREC runs). I use the bootstrap because the gates need CIs at several levels and NI/TOST margins from one set of draws.

**3. "Derive the MDD. Where does 3.58 come from?"**
d̄ is about N(Δ, se²) with se = SD_d/√n. A two-sided test at α/m rejects when |d̄| > z_{1−α/(2m)} · se. Setting the power Φ(Δ/se − z) to 0.8 gives MDD = (z_{1−α/(2m)} + z_{0.8}) · se. For m = 8, z_{0.996875} = 2.734 plus 0.842 gives 3.576. For m = 3 it is 3.236, and unadjusted 2.802. α/m is Holm's strictest step, so the table is conservative. At SD_d = 0.05 and n = 8,956 that is 0.0019 for family 1.

**4. "Your difference is below the MDD. So the systems are equal?"**
No. Not significant is absence of evidence. To claim equality I run TOST at a margin pre-registered before the read: the 90% CI has to sit inside ±δ. For "not worse", NI needs the one-sided 95% lower bound above −δ. Before registering a margin I check it is resolvable where it will be tested. The int8 margin of about 0.0015 is a dev gate first, at n = 4,068, so SD_d(int8 − fp32) must be at most 0.033 there; in family 1 it must be at most 0.038.

**5. "TOST at 5% reads a 90% CI. Isn't that a 10% error rate?"**
No. The null is the union of "worse by δ or more" and "better by δ or more", and I claim equivalence only if both one-sided tests reject. Whichever half of the null is true, a false claim needs that half's test to reject wrongly, which has probability at most 5%. That makes it an intersection-union test of size α. The 90% interval is just the two one-sided 95% bounds side by side.

**6. "Why Holm? What is a Holm-consistent simultaneous CI?"**
Holm controls the family-wise error rate with no assumption about how the 8 tests depend on each other, and it is uniformly more powerful than Bonferroni. BH controls false discoveries, the wrong target for a launch decision. Hochberg needs positive dependence I cannot verify.

The simultaneous CIs are every row's interval at 1 − α/m = 99.375%, the NI and TOST rows included. Together they cover with probability at least 95%. Each interval is the dual of its row's p-value, so one that clears its null means p ≤ α/m, and Holm rejects that row too. The converse can fail at Holm's later steps, so I report both and the adjusted p decides. My first version claimed this without it being true: its gates read percentile intervals that were not duals of the p-values, and a reviewer found a 99.375% interval excluding 0 beside a Holm-adjusted p of 0.13.

**7. "Is B = 10,000 enough?"**
For the SE, the Monte Carlo error is about 0.7%. For a p-value near Holm's first threshold of 0.00625, it is ±0.0008. Each studentized tail of a 99.375% interval rests on 31 draws, and the measured width matched normal theory to within 2 to 3%. If a p-value lands within 0.002 of a threshold, I rerun at B = 100,000, about 5 s. B only controls simulation error; the real uncertainty comes from n.

**8. "Your three seeds give +0.004, +0.006 and −0.001. What do you claim?"**
Nothing at the procedure level. The mean is 0.003, the seed SE 0.0021 and t = 1.4, so it fails the two-SE rule, and the signs disagree as well. With three seeds those are the same condition: one opposite-sign seed caps |t| at 2. The rule is a screen, not a test: on pure noise it fires 18% of the time with 3 seeds. With 2 seeds it would fire 29.5% of the time, which is why two seeds never claim. Any test-set CI is conditional on the frozen median-dev checkpoint, and I say so.

**9. "How do you put a CI on p95 latency?"**
Consecutive requests share GC pauses and noisy neighbours, so the requests are not independent. Bootstrapping the quantile itself gave lumpy, low intervals: on independent requests the p99 interval missed low 6% of the time instead of 2.5%. So I work on the CDF scale instead. The fraction of requests at or below the sample p95 is a mean, and a moving-block bootstrap gives its SE. I put q ± 1.96·SE on the CDF and map it back through the sample's quantiles, which is Woodruff's interval. It covers 94% to 96% on independent or mildly correlated requests at 1,000 per level, but only 87% to 90% when the lag-1 autocorrelation is 0.8, because those 1,000 requests carry the information of about 300. So I measure the host's autocorrelation, report n_eff, and quote the coverage at that autocorrelation.

**10. "You randomize by user but report conversion per session. What is the standard error?"**
Sessions from one user are correlated, so the per-session SE is too small. The delta method works with per-user totals: Var(R) ≈ Var(X − rY)/(K μ_Y²). In my simulation with a design effect of 2.07, the naive SE was 70% of the truth and the A/A false-positive rate was 17%. The delta method matched the true SD to within 1% and held the A/A rate at 4.3%. For sizing, 5% conversion and a 2% relative MDE need about 753,000 sessions per arm (about 760,000 by Lehr's rule of 16). Multiplied by a 2.9 design effect that is 2.2 million, before CUPED. The A/A check passes when its false-positive rate lies inside a Clopper–Pearson interval.

**11. "Why not just use the bootstrap-t everywhere? It is second-order accurate."**
Second order is an asymptotic statement, and slices are not asymptotic. The bootstrap-t corrects using the sample's skewness. With five large moves among 100 queries, that skewness is decided by five signs: noise when the population is symmetric. On those slices it rejected 10% at a nominal 5%. On a slice where the skew is real (rare large losses), it was the only test that held. I cannot tell the two cases apart from one sample, so I require both tests. That costs a little power under normal data, where the two agree, and on real dev seed-pair slices the rule held 4.4% to 5.0%.

**12. "How do you say a slice is worse than the whole?"**
I compute the slice mean minus the overall mean on the same resample, every replicate. Two separate bootstraps cannot be differenced, because the slice is part of the whole: adding their variances overstates the SE by √((1 + f)/(1 − f)), about 26% for a 23% slice. The slice also has to span enough clusters that no resample misses it.

## 10. Things not to say

- "p = 0." The floor is 2/(B + 1) = 0.0002 two-sided, 1/(B + 1) one-sided.
- "The +1 makes the bootstrap test valid at finite B." It keeps p above 0. Validity is asymptotic in the number of clusters.
- "It is Sakai's test." Sakai studentizes symmetrically; the module takes the larger of a shift p-value and an equal-tailed studentized one.
- "Below the MDD, so equal." Only TOST at a pre-registered margin claims equality.
- "The CI excludes 0, so the effect is at least the MDD." The MDD is a power statement made before the read, not a bound on the effect.
- "TOST uses a 90% CI, so it is a 10% test." Its size is α.
- "The 99.4% CI touches 0, so Holm did not reject." Holm can reject at a later step.
- "The NI rows' simultaneous interval is the 98.75% one." That leaves joint coverage near 93%; every row is read at 99.375%.
- "Two seeds agree, so the effect is real." Two seeds never claim, and three agreeing seeds pass on pure noise 18% of the time.
- "Clustering by normalized query handles near-duplicate queries." It merges exact normalized strings only, and on dev there are none.
- "The percentile interval is fine above 100 queries." The criterion is skewness against the number of clusters; a skewed 1,000-query slice still put 3.4% in a 2.5% tail under the shift test.
- "Our p95 CI covers the host's p95." It covers this run on this host on this day, and at a lag-1 autocorrelation of 0.8 it covers 87% to 90% of the time.
- "A longer block always fixes autocorrelation." It gained 3 to 4 points at φ = 0.8 and cost 2 to 3 on independent requests; measure first.
