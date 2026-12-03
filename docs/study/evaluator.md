# Study guide: the evaluator

`src/esci_search/evaluator.py` is the only implementation of every ranking metric in this project. Every rung of the ladder, every bootstrap and every sealed test read goes through it. Agents wrote it on 2026-10-28 at your request, which waived the plan's hand-write rule. This guide is the price of that waiver: you should be able to rebuild each formula on a whiteboard and defend each design choice.

Read it with the code open. Every number here was produced by the code or its tests (agent-run, 2026-10-28, on DONG). Re-run them before quoting any of them.

## 1. The metric in one paragraph

ESCI Task 1 (Reddy et al. 2022, Sec. 3.1) works per query. You rank the query's judged candidates (median 16, range 8 to 188 on dev), then score the ranking with nDCG over the whole list, with no cutoff. The gains are E 1.0, S 0.1, C 0.01 and I 0, and the discount is 1/log2(r + 1) for a 1-based rank r. The final number is the mean over queries.

Two details separate a correct implementation from a naive one:

- **The official evaluation swaps S and C.** Two scripts are involved. `ranking/prepare_trec_eval_files.py` writes the qrels with the grades E:4, S:2, C:3, I:1. `ranking/launch-predictions-task1.sh` then runs Terrier's trec_eval with `-c -J -m ndcg.1=0,2=0.01,3=0.1,4=1`, which maps grade 2 to 0.01 and grade 3 to 0.1, so S gets 0.01 and C gets 0.1. This was reported in issue #9, acknowledged in #18, and fix PR #26 was still unmerged on 2026-10-27. The README's 0.83 is the swapped number. SQID's 0.8562 for the same model is the corrected one.
- **Ties.** trec_eval breaks score ties by document id, larger id first (checked with pytrec_eval 0.5.11 in `test_trec_eval_breaks_ties_by_docno_and_the_tie_aware_metric_does_not`). On a run with ties, its number depends on the ASIN strings. We take the expected value over tie orderings instead, in both protocols.

## 2. Conventions, and why

| Convention | Why |
|---|---|
| Ranks are 1-based; `discount(r) = 1/log2(r+1)` | Matches the paper and trec_eval's `ndcg`. pytrec_eval agrees with us to 1e-12 on 400 random strict rankings |
| Default gain table `linear_corrected` (E 1, S 0.1, C 0.01, I 0) | The paper's definition. The other three tables exist so the week-1 gate can rule them out |
| IDCG = all judged gains, sorted descending, truncated at k | The denominator must not depend on the system. If it did, a run that skipped judged items would be normalized by a smaller ideal and score higher. A fixed denominator also makes the random closed form exact (Sec. 3.2) |
| Every metric is the expected value over orderings consistent with the scores (McSherry & Najork, ECIR 2008) | Deterministic, it adds no variance, and it does not depend on product ids. An all-tied run scores exactly the random baseline. Protocol B too: its ties are runs of consecutive ranks with equal scores (Sec. 3.6) |
| Ties are exact float equality, with -0.0 == 0.0; NaN is rejected | An epsilon would make "tied" non-transitive (a≈b, b≈c, a≉c) and add a knob. NaN != NaN would put every NaN in a group of its own, and sorting with NaN is undefined |
| Rank on logits, never on sigmoid outputs | Measured with torch 2.14.1 on a 0.01 grid of logits: in bf16, sigmoid returns exactly 1.0 from logit 6.24 (the threshold is ln 511 ≈ 6.236; sigmoid(6.2) is 0.99609375), and logits from 4 to 9 collapse to 6 distinct values. In fp16 the first exact 1.0 is at 8.32, in fp32 at 16.64. In one zero-shot ms-marco-MiniLM-L6 run on 150 dev queries (lab notes, int8 probe), fp32 logits ran from −11.5 to 8.9, so a bf16 sigmoid would merge every logit above 6.24 into one tie. How many judged Exacts sit up there was not measured |
| IDCG = 0 → the query scores 0.0, stays in the mean, and is counted (`n_zero_idcg`) | This is how the official `trec_eval -c` average treats it, so our numbers stay comparable to published ones. Such a query adds the same 0 to every system, so paired differences do not change |
| Exact-based metrics are null for queries with no judged E; `aggregate` reports how many were excluded | Exact-precision there would be 0 for every system. That is not a measurement, and it would drag the mean toward 0 by an amount that depends on the query mix. 0 dev queries are excluded |
| Irrelevant@k keeps queries with no judged I (1,750 of 4,068 dev queries, 43.0%) | The headline is "the share of queries with an Irrelevant product in the top 4", and its denominator is all queries. A no-I query scores 0 for every system, so it changes no paired difference and no relative cut. It does shrink absolute differences: on dev they are 0.57 of what they would be over the 2,318 queries with a judged I. `n_irrelevant` in `evaluate_frame` lets you report that secondary number with its n (Sec. 7) |
| `exact_p@k` always divides by k | The usual P@k convention (trec_eval's P_k does the same). Every list has at least 8 candidates, so @4 never meets a short list. @10 does for 26 dev and 57 test queries with 8 or 9 candidates |
| A Protocol A run has exactly one row per judged candidate; `evaluate_frame` raises on missing rows and on unjudged rows | docs/architecture.md says "no more, no fewer". An unjudged row would take a position at gain 0 and lower the score silently (0.631 → 0.5 in `test_unjudged_rows_are_refused_unless_allowed`). `allow_missing` and `allow_unjudged` exist for tests and Protocol B-style experiments |
| Headline Protocol A numbers are per product; `clusters=` gives a cluster-once sensitivity row | The official metric is per product, and every anchor (0.7483, 0.8292, 0.8562) was computed that way. Plan 2.2 asks to credit each content cluster once, so that number is reported beside the headline (Sec. 3.7) |

## 3. Derivations

### 3.1 DCG, IDCG, nDCG

DCG@k = Σ_{r=1..min(k,n)} g_r / log2(r + 1), with gains in rank order.
IDCG@k is the DCG@k of the judged gains sorted descending.
nDCG@k = DCG@k / IDCG@k, or 0 when IDCG@k = 0.

Worked example (spec `test_ndcg_perfect_and_reversed`). Take gains [1, 0.1, 0] and rank them in reverse:
- DCG = 0/1 + 0.1/log2 3 + 1/log2 4 = 0.06309 + 0.5 = 0.56309.
- IDCG = 1 + 0.1/log2 3 = 1.06309.
- nDCG = 0.529674.

### 3.2 Closed-form random (the L0 rung)

Under a uniformly random permutation of n items, each position holds each item with probability 1/n. So the expected gain at any position is mean(g). By linearity of expectation:

    E[DCG@k] = mean(g) · Σ_{r=1..min(k,n)} 1/log2(r+1)

IDCG@k depends only on the judged gains, not on the ordering. It is a constant, so E[nDCG@k] = E[DCG@k] / IDCG@k exactly. This step would be wrong if IDCG depended on the ordering, for example if it were computed over "retrieved" items. In that case the expectation of a ratio is not the ratio of expectations. Interviewers like this point.

Worked example (`LIST_20` in the spec: 9 E, 7 S, 1 C, 3 I, corrected gains):
- mean(g) = 9.71 / 20 = 0.4855, and Σ_{r=1..20} 1/log2(r+1) = 7.040268, so E[DCG] = 3.418050.
- IDCG = 4.442043, so E[nDCG] = 0.769477.
- At k = 10: E[DCG@10] = 0.4855 · 4.543559 and IDCG@10 = 4.283401, so E[nDCG@10] = 0.514988.

**Why random is so high.** Four things combine:
- The candidates are Amazon's own top results: 43.2% of dev judgments are E (35,619 of 82,360; the train+dev share is 43.3%).
- The lists are short.
- The discount decays slowly: 1/log2(21) = 0.23 at rank 20.
- S and C gains are tiny, so the ideal list barely beats a random one below the Exacts.

Random is not a floor. On dev, random scores 0.743, while the worst possible ordering (gains ascending) averages 0.561, and one query goes as low as 0.194. A real ranker can land below random: the paper's catalog-wide BM25 scored 0.675 against random's 0.748 (different gains and splits, but a large gap). So report lift over random, and the share of headroom captured, (score − random)/(1 − random). SQID's README cross-encoder captures (0.8562 − 0.7483)/(1 − 0.7483) = 43% on test.

### 3.3 Ties: McSherry & Najork

Take a group of g items with exactly equal scores that occupies positions a..b, where b = a + g − 1. "Expected value over consistent orderings" means every permutation within each group is equally likely. Under that uniform distribution, each member lands at each position a..b with probability 1/g. So each member's expected discount is the mean discount over a..b, and the group contributes

    (Σ gains in the group) · (1/g) · Σ_{r=a..min(b,k)} 1/log2(r+1)

Positions beyond k carry discount 0. That is how a group straddling the cutoff loses part of its credit. With no ties every group has g = 1, and this reduces to plain DCG.

Worked examples:
- Two tied items with gains 1 and 0: (1 + 1/log2 3)/2 = 0.815465 (spec).
- An all-tied list is one group covering 1..n, so it gives mean(g) · Σ_{r ≤ min(k,n)} d(r), which is the random closed form. The spec checks this to 1e-12, and on dev the all-tied bulk run matches the closed form to 7.8e-16.

Cost: one sort plus one pass, O(n log n). Enumerating the orderings would take g! work per group. That cost is why McSherry and Najork wrote the paper.

### 3.4 Exact-precision@k

By linearity, E[#E in the top k] = Σ_i P(item i is in the top k). An item in a group spanning a..b is in the top k with probability |{a..b} ∩ {1..k}| / g = max(0, min(b,k) − a + 1)/g. So:

    E[Exact-precision@k] = (1/k) · Σ_groups n_E(group) · max(0, min(b,k) − a + 1) / g

Spec example: scores [3, 2, 2, 1], labels E, I, E, E, k = 2. The rank-1 E counts 1. The tied E lands in the top 2 with probability 1/2. That gives (1 + 0.5)/2 = 0.75.

### 3.5 Irrelevant@k: the headline metric

Irrelevant@k is P(at least one I in the top k). It is a probability, not an expected count, because the user-visible failure is the event "an Irrelevant product appears in the top 4".

- A group that lies entirely inside the top k (b ≤ k) is always fully shown. If it holds an I, the probability is 1.
- A group that starts after k is never shown.
- At most one group straddles k (a ≤ k < b): the one that contains both position k and position k + 1. Its m = k − a + 1 open slots receive a uniformly random m-subset of its g members. All C(g, m) subsets are equally likely, and C(g − n_I, m) of them contain no I. So

      P(no I in the top k) = C(g − n_I, m) / C(g, m) = Π_{j=0..m−1} (g − n_I − j)/(g − j)

  This is the hypergeometric probability of drawing zero I's. If g − n_I < m it is 0, because the open slots cannot avoid every I. `math.comb` returns 0 in that case.

Examples:
- From the spec, [3, 2, 2, 1] with E, I, E, E: at k = 1 the answer is 0; at k = 2 the straddling pair {I, E} has one open slot, so 1/2; at k = 3 the pair is fully inside, so 1.
- From the extra tests: a 5-way tie with 2 I's and 2 open slots gives 1 − C(3,2)/C(5,2) = 0.7.

The scalar function uses `math.comb`, exact integers with one rounding. The bulk path uses the product form. They agree within a few ulps.

Be honest about this metric's weakness. Most ESCI label noise sits exactly at S vs I: the paper's audit found about half the disagreements were Irrelevant items called Substitutes. Exact-vs-rest agreement is above 96%. That is why Exact-precision@4 is reported alongside it.

The same machinery answers any "is a flagged item shown?" question. `flagged_at_k` (scalar) and `evaluate_flags` (bulk) take a Boolean per row instead of the I label. The negation slice's error, "the share of queries whose top-1 product contains the negated term" (plan 2.5), is the mean of `flagged@1` with `text.negation_violated` as the flag. Breaking ties by row order there would make the number depend on the run file's row order, which is the trec_eval failure again.

### 3.6 Protocol B: retrieval over the whole catalog

Protocol B scores the top K of 1,215,854 products, but only about 20 per query are judged, and those 20 came from Amazon's engine.

- **Pool recall@k:** the share of the judged E (`pool_recall_e`) or E+S (`pool_recall_es`) units that appear in the top k. It is not a lower bound on true recall. The numerator misses relevant items Amazon never showed, which understates it. The denominator also omits them, which overstates it. It is biased toward retrievers that resemble Amazon's, so call it pool recall in every table. It is null when the query has no relevant unit. A query the retriever returned nothing for scores 0, not null, and `aggregate` counts it in `n_no_results`. A run that returns nothing for every judged query is a wrong split or a query_id mismatch, so it raises unless `allow_empty=True`.
- **DCG@10 bounds:** `dcg@10_lower` gives unjudged items gain 0. `dcg@10_upper` gives them the E gain, which is the maximum in every table. If the judged labels are right, the true DCG@10 lies between the two. A claim stands only if it holds at both bounds. The plan's family-1 test #8 uses the lower bound and requires the upper to agree.
- **nDCG@10 bounds** divide both DCGs by the same judged-only IDCG@10, so `ndcg@10_upper` can exceed 1. That is deliberate. An IDCG that included the run's own unjudged items would differ from system to system, and a paired difference between two systems would then mix ranking quality with normalization.
- **judged@10** is the expected share of the 10 slots holding a judged item. Empty slots count as unjudged, so the denominator is always 10. The two bounds are equal whenever no unjudged item can reach the top 10 (tested).
- **Order and ties.** The rank column is the order the system serves; ranks must be exactly 1..n within each query, or the evaluator raises. The score column says which neighbours the system could not tell apart. A tie group is a maximal run of consecutive ranks with exactly equal scores, and every metric is the expectation over the orders inside the groups, exactly as in Protocol A: DCG terms take the mean discount over the group's positions (0 past k), and recall and judged@k count each member with probability (the group's positions ≤ k)/g.

Why Protocol B needs this. Without it, the retriever's tie-break decides the number. An E tied with an I at the top scores DCG@10 1.0 or 0.631, depending only on which row came first; the tie-aware value is 0.815 (`test_protocol_b_metrics_are_tie_aware_like_every_other_metric`). The first version of this guide told retrievers to break ties by product_id. That is exactly the trec_eval docno dependence Sec. 1 rejects. Ties are not rare:
- identical texts score identically under any text-only scorer, and 36,975 US products (3.0%) share an exact title with another product;
- the dev Protocol A runs of the zero-shot bi-encoders and L4 hold exact fp32 ties in 208 or 209 of 4,068 queries (262 or 263 groups, 70 of them mixing labels, up to 8 products);
- on L2-minilm-l12-zs, breaking those ties by product_id ascending rather than descending moves dev Irrelevant@4 by 2.46e-4 and nDCG by 3.0e-5. Small, but it is a bias that depends on ASIN strings, not noise.

Why consecutive ranks rather than equal scores anywhere in the list. The final pipeline's score column can mix stages (cross-encoder logits on top, LTR scores below), so two equal scores far apart need not be a tie, and the order between groups is the system's decision. Since only neighbours can tie, a mixed-stage score column can at worst tie two neighbours that two stages happened to score identically, which needs an exact float collision. `ties="rank"` switches the rule off and scores the served order as given; it then needs no score column.

`tied@10` is the share of the top 10 slots that sit in a tie group of two or more: how much of the top 10 the tie rule, rather than the system, ordered. A tie group that straddles a cutoff inside the run is kept whole. A group cut by the run's own depth (the top-K truncation) is scored as returned: which members of a tie at rank K made the cut was the retriever's choice, and the evaluator cannot see the ones it dropped. That matters only when a tie reaches rank K. Usually it sits at the bottom and touches pool recall@K alone, but a query whose every returned product scores 0 (BM25 with no matching term) is one group of K items picked from many more.

**Protocol C (TREC 2023 Product Search, optional) uses the same function.** NIST judged on four grades: 3 perfectly relevant, 2 highly relevant (substitute-like), 1 related (complement-like), 0 irrelevant. `TREC_LABELS` maps them onto E, S, C, I, and `TREC_GAINS` (3, 2, 1, 0) is trec_eval's default gain, the grade itself. The track counts grades 3 and 2 as relevant for binary metrics (Campos et al. 2023), so its R@100 is `pool_recall_es@100` and its nDCG@10 is `ndcg@10_lower`. A reviewer asked for recall at grade ≥ 1 (E+S+C); that is trec_eval's default relevance level, but not the track's. `test_protocol_c_matches_trec_eval_at_the_track_settings` pins both numbers to pytrec_eval at `relevance_level=2` on strict runs capped at depth 100, and checks that the default level gives a different recall. One difference remains by design: trec_eval breaks score ties by docno and we take the expectation, so on a run with ties our number need not equal the official tool's. Compare with the published anchors (BM25 0.6540 / 0.7241) only on runs without ties at the cutoffs, or report `tied@10` beside them.

### 3.7 Content clusters

ESCI has products with identical text, and a few of those duplicates carry conflicting labels. Without dedupe, a retriever that returns three copies of an Exact earns three gains. Recall also breaks: if the judged pool holds two copies of one E, a recall of 1 needs both copies. Plan 2.2 asks to "credit each cluster once in evaluation". With `clusters` (product_id to cluster_id, in `evaluate_retrieval` and `evaluate_frame` alike), the cluster becomes the unit on both sides of every ratio:

1. A judged cluster's gain is the max over its judged members, and its E or E+S flag is "any member". It counts as Irrelevant only if every judged member is I. Conflicts are rare, and the audit counts them. Max is a property of the pool, not of the system, so it treats every system the same. The alternative, min for the lower bound and max for the upper, was rejected: the bounds bracket missing judgments, not disagreeing ones.
2. Only a cluster's first-ranked member earns gain, recall or a place in Exact-precision. It earns the cluster's judged gain even if that member was not itself judged, because its content was judged.
3. Later members of the same cluster still fill their slots but earn 0 under both bounds, since a repeat shows the user nothing new. They count as judged for judged@10, because their label is known. Irrelevant@k asks whether any member of an all-I cluster is shown, and a repeat always ranks below its first member, so repeats cannot change it.
4. IDCG ranks one gain per judged cluster, since the ideal list cannot repeat a cluster either. Recall divides by relevant clusters.
5. Products missing from the mapping are singletons. Cluster keys are prefixed (`c:` for mapped, `p:` for singletons) so a cluster id can never collide with a product id. Null or NaN ids, and different ids that print alike (7 and "7"), raise: compared as strings they would merge unrelated products into one cluster.

**Duplicates tie with each other.** A text-only scorer gives content-identical products identical scores, so a cluster's members usually share one tie group. If m members sit in a group of g items at positions a..a+g−1, the first of them lands at a + J, where J is the smallest of m offsets drawn without replacement from 0..g−1:

    P(J = j) = C(g − j − 1, m − 1) / C(g, m),   j = 0..g − m

(choose the other m − 1 members among the g − j − 1 positions after j). So the cluster's gain takes the expected discount Σ_j P(J = j)·d(a + j), and it reaches the top k with probability 1 − C(g − s, m)/C(g, m), where s is the group's positions ≤ k: the hypergeometric from Sec. 3.5 again. With m = 1 both reduce to the plain tie rule. Members in later groups can never be first. Example (`test_protocol_b_duplicate_members_tied_with_each_other`): two copies of an Exact tied with one unjudged item at ranks 1-3 give P(J = 0) = 2/3 and P(J = 1) = 1/3, so the cluster earns 2/3 + (1/3)/log2 3 = 0.877.

Without `clusters`, every product is its own cluster, and everything reduces to product-level metrics. The hand examples `test_cluster_crediting_by_hand` and `test_protocol_a_cluster_once_by_hand` walk through every rule.

**Protocol A headline stays per product.** The official metric, and every anchor (0.7483, 0.8292, 0.8562), is per product, so the headline numbers are too, and `evaluate_frame(..., clusters=...)` gives the cluster-once number as a sensitivity row. On dev, 84 of 4,068 queries (2.06%) hold two or more judged products of one cluster (105 groups; crediting once drops 149 pairs). Measured with the audit's `dup_clusters.parquet`, per product minus once per cluster:

| Dev run | nDCG | Irrelevant@4 | Exact-precision@4 | Queries whose nDCG moves |
|---|---|---|---|---|
| L2-minilm-l12-zs | +4.76e-4 | +1.07e-3 | +1.50e-3 | 72 |
| L2-bge-small-zs | +4.87e-4 | +1.23e-3 | +1.61e-3 | 72 |
| L4-readme-s1 | +4.20e-4 | +8.19e-4 | +1.38e-3 | 71 |
| L4-readme-s2 | +3.99e-4 | +9.42e-4 | +1.34e-3 | 71 |
| L4-readme-s3 | +3.91e-4 | +9.42e-4 | +1.34e-3 | 71 |

Per-product credit flatters a ranker that puts duplicate Exacts at the top, and Irrelevant@4 drops under clusters because an I product whose twin was judged E or S stops counting as Irrelevant. The nDCG differences (3.9e-4 to 4.9e-4) are well below the gaps between rungs, and they are a little smaller for the L4 runs than for the zero-shot ones, so a paired comparison barely moves: L4-readme-s1 minus L2-minilm-l12-zs is 0.02702 per product and 0.02707 once per cluster. They are not zero, though, and a close comparison could change, which is why the sensitivity row exists. This is a deviation from plan 2.2 for the headline, and it belongs in the README as one.

## 4. The bulk path, and why it matches the scalar path

The scalar functions (`discount` through `evaluate`) handle one query at a time and are written to be read. `evaluate_frame` (Protocol A), `evaluate_retrieval` (Protocol B), `evaluate_flags` and `aggregate` are what run files go through. The tests hold the two paths to 1e-12. On 181,215 random rows over 9,000 queries with heavy ties (the extra tests' `random_queries` generator, regime "heavy", seed "worst/heavy"), the worst disagreement over nDCG, nDCG@k, DCG@k, Exact-precision@k and Irrelevant@k at k = 1, 4, 10 was 1.8e-15. Clusters and Protocol B ties have no scalar twin; their tests enumerate every order the ties allow and score each one with a plain rank walk.

`evaluate_frame` works in seven steps:

1. **Validate qrels.** It checks the columns, nulls, labels in {E, S, C, I} and unique (query, product) pairs, then builds a dense query index `q` over sorted query_ids. Each output frame has one row per judged query, in that order.
2. **Validate the run.** It checks columns, nulls, NaN and duplicates, then drops queries that are not in qrels. To evaluate a slice, pass the slice's qrels.
3. **Check coverage.** Two anti-joins find judged rows the run lacks and run rows qrels does not judge. A Protocol A run scores exactly the judged candidates, so either kind raises, unless `allow_missing=True` (a missing item is then simply not ranked, and still counts in IDCG) or `allow_unjudged=True` (an unjudged row then takes a position at gain 0).
4. **Join and sort.** Each row takes its cluster's judged values (its own, without `clusters`): gain, "has an E", "all I". An unjudged row gets gain 0 and no label, exactly as in `evaluate()`. The rows are then sorted by (q, score descending, product_id).
5. **Find tie groups (numpy).** A group starts wherever q or the score changes. `np.add.reduceat` gives each group's gain sum, number of E's and number of I's. Each group's a, b and size come from the positions.
6. **Compute per-query sums.** A group contributes `gain_sum · reduceat(discount masked past k) / size`, and `np.bincount(group_query, weights=...)` adds up the groups of each query. IDCG works the same way over the judged gains sorted descending. With `clusters`, the unit is a cluster's first member instead: one row per (query, cluster) with its first group and m, and the order statistic of Sec. 3.7 gives its expected discount and its chance of reaching the top k.
7. **Compute Irrelevant@k.** If a group wholly inside the top k holds an I, the event is certain. Otherwise the product formula is applied to the single straddling group, vectorized as one (straddling groups × max open slots) array. `evaluate_flags` runs the same step on any Boolean flag.

`evaluate_retrieval` validates the same way, checks that ranks are exactly 1..n, sorts by (q, rank) and starts a new group wherever q changes or the score differs from the previous rank's. Groups that start past the deepest cutoff are dropped whole, then the same per-group and per-cluster sums run.

Why the two paths agree:
- The discount table is built by calling the scalar `discount()`, so both paths use bit-identical discounts.
- Both add the groups of a query in rank order. Inside a tie group the order differs: the scalar path sums the group's gains in the order `sorted` leaves equal scores in (input order), the bulk path in product_id order. Float addition is not associative, so that alone moves the last bit or two.
- The other algebraic difference is `math.comb` (scalar) against the product form (bulk). They are equal in exact arithmetic and differ by a few ulps in floats. So the two paths agree to a few ulps, not bit for bit, and the tests use 1e-12.

Why product_id is the last sort key: the expected value does not depend on order within a tie group, but float addition is not associative. A fixed order makes every output bit-identical when the input rows are shuffled (`test_shuffling_rows_leaves_every_number_bit_identical`). That makes the plan's perturbation test (identical to 1e-9 under shuffles) trivially true for the evaluator. The per-cluster rows are summed in (query, first position) order, which depends on neither product nor cluster names, so renaming clusters changes no bit either.

Speed, measured 2026-10-28 on DONG (best of 3):

| Input | Time |
|---|---|
| Dev Protocol A, 82,360 rows (L4-readme-s1) | 0.03 s |
| Same, with the audit's 1.2M-product cluster map | 0.33 s |
| Synthetic Protocol A, 181,861 rows (test-sized, heavy ties) | 0.04 s |
| Protocol B, 2.03M rows (4,068 queries × 500) | 0.68 s |
| Same Protocol B run with the cluster map | 1.38 s |
| Protocol B, 4.48M rows (8,956 queries × 500), plain / with a 1.2M-product map | 0.97 s / 2.12 s |

These are best-case figures: a re-run later that evening, with other sessions holding every core, came out 1.3 to 3 times slower. Tie-awareness roughly doubled Protocol B's time (it was 0.41 s and 0.73 s on the 2.03M-row run): the run is now sorted and grouped before the depth filter, and clusters need the per-cluster first-group step. Speed matters because evaluation sits inside dev grid searches (BM25 k1, b and field weights). A paired bootstrap over queries resamples the per-query values, so each run is evaluated only once, however many resamples follow.

`aggregate()` takes any per-query frame, or `evaluate()`'s result, and returns `{"n", "n_zero_idcg", "n_no_results", "excluded", metric: mean...}`.
- Means skip nulls. `excluded` always lists the Exact-based and pool-recall metrics, even when their count is 0. A metric that no query has (exact_p@k on a slice without a judged E) is still listed, with every query excluded and a null mean.
- `n_*` and `idcg*` columns are counts and denominators, so they are not averaged.
- `n_zero_idcg` comes from the `idcg` column of a frame. `evaluate()` returns a dict subclass (`PerQueryMetrics`) that carries the zero-IDCG count and the names of the metrics it emits, so the dict path reports the same things. A hand-built dict carries neither, and then `n_zero_idcg` is absent rather than wrong.
- `n_no_results` (Protocol B frames only) counts queries the run returned nothing for.

`evaluate()` (the dict path) is deliberately permissive. Missing judged items are unranked but still count in IDCG, unjudged items take a position at gain 0, and a query the run skipped scores 0, as with `trec_eval -c`. The strict Protocol A coverage check lives in `evaluate_frame` and in `runs.write_run`.

## 5. Edge cases

| Case | Result | Where it is tested |
|---|---|---|
| One candidate, E | nDCG 1, Irrelevant@4 0, Exact-p@4 0.25 | `test_one_candidate` |
| One candidate, I | IDCG 0, so nDCG 0; Irrelevant@4 1; Exact-p null | `test_one_candidate` |
| All I | nDCG 0, kept in the mean, counted in `n_zero_idcg` | `test_all_irrelevant_query_scores_zero_and_is_reported` |
| No judged E | Exact-p null, counted in `excluded` | same, plus `test_unjudged_retrieval_aggregate_...` |
| All tied | Equals the random closed form exactly | spec, `test_all_tied_bulk_equals_closed_form` |
| k > n | nDCG@k equals full nDCG; Exact-p still divides by k | `test_cutoff_beyond_the_list` |
| Straddling tie with too many I's | Probability 1 (C(g − n_I, m) = 0) | `test_straddling_group_counts_subsets` |
| -0.0 vs 0.0 | Same score, so tied, in both paths | `test_negative_zero_ties_with_zero` |
| Judged rows missing (Protocol A) | Raise, or with `allow_missing` unranked but kept in IDCG | `test_evaluate_frame_with_unjudged_and_missing_rows_matches_scalar` |
| Unjudged rows in a Protocol A frame | Raise, or with `allow_unjudged` gain 0, no label, but they occupy positions | `test_unjudged_rows_are_refused_unless_allowed` |
| Query with no results (Protocol B) | 0 on everything; recall 0, not null; counted in `n_no_results` | `test_a_query_with_no_results_scores_zero` |
| Protocol B run with no rows for any judged query | Raise, or with `allow_empty` zeros (as floats) | `test_a_run_that_covers_no_judged_query_is_refused` |
| Protocol B tie straddling a cutoff | Kept whole: each member is inside with probability (positions ≤ k)/g | `test_protocol_b_keeps_a_tie_group_whole_across_the_deepest_cutoff` |
| Equal Protocol B scores that are not neighbours | Not a tie; the served order stands | `test_protocol_b_tie_rule_by_hand` |
| Duplicates of one cluster tied with each other | First member at a + J, P(J = j) = C(g−j−1, m−1)/C(g, m) | `test_protocol_b_duplicate_members_tied_with_each_other`, `test_protocol_a_cluster_once_by_hand` |
| Null, NaN, or look-alike (7 and "7") cluster ids | Raise | `test_null_cluster_ids_are_refused`, `test_cluster_ids_that_print_alike_...` |
| Slice with no judged E, through `evaluate()` | exact_p@k listed with every query excluded, null mean | `test_aggregate_of_evaluate_counts_zero_idcg_...` |
| Rank gaps, duplicates, or ranks not starting at 1 | Raise | `test_bad_ranks_are_refused` |
| NaN score, unknown label, duplicate rows, negative gain, duplicate cutoffs | Raise | `test_bad_frames_are_refused` |

## 6. How the code was checked

There are 237 tests: 16 spec tests, 150 in `tests/test_evaluator_extra.py`, and 71 written by two independent reviewers (`tests/test_evaluator_review1.py` and `review2.py`). 11 of them need the ESCI files (`-m data`). The whole set runs in about 80 s, about a minute of it in the reviewers' 2,000-draw Monte Carlo.

- **Spec hand cases:** discount, DCG, reversed list, the tie pair, IDCG over every judged gain, zero IDCG, the closed form under four tables, Monte Carlo, the straddling tie, `evaluate()`.
- **Brute force:** 60 random small lists with heavy ties, plus a 7-way tie (5,040 orderings). For each, every one of the n! permutations is checked for being consistent with the scores, and each tie-aware metric must equal the mean over the consistent ones to 1e-12, at k = None, 1 to 4, n and n + 2. This check does not share the grouping code.
- **Bulk vs scalar:** 5 tie regimes × 4 gain tables × 150 random queries, at cutoffs 1, 3, 4, 10 and 50, including all-I and no-E queries. A further set adds 15% unjudged and 15% missing rows. `evaluate()` and `evaluate_frame` agree, and so do their aggregates.
- **Monte Carlo through the bulk path:** 4,000 random orderings of LIST_20 land within 4 standard errors of the closed forms for nDCG, nDCG@10, Exact-p@4 (9/20) and Irrelevant@4 (1 − C(17,4)/C(20,4) = 0.508772).
- **trec_eval:** on 400 strictly ranked random queries, nDCG and nDCG@4/10 agree with pytrec_eval to 1e-12, with grades E=100, S=10, C=1, I=0. nDCG is scale-invariant, so this is the corrected linear table. The same holds on a random strict run over all of dev (data-marked test).
- **Protocol B:** 4 seeds × with and without clusters are checked against a per-query reference built from `pool_recall_at_k`, `dcg` and `ideal_dcg`, with explicit cluster logic. The tests also check lower ≤ upper, bounds that meet when the top 10 is judged, crediting worked by hand, conflicting labels, empty results and bad ranks.
- **Protocol B ties:** 160 random served lists with heavy ties (half sorted by score, half in arbitrary order, as a mixed-stage pipeline would be), with unjudged products, with and without clusters, at two sets of cutoffs: k = 1, 2, 3, 5, 8 with DCG@4, and k = 1, 3 with DCG@2, shallow enough that tie groups straddle the deepest cutoff. Every metric must equal, to 1e-12, the mean over every order the ties allow, each order scored by the strict rank walk above. Hand cases cover the tie rule, duplicates tied with each other, a group straddling the deepest cutoff, `ties="rank"`, and bit-identical output under shuffles and cluster renames.
- **Protocol C:** 200 TREC-style queries with grades 0 to 3 and strict runs capped at depth 100. Through `TREC_LABELS` and `TREC_GAINS`, `ndcg@10_lower` equals pytrec_eval's ndcg_cut_10 and `pool_recall_es@10/100` its recall_10/100 at `relevance_level=2`, to 1e-12.
- **Protocol A clusters:** 150 random queries with ties, unjudged and missing rows, under two gain tables. The cluster-once numbers must equal the mean over every tie order of a rank walk that credits each cluster once. Without shared clusters (`{}`, or every product its own cluster) the numbers equal the per-product ones.
- **Mutation check (not committed):** thirteen bugs, planted one at a time in a copy of `evaluator.py` and run against the 226 tests that need no data files (re-run 2026-10-28 against the final tests). Every one is caught:

  | Planted bug | Failing tests |
  |---|---|
  | No tie mean: ties broken by row order, in every path | 109 |
  | The straddling tie group ignored in Irrelevant@k | 55 |
  | Exact-precision divided by min(k, n) instead of k | 59 |
  | Protocol B: a cluster's first member earns its own label, not the cluster's | 18 |
  | Protocol B: recall divides by judged products, not clusters | 19 |
  | First-member order statistic ignores m > 1, in the expected discount | 8 |
  | The same, in the probability of reaching the top k | 8 |
  | Protocol B ignores score ties | 11 |
  | Tie groups cut at the deepest cutoff instead of kept whole | 4 |
  | Equal scores tie even when not neighbours (the run re-sorted by score) | 7 |
  | A cluster counts as I if any member is | 2 |
  | Repeats earn their cluster's gain | 24 |
  | judged@k counts a whole straddling group as shown | 7 |

  The first five are the first version's planted bugs, re-planted in the current code; against the first version's smaller test set they failed 63, 19, 25, 7 and 11 tests. The other eight target the review fixes.
- **The anchor command's test path** is exercised with a fake sealed read (`monkeypatch`). It checks the ledger purpose string and note, the merge into `anchors.json` that leaves other keys alone, and the gate, including the deferral when two tables fall inside the tolerance. A reviewer's test checks that the dev path never opens a test file and that the test path reads labels only through the ledger.

## 7. Numbers measured on dev (agent-run, 2026-10-28)

`uv run esci anchor random --split dev` covers 4,068 queries and 82,360 judgments. The results go to `results/anchors.json` under `closed_form_random.dev`.

| Gain table | Random nDCG (full) | Random nDCG@10 | Full-list distance from 0.7483 |
|---|---|---|---|
| linear_corrected | 0.743179 | 0.573168 | 0.005121 |
| linear_swapped | 0.710038 | 0.537193 | 0.038262 |
| exp_corrected | 0.732387 | 0.561062 | 0.015913 |
| exp_swapped | 0.707196 | 0.534303 | 0.041104 |

- The label-only random baselines are Irrelevant@4 0.353963 and Exact-precision@4 0.427945. No query is excluded, and no query has IDCG 0. Over the 2,318 dev queries with a judged I, random Irrelevant@4 is 0.621191 (the secondary number of Sec. 2; L4-readme-s1 scores 0.229328 over all queries and 0.402461 over those).
- **Monte Carlo, the week-1 exit criterion** ("Monte Carlo matches the closed form to <1e-4", plan 2.8): 2,000 uniformly random strict orderings of all of dev, scored through `evaluate_frame`, average 0.743183 against the closed form's 0.743179. The difference is +3.2e-6 with a standard error of 3.47e-5 (SD of one draw's mean 0.00155), so the criterion holds with room to spare and the test can resolve it (`test_dev_monte_carlo_through_evaluate_frame_is_within_1e4_of_the_closed_form`, about a minute). The second pass reran the same 2,000 draws and got the same numbers. The reviewer's three extra 2,000-draw runs with a different row order gave −8.05e-5, +2.55e-5 and +3.93e-5, each with an SE of about 3.4e-5.
- The first evidence offered for that criterion was too weak to show it: 40 strict orderings scored by pytrec_eval gave 0.743022 ± 0.000242 SE, a difference of 1.57e-4 that cannot resolve 1e-4. It remains a useful check of a different kind, since pytrec_eval shares no code with our evaluator.
- The swap alone moves random nDCG on dev by 0.0331 (0.7432 against 0.7100).
- The gate applies to test only, because 0.7483 is a test-set number. The 0.005 dev gap is not a gate result. Dev is a different sample of queries. The orchestrator runs `--split test`, which is a declared-exception read logged in the ledger. Its ledger note names everything the read produces: the random nDCG under four tables, plus random Irrelevant@4 and Exact-precision@4. The latter is the mean per-query E-share, so it is a label-mix aggregate too.

Why the gate tolerance is ±0.003: SQID's 0.7483 may come from one random draw rather than the closed form. One draw's mean has SD of about 0.0015 · √(4068/8956) ≈ 0.001 on test (an inference from the dev measurement), so a single draw lands within 0.003 of the closed form with high probability. On dev, linear_corrected sits 0.011 to 0.036 from each of the other three tables (the two swapped tables are only 0.003 from each other, which does not matter here). Requiring linear_corrected to be the closest table guards against its nearest rival, exp_corrected.

The gate has three outcomes, following plan 2.8:
- **PASS:** linear_corrected is within ±0.003 and is the only table that is.
- **FAIL:** linear_corrected is outside ±0.003, whatever the other tables do.
- **DEFERRED:** linear_corrected and at least one other table are both within ±0.003. The plan says "the week-3 L4 diagnostic decides", so `gate()` returns `pass: None`, not a pass, even when linear_corrected is the closer one. Two tables can both sit inside ±0.003 only if they are within 0.006 of each other. On dev, linear_corrected's nearest rival, exp_corrected, is 0.0108 away, so a deferral would need test to behave quite differently from dev.

## 8. Questions an interviewer will drill on

**1. "Random ordering scores 0.74. Doesn't that make full-list nDCG useless?"**
It compresses the metric; it does not make it useless. Random is high because the candidates are Amazon's own top results (43% Exact on dev), the lists are short, the last rank still carries a discount of about 0.23, and S and C are nearly worthless. Random is not the floor, though: the worst ordering averages 0.56 on dev, and the paper's catalog-wide BM25 scored 0.675, below random's 0.748. So I report lift over random and the share of headroom captured. Amazon's fine-tuned baseline captures 43%. I also report Exact-precision@4 and Irrelevant@4, which are not compressed this way.

**2. "Derive the random baseline."**
Each position holds mean(g) in expectation, so E[DCG@k] = mean(g) · Σ_{r ≤ min(k,n)} 1/log2(r+1). IDCG is fixed by the judged gains, so E[nDCG] = E[DCG]/IDCG exactly. If the denominator depended on the ordering, that step would fail, because the expectation of a ratio is not the ratio of expectations. As a check, an all-tied run through the tie-aware code reproduces the closed form to 1e-15.

**3. "How do you handle ties, and why does it matter?"**
Ties are common:
- in bf16, sigmoid outputs collapse logits from 4 to 9 into 6 values;
- BM25 gives duplicate texts identical scores;
- trec_eval then breaks ties by docno, so the number depends on ASIN strings.

I use McSherry and Najork: each tie group contributes its gain sum times the mean discount over the positions it occupies. That is the exact expectation over all tie orderings. It is deterministic, adds no seed variance, and gives a constant scorer exactly the random baseline. On the dev runs I have, 208 of 4,068 queries hold an exact fp32 tie, and breaking them by product_id ascending rather than descending moves Irrelevant@4 by 2.5e-4: small, but a bias set by ASIN strings. The same rule covers retrieval runs, where only neighbouring ranks with equal scores tie.

**4. "Why IDCG over all judged items rather than the ones the run returned?"**
The denominator has to be a property of the query, not of the system. Otherwise a system that drops hard candidates, or a retriever that finds few judged items, would be normalized by a smaller ideal and look better. A fixed IDCG also makes paired nDCG differences proportional to DCG differences, query by query.

**5. "What is the S/C swap, and how do you know which gains a published number used?"**
The official script maps S to 0.01 and C to 0.1, the reverse of the paper. That moved Amazon's own baseline from 0.8562 to 0.83. To tell which gains a published number used, I compute closed-form random under all four tables: linear and exponential, each corrected and swapped. Only the table SQID used should land within ±0.003 of their 0.7483. On dev, the corrected linear table is 0.011 to 0.036 from each of the other three, while one random draw's noise is about 0.001 on test. That is the week-1 gate.

**6. "Walk me through Irrelevant@4 with ties."**
Only the tie group that straddles position 4 is uncertain. Groups above it are always shown, and groups below it never are. If that group starts at a and has g members, n_I of them Irrelevant, its m = 4 − a + 1 open slots take a uniformly random m-subset. The probability of no Irrelevant is C(g − n_I, m)/C(g, m), so P(at least one) = 1 − C(g − n_I, m)/C(g, m), or 1 outright if an Irrelevant sits in a group fully above position 4. I use a probability because the user-visible failure is the event "an Irrelevant shows in the top 4", not the count.

**7. "Why drop no-Exact queries from Exact-precision but keep zero-IDCG queries in nDCG?"**
nDCG follows the official convention (`trec_eval -c`) so the numbers compare with published ones, and a zero-IDCG query scores 0 for every system anyway. Exact-precision is undefined when nothing is Exact, so it is null, and the excluded count is printed next to the mean. Nothing is dropped silently: on dev both counts are 0.

**8. "Your retriever surfaces products Amazon never judged. How do you score it?"**
I report two bounds. The lower bound scores unjudged items as irrelevant; the upper scores them as Exact. A claim has to hold at both. judged@10 shows how far apart the bounds can be, and recall is called pool recall, because it is biased toward Amazon-like retrievers and is not a lower bound on true recall. The upper nDCG can exceed 1, because both bounds share a fixed judged-only IDCG; a denominator that moved with each system's unjudged items would break paired comparisons. The tests for these bounds are on DCG@10.

Ties are handled the same way as in reranking. The served rank order fixes which group comes first, and a run of neighbouring ranks with exactly equal scores is a tie group, scored as the mean over its internal orders. Otherwise an Exact tied with an Irrelevant at rank 1 would score DCG@10 1.0 or 0.63 depending on which row the retriever happened to write first. Only neighbours tie, because a multi-stage pipeline's score column mixes scales. `tied@10` shows how much of the top 10 the tie rule decided.

**9. "How do you treat duplicate products?"**
I credit each content cluster once:
- the first-ranked member earns the cluster's best judged label, even if that member was unjudged;
- repeats earn 0 under both bounds;
- IDCG ranks one gain per judged cluster;
- recall divides by relevant clusters.

Otherwise returning three copies of an Exact triples the gain, and a pool containing two copies of one Exact makes recall 1 unreachable. Duplicates also tie with each other under a text-only scorer, so the first member's position is an order statistic: with m copies in a tie group of g, the first lands j places in with probability C(g − j − 1, m − 1)/C(g, m).

In reranking (Protocol A), the headline stays per product, because the official metric and every published anchor are per product. The cluster-once number is a sensitivity row: on dev it is 3.9e-4 to 4.9e-4 lower in nDCG across the five L2 and L4 runs, all of it from the 84 queries (2.06%) that hold two judged products of one cluster.

**10. "How do you know the evaluator is right?"**
I used seven independent checks:
- hand-derived spec cases;
- brute-force enumeration of every consistent ordering for tied lists, including retrieval runs with clusters;
- Monte Carlo against the closed form: 2,000 random orderings of dev through the real evaluator land 3.2e-6 from it, with a standard error of 3.5e-5, which meets the plan's <1e-4 week-1 criterion;
- agreement with pytrec_eval to 1e-12 on strict rankings, using integer grades because nDCG is scale-invariant;
- a vectorized path that matches the scalar path to 1e-12 under heavy ties;
- mutation testing, where thirteen planted bugs were each caught;
- two independent reviews that wrote their own reference implementations and found real defects (Sec. 10).

On real data, the dev closed form equals the all-tied bulk run to 8e-16.

**11. "Exact-precision drops queries with no Exact. Why doesn't Irrelevant@4 drop queries with no Irrelevant?"**
Because they answer different questions. Exact-precision on a query with no Exact is 0 for every system: there is nothing to measure, so the query is null and the count is printed. Irrelevant@4's headline is "the share of queries where an Irrelevant shows in the top 4", and a query with no judged Irrelevant is a query where that cannot happen, which is a legitimate part of that share. Those queries score 0 for every system, so paired differences and relative cuts are unchanged. The cost is dilution: on dev 1,750 of 4,068 queries (43%) have no judged I, so absolute differences are 0.57 of what they would be over the other 2,318. I report that subset too, with its n: random Irrelevant@4 is 0.354 over all dev queries and 0.621 over those with a judged I.

**12. "Your retrieval run has an Exact and an Irrelevant tied at rank 1. Which one did you score first?"**
Neither: I take the expectation over both orders, so DCG@10 is (1 + 1/log2 3)/2 = 0.815 and pool recall@1 is 0.5. The rank column still decides everything that is not a tie, because in a multi-stage pipeline the scores of different stages are not comparable. If a team wanted the served tie-break scored as is, `ties="rank"` does that, but then the number depends on how the writer broke the tie.

**13. "Can your numbers be compared with the TREC Product Search track's?"**
Only on TREC's own queries and grades, and only with TREC's settings: gain equal to the grade (3, 2, 1, 0), nDCG@10 with unjudged products at 0, and recall counting grades 3 and 2 as relevant. The same retrieval function computes those, and a test holds it to pytrec_eval. Two caveats: trec_eval breaks ties by docno where I take the expectation, so I report `tied@10` beside any comparison; and ESCI's corrected gains (1, 0.1, 0.01, 0) are a different scale, so an ESCI nDCG and a TREC nDCG are never put in one table.

## 9. Things not to say

- "Pool recall is a lower bound on recall." It is neither a lower nor an upper bound.
- "Random is 0.74, so 0.85 is a 15% improvement." Say lift over random, or headroom captured.
- "nDCG can't exceed 1." Our Protocol B upper bound can, by design.
- "We break ties randomly." We take the expectation, which is the mean over every tie-break.
- "The official evaluator is trec_eval, so it's right." It swaps S and C, and it breaks ties by docno.
- "Tie-breaking is the retriever's job." Then the retriever's id strings set the number. The evaluator takes the expectation in Protocol B too.
- "Random is the floor of full-list nDCG." The worst ordering is about 0.56 on dev, and a bad ranker can score below random.
- "Evaluation credits each duplicate once." Say which number: Protocol B and the sensitivity row do; the Protocol A headline is per product, like the official metric.

## 10. What the reviews found (2026-10-28)

Two reviewers tested the first version independently, from the plan and the architecture rather than from the code. Their tests are in `tests/test_evaluator_review1.py` and `review2.py`. What they found, and what changed:

| Finding | Change |
|---|---|
| Protocol B read only the rank column, so a tie-break moved DCG@10 and pool recall | Tie groups of consecutive equal scores, scored as expectations; `tied@10`; `ties="rank"` to opt out (Sec. 3.6) |
| Protocol A could not credit clusters once, though plan 2.2 asks for it | `evaluate_frame(clusters=...)` as a sensitivity row; the per-product headline is a stated deviation (Sec. 3.7) |
| The week-1 gate passed when two tables fell inside the tolerance | A third outcome, DEFERRED, as plan 2.8 says (Sec. 7) |
| The <1e-4 Monte Carlo criterion was not shown | 2,000 draws through `evaluate_frame`: +3.2e-6, SE 3.5e-5 (Sec. 7) |
| None or NaN cluster ids became one real cluster in the dict form | Refused in both forms, as are ids like 7 and "7" |
| `aggregate(evaluate(...))` lost `n_zero_idcg` and could drop exact_p@k entirely | `evaluate()` returns `PerQueryMetrics`, which carries both (Sec. 4) |
| `evaluate_frame` accepted rows qrels does not judge | They raise unless `allow_unjudged=True` |
| A Protocol B run covering no judged query scored 0 silently | It raises unless `allow_empty=True`; `aggregate` reports `n_no_results` |
| The test anchor's ledger note named only the nDCG | The note names the random Irrelevant@4 and Exact-precision@4 too |
| Study-guide slips: dev E share, random as a floor, the no-I dilution, the two official scripts, the sigmoid threshold, the logit range's source, the summation-order claim | Corrected in Secs. 1, 2, 3.2, 4 and 8 |
| The negation slice needs a tie-aware "is a flagged item in the top k" metric | `flagged_at_k` and `evaluate_flags` (Sec. 3.5); `text.negation_metric_report` computes the slice with it |
| Protocol C needs R@100 at grade ≥ 1 (E+S+C) | Not needed: the track counts grades 3 and 2 as relevant, so its R@100 is `pool_recall_es@100` under `TREC_LABELS` and `TREC_GAINS`, pinned to pytrec_eval (Sec. 3.6) |
| `ruff format` failed on the builder's files | Formatted; no line in the evaluator's files exceeds 100 characters |

A second pass on 2026-10-28 rechecked the numbers in this guide, all but the timings of Sec. 4, against the code, dev data and torch, re-planted the thirteen bugs of Sec. 6 against the final tests, strengthened the Protocol B tie test (it now also runs with cutoffs shallow enough for tie groups to straddle the deepest one), and added the Protocol C test.
