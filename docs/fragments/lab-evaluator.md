## 2026-10-28: Evaluator review fixes and the week-1 Monte Carlo criterion (agent-run, DONG)

### What changed

Two independent reviews of `src/esci_search/evaluator.py` found two major gaps and a set of smaller ones. The fixes, all uncommitted at the time of these runs:

- **Protocol B is tie-aware.** `evaluate_retrieval` read only the rank column, so how a retriever broke an exact score tie decided DCG@10 and pool recall. A tie group is now a maximal run of consecutive ranks with exactly equal scores, scored as the expectation over its internal orders. New column `tied@10`; `ties="rank"` restores the old behaviour.
- **Protocol A can credit content clusters once** (`evaluate_frame(..., clusters=...)`), as a sensitivity row beside the per-product headline. Tied duplicates use the order statistic P(first at offset j) = C(g−j−1, m−1)/C(g, m).
- **Smaller fixes:** the week-1 gate defers when two gain tables fall inside ±0.003 (plan 2.8); None/NaN and look-alike cluster ids are refused; `aggregate(evaluate(...))` reports `n_zero_idcg` and keeps exact_p@k on slices with no judged E; `evaluate_frame` refuses unjudged rows unless `allow_unjudged=True`; a Protocol B run covering no judged query raises unless `allow_empty=True`, and `aggregate` reports `n_no_results`; the test anchor's ledger note names the random Irrelevant@4 and Exact-precision@4 it also writes; `evaluate_flags` and `flagged_at_k` give the negation slice a tie-aware metric.
- **Protocol C** (TREC 2023 Product Search, optional): `TREC_LABELS` and `TREC_GAINS` route NIST grades through `evaluate_retrieval`. A reviewer asked for R@100 at grade ≥ 1, but the track counts grades 3 and 2 as relevant (Campos et al. 2023), which is `pool_recall_es`. A test holds nDCG@10 and R@10/R@100 to pytrec_eval at `relevance_level=2` on 200 synthetic queries.

### Week-1 exit criterion: Monte Carlo matches the closed form to <1e-4

2,000 uniformly random strict orderings of all 4,068 dev queries (82,360 judgments), scored through `evaluate_frame`, numpy seed 0:

| Quantity | Value |
|---|---|
| Closed-form random nDCG, `linear_corrected` | 0.743179 |
| Mean over 2,000 draws | 0.743183 |
| Difference | +3.20e-6 |
| SD of one draw's dev mean | 0.00155 |
| Standard error of the mean | 3.47e-5 |

The criterion holds, and the standard error is small enough to resolve it. The first evidence (40 pytrec_eval draws: 0.743022 ± 0.000242, a 1.57e-4 gap) could not. The test is `tests/test_evaluator_review1.py::test_dev_monte_carlo_through_evaluate_frame_is_within_1e4_of_the_closed_form` (`-m data`, about a minute). A rerun of the same 2,000 draws in the second pass gave the same numbers.

### Dev numbers behind the fixes

- **Ties in the dev Protocol A run files:** L2-minilm-l12-zs and L2-bge-small-zs hold exact fp32 ties in 208 queries (262 groups, 70 mixing labels, 169 spanning two or more content clusters, up to 8 products); the three L4-readme seeds in 208 or 209 queries (262 or 263 groups). On L2-minilm-l12-zs, ranking the ties by product_id ascending gives Irrelevant@4 0.247542 and nDCG 0.824375, descending gives 0.247788 and 0.824405, against tie-aware values of 0.247764 and 0.824394.
- **Exact-title duplicates:** 36,975 US products (3.04%) share an exact title with another product, more than twice the 15,849 in the audit's full-content clusters.
- **Cluster-once sensitivity** (audit's `dup_clusters.parquet`): 84 dev queries hold 105 groups of two or more judged products of one cluster (149 pairs). Per product minus once per cluster, over all 4,068 queries:

  | Run | nDCG | Irrelevant@4 | Exact-precision@4 | Queries whose nDCG moves |
  |---|---|---|---|---|
  | L2-minilm-l12-zs | +4.76e-4 | +1.07e-3 | +1.50e-3 | 72 |
  | L2-bge-small-zs | +4.87e-4 | +1.23e-3 | +1.61e-3 | 72 |
  | L4-readme-s1 | +4.20e-4 | +8.19e-4 | +1.38e-3 | 71 |
  | L4-readme-s2 | +3.99e-4 | +9.42e-4 | +1.34e-3 | 71 |
  | L4-readme-s3 | +3.91e-4 | +9.42e-4 | +1.34e-3 | 71 |

  The L4-readme-s1 minus L2-minilm-l12-zs nDCG gap is 0.02702 per product and 0.02707 once per cluster.

- **Irrelevant@4 without the no-I queries:** 2,318 of 4,068 dev queries have a judged I. Random Irrelevant@4 is 0.353963 over all queries and 0.621191 over those; L4-readme-s1 scores 0.229328 and 0.402461.
- **Worst possible ordering** (gains ascending): dev nDCG 0.5607 on average, 0.194 at the lowest query.
- **Sigmoid saturation** (torch 2.14.1, first logit on a 0.01 grid with sigmoid exactly 1.0): bf16 6.24, fp16 8.32, fp32 16.64; logits 4 to 9 give 6 distinct bf16 values.

### Anchor rerun

`uv run esci anchor random --split dev` after the fixes reproduced every number in `results/anchors.json` bit for bit (random nDCG 0.743179 under `linear_corrected`, Irrelevant@4 0.353963, Exact-precision@4 0.427945, all-tied bulk check 7.77e-16); only `computed_utc` changed. It did so again after the second pass below (22:12 UTC). The test split was not read.

### Tests and speed

237 evaluator tests (16 spec, 150 module, 71 from the two reviews; 11 need the ESCI files) pass in about 80 s (5 min 26 s while other sessions held every core). Thirteen planted bugs were each caught (counts in the study guide, Sec. 6). Best of 3 on DONG, first pass: dev Protocol A 0.03 s (0.33 s with the 1.2M-product cluster map); Protocol B on 4,068 × 500 rows 0.68 s (1.38 s clustered), on 8,956 × 500 rows 0.97 s (2.12 s clustered). Tie handling roughly doubled Protocol B's time.

### Second pass (verification, same evening)

A second agent pass rechecked the review fixes before they were committed:

- Reproduced every review finding with the old behaviour (for Protocol B, `ties="rank"`) and confirmed the fix: the E/I pair tied at 5.0 scores DCG@10 1.0 or 0.6309 and pool recall@1 1 or 0 by row order, 0.8155 and 0.5 tie-aware; the reviewer's six-item run scores 1.406207 or 0.986853, 1.152871 tie-aware.
- Recomputed every dev number above and in the study guide from the code, dev data and torch; all matched. Two study-guide statements changed: the worst bulk-vs-scalar disagreement is now quoted from a reproducible run (1.8e-15 on 181,215 heavy-tie rows, where the guide said 1.3e-15 with no recipe), and "the cluster-once differences favour better rankers" was dropped, since the five runs show the opposite slightly.
- The first-member order statistic matches exact subset enumeration (groups up to 18, up to 5 members) to 1.1e-16.
- Protocol C: added `TREC_LABELS`, `TREC_GAINS` and the pytrec_eval test above. The Protocol B tie test now also runs with cutoffs shallow enough for tie groups to straddle the deepest one; that raised the failures of a planted "cut groups at the deepest cutoff" bug from 1 test to 4.
- Wrapped the six lines over 100 characters left after `ruff format`.
- Timings could not be re-verified: other sessions held every core all evening, and best-of-3 re-runs came out 1.3 to 3 times slower than the first pass, so the first-pass figures stand as best-case numbers.
