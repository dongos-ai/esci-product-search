# Study guide: leakage controls

`src/esci_search/leakage.py` holds the plan's leakage controls (section 2.2): a feature allowlist, a perturbation test, a cross-fitting guard and a train-only guard for calibration data, plus thin wrappers over the audit's overlap and duplicate numbers. Agents wrote it on 2026-10-28 at your request. An independent review the same day found real holes in the first version, and section 12 lists what changed and why. This guide is what you need to defend it line by line: the threat model, the derivations behind every tolerance, the design choices, the edge cases, and the questions an interviewer will drill on.

Read it with the code open. Every number below was produced on DONG on 2026-10-28 (agent-run), from `prepared/` only. Nothing here read `sealed/`. Re-run before quoting.

## 1. The idea in one paragraph

A leak is information a model or an evaluation uses that a served query would not have, or that encodes the answer or the split. In quant terms it is look-ahead bias, and offline evaluation is a backtest. A served query arrives with its text and meets the catalog. It does not know which judged list it came from, where its row sat in a file, how many candidates Amazon judged for it, its split or sampling source, its labels, or the id the dataset gave it. Each control checks one side of that boundary. The allowlist governs what a model may read by name, the perturbation test checks on data whether a score depends on anything other than the query and the product, and cross-fitting ensures no model scores a query it trained on. Every check raises `LeakageError`, a subclass of `AssertionError`, so later stages call them from their own tests and a leak fails CI instead of inflating a number.

How a stage uses it:

```python
from esci_search import leakage, runs

# products: the catalog frame (product_id plus the text fields the scorer reads)
leakage.check_feature_columns(feature_names)            # before training LightGBM
report = leakage.perturbation_check(                    # in the stage's test file
    score_fn, runs.candidates("dev"), products, "ltr", qrels=runs.labels("dev")
)
leakage.assert_cross_fitted(scored_queries, train_queries_of_that_model)
leakage.assert_train_only(calibration_queries, what="int8 calibration")
```

`score_fn(candidates, products)` must compute everything it uses from the ids, the query text and the product text it is handed (section 4.6). For the L5 check that means one scorer that builds the feature table and then calls `model.predict`, not a feature table built upstream and passed in.

## 2. What leaks in ESCI, and how much signal our files carry

The KDD Cup 2022 leaks are documented. ETS-Lab (arXiv 2208.00108) used the share of a query's products found in the Task-1 list (about +0.005 on Task 2), products per query (about +0.002) and query-group statistics (about +0.008). They also reported that the catalog order was not randomized (train, then private test, then public test) and that most queries have 16 or 40 candidates. The Task 2/3 winners (Ant Group) used a LightGBM post-processing flag for "is in the Task-1 public test".

I measured how much of that signal survives in our prepared files (train labels only, dev untouched):

| Leak | Measured on our files | Guard |
|---|---|---|
| Candidates per query | Dev: 2,963 of 4,068 queries have exactly 16 candidates and 510 have exactly 40 (min 8, median 16, max 188). On train, the Irrelevant share is 14.9% in 16-lists, 18.1% in 40-lists and 21.6% in other sizes. The Exact share is flat (43.0%, 43.6%, 44.2%) | `candidates_per_query`; `candidate_subset` |
| Catalog row order and Task-1 membership | 482,105 of 1,215,854 US products are judged in Task 1. Row index predicts "judged" with AUC 0.588: the judged share is 0.29 to 0.32 in each of the first five deciles of the file, and 0.42 to 0.60 in each of the last five | `row_order`, `task1_membership`; `catalog_order` |
| Catalog row order and split | Row index does not separate test-only products (130,144) from train/dev-only ones (317,205): AUC 0.486 | `row_order` |
| Position within a judged list | Within-query AUC of file position: 0.491 for Exact, 0.516 for Irrelevant. Almost no signal in our file | `row_order`; `candidate_order`, `candidate_reverse` |
| Query id and sampling source | query_id predicts the hidden `source == "negations"` with AUC 0.314 on train (16,820 queries), 0.300 on dev (4,068) and 0.325 on test (8,956). Pooled, the 2,080 queries with query_id < 5,000 are 44.9% negations, against 5.0% above. AUC for nlqec: 0.101 | `identifier`; `id_relabel` |
| Per-query label priors, label itself | Target leakage by definition | `label_prior` |
| Query-group statistics | Not measured; ETS-Lab, +0.008 | `query_group_stats`; `candidate_subset` |
| Split, role, fold | By definition | `split_membership` |
| Sampling source tag | Slices only: other, parse_pattern, negations, behavioral, nlqec | `source_tag`; hidden from scorers |
| HF mirror split column | Not in our data (we used the official files); banned for any re-export | `mirror_split` |
| Identifiers as features | A tree splits on id ranges and memorizes per-id labels | `identifier` |

Three readings matter in an interview:
- **Where our measured signal is small, the ban still stands.** It costs nothing, and the signal comes back with any re-export. A pandas index written to parquet, a file sorted by label during preprocessing, or the mirror's split column would each reintroduce it.
- **Row order is a real leak for Protocol B even on our files.** Pool recall rewards retrieving judged products, and the row index predicts "judged" at AUC 0.588. bm25s and FAISS return row positions, and an argsort breaks score ties by position. A retriever whose ties break by row would therefore drift toward or away from judged products for no reason. The catalog shuffle catches exactly that.
- **Hiding a column does not hide its information.** The first version hid `source` from every scorer but handed it `query_id`, which carries much of the same signal: low ids are mostly negation queries, in every split. An id is a join key, and the only safe thing to do with it is join. The `id_relabel` perturbation checks that on data.

## 3. The feature allowlist

### 3.1 Design

| Choice | Why |
|---|---|
| **Default-deny, with closed patterns.** A feature must fullmatch a pattern in `FEATURE_ALLOWLIST`, and every pattern is closed: a field from a fixed list, an attribute from a fixed list (`attr_{brand,color,size,unit,number,pack}_{match,conflict}`, `neg_term_in_{field}`, `query_has_{negation,number,unit}`), or a model name from a registry (`ZERO_SHOT_BIENCODERS`, `ZERO_SHOT_CROSS_ENCODERS`, `RETRIEVERS`, `CROSS_FITTED_MODELS`) | A deny-list only stops the leaks someone already thought of. With closed default-deny, a new feature needs a written pattern or registry entry, and a reason, before it can exist. The first version ended 8 of its 12 patterns in an open tag (`[a-z0-9]+(_[a-z0-9]+)*`), so `attr_judged_count`, `cos_minilm_l12_zscore` and `query_has_40_candidates` passed: for those prefixes, "default-deny" was the ban list alone |
| **A banned list with reasons as well** (`BANNED_FEATURES`) | It gives two things the allowlist can't. The error says *why*, citing the source where there is one, and a ban beats any allowlist pattern. Two tests check that the bans stand on their own: one sets the allowlist to `.*` and checks all 85 banned examples, the other puts the first version's open tags back and checks that the leak names the review found are still rejected |
| **Bans match tokens of a normalized name; the allowlist matches the raw name exactly** | Bans should be hard to dodge. `normalize_feature_name` turns `smallVersion`, `Small-Version` and `__small_version__` into `small_version`, and splits acronym runs first, so `NCandidates`, `EShare` and `ESCILabel` become `n_candidates`, `e_share` and `esci_label` (the first version glued them into `ncandidates`). Each pattern is searched in `_name_`, so `_row_` hits the token `row` anywhere but never the `row` inside `arrow`. Allowed names, by contrast, must already be canonical (`BM25_Title` is rejected), which keeps one spelling per feature |
| **Bans cover the natural spellings, not one word order** | The review found eleven natural names of the plan's own leaks that no ban hit. Now a count after the noun (`candidate_count`, `judged_count`), `judged` anywhere, a statistic on either side of a label token (`share_exact`, `frac_irrelevant`, `is_exact`), a z-score or maximum next to the query or list (`bm25_zscore_in_query`, `query_max_bm25`) and original or sort order (`orig_rank`, `sort_order`) are banned |
| **Single words are banned only where they mean the label or the split** | `gain`, `grade` and `relevance` are banned bare or next to a label, query or statistic token; `id` bare or in `query_id`, `product_id` and kin; the mirror ban needs a split word. Since a ban always wins, the first version's single-word bans meant `xfit_teacher_expected_gain` (the L6 teacher ranks by an expected gain), `zs_relevance_logit`, `attr_grade_match` ("food grade"), `attr_model_id_match`, `attr_n_items_match` (a pack count), `attr_usb_hub_match` and `cos_hf_minilm` could never be allowed. `price_pattern` was dropped: the ESCI sources are behavioral, negations, nlqec, other and parse_pattern |
| **The name's prefix declares where the value comes from** | `bm25_`, `match_`, `len_`, `missing_`, `attr_`, `neg_term_in_` and `query_has_` are functions of the query text and the catalog. `cos_` and `zs_` come from registered zero-shot models that never saw ESCI labels. `rank_`, `rrf_`, `fused_` and `found_by_` are outputs of registered retrievers over the full catalog. `xfit_` marks scores from models that trained on ESCI labels (`xfit_teacher`, optionally with an output such as `_expected_gain`), and those must pass `assert_cross_fitted` |
| **Keys are not features** | `query_id` and `product_id` reach every scorer as join keys, and `check_feature_columns` still rejects them as features. Pass it exactly what the model sees (LightGBM's `feature_name`), never the frame with keys and labels |

Every raw column of the prepared files is rejected as a feature (a data test checks this against the real schemas). `query_id`, `query`, `query_norm` and `product_id` hit `identifier`, `esci_label` hits `label_prior`, `source` hits `source_tag` and `role` hits `split_membership`. The product text columns are not banned but are not on the allowlist either, because raw text is a model input, not a feature.

### 3.2 What the names cannot prove

A name is a declaration, not a proof. Nothing stops someone from storing a fine-tuned model's cosine under `cos_`, or a list z-score under a registered model's name. Two checks run on data instead of names: the perturbation test (does the value depend on position, the catalog order, the ids or the other candidates?) and the cross-fitting guard (did the model that produced an `xfit_` score train on that query?). In the interview, say that the allowlist is the cheap first gate and the data checks are the ones you trust.

The data check sees only what the scorer computes. The first version handed `score_fn` every candidate column without a banned name, so a feature table built upstream rode through every perturbation unchanged: `candidate_subset` drops rows but never recomputes a value. A list-size flag named `query_has_40_candidates`, a judged-list count named `attr_judged_count`, a within-list z-score named `cos_minilm_l12_zscore` and a per-query Exact share named `attr_share_exact` each passed both gates. That was the review's blocker. Now each of those names fails the name gate twice (no closed pattern admits it, and a ban hits it), and the perturbation test refuses any column beyond ids and text (section 4.6). The L5 check therefore rebuilds its features inside `score_fn`, or checks each feature builder as a scorer of its own.

Within-list features (`bm25_title` minus the query's max, z-scores within a list) are not allowed: no closed pattern admits them, and `query_group_stats` bans the usual spellings. In Protocol A the list is Amazon's judged list, so its statistics carry the 16-vs-40 construction. Add them only for a model trained on our own fused lists, with a pattern and a reason, after the subset perturbation passes.

## 4. The perturbation test

### 4.1 What a leak-free scorer satisfies

Write the scores as s = f(C, P), where C is the candidate table and P the catalog. A pointwise scorer is one whose score for a row depends only on that row's query text, the product's content and catalog-wide statistics. It satisfies four identities:

1. **Candidate equivariance:** for any row permutation π, f(πC, P) = π f(C, P). Position does not matter.
2. **Catalog invariance:** for any permutation σ of the catalog rows, f(C, σP) = f(C, P). Catalog order does not matter.
3. **Subset consistency:** for any subset S of the candidate rows, f(C_S, P) = f(C, P)_S. The other candidates do not matter.
4. **Id invariance:** for any renaming ρ of the query and product ids, applied to C and P alike, f(ρC, ρP) = f(C, P). The ids are join keys; nothing may be computed from them.

`perturbation_check` tests instances of each, plus two controls:

| Perturbation | What changes | What it catches |
|---|---|---|
| `identity` | Nothing: the same inputs again | Nondeterminism within this process. If this fails, no other row of the report can be read as an order effect |
| `candidate_order` | Candidate rows in a random cyclic order; scores realigned before comparing | Row index, position in the list, tie-breaks by position, batches formed from consecutive rows |
| `candidate_reverse` | Candidate rows reversed | The same, for certain: reversal flips every pair, while a cycle flips a given pair only about half the time |
| `catalog_order` | Catalog rows in a random cyclic order, and product ids renamed to `~` + id, which keeps their sort order | Catalog row index, bm25s/FAISS doc ids used as features, an embedding matrix looked up by position. The renaming also makes state keyed by the catalog's ids, or by an order-free snapshot of it (a cached or prebuilt index), miss |
| `candidate_subset` | Two draws, each compared on its kept rows: a random half of every list, and k of n candidates (1 ≤ k ≤ n − 1) spread over 1..n−1 within each list size | List size (16 vs 40) and thresholds on it, list statistics, candidate-set IDF, listwise models |
| `id_relabel` | query_id permuted among the queries and product_id among the products, in candidates and catalog alike | Id thresholds (query_id carries the sampling source), tables and caches keyed by the ids, product-id tie-breaks |
| `new_process` | Only for a scorer given as an import spec (`"module:function"` or `"file.py:function"`): two reruns in fresh interpreters, with PYTHONHASHSEED 1 and 2 and 1 and 2 threads | Float order that follows set iteration or the thread count, which `identity` cannot see |

Every run, the base included, gets a fresh scorer: `make_score_fn()` when you pass one, else a deep copy of `score_fn` taken before the first call. A scorer that raises on a perturbed input fails that perturbation, and the report names the exception. One that raises on the plain input simply raises.

### 4.2 Why subsets, and why two of them

A shuffle preserves every set, so any function of the set survives it. `list_size_leak` in the tests adds 0.01 × (candidates in the query) to BM25. It passes every other perturbation bit for bit and fails only `candidate_subset`. Without a subset, the KDD 16-vs-40 leak sails through a shuffle test.

The first version kept exactly ⌊n/2⌋ rows of every list, so any g(n) with g(n) = g(⌊n/2⌋) on the frame's sizes passed. "Long list" (n ≥ 20) keeps its value from 40 to 20 and from 16 to 8, so a ranking that flipped on 40-candidate lists passed on a frame of 16- and 40-lists (on real dev only the 20 to 39 candidate lists exposed it). The spread draw fixes that. The m queries of each list size get k = 1 + ⌊(j + u)(n − 1)/m⌋ for j = 0..m−1 in random order, with u uniform. Every list with two or more candidates changes size, and every threshold above the smallest k of its size class is crossed: four 40-lists get k in 1–10, 10–20, 20–30 and 30–39, so `n >= 20` flips for at least one.

The spread alone moves a sparse list statistic less often than halving, though. A list maximum moves only when every row holding it goes and a smaller nonzero score stays, and that is likeliest at k = n/2. On the review's 40-query toy frames, a max-normalized BM25 was caught by halving in 178 of 200 frames, by the spread in 161 and by the two together in 191. On real data, with thousands of lists, either one catches it; the pair is for toy-sized frames and costs one more subset-sized run.

### 4.3 Why a cyclic permutation, and why reversal too

A uniform shuffle leaves about one row in place on average, and on a 3-row frame it is the identity one time in six, so a leaky scorer would pass a toy test by luck. `_cycle` draws a uniformly random n-cycle: take a random order p and send p[i] to p[i+1]. Every row moves.

Moving every row is not flipping every pair, though. A cycle flips the relative order of a given pair only about half the time, and a position tie-break shows only when a tied pair flips. A neural scorer with one exact tie (duplicate content) broken by row position passed all four of the first version's perturbations for 18 of 40 seeds. Reversal flips every pair, deterministically. On all of dev, a 1e-9 row tie-break on title BM25 reorders 3,140 queries under one cycle and 3,585 under reversal, which is every query with an exact tie. Each perturbation draws its randomness from `default_rng([seed, index])`, so choosing a subset of perturbations does not change the others' draws.

### 4.4 The tolerances, derived

**Lexical and LTR: bit-identical.** Lucene BM25 is

score(q, d) = Σ_{t ∈ q} IDF(t) · tf(t,d)(k1+1) / (tf(t,d) + k1(1 − b + b·|d|/avgdl)),  IDF(t) = ln(1 + (N − df(t) + 0.5)/(df(t) + 0.5)).

N, df(t) and Σ|d| are integer counts, exact in any order. Float64 holds integers exactly up to 2^53 ≈ 9 × 10^15, and Σ|d| over the 1,215,854 titles is 21,013,219 tokens. avgdl is one division of two exact integers. The per-pair sum runs over the query's terms in query order. So no floating-point operation depends on row order, and bit-identity is achievable. Because it is achievable, it is required: any difference means some operation depends on order. LightGBM's prediction is a sum of leaf values over trees in a fixed order, computed per row, so it is bit-identical too. "Bit-identical" means IEEE equality after mapping −0.0 to 0.0; for finite doubles that is the same bits.

Two traps. First, a lexical scorer that accumulates in catalog order (vocabulary ids assigned by first appearance, a sparse matrix summed column by column) can differ in the last bit after a catalog shuffle. The test fails it, and that is correct: canonicalize the accumulation order. Second, a sum over a Python `set` of strings, `for term in set(query.split())`, follows the string hash, which is randomized per process (PYTHONHASHSEED). It is deterministic within a process, so `identity` passes it, but it differs in the last bits across processes: over ten hash seeds the review's example printed eight different score vectors, so a re-score in a fresh process could never reproduce a committed run-file sha256. Iterate the query's own token order, or `sorted(set(...))`. `identity` covers this process only; the `new_process` check, which needs an importable scorer, covers the rest.

**Neural: 1e-5 where the computation repeats, a scaled bound where it changes.** GEMM kernels block the computation by matrix shape, and the padded length is the longest sequence in the batch. A different batch composition means different shapes, a different summation order, and different rounding. fp32's unit roundoff is 2^-24 ≈ 6e-8 relative, so on logits around 10 the expected drift is about 1e-6. Measured with the zero-shot ms-marco-MiniLM-L6-v2 at max_len 64, fp32 on CPU with 8 threads, one query per batch with rows sorted by product_id:

| Perturbation | 300 dev queries (6,163 pairs, seed 0) | All of dev (82,360 pairs) |
|---|---|---|
| `identity`, `candidate_order`, `candidate_reverse`, `catalog_order` | 0 scores changed | not run |
| `id_relabel` | 1 of 6,163 changed, by 9.5e-7; 0 queries reordered | not run |
| `candidate_subset`, half draw | 201 of 3,066 changed, max 4.8e-6; 0 reordered | [FULL-DEV half] |
| `candidate_subset`, spread draw | 267 of 3,032 changed, max 4.8e-6; 0 reordered | [FULL-DEV spread] |
| First version (one half draw) | 261 of 3,066 changed, max 5.2e-6 (this guide's first measurement) | 3,057 of 40,988 changed, max 9.8e-6; 0 reordered (the review's run) |

The logits ranged from −11.5 to 9.79 on the sample ([FULL-DEV logit range] on all of dev). Within a query, the median gap between adjacent scores was 0.214, the 1% quantile 5.6e-4, the smallest nonzero gap 6.7e-6, and 17 adjacent pairs tied exactly (duplicate content). Three things follow.

- **Where the computation repeats, 1e-5 and strict rankings.** Under `identity`, the candidate shuffles and the renamed catalog, serving batching recomputes exactly the same batches, and the scores were bit-identical. That is where the plan's "1e-5 with identical rankings" applies.
- **`id_relabel` changes the computation.** Batches sorted by product_id come out in another order once the ids are permuted, and one row moved by 9.5e-7, one fp32 step for |s| in [8, 16). At the sample's rate that is about 13 rows on all of dev; one inside an exact tie would split it and fail an honest scorer under a strict ranking rule. So `id_relabel` joins `candidate_subset` (new batch shapes) and `new_process` (another thread count) as the perturbations that recompute. For neural scorers they get the scaled bound below, and ranking changes are reported, not failed.
- **The subset bound scales with the scores.** The first version held the subset to 1e-5 as well, and this guide said that was "about 2× above the worst drift" (5.2e-6 on 300 queries). On all of dev the same check reached 9.8e-6, within 2% of the bound: a test-sized frame, another seed or a model with larger logits could have failed an honest scorer. The bound is now `NEURAL_BATCH_RTOL × max(1, max |s|)`. With 1e-5 and the largest logit of 11.5, that is 1.15e-4 on the sample and [FULL-DEV bound] on all of dev, [FULL-DEV ratio] the worst drift measured there and still about 1,800× below the median adjacent gap. It scales because fp32 rounding grows with the activations, and the largest logit tracks their scale; cosines (|s| ≤ 1) keep 1e-5.

bf16 has a unit roundoff of 2^-8 ≈ 4e-3, so it cannot meet these bounds on logits of this size. Run neural checks in fp32, as the architecture says for anything compared at 1e-5.

**Identical rankings.** This is the derivation to know cold. Suppose every score moves by at most ε, and items a and b swap order: s_a > s_b but s'_a < s'_b. Then

s_a − s_b = (s_a − s'_a) + (s'_a − s'_b) + (s'_b − s_b) < ε + 0 + ε = 2ε.

So once the tolerance check passes, every possible flip is between two items that were already within 2ε of each other. A lenient ranking check ("no flips except near-ties") would therefore be implied by the tolerance check and add nothing. The plan's "identical rankings" means something only if it is strict, including the tie structure: a tie that splits, or a split that becomes a tie, counts. Rankings are compared as weak orders: two score vectors rank a query identically, ties included, exactly when their dense ranks are equal.

Strict is right where the computation repeats, because there it is achievable: one query per batch, sorted by product_id, makes the batch a function of the candidate *set*, and the measurement above shows bit-identical scores. Global batching fails it: on the first version's 300-query measurement, batches of 32 consecutive rows flipped one near-tie under `candidate_order`. That flip is noise rather than a leak, but it is also avoidable, so the test sends you to serving batching, which the plan uses anyway. Strict is wrong where the computation must change (new batch shapes, a new order inside the batch, another thread count). There ranking changes are reported as notes, and by the derivation above they can only be near-ties. Metric differences under those perturbations are reported the same way.

**Per-query metrics: 1e-9.** Summing ~20 gains in another order moves a float64 metric by about 1e-15. The smallest real change on ESCI is a Complement (gain 0.01) and an Irrelevant (0) tied at ranks 187 and 188 of the longest judged list (188 items, IDCG 16.505) when the tie splits. The tie-aware expected DCG then moves by 0.01 × (1/log2 188 − 1/log2 189) / 2 = 6.7e-7, so nDCG moves by 4.1e-8. A full swap of the two moves twice that (DCG 1.34e-6, nDCG 8.1e-8); the first version of this guide gave the swap as the floor, 2× too high. In a 16-item list the same swap moves DCG by 5.3e-5. 1e-9 sits about 40× below the smallest real change and six orders of magnitude above summation noise.

### 4.5 Why the test needs a tie-aware evaluator, and the bug it caught

Ties are everywhere. In the title BM25 used by the data test, 3,585 of 4,068 dev queries (88.1%) contain an exact tie, 387 (9.5%) have a tie at the top, 31,779 of 82,360 rows sit in a tie, and 15,714 rows score exactly 0. An evaluator that sorts with a stable sort breaks ties by input order, so the metric itself leaks row order: shuffle the rows and the number moves while every score stays fixed. `evaluator.evaluate_frame` takes the expected value over tie orderings and also sorts by product_id inside a tie, so even its float sums are order-independent. Through the harness, title BM25 on all of dev gives per-query metrics identical to the last bit (max difference 0) under all six perturbations.

How big is the row-order artifact? Add a 1e-9 × row-index tie-break to the same BM25 and shuffle the dev rows once. It changes nDCG for 2,065 of 4,068 queries and moves the means by 0.0006 (nDCG), 0.0019 (nDCG@10), 0.0030 (Irrelevant@4) and 0.0009 (Exact-precision@4). That is the same order as the unadjusted minimum detectable nDCG difference at the plan's assumed SD_d (2.80 × 0.05 / √8,956 ≈ 0.0015; SD_d is an estimate, not a measurement). The plan's Holm-adjusted family-1 MDD is 3.58 × 0.05 / √8,956 ≈ 0.0019. File order alone could fake a small method effect.

The test suite caught a real bug in the first version of the harness. It realigned the shuffled scores to the original row order *before* calling the evaluator, so the evaluator always saw the same order and the 1e-9 check could never fire. A test with a deliberately order-dependent evaluator stub (`first_row_top_gain`) exposed it. The harness now evaluates each shuffled run in the order the scorer produced it. One exception is deliberate: an `id_relabel` run is evaluated under the original ids. The relabeling is a bijection on the same rows, and under the new ids the evaluator's product_id tie key would reorder its float sums inside tie groups, which is last-bit noise, not a leak.

The metric check must also compare something. qrels from another split used to make every per-query metric frame empty, while the report still said the metrics went through `evaluate_frame`. Now qrels must judge every candidate row (Protocol A judges every candidate), and the report says how many queries the metric check covered (`metric_queries`). If an interviewer asks "how do you know your test can fail?", this is the answer: every check has a test with a scorer or an evaluator built to fail it.

### 4.6 What the scorer is allowed to see

The scorer's view is default-deny, like the allowlist. `score_fn` gets:
- from the candidates: `query_id`, `product_id`, `query`, `query_norm`, and product text fields if they were joined in;
- from the catalog: `product_id` and the product text fields, under their raw names (`product_title`, `product_brand`, `product_color`, `product_bullet_point`, `product_description`) or the cleaned names of `text.product_frame()` (`title`, `brand`, `color`, `bullets`, `description`).

Dataset columns that the project's own loaders carry (`source`, `role`, `split`, `small_version`, `large_version`, `product_locale`, `example_id`) are *hidden*: dropped and listed in `report.hidden_columns`, so `runs.candidates()` can be passed as it is. Label columns are *refused* (`LeakageError`): labels sitting next to the scoring code mean they were in scope while it was written, so they go in only through `qrels=`. Every other column is refused too, with a message telling you to build features inside `score_fn`.

The first version did this the other way round: it hid only columns whose names hit a ban. A per-query constant like `source` survives every shuffle and every subset, and a precomputed feature survives every subset, so under a default-allow view a label stored as `is_exact`, `esci`, `y_true`, `relevant` or `ESCILabel`, or the source tag renamed `query_type`, reached the scorer and passed all four perturbations and the real metric check. This guide said a scorer that reads the source tag "crashes with ColumnNotFoundError instead of passing"; that held only for the literal name `source`. It holds now for any name, because nothing outside the list reaches the scorer.

The ids still reach the scorer, because joining needs them, and query_id carries the source tag (section 2). That is why `id_relabel` exists: an honest scorer only joins on the ids, so permuting them changes nothing, while a threshold on query_id, a label table keyed by (query_id, product_id), or the source tag looked up by query_id all move or raise `KeyError`. On real dev, a scorer that adds 1 for query_id < 5,000 fails it.

### 4.7 What the perturbation test does not prove

- **Training-time leaks.** It checks how a fixed scorer behaves at inference. A model trained on test queries, or with a target encoding computed on all the data, scores deterministically and pointwise and passes. The allowlist (target encodings by name), the cross-fitting guard and the sealed test cover that side.
- **State a fresh copy can't reach.** Each run gets a fresh scorer, so state in the object (an instance cache, a `functools.partial` argument) starts empty: a BM25 normalized by the query's maximum, with the maximum cached by query text at first sight, fails the subset as it should. Module globals, closures and files are not reset. The renamed catalog and `id_relabel` catch the id- and snapshot-keyed kinds. An index cached under an order-free catalog snapshot (the plan keys its bundles by catalog snapshot), here the hash of the sorted product ids, misses under the renamed catalog and serves the wrong rows under `id_relabel`. A cache keyed by query text in a module global would still hide a list statistic, so keep scorers stateless. Pass `make_score_fn` for anything that can't be deep-copied (an ONNX Runtime session) or shouldn't be (a large model that copies can share read-only).
- **Precomputed features.** The harness refuses them rather than checking them, so the L5 check must rebuild its features inside `score_fn`, or check each feature builder as its own scorer.
- **Dependences under the bound, for neural scorers.** By the derivation in 4.4, a dependence that small can change only near-ties, which the strict perturbations still catch.
- **Cross-process determinism, for a scorer that is not importable.** `identity` reruns in the same process; `new_process` needs an import spec.
- **Batch-dependent quantization.** Dynamic int8 sets one activation scale per batch tensor, so a candidate's score depends on what shares its batch. One query per batch should pass the strict perturbations and fail `candidate_subset` by construction. That is expected, not measured here. Run int8 with every perturbation except `candidate_subset`, and let the int8 TOST measure the batch effect.

## 5. Cross-fitting

**Why.** A model scoring its own training queries gives in-sample, optimistic scores. If those scores become an LTR feature on the training queries, LambdaMART learns to trust a feature that is much weaker at serving and on dev. If they become distillation pseudo-labels, the student is trained on memorized labels: a disguised label-trained twin, which inflates the measured value of distillation. Every score that feeds another model must therefore come from a model that did not train on that query.

**How.** The 2-fold teacher: the fold-k model trains on queries with `runs.fold_of(q) != k` and scores only those with `fold_of(q) == k`. `assert_cross_fitted(scored, trained)` checks one model's two sets for overlap, so call it once per model. On train, the folds hold 8,357 and 8,463 of the 16,820 distinct normalized queries.

**Why normalized strings, not query_id.** The same query typed twice gets two ids, and `normalize_query` (NFKC, lowercase, single spaces) also folds case, spacing and full-width forms. A test checks that "Gluten-FREE   Bread" collides with "gluten-free bread", and that "ｗｉｒｅｌｅｓｓ mouse" collides with "wireless mouse". On our data, normalization is idempotent on all 20,888 train and dev strings, so passing already-normalized strings is safe. No normalized string maps to two query_ids in train and dev, and train and dev share no normalized query (the dev carve guarantees it, and a data test asserts it).

**Coarser keys: a report on the real folds, not a gate.** Near-duplicates such as "iphone 12 case" and "case iphone 12" are different strings. `normalize=` adds a coarser key on top of `normalize_query`; in the first version it replaced it, so a bag-of-words key that forgot to lowercase missed a pair the default catches. An empty key matches nothing. With `audit.token_set`, the audit's own near-duplicate key, 9 fold-1 train strings have a fold-0 twin ("dyson v11" / "v11 dyson", "otterbox case iphone 8" / "iphone 8 case otterbox", "24 oz hydro flask straw lid", ...). `fold_of` hashes `query_norm`, so near-duplicates can straddle the folds. That makes the coarse key a report on the real folds, not a gate. Making it a gate means assigning folds by `fold_of(audit.token_set(query_norm))`, a change to `runs.py` (outside this module) that would move fold assignments; 9 of 16,820 strings is 0.05%.

**Calibration data: train only.** Plan 2.2 says quantization calibration data comes from train only. `assert_train_only(calibration_queries, what="int8 calibration")` requires every normalized string to be a train query (from `runs.candidates("train")`). This guide's first recipe, `assert_no_query_overlap(calibration, dev)`, passed test queries. Calibration needs no labels, so the label-free test candidates in `prepared/` are the tempting mistake. The splits share no normalized string (the audit finds 0 between test and train/dev, and 0 between dev and train), so membership in train excludes dev and test.

## 6. Query overlap and duplicate clusters

These numbers belong to `audit.py`. `leakage.query_overlap` and `leakage.duplicate_clusters` are thin wrappers that import `audit` only when called, so `leakage` stays importable whatever state `audit` is in (a test runs the import in a fresh interpreter and checks that `esci_search.audit` was never loaded). The 1% novel-query rule lives in the audit (`NOVEL_QUERY_RULE`), which keeps one source of truth.

## 7. Edge cases

- **Ties in the scores:** compared as weak orders via dense ranks, and metrics come from the tie-aware evaluator.
- **−0.0 vs 0.0:** mapped to 0.0 (`x + 0.0`) before comparing, because IEEE says they are equal and the evaluator can't tell them apart.
- **NaN, infinite, or the wrong number of scores:** `ValueError` on the plain input, and a failure of the perturbation when only a perturbed input produces them. Never a pass. Run files forbid NaN anyway.
- **A scorer that raises** on a perturbed input fails that perturbation; the report shows the exception and NaN as the score difference.
- **A scorer that returns scores sorted rather than aligned** fails `candidate_order`, as it should.
- **Checks that compare nothing:** naming no perturbation is a `ValueError` (`all([])` is true, and the first version passed an empty report). With the default set, `catalog_order` without a catalog of 2+ rows, `candidate_subset` when every query has one candidate, and `new_process` for a scorer that is not an import spec are skipped with a note; naming one of them explicitly when it can't run is a `ValueError`.
- **One candidate row:** `ValueError`, because it cannot be reordered. A query with one candidate is kept whole in both subset draws.
- **Repeated (query_id, product_id) rows:** `ValueError`; a run scores each pair once.
- **qrels that leave candidate rows unjudged:** `ValueError`, with the count.
- **A scorer deep-copy can't handle** (an ONNX Runtime session): `TypeError` asking for `make_score_fn`. Passing both `score_fn` and `make_score_fn`, or neither: `TypeError`.
- **Integer product ids:** the renamed catalog shifts them past their range instead of prefixing them, which also keeps their order.
- **Duplicate content inside a query** (17 exactly tied adjacent pairs in the 300-query sample): the real cross-encoder scored them exactly equal within a batch.
- **`evaluate_frame` missing or raising `NotImplementedError`:** rankings stand in, and `report.metric_check` says which was used.
- **One string passed where a collection is expected:** `check_feature_columns("rank")` treats it as one name, and `assert_cross_fitted("q", ...)` raises `TypeError` rather than checking characters.
- **Null queries:** `ValueError`.

## 8. How the code was checked

`tests/test_leakage.py` has 295 tests (290 synthetic, 5 data), and the review's adversarial file `tests/test_leakage_review1.py` has 137 (131 synthetic, 6 data). All 432 pass, data tests included; the synthetic ones run in about 15 s. The synthetic tests in `test_leakage.py` never call the real evaluator; they stub `evaluate_frame`. The review file runs the real one. Highlights:

- every one of the 85 banned example names, in up to six spellings each (UPPER_SNAKE, kebab, spaced, dunder, camelCase, PascalCase), is rejected with its own ban key, even when the allowlist is `.*`; the twelve leak names the review found are rejected by bans alone with the first version's open tags restored;
- all 184 names the closed allowlist admits with single fields are allowed and hit no ban, a registered prefix with an unregistered suffix is rejected, and eight honest names that single-word bans used to hit pass the bans;
- a catalog-IDF BM25 passes bit-identical on toy catalogs built with ties, through the real evaluator, for ten random frames;
- scorers that leak the row index, list position, list size, a list threshold, a list maximum, candidate-set IDF, catalog position, a query-id switch, an id-keyed label table or a product-id tie-break each fail exactly the perturbations that should catch them;
- a precomputed feature column, labels under five other names (`is_exact`, `esci`, `y_true`, `relevant`, `ESCILabel`) and the source tag renamed `query_type` are refused before the scorer runs;
- a per-query cache in the scorer object is defeated by the fresh copy, and an index cached under a catalog snapshot by the renamed catalog and `id_relabel`;
- a set-iteration BM25 passes in process (with a note) and fails `new_process` as an import spec;
- a nondeterministic scorer fails the identity control;
- a neural-like scorer whose batch-shape noise moves scores by a few 1e-6 passes, the same noise fails a lexical scorer, and 1,000× the noise fails a neural one; list-size drift of about 1e-4 passes a logit-scale scorer under the subset and fails a cosine-scale one; ties split by the order inside a sorted batch are a note under a neural `id_relabel` and a failure for a lexical one;
- an evaluator that breaks ties by row order is caught while the tie-aware one passes, and qrels from another split are an error.

The data tests: no prepared column is usable as a feature; title BM25 on 500 dev queries is bit-identical with metrics identical through the real evaluator, while a row tie-break is caught; the train folds and dev never share a query; calibration from dev or test candidates is refused; a query-id switch on real dev fails `id_relabel`. The review file's data tests recompute this guide's numbers from `prepared/` with code of their own.

## 9. Numbers measured (agent-run, 2026-10-28, DONG, prepared/ only)

| What | Value |
|---|---|
| Title BM25 (catalog IDF, untuned, a test helper, not L1), all of dev, all 6 perturbations | 82,360 rows (82,116 in the two subset draws), 4,068 queries: 0 scores changed; per-query metrics max difference 0 via `evaluate_frame` on 4,068 queries; about 13 s per check on a loaded machine |
| Same, plus a 1e-9 × row-index tie-break | All 82,360 scores changed under one cycle and under reversal; 3,140 and 3,585 of 4,068 queries reordered. One shuffle moved the means by 0.0006 (nDCG), 0.0019 (nDCG@10) and 0.0030 (Irrelevant@4) |
| Same reference scorer, mean nDCG on dev (n = 4,068) | 0.8122 tie-aware; with the row tie-break 0.8119 in file order and 0.8123 in reversed file order. Irrelevant@4: 0.2725, 0.2738, 0.2724 |
| Dev queries with an exact title-BM25 tie | 3,585 of 4,068 (88.1%); 387 (9.5%) tie at the top |
| Cross-encoder (MiniLM-L6, fp32 CPU), 300 dev queries | 0 changed under identity, the candidate shuffles and the renamed catalog; 1 of 6,163 changed by 9.5e-7 under `id_relabel`; subset max 4.8e-6 in both draws |
| Cross-encoder, all of dev, `candidate_subset` | First version (half only): 3,057 of 40,988 changed, max 9.8e-6. Fixed harness: [FULL-DEV summary] |
| query_id and the source tag | AUC for negations 0.314 / 0.300 / 0.325 (train / dev / test); query_id < 5,000: 44.9% negations vs 5.0% |
| Smallest real per-query change | A C/I tie splitting at ranks 187–188 of the 188-item list: ΔDCG 6.7e-7, ΔnDCG 4.1e-8 (a full swap: 1.34e-6, 8.1e-8) |
| Token-set twins across the real folds | 9 fold-1 strings with a fold-0 twin |
| Leak signal in our files | See the table in section 2 |

## 10. Questions an interviewer will drill on

**1. "What counts as leakage here? Name the ones you guard against."**
Anything a model or the evaluation uses that a served query would not have, or that encodes the label or the split. Concretely, the KDD-era list: Task-1 membership, catalog row order, candidates per query (16 vs 40), per-query label priors and query-group statistics. Then split or fold membership, ESCI's sampling-source tag, a mirror's split column, and ids used as features or lookups. On the modeling side, a model scoring queries it trained on, and calibration data from outside train. I measured the signal: on our train split, list size moves the Irrelevant share from 14.9% to 21.6%, catalog row order predicts Task-1 membership at AUC 0.588, and query_id predicts the negation source at AUC 0.30.

**2. "Why both an allowlist and a banned list?"**
The allowlist is the guarantee: default-deny with closed patterns means a new feature needs a written pattern or a registered model name before it exists. My first version got this wrong: most patterns ended in an open tag, so `attr_judged_count` was "allowed", and a review caught it. The banned list adds two things. The error explains why, citing ETS-Lab or the plan. And bans win over any pattern, so a later edit that reopens the allowlist still meets them; a test puts the old open tags back and checks that every leak name the review found is still rejected. Bans are a backstop, not a proof: names are declarations, and the data checks are what I trust.

**3. "Walk me through the perturbation test. What does it actually prove?"**
A leak-free pointwise scorer satisfies four identities: equivariance to candidate permutations, invariance to catalog permutations, consistency on subsets of each list, and invariance to renaming the ids. I test instances of each (a random cycle, a reversal, a renamed and shuffled catalog, two subset draws, an id permutation), plus an identity rerun as a nondeterminism control and, for importable scorers, a rerun in fresh processes. A pass proves that, for that scorer on that data, the scores don't depend on position, catalog order, the other candidates or the ids. It holds because the scorer sees only ids and text and gets a fresh copy per run. It proves nothing about training, and nothing about state in module globals or files: a model trained on test queries passes, and that is what cross-fitting and the sealed test are for.

**4. "A shuffle can't change a list's size. How do you catch the 16-vs-40 leak?"**
With subsets: every query with two or more candidates loses some, and the kept rows' scores must stay the same. One draw keeps half of each list, the draw most likely to move a list statistic. The other spreads the kept count over 1..n−1 within each list size, because halving alone misses thresholds: "n ≥ 20" is true for 40 and 20 and false for 16 and 8. A test adds 0.01 × list size to BM25; it passes every shuffle bit for bit and fails only the subset.

**5. "Why bit-identical for BM25 but 1e-5 for neural? Where does 1e-5 come from?"**
BM25's catalog statistics are integer counts, exact in any order, and each pair sums its terms in query order, so nothing depends on row order. Exactness is achievable, so I require it. A neural model's rounding depends on batch shape, because padding and GEMM blocking change the summation order. With one query per batch sorted by product_id, the shuffles recompute the same batches and the scores came out bit-identical, so the plan's 1e-5 is generous there. Where the computation must change (a subset, ids that reorder a sorted batch, another thread count), I measured the drift on all of dev: up to 9.8e-6 under the old half subset, right at 1e-5. So there the bound is 1e-5 times the largest |logit|, about 1.2e-4 for MiniLM-L6, which scales with the activations and is still three orders below the median adjacent gap of 0.21.

**6. "If scores move at most 1e-5, why also require identical rankings? Isn't that redundant?"**
It is redundant only in its lenient form. If every score moves by at most ε, a flipped pair must have been within 2ε, by the triangle inequality. So the ranking check adds information only when it is strict, ties included, and then it is the check that guarantees the metric cannot move. I make it strict where it is achievable, where serving batching recomputes the same batches and measured bit-identical. I report rather than fail it where the computation must change, because there even an honest model can split an exact tie by one ulp: under the id permutation, one cross-encoder row in 6,163 moved by 9.5e-7.

**7. "Why does this test need a tie-aware evaluator?"**
Because ties are everywhere: 88% of dev queries have one under title BM25. A stable-sort evaluator breaks ties by input order, so the metric itself leaks row order. I measured it: a 1e-9 row-index tie-break moved mean nDCG@10 by 0.0019 and Irrelevant@4 by 0.003 under one reshuffle, comparable to the smallest differences the plan expects to resolve. And the harness must hand the evaluator the shuffled run in shuffled order. My first version realigned the scores first, which made the metric check vacuous, and a deliberately order-dependent evaluator stub caught that.

**8. "What's cross-fitting, and why key it on normalized strings rather than query_id?"**
Any score that feeds another model, whether an LTR feature or a distillation pseudo-label, comes from a model that did not train on that query. Otherwise the downstream model learns from in-sample, overconfident scores. Two folds by `fold_of(query_norm)`, a salted hash, so identical strings always share a fold. Strings rather than ids, because the same query typed twice gets two ids, and normalization folds case, spacing and full-width forms. It misses near-duplicates like reordered words: with the audit's token-set key, 9 of 16,820 train strings have a twin in the other fold. I report that rather than gate on it, because the folds hash the normalized string.

**9. "Your own numbers say file position carries almost no label signal. Why ban it?"**
Within-list position measured AUC 0.49 for Exact, close to chance, but the ban costs nothing, and the signal comes back with any re-export or sort. Catalog row order does carry signal on our files: it predicts which products are judged at AUC 0.588. In Protocol B that would bias pool recall through any retriever whose ties break by row index.

**10. "How does this change with real logs?"**
The leaks change shape, and the method carries over. Position becomes the big one: clicks depend on where an item was shown. The standard fix (Airbnb) is to train with position as a feature and serve it as a constant. Features must be logged as they were at serving time and joined point-in-time, so nothing from after the impression leaks in (Rules of ML #29), and train/serve skew gets measured (#37). Splits become time-based. The perturbation test generalizes as "change something the served system can't see, and require nothing to move."

**11. "How do you stop a feature table from smuggling a leak past the perturbation test?"**
By not letting it in. A column computed upstream doesn't change when the harness drops rows, so the subset can't see a list statistic baked into it; my first version accepted such columns, and a review showed four plan-listed leaks passing both gates under allowed names. Now the scorer's view is default-deny: ids, query text and product text only, labels refused, everything else refused with a message. The LTR check runs the feature builders and the model together inside the scorer, so the subset really recomputes the features.

**12. "The ids are just join keys. How could they leak?"**
Through how the dataset was built. On ESCI, query_id predicts the negation source at AUC 0.30 in every split: the 2,080 queries with id below 5,000 are 45% negations against 5% above. So hiding the `source` column while handing the scorer query_id hides nothing. The `id_relabel` perturbation permutes the ids among queries and among products: an honest scorer only joins on them and doesn't move, while an id threshold, a label table keyed by the ids or an id-keyed cache moves or raises.

## 11. Things not to say

- Don't say the perturbation test "proves there is no leakage." It proves invariance to the perturbations tested, for that scorer on that data, given that the scorer keeps no state outside the object.
- Don't say it checks a feature table. It refuses one; the features must be computed inside the scorer.
- Don't say "row order leaks labels in ESCI" without qualification. In our files, within-list position is near chance (AUC 0.49 to 0.52), while catalog order predicts Task-1 membership (AUC 0.588). The KDD-era file order is ETS-Lab's observation about the competition files.
- Don't quote 0.8122 as a BM25 result. The title BM25 in the tests is an untuned reference scorer used to exercise the harness, not the L1 rung.
- Don't call the cross-encoder nondeterministic. It was deterministic on identical input (the identity control changed 0 scores). It depends on batch composition and on the order inside a batch, which is a different thing.
- Don't say 1e-5 is "about 2× the worst drift". On all of dev the subset drift reached 9.8e-6; that is why the subset bound now scales with the logits.
- Don't claim that int8 fails the subset perturbation as a measurement. It is expected by construction and was not run here.

## 12. What the review changed

An independent review on 2026-10-28 wrote leaky scorers designed to slip past each check (`tests/test_leakage_review1.py`). Its findings, and the fixes:

| Finding | Fix |
|---|---|
| Precomputed feature columns reached `score_fn`, so four plan-listed leaks under allowed names passed both gates (blocker) | Default-deny scorer view; closed allowlist; new bans |
| Labels and the source tag under other names reached the scorer | The same default-deny view |
| query_id carries the source tag, and id-keyed lookups passed | `id_relabel` |
| Memoizing scorers defeated the subset and the catalog shuffle | A fresh scorer per run (deep copy or `make_score_fn`); product ids renamed under `catalog_order` |
| Open allowlist tags; bans missed natural spellings | Closed patterns with model registries; broader bans |
| No train-only guard for calibration data | `assert_train_only` |
| The neural subset tolerance sat within 2% of the worst real drift | `NEURAL_BATCH_RTOL` times the largest absolute score (at least 1), for the perturbations that recompute |
| A random cycle misses a single tied pair half the time | `candidate_reverse` |
| ⌊n/2⌋ subsets miss thresholds on n | A second, spread subset draw |
| Checks that compare nothing passed | `ValueError` for empty or impossible requests; qrels must judge every row |
| Cross-process float order escaped `identity` | `new_process` for import-spec scorers; the limitation documented |
| Acronym-led camelCase dodged the bans; single-word bans hit honest names | Acronym-aware normalization; narrower single-word bans |
| `normalize=` replaced the default key; the real folds fail the coarse key | Keys compose; the coarse key is documented as a report |
| This guide's metric floor was 2× too high and its MDD unadjusted | Corrected in 4.4 and 4.5 |

Not done: the plan's optional Protocol C guards (never loading the TREC train/dev qrels, counting TREC-vs-ESCI-train query overlaps, the known-item flag). Nothing loads TREC yet; they belong with the Protocol C loader.
