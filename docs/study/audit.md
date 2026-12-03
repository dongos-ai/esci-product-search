# Study guide: the data audit

`src/esci_search/audit.py` and its command, `uv run esci audit`, produce every number in the README's Data section: the label mix, each query's Exact share and random-ordering nDCG, missing fields, tokens per field and per pair, content-duplicate clusters, query overlap between splits, and the query-source mix. Agents wrote it on 2026-10-28 at your request, which waived the plan's hand-write rule. This guide is what you need to defend it line by line: what each number means, how it is derived, why the code computes it the way it does, the edge cases, and the questions an interviewer will drill on.

Read it with the code open. Every number below comes from `uv run esci audit` on DONG on 2026-10-28 (agent-run; 139 s, peak memory 2.5 GB, while other agents' jobs shared the CPU), computed from `ESCI_DATA/prepared` only, with `text.py` at clean version 3. Nothing here read `sealed/`. Re-run before quoting.

The audit was revised the same day after an independent review (`tests/test_audit_review1.py`). The changes that moved numbers: token counts are now taken on the cleaned text the models read, the student's pair length on the shared `tbc` template, and the test-candidate products are a population of their own. Section 11 lists every fix.

## 1. What the audit answers

| Question | Function | Answer (train+dev unless stated) |
|---|---|---|
| Is our label mix the paper's? | `label_counts`, `label_mix` | E 43.33 / S 35.18 / C 4.55 / I 16.95 %, vs the paper's all-locale E 43.72 / S 34.33 / C 5.13 / I 16.82 |
| How much headroom does a query have? | `exact_share_per_query` | Median Exact share 0.400 (p10 0.125, p90 0.786). No query has zero Exacts and none is all Exact |
| What does a random ordering score? | `random_ndcg_per_query` (calls the evaluator) | Mean full-list nDCG 0.7432 on dev, 0.7445 on train. SQID reports 0.7483 on test |
| Which fields are missing? | `field_missingness` | NaN share over 1,215,854 US products: description 46.86%, color 33.40%, bullets 14.70%, brand 5.95%, title 0. Over the 164,900 test-candidate products: description 48.94%, color 31.35%, bullets 12.52%, brand 5.37%. Empty strings: 3 descriptions; 37 more judged descriptions are markup only, empty once cleaned |
| How long are the model inputs? | `tokens_per_field`, `pair_tokens` | Query + `tbc` text ("Title. Brand: X. Color: Y.", cleaned), the student's input: p50 44, p90 64, p99 81 tokens; 9.16% of pairs exceed 64, 0.17% exceed 96 |
| Are there duplicate products? | `content_duplicate_clusters` | 6,315 clusters of 2+ products hold 15,849 products; 3,163 of the clusters have no text but the title |
| Do duplicates conflict? | `label_conflicts` | 127 groups in 116 queries (0.555%); 91 of the 127 groups are title-only |
| Do test queries occur in train/dev? | `query_overlap`, `token_set` | 0 of 8,956 (normalized string); 22 (0.246%) when word order and punctuation are ignored. The 1% rule does not trigger |
| Which sampling sources? | `source_mix` | other 80.9%, parse_pattern 8.5%, negations 7.7%, behavioral 2.6%, nlqec 0.3% (train) |
| What do the test labels look like? | `read_sealed_label_stats` | Not read by me. `--include-test` reads them once, through the ledger, for the label mix and the per-query Exact share only |

## 2. How the code is laid out

`audit.py` has seven sections, in pipeline order:

1. **Helpers.** `_lazy` turns a path, DataFrame or LazyFrame into a LazyFrame. `_batches` reads the catalog in 100,000-row batches (section 6 says why). `quantiles` is the one quantile function.
2. **Labels.** `label_counts`, `label_mix`, `per_query_exact`, `exact_share_per_query`, `random_ndcg_per_query`.
3. **Missing fields.** `field_missingness`.
4. **Tokens.** `load_tokenizer`, `token_counts`, `clean_products` (the text layer's cleaning, row by row), `field_token_counts` (one count per product and field), `summarize_field_tokens`, `tokens_per_field`, `largest_difference`, `add_cleaning_empties`, `document_text`, `pair_documents`, `pair_tokens`, `sample_product_ids`.
5. **Duplicates.** `cluster_products` (the map), `cluster_summary`, `cluster_split_span`, `within_query_duplicates`, `label_conflicts`, `content_duplicate_clusters` (all of the above), `largest_clusters`, `write_clusters`.
6. **Queries and sources.** `token_set`, `query_overlap`, `source_mix`.
7. **Sealed test, driver, outputs.** `sealed_label_stats` (pure), `read_sealed_label_stats` (the one ledgered read), `stale_reason` and `carried_test_section` (keeping a read across runs), `load_pairs`, `input_hashes`, `run`, then the renderers and `write_outputs`.

The data flow is one frame and pure functions. `load_pairs()` builds all 601,354 judged pairs (query_id, query, query_norm, product_id, source, split, esci_label), with a null label on test, from `runs.candidates` and `runs.labels`. Every statistic is a function of that frame and the catalog path. `run()` collects the results into one dict, and `write_outputs()` writes `results/audit.json` from it first, then renders `results/audit.md` and `docs/fragments/audit.md` from that same dict, so the three can never disagree. The command (`commands/audit.py`) adds the runtime and the peak memory, keeps an earlier test section when it still applies, and declines a second sealed read (section 8).

The only side effect outside `results/` and `docs/fragments/` is the cluster map, `ESCI_DATA/artifacts/catalog/dup_clusters.parquet`: product_id, cluster_id, cluster_size, title_only_cluster, one row per US product.

## 3. Conventions, and why

| Convention | Why |
|---|---|
| Labeled statistics on train, dev and train+dev; label-free statistics on test candidates too | Query text, product ids and `source` are inputs at prediction time, not labels. Test missing fields, token counts, overlap and within-query duplicates need no label |
| Shares are fractions in JSON and percentages in markdown, always with n | The JSON is for code, the markdown for people. A share without its denominator cannot be checked |
| Quantiles are inverted-CDF (`np.quantile(..., method="inverted_cdf")`) | Every reported quantile is an observed value. "p99 = 81 tokens" means at least 99% of pairs have 81 tokens or fewer, exactly (4.3) |
| Exact-share histogram has separate bins for exactly 0 and exactly 1, and bins in integer arithmetic | Share 0 drops a query from Exact-based metrics and share 1 means any ordering scores 1, so they are not "(0, 0.1]" and "(0.9, 1]". Integer ceil division puts boundary shares in the right bin by construction (4.4) |
| NaN, empty and placeholder are three separate counts | Published rates count NaN only. An empty string is the same "no text" to a model but a different code path in pandas and polars. A placeholder ("N/A", "-") is text the model reads, so it is never folded into "missing" |
| "Empty" means nothing left after stripping Python's whitespace (`^[\s\x1c-\x1f]*$`) | No-break space (U+00A0) is whitespace; zero-width space (U+200B) is not. Python's `str.isspace()` set is Unicode White_Space plus the four C0 separators U+001C..U+001F, which Rust's `\s` lacks, so the pattern adds them. Then "empty" agrees with `text.clean_field` and `data.normalize_query`, which split on Python whitespace; a test checks every Python whitespace character. No catalog value contains U+001C..U+001F, so no count moved |
| Field token counts are taken on the cleaned text (`text.clean_field`, `clean_bullets` for bullets), exclude special tokens and cover non-empty values; pair counts include `[CLS]`, `[SEP]`, `[SEP]` | The cleaned text is what every model reads, so it is what max_len and the FLOP model need; raw counts, HTML included, are reported beside them for the judged products. A field's length is what it adds to an input; a pair's length is what the model sees and what max_len cuts. Empty values would put spikes of 0 into the length quantiles, and their rate is reported separately |
| Nothing is truncated while counting | The point is to see what truncation would cut. The tokenizer backend is copied and its truncation and padding switched off, so the caller's tokenizer is untouched |
| The 200,000-product sample is drawn with `numpy.random.default_rng(0)` from the sorted ids | Sorting first makes the sample depend on the set of ids and the seed, not on file row order (the same principle as the perturbation test in `leakage.py`) |
| "Judged products" = products judged in train, dev or test (482,105); "test" = the 164,900 products among the test candidates | Missingness and length on the products the reranker actually scores. Plan 2.2 asks for NaN and empty rates and tokens per field on the US test, which need no label: the candidates' product ids are inputs at prediction time |
| Duplicate = identical title, brand, color, bullets and description after whitespace normalization; NaN = empty; case and HTML kept | Headline metrics are per product, as the official metric is; the evaluator's cluster-once number is a sensitivity row. Crediting a cluster once merges items there: a false merge hides a real ranking difference, while a missed merge only leaves a duplicate in a list, so the definition errs strict (4.6) |
| cluster_id = the smallest product_id in the cluster | Deterministic, independent of row order, and a real member, so it joins back to the catalog |
| Overlap share is over test query_ids, and the rule fires strictly above 1% | Metrics average over query_ids, so that is the unit whose contamination matters. "Exceeds 1%" in the plan means `>`; a test pins 1/100 to "does not trigger" |
| An empty key matches nothing | `token_set("!!!") == token_set("???") == ""`: two punctuation-only queries would otherwise count as one near-duplicate. No real query has an empty key, so the 22 below stand |
| Test labels: one ledgered read, last, behind `--include-test`, for the label mix and the Exact share only | Sealing (section 8) |

## 4. Derivations

### 4.1 Closed-form random nDCG

For a query with n judged candidates, gains g_1..g_n and discount d(r) = 1/log2(r + 1), a uniformly random ordering π gives

    E[DCG] = E[ Σ_r g_π(r) d(r) ] = Σ_r E[g_π(r)] d(r) = ḡ · Σ_{r=1..n} d(r) = ḡ · H(n)

by linearity of expectation: under a uniform permutation, every position holds every item with probability 1/n, so each position's expected gain is the mean gain ḡ. H(j) = Σ_{r≤j} 1/log2(r+1) is the sum of the first j discounts.

IDCG does not depend on the ordering, so E[nDCG] = E[DCG / IDCG] = E[DCG] / IDCG exactly, with no Jensen gap:

    E[nDCG_random] = ḡ · H(n) / IDCG

That is `evaluator.expected_random_ndcg`. The audit calls it rather than re-deriving it, because the evaluator is the only implementation of every metric (docs/architecture.md). While the evaluator was a stub, `random_ndcg_per_query` caught `NotImplementedError` and reported "skipped"; it is implemented now.

### 4.2 Why the Exact share sets the headroom

Treat S, C and I as gain 0 (S is 0.1, so this is a lower bound). With m Exacts among n candidates, ḡ = m/n and IDCG = H(m), so

    E[nDCG_random] ≈ (m/n) · H(n) / H(m) = [H(n)/n] / [H(m)/m]

H(j)/j is the average discount over the first j positions. Discounts decrease, so that average falls as j grows. With m ≤ n, the ratio is at most 1, and since H(n) ≥ H(m) it is at least m/n:

    Exact share  ≤  E[nDCG_random]  ≤  1

Worked numbers (H(16) = 6.1060, H(6) = 3.3047, H(1) = 1, H(15) = 5.8613):

| List | Exact share | Binary formula | With real S/C gains |
|---|---|---|---|
| 16 candidates, 1 Exact | 0.0625 | 0.3816 | depends on S/C |
| 16 candidates, 6 Exact | 0.375 | 0.6929 | 0.7236 for 6E/6S/1C/3I (evaluator) |
| 16 candidates, 15 Exact | 0.9375 | 0.9766 | |

So a query's headroom, 1 − E[nDCG_random], is set almost entirely by its Exact share and list length. The audit's distribution: random nDCG p10 0.5687, median 0.7452, p90 0.9255 on train+dev. A query at p90 can gain at most 0.07; one at p10 can gain 0.43. When a system beats random, most of the difference comes from low-Exact-share queries, and an Exact-share slice tells you where the headroom is.

Two facts the audit found here: every train+dev query has at least one Exact (minimum share 0.024, 1 of 41) and at least one non-Exact (maximum 0.975, 39 of 40). So Exact-based metrics (Exact-precision@4) exclude no train or dev query, and no query has zero headroom.

### 4.3 Inverted-CDF quantiles

For sorted values x_(1) ≤ ... ≤ x_(n), the inverted-CDF quantile at q is x_(⌈nq⌉), the smallest observed value with at least a share q of the data at or below it. Example from the tests: for [1, 2, 3, 4], p50 = x_(2) = 2 and p90 = x_(⌈3.6⌉) = x_(4) = 4. numpy's default (linear interpolation) would report 2.5 and 3.7, values that do not occur. For token counts that matters: "p99 = 81" has an exact reading for max_len, while "p99 = 80.4" does not.

### 4.4 Binning a share without floats

The bin of k/n with 0 < k < n is b = ⌈10k/n⌉ (1 = "(0, 0.1]", ..., 10 = "(0.9, 1)"), computed as `-(-10 * k // n)`, integer ceiling division. A share of exactly b/10 must land in the bin closed at b/10. Computing `ceil(10 * (k / n))` in floats happens to give the same bins for every k/n with n ≤ 200 (checked), but only because each k/n rounds favorably: a share built another way, such as 0.1 * 3 = 0.30000000000000004, lands one bin too high. The integer form makes it a guarantee, and `test_exact_share_bins_are_exact_at_every_boundary` checks every boundary for n in {10, 20, 30, 50}.

### 4.5 Tokens, max_len and the FLOP model

**The tokenizer.** `cross-encoder/ms-marco-MiniLM-L6-v2` uses BERT's uncased WordPiece (vocab 30,522). `load_tokenizer` reads the model repo's own `tokenizer.json` into a Rust `tokenizers.Tokenizer`. transformers builds its fast tokenizer from the same file; the normalizer, pre-tokenizer, vocab and pair template are identical for this model, and `test_tokenizer_json_counts_like_transformers` checks that the two count the same on accented, non-Latin and empty strings. Skipping transformers avoids importing torch (about 10 s and 0.5 GB). The report records the sha256 of the serialized tokenizer.

**A pair.** The cross-encoder sees `[CLS] query [SEP] document [SEP]`, so a pair has q + d + 3 tokens. The BERT pre-tokenizer splits on whitespace and punctuation before WordPiece runs, so tokens do not cross a space or a punctuation mark: a period is a token of its own ("bread." is `bread` `.`), and so is the colon of a label. `pair_tokens` encodes the real pair rather than adding field counts, so no such identity is assumed.

**The document templates.** Two, by what reads them:

- **Raw title** (`product_title` as stored). The L2 anchor (all-MiniLM-L12-v2) and the L4 README recipe read it, because they reproduce published numbers.
- **`tbc` text**, `text.doc_text(..., "tbc")` with labels on cleaned fields: `Title. Brand: X. Color: Y.`, with an empty field skipped together with its label. It is the cross-encoder default (plan 2.4, stage 0: "one field template shared by training and serving"), so it is what the served student reads. `pair_documents` builds it with `text.doc_texts` over `clean_products()`, which applies `text.clean_field` to each value exactly as `text.product_frame()` does (a test compares the two byte for byte).

The template costs tokens. Against the three fields joined by spaces, a full `tbc` string adds a period after the title (1 token), `Brand:` and its period (3) and `Color:` and its period (3): up to 7 tokens, 4 when the color is missing, and one fewer for each value that already ends in punctuation. The audit's first version measured the space-joined raw fields and reported p50 38 and 3.88% of pairs over 64. That understated the student's input by about 6 tokens at the median.

**Truncation share.** `over_max_len[L]` is the share of pairs with more than L tokens, the ones max_len L would cut. For query + `tbc` text on train+dev (419,653 pairs; p50 44, p90 64, p99 81, mean 44.9):

| max_len | 32 | 48 | 64 | 96 | 128 |
|---|---|---|---|---|---|
| Pairs truncated | 80.96% | 38.66% | 9.16% | 0.17% | 0.01% |

Hugging Face truncates `longest_first`, so the long side, almost always the document, loses its tail. Queries are short (p50 5, p99 13 tokens), so the query survives. The tail of a `tbc` string is its color segment, then its brand: those are what a 64-token cap removes first, from the 9.16% of pairs it cuts. Query + raw title alone is shorter (p50 33, p99 69; 1.85% over 64).

**Per-query maximum.** Serving scores one query's K candidates as one batch, padded to the longest pair in it (plan section 2.4). The cost of a query therefore follows its longest pair, not the mean pair. Over each query's judged list (median 16 candidates), the longest query + `tbc` pair has p50 64, p90 79 and p99 102 tokens, against a mean pair of 44.9. At max_len 64 the median query's batch is already at the cap.

**The FLOP model.** MiniLM-L6 has about 10.6M non-embedding parameters, so a forward pass costs about 2 × 10.6M ≈ 22 MFLOP per token. At K = 20:

- max_len 64, the median query (padded to 64, the cap): 20 × 64 × 22 MFLOP ≈ 28.2 GFLOP, and no query costs more;
- at the mean pair length, 45 tokens, without padding: 20 × 45 × 22 MFLOP ≈ 19.8 GFLOP, the plan's "~45 tokens, ≈20 GFLOP" estimate. Padding to the longest pair costs about 1.4×;
- max_len 96: the median query stays at 28.2 GFLOP, the p90 query (79 tokens) costs 34.8 and the cap is 42.2.

Attention adds about 4 · L² · d per layer, 4 × 64² × 384 × 6 ≈ 38 MFLOP per sequence at L = 64, about 0.6 MFLOP per token, 3% of the dense cost. The linear model holds at these lengths. So max_len 64 cuts 9.16% of pairs (their color or brand first) and puts more than half the queries at the cap; 96 cuts 0.17% for at most 1.5× the cost. That trade is what ablation 7's max_len sweep measures. The plan sweeps {32, 64, 128}, and the truncation share falls from 9.16% at 64 to 0.17% at 96.

**Long fields.** On the cleaned text, bullets have p50 134 and p99 470 tokens on judged products, and descriptions p50 163 and p99 510. Either would multiply the cost several times over, which is why they are an ablation (plan ablation 4), not the default input. On the raw text, HTML included, descriptions have p50 203 and p99 686: removing markup and entities lowers the median by a fifth and p99 by a quarter. Bullets barely move (p50 131 raw, 134 cleaned): they carry little markup, and `clean_bullets` ends each line with a period, a token of its own. Sizing ablation 4 on the raw numbers overstates the description arm.

**Populations.** Field token counts are reported for a uniform 200,000-product sample, the 482,105 judged products and the 164,900 test-candidate products, all on cleaned text, plus the judged products on raw text. The sample's p50/p90/p99 sit within 5 tokens of the judged products' (largest gap: bullets p99, 465 vs 470; the JSON records the maximum as `sample_vs_judged`). The test-candidate products match the judged ones within 4 tokens.

### 4.6 Duplicate clusters: blocking, and why it is exact

**Definition.** Two products are duplicates when all five text fields are equal after `_normalized`: NaN becomes "", every run of whitespace (Python's, as for "empty") becomes one space, and the ends are stripped. Case and HTML are kept.

**Blocking.** Identical content needs an identical normalized title. So `cluster_products` first loads only (product_id, normalized title), keeps the products whose title occurs at least twice (36,999 of 1,215,854, 3.0%), and groups those exactly on all five normalized fields. Every product outside the block has a unique title and is a singleton. Exactness holds by construction: a multi-product cluster lies inside one title group, so nothing is missed, and the final grouping compares full strings, so nothing is falsely merged.

**Verification.** On 2026-10-28 I grouped all 1,215,854 products on the full normalized key (the five fields joined with an unused separator) without blocking. Every product got the same cluster_id and cluster_size as the blocked method.

**Why not hash the concatenation?** Two traps. Joining fields needs a separator that cannot occur in the text, or ("ab", "c") collides with ("a", "bc"). And a 64-bit hash over 1.2M keys has a small but non-zero collision probability (about n²/2⁶⁵ ≈ 4 × 10⁻⁸), so a careful version must verify each group anyway. Blocking avoids both and keeps one text column in memory.

**cluster_id = min(product_id).** Deterministic, order-free (`test_cluster_ids_do_not_depend_on_row_order` reverses the catalog), and a real product, so it joins.

**Title-only clusters.** `title_only_cluster` marks a cluster of 2+ products whose brand, color, bullets and description are all empty. 3,163 of the 6,315 clusters (8,325 products) are title-only, including the five largest: 152 products titled "Episode 1", 134 "Pilot", then "Episode 2", 3 and 4. Those are episodes of different shows. They are identical to a model that reads text, and they are not the same product. The flag is saved in the cluster map, so the evaluator's cluster-once sensitivity row can be computed with or without them. How to credit them is decided on train and dev (127 conflicting groups, 91 title-only), never on test labels.

**How evaluation uses the map.** The evaluator's headline Protocol A numbers are per product, as the official metric is, so they stay comparable with every published anchor (0.7483, 0.8292, 0.8562). Crediting each cluster once is a sensitivity row (`evaluator.py`, `docs/study/evaluator.md`). Plan 2.2 words it as "credit each cluster once in evaluation"; the evaluator kept that as a sensitivity row, and the README fragment says so.

### 4.7 Spanning the split

For a cluster c, let TD be its members judged in train or dev and T its members judged in test. It spans the split when TD and T are both non-empty. It spans through two different products when there is a ∈ TD and b ∈ T with a ≠ b, which holds exactly when |TD ∪ T| ≥ 2: if the only judged member is one product judged in both splits, the link is that product itself.

A test product p in cluster c has a different-id twin in train/dev when |TD(c)| − [p ∈ TD] ≥ 1, which is the `other_td` column in `cluster_split_span`. The counts: 770 clusters span the split, 655 through two different products, and 836 test products (0.507% of 164,900) have a different-id twin judged in train/dev. For scale, 34,756 test products (21.08%) are themselves judged in train/dev for another query.

### 4.8 Query overlap and the 1% rule

`query_overlap(train_dev, test)` takes one string per test query_id and reports the shared count, the share of test queries, and the same for distinct strings. The plan's rule: if more than 1% of test queries have a normalized string seen in train/dev, the novel-query subset becomes the primary test metric.

- Normalized strings (`data.normalize_query`: NFKC, lowercase, single spaces): 0 of 8,956 test queries are shared. Raw strings: 0. The rule does not trigger.
- Dev vs train: 0 by construction. `data.dev_bucket` hashes the normalized string, so every string lands in one side.
- Token sets, a looser key (`token_set`: the distinct `\w+` tokens of the normalized string, sorted): 22 test queries (0.246%) match a train/dev query, for example "11x14 frame without mat" and "aquarium all in one". Dev vs train: 5 (0.123%). Still under 1%. `\w` is Unicode-aware, so a Chinese query keeps a non-empty key; an ASCII-only `[0-9a-z]+` would collapse every non-Latin query onto "" and invent matches. A query with no `\w` character at all (`!!!`, an emoji) still has the empty key, so `query_overlap` lets an empty key match nothing and reports how many there are (0 in train, dev and test).

The overlap is 0 because US Task 1 has one query_id per distinct normalized string within each split (checked) and ESCI assigns query_ids, and therefore strings, to train or test.

## 5. Findings worth saying out loud

- **Label mix.** US train+dev is within 1 point of the paper's all-locale mix on every label: E −0.39, S +0.85, C −0.58, I +0.13 points.
- **Random is high because lists are short and Exact-rich.** A median list has 16 candidates and 40% Exacts. Random orderings score 0.7432 on dev, so a reranker's whole range is 0.257 of nDCG.
- **The dev random baseline sits 2 standard errors under SQID's test number.** Dev 0.7432 (sd 0.137 over 4,068 queries, SE 0.0022), train 0.7445 (SE 0.0011), test 0.7483 (SQID). Random nDCG is a function of each list's gain multiset, so the gap is a difference in query mix, not in the formula. The test label mix and Exact share from the `--include-test` read will show which. The week-1 gate compares the closed form on test, through its own declared exception, with 0.7483.
- **Missingness is lower in the US than the published all-locale rates.** Description 46.86% vs 48.4%, color 33.40% vs 38.1%, bullets 14.70% vs 16.8%, brand 5.95% vs 7.9%. Titles are never missing. Empty strings barely exist (3 descriptions, all whitespace), and placeholders are rare (360 colors, mostly "-"). The test-candidate products are a little more complete than the catalog except for descriptions: brand 5.37%, color 31.35%, bullets 12.52%, description 48.94% NaN. Cleaning empties 37 more judged descriptions (10 of them test candidates) that hold only markup.
- **The student's input is longer than the raw fields suggest.** The shared `tbc` template adds labels and periods: p50 44 tokens per pair against 38 for the raw fields joined by spaces, 9.16% of pairs over 64 against 3.88%. The median query's longest pair is 64 tokens, the max_len cap itself.
- **Descriptions are a fifth markup at the median.** p50 203 tokens raw, 163 once cleaned; p99 686 vs 510.
- **Half the duplicate clusters are title-only,** and they hold 91 of the 127 conflicting train+dev groups. Identical text does not mean the same product.
- **No query overlap,** even on a looser key: 22 test queries (0.246%).
- **List sizes cluster at 16 and 40** (p10 to p75 are all 16; p90 is 40; range 8 to 188). That count is a known KDD-era leak and is banned as a feature (`docs/study/leakage.md`).

## 6. Design decisions, and the alternatives I rejected

| Decision | Alternative | Why |
|---|---|---|
| Full-catalog text scans read 100,000-row batches through pyarrow (`_batches`) and release Arrow's cached pages after each scan | `pl.scan_parquet(...).filter(...).collect()` | polars' parquet reader decodes whole columns. The first full run peaked at 4.5 GB; batches brought it to 2.3 GB with identical results (2.5 GB since the token stage also cleans the text), at about 20% more time in those scans. Other agents share the 31 GB machine |
| Missing-field tests as regexes (`EMPTY_PATTERN`, `PLACEHOLDER_PATTERN`) | `str.strip_chars() == ""` and `str.to_lowercase().is_in(...)` | The regex returns booleans without copying the column. `test_patterns_match_strip_and_lowercase` pins the equivalence |
| `tokenizer.json` through `tokenizers` | `transformers.AutoTokenizer` | Same file, same counts (tested), no torch import |
| Count tokens on cleaned text, cleaning each needed product with `text.clean_field` / `clean_bullets` in row batches (`clean_products`) | Read `text.product_frame()`, the cached cleaned catalog; or count raw text | Raw text is not what any model reads (descriptions lose a fifth of their tokens once cleaned). The cache would put all 1.2M cleaned rows in memory and, when stale, rebuild a shared artifact the text module owns. Cleaning the ~600,000 products the populations need costs about 30 s, uses the same functions (a test compares `clean_products` with `product_frame()` byte for byte), and the report records `text.cleaning_fingerprint()` |
| Report raw counts beside cleaned ones, for the judged products | Cleaned only | Earlier numbers and other guides quoted raw counts (description p50 203); the raw column keeps them traceable and shows what cleaning removes |
| One table of token counts per product, then a filter per population | One tokenizer pass per population | The test candidates are inside the judged set and the sample overlaps it: one pass over the union (603,005 products) counts each product once |
| `encode_batch_fast`, 10,000 texts per call, strings materialized per chunk | `encode_batch` on the whole column | A count needs no character offsets. Chunks bound the Encoding objects and the Python strings in memory |
| Blocking on the title, then exact grouping | Hash the concatenated fields; MinHash or embeddings for near-duplicates | Exact without a separator or a collision argument. Near-duplicate detection would merge items that differ, and the merge is what crediting a cluster once does |
| Report title-only clusters apart, and save the flag | Drop them; ignore the distinction | Dropping them would hide real duplicates of title-only products. Ignoring the flag would overstate label noise |
| Placeholders counted, not called missing | Treat "N/A" as missing | They reach the model as text. Calling them missing would change what the README says the model sees |
| Per-query maximum pair length | Only pair quantiles | Padding to the longest pair sets the cost of a query |
| One run, 2 to 3.5 minutes, no `--max-minutes` | Resumable shards | The architecture asks for resumability only above 8 minutes. The slowest stage, cleaning and tokenizing, took 121 to 183 s depending on machine load |
| The test section is carried over by later runs without the flag, only while it describes the current test candidates | Erase it, re-read, or carry it unconditionally | Re-reading would add a ledger line for nothing. Carrying it unconditionally would pair re-prepared data with an old label mix, so the section records the candidates' sha256 and a schema number; a mismatch makes it "stale": shown as not read, with the old numbers kept under `previous` |
| A second `--include-test` does not read again; `--reread` forces it | Read on every `--include-test` | "Run once" was a convention; now the command keeps it: when the ledger shows a read and `results/audit.json` holds a valid section for the current candidates, it runs without the read and keeps the section |
| `results/audit.json` is written first, through a `.part` file and a rename, before anything is rendered | Render all three texts, then write | A renderer bug after a ledgered read would otherwise lose the read's numbers, and getting them back costs another read |
| JSON, markdown and the README fragment rendered from one dict | Hand-written fragment | The README cannot drift from the numbers. The fragment begins with an HTML comment saying it is generated |

## 7. Edge cases, and where they are tested

| Case | Behavior | Test |
|---|---|---|
| A null or unknown label | `ValueError`: a broken join upstream | `test_label_mix_rejects_unknown_null_and_empty` |
| No labels, no queries, no products | `ValueError` | same, and `test_empty_inputs_raise` |
| A share exactly on a bin edge (0.1, 0.3, 0.7, ...) | Right-closed bin, by integer arithmetic | `test_exact_share_bins_are_exact_at_every_boundary` |
| A query with no Exact, or all Exact | Bins "0" and "1"; counted separately | `test_exact_share_quantiles_and_histogram` |
| The evaluator still a stub | Random nDCG "skipped" with a note; the run continues | `test_random_ndcg_skips_while_the_evaluator_is_a_stub` |
| A query whose candidates are all Irrelevant (IDCG = 0) | Scores 0 by the evaluator's convention, stays in the mean, counted (0 here) | `test_random_ndcg_summarizes_the_evaluator_values` |
| No-break space vs zero-width space | Empty vs text | `test_field_missingness_separates_nan_empty_and_placeholders` |
| U+001C..U+001F (Python whitespace, not Rust's `\s`) | Whitespace, in "empty", placeholders and the cluster key | `test_patterns_match_strip_and_lowercase`, `test_cluster_key_reads_whitespace_as_python_does`, `test_empty_pattern_agrees_with_python_strip_for_every_python_whitespace` (review) |
| "N/A", " nan ", "-" | Placeholder, not missing | same |
| A markup-only description (`<br><br>`) | Text when raw, empty once cleaned; counted in `emptied_by_cleaning` | `test_field_tokens_count_the_cleaned_text_unless_raw`, `test_add_cleaning_empties_counts_what_cleaning_removes` |
| The audit's cleaning vs the text layer's | Byte for byte, all five fields and the `tbc` string | `test_clean_products_matches_the_text_layer_cache` |
| The student's pair length | `text.doc_text` "tbc" on cleaned fields, not raw fields joined | `test_pair_tokens_templates_and_per_query_max`, `test_student_pair_lengths_use_the_shared_doc_template` (review) |
| A punctuation-only query (`!!!`) | Empty token set, matches nothing | `test_query_overlap_never_matches_an_empty_key`, `test_token_set_overlap_never_matches_empty_keys` (review) |
| A caller's tokenizer with truncation on | Counted on a copy with truncation off; the caller's object unchanged | `test_counting_ignores_truncation_and_leaves_the_tokenizer_alone` |
| A whitespace-only brand in a template | Skipped, no double space | `test_pair_tokens_templates_and_per_query_max`, `test_document_text_joins_present_fields` |
| A judged product missing from the catalog | `ValueError` | `test_pairs_must_name_catalog_products`, `test_pair_tokens_refuse_unknown_products` |
| A product_id twice in the catalog | `ValueError`: clusters would be ill-defined | `test_cluster_products_refuses_duplicate_ids_and_a_non_title_key` |
| Catalog rows in another order | Same clusters, same sample | `test_cluster_ids_do_not_depend_on_row_order`, `test_sample_is_seeded_and_ignores_row_order` |
| Batched parquet read vs in-memory frame | Same missingness, tokens and clusters | `test_parquet_batches_match_the_in_memory_frame` |
| A query with two sources | `ValueError` | `test_source_mix_refuses_two_sources_for_one_query` |
| Overlap exactly 1% | Does not trigger (strict) | `test_novel_query_rule_is_strictly_above_one_percent` |
| Test labels that do not cover the candidates | `ValueError` after the (logged) read | `test_sealed_read_refuses_partial_label_coverage` |
| A malformed or missing previous results/audit.json | No carry-over | `test_carried_test_section_keeps_only_a_read_of_the_current_inputs` |
| Re-prepared test candidates, or a section of an older schema | Stale: shown as not read, old numbers kept under `previous` | same, and `test_carried_over_test_section_matches_the_current_inputs` (review) |
| `--include-test` twice | One read; the second run keeps the section. `--reread` reads again | `test_command_reads_once_keeps_the_section_and_rereads_on_request`, `test_second_include_test_run_does_not_read_again` (review) |
| `esci audit --i` (a prefix of the flag) | Rejected: the parser has `allow_abbrev=False` | `test_command_registers_the_flag`, `test_sealed_read_flag_cannot_be_abbreviated` (review) |
| A renderer error after the read | `results/audit.json` is already written | `test_write_outputs_keeps_the_json_record_when_a_renderer_fails` (review) |
| The Windows console (cp1252) | The command prints ASCII only; files are UTF-8 with LF endings | `test_run_end_to_end_on_a_miniature_catalog` checks LF |

The end-to-end test builds a seven-product catalog in a temporary `ESCI_DATA`, runs `audit.run` twice (without and with `include_test`, against a fake `open_test_qrels`) and checks the overlap arithmetic, the conflict count, the three populations, the artifact and all three outputs. `tests/test_audit_review1.py`, the independent review, re-derives the numbers by brute force (an explicit Unicode White_Space set, exact fractions, grouping without blocking, every ordering of small lists), wraps the sealed directory in tripwires, and recomputes the published numbers from `ESCI_DATA/prepared` (`-m data`).

## 8. The sealed read

- **Who reads.** Only `read_sealed_label_stats`, and only when `esci audit --include-test` is passed. It calls `sealing.open_test_qrels("stats:test-label-mix")`, a declared exception, which appends the ledger line before returning anything. I did not run it; the orchestrator runs it once. The flag cannot be abbreviated (`allow_abbrev=False`): argparse would otherwise turn `--i` into a sealed read.
- **What it computes.** The test label mix and the per-query Exact share distribution, the two labeled statistics plan 2.2 asks for. Nothing else. Duplicate-label conflicts are measured on train and dev only: the rule for crediting title-only clusters is decided there, and a test number would bear on that decision. Random nDCG on test is the separate declared exception `anchor:closed-form-random`.
- **When.** Last in `run()`, after every stage that could fail. The input files are hashed first, so the report names exactly what it read.
- **Checks.** Every test candidate must get a label and the label count must equal the candidate count (181,701). Otherwise it raises, after the read, which the ledger has already logged.
- **Saving it.** `write_outputs` writes `results/audit.json` before rendering anything, through a `.part` file and a rename, so a renderer error cannot lose the read.
- **Keeping it.** The section records the sha256 of `us_test_candidates.parquet` (the only input it depends on) and a schema number. A later run without the flag carries it over, marked `carried_over`, while both match; otherwise it becomes "stale", the tables say "not read", and the old numbers stay in the JSON under `previous`.
- **Not reading twice.** `--include-test` declines the read when the ledger already shows one and `results/audit.json` holds a valid section for the current candidates: it runs without the read and keeps the section. `--reread` overrides that and adds a ledger line.
- **What test statistics need no read.** Missing fields and tokens per field on the 164,900 test-candidate products, query overlap, pair tokens, within-query duplicates (238 test groups) and split spanning use `us_test_candidates.parquet`, which carries no labels.

## 9. Questions an interviewer will drill

**1. "Random scores 0.74. Why so high, and what does that mean for your results?"**
E[nDCG_random] = ḡ · H(n) / IDCG by linearity of expectation, and with m Exacts out of n it is about [H(n)/n] / [H(m)/m], which is at least the Exact share. ESCI lists are short (median 16) and 43% Exact, so random already scores 0.7432 on dev. The whole range a reranker can win is 0.257 nDCG, which is why the plan reports Irrelevant@4 and Exact-precision@4 beside nDCG.

**2. "Your dev random baseline is 0.7432; SQID's test number is 0.7483. Is your evaluator wrong?"**
No. The formula is the same; the queries differ. Random nDCG depends only on each list's gain multiset. Its per-query sd is 0.137, so the dev mean has SE 0.0022 and the gap is about 2 SE. Train gives 0.7445 on 16,820 queries. The real check is the week-1 gate: the closed form on the test lists, through `anchor:closed-form-random`, must land within ±0.003 of 0.7483 and be the closest of the four gain tables.

**3. "How did you define a duplicate, and why that strictly?"**
All five text fields equal after whitespace normalization, with NaN equal to empty, and case and HTML kept. The headline metrics stay per product, as the official metric is, so they compare with the published anchors; crediting each cluster once is a sensitivity row in the evaluator, and that row merges items. A false merge would hide a real ranking difference, while a missed merge leaves one duplicate in a list, so I erred strict. Even the strict definition merges different products when the only text is a title: 3,163 of 6,315 clusters are title-only, like 152 "Episode 1" listings from different shows. I flag them, so the sensitivity row can be computed with or without them.

**4. "Do duplicates leak test information into training?"**
Not labels. A leak needs the test query or its label in training. 836 test products (0.5%) have a different-id twin judged in train/dev, but for other queries; 34,756 test products (21%) are themselves judged in train/dev for other queries. That is catalog reuse, as in production, where one catalog serves every query. It would become a leak only through a per-product label-prior feature, which `leakage.py` bans.

**5. "What do conflicting labels on identical products tell you?"**
116 train+dev queries (0.555%) have a cluster carrying two or more labels, 127 groups, mostly E/S (68) and E/I (30). A model that reads text gives identical products identical scores, so these become ties, and the tie-aware metric gives them their expected credit: no text ranker can do better there. 91 of the 127 groups are title-only clusters, where the annotator saw a product page the catalog text lacks (two shows' "Episode 1"), so those may not be noise at all. The other 36 groups are the better estimate of annotation noise among identical items.

**6. "Why max_len 64 for the student?"**
Measured on the student's own input, the shared `tbc` string ("Title. Brand: X. Color: Y." on cleaned fields), a query + document pair has p50 44, p90 64 and p99 81 tokens. 9.16% of pairs exceed 64 and lose the tail of the document, which is the color segment, then the brand (longest_first truncation; queries are 13 tokens at p99). 96 would cut 0.17%. Cost per query is K × padded length × ~22 MFLOP, and the padded length is the longest pair in the batch: median 64, p90 79. So at max_len 64 the median query is already at the cap: 20 × 64 × 22 MFLOP ≈ 28.2 GFLOP at K = 20, the most any query costs. At 96 the p90 query would cost 34.8 GFLOP and the cap 42.2. 64 is the cheap end of a real trade, not a free choice, and ablation 7 sweeps max_len to measure what the cut costs in nDCG. A first version of the audit measured the raw fields joined by spaces (p50 38, 3.88% over 64) and made 64 look nearly free; the labels and periods of the shared template add 4 to 7 tokens.

**7. "Is there query leakage between train and test? How would you know?"**
I counted it three ways. Normalized strings (NFKC, lowercase, single spaces): 0 of 8,956 test queries. Raw strings: 0. Token sets ignoring order and punctuation: 22 (0.246%). The plan's rule, a novel-query primary metric above 1%, does not trigger. Dev vs train is 0 by construction because the dev carve hashes the normalized string, and the bootstrap clusters by the same normalized string, so one information need is never counted as two.

**8. "Why count empty strings separately from NaN?"**
The published rates count NaN only, and a model sees both as no text, so an empty-string rate hidden inside "present" would understate missingness. Measured: empty strings barely exist here (3 descriptions, all whitespace). A fourth kind only shows after cleaning: 37 judged descriptions hold nothing but markup or invisible characters, so the model sees them as empty too. Placeholders like "N/A" (360 colors) are a third thing: the model reads them, so they are counted but not called missing.

**9. "You computed test statistics. Isn't that peeking?"**
Two kinds. Label-free ones (missing fields and token lengths on the test-candidate products, overlap, within-query duplicates, products shared across splits) read query text and product ids, which a system sees at prediction time anyway. The label mix and the per-query Exact share on test go through one declared exception, `stats:test-label-mix`, which selects nothing: no model, threshold or configuration depends on them. Duplicate-label conflicts are not computed on test, because how to credit title-only clusters is still open, and a test number would bear on it; that rule is decided on train and dev. The read is logged in the ledger, run once by the orchestrator, and its numbers are carried forward instead of re-read; the command declines a second read unless told `--reread`.

**10. "How do you know your clustering is right?"**
Three ways. Unit tests on hand-built cases: whitespace runs, NaN against empty and whitespace-only, case kept, title-only flags, order independence, duplicate ids refused. An identity: blocking on the title is exact because identical content implies an identical title. And a full check: grouping all 1,215,854 products on the full normalized key without blocking gave the same cluster_id and size for every product.

## 10. Re-running

```bash
uv run esci audit              # 2-3.5 minutes; writes results/audit.{json,md}, docs/fragments/audit.md, the cluster map
uv run pytest tests/test_audit.py tests/test_audit_review1.py
uv run pytest tests/test_audit.py tests/test_audit_review1.py -m data   # the checks that read ESCI_DATA and the HF cache
```

`uv run esci audit --include-test` adds the sealed test section. It is a ledgered read, run once, by the orchestrator; a second `--include-test` keeps the saved section unless `--reread` is passed.

## 11. What the review changed

An independent review (`tests/test_audit_review1.py`) re-derived every number. The arithmetic held; these did not, and are fixed:

| Finding | Fix |
|---|---|
| The student's pair length was measured on raw fields joined by spaces, not the shared `tbc` template: p50 38 and 3.88% over 64 instead of 44 and 9.16% | `pair_tokens` builds the document with `text.doc_texts` over cleaned fields; the raw title stays as the L2/L4 template. The report records the template and `text.cleaning_fingerprint()` |
| Field token counts were taken on raw HTML: descriptions p50 203 instead of 163 | Counts on the cleaned text; raw counts kept beside them, labeled |
| Plan 2.2's NaN/empty rates and tokens per field for the US test were missing | A test-candidate population (164,900 products, no label read) in both |
| The README fragment said evaluation credits each cluster once; the evaluator's headline is per product | The fragment and docstrings state the evaluator's convention |
| The sealed read also computed duplicate-label conflicts on test | Label mix and Exact share only |
| A renderer error after the read would lose its numbers | JSON written first, atomically |
| A carried test section was not checked against the current data | sha256 of the candidates and a schema number; stale otherwise |
| `--include-test` read again when a valid section existed | Declined unless `--reread` |
| `--i` and other prefixes of the flag started the read | `allow_abbrev=False` |
| Two punctuation-only queries matched on the empty token set | Empty keys match nothing |
| The "empty" regex was said to match `strip()` but missed U+001C..U+001F | The pattern adds them (no catalog value has one) |
| The builder said the 200,000-product sample was within 4 tokens of the judged products; it was 5 | The JSON records the largest gap (`sample_vs_judged`): 5 tokens on cleaned text, bullets p99 |
