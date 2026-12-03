# Study guide: the zero-shot rungs

Agents wrote `src/esci_search/zeroshot.py` on 2026-10-28 at your request, which waived the plan's hand-write rule. This guide is the price of that waiver: you should be able to rebuild the recipe on a whiteboard, defend each choice, and say exactly where it departs from the paper it reproduces.

The guide has two parts:
- **Part A, L2 (done):** zero-shot bi-encoders.
- **Part B, L3 (a later agent adds it):** zero-shot cross-encoders.

Read it with the code open: `src/esci_search/zeroshot.py`, `src/esci_search/commands/zeroshot.py` and `tests/test_zeroshot.py`. Every number here was produced by that code on DONG (agent-run, 2026-10-28). Re-run before quoting any of them.

---

# Part A. L2: zero-shot bi-encoders

## A1. What the rung is for

A bi-encoder embeds the query and each product title separately into one vector each. The score is the cosine of the two vectors. "Zero-shot" means we never train the models on any ESCI query or label: we download them and score. Whether their makers trained on ESCI is a separate question. For MiniLM the answer is no; for bge-small it can't be ruled out (A8).

The rung does four jobs:

1. **A second external anchor.** SQID (Al Ghossein et al., SIGIR eCom'24, arXiv 2405.15190, Table 2) reports full-list nDCG on the US Task-1 test, with corrected gains, for two systems:
   - random order: 0.7483;
   - zero-shot `all-MiniLM-L12-v2` on query plus product title: **0.8292**.

   The random anchor checks the gain table and the label mix. A real model checks more: the data join, the split, and that the evaluator rewards a good ordering the way SQID's did. If our L2 test number lands far from 0.8292, something in the pipeline differs, and we want to know before any learned rung is compared to anything.
2. **A cheap semantic floor.** No ESCI training on our side, 33M parameters. Every trained rung should beat it. The plan's rule still holds, though: fine-tuning gains are measured against the best L3 cross-encoder, never against L2 or L1.
3. **Inputs for later rungs.** The bi-encoder cosine is an L5 LambdaMART feature. bge-small is the query/document encoder of the dense retriever in Protocol B (funnel stage 1b). L2 shows how much signal that encoder carries on its own, on the judged lists.
4. **Train-split scores with no cross-fitting.** Cross-fitting exists so that a feature on a train query comes from a model that never trained on that query. A zero-shot model never trained on any ESCI query, so its train-split scores are legitimate features as they are. That is why this rung writes train and dev run files, not only test. For all-MiniLM-L12-v2 this is checked. For bge-small it is an assumption: no source of its English training data is named, and the model postdates ESCI (A8).

## A2. The recipe, exactly

| | all-MiniLM-L12-v2 (the anchor) | bge-small-en-v1.5 |
|---|---|---|
| Hugging Face id | `sentence-transformers/all-MiniLM-L12-v2` | `BAAI/bge-small-en-v1.5` |
| Pinned revision | `a50ef00143b4d5391434df20ae11632588ac25be` (2026-03-31, a docs-only commit; weights uploaded 2021-08-30, safetensors copy added 2024-03-26) | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (2024-02-22, "onnx support"; model released 2023-09-12) |
| Shape | BERT, 12 layers, hidden 384, 12 heads, FFN 1536, uncased 30,522 vocab: 33.4M parameters (21.3M in the layers) | Identical shape and parameter count |
| Pooling, then | mean over tokens, then L2 normalize | [CLS] token, then L2 normalize |
| `max_seq_length` | 128 (its own config, and its training length) | 512 |
| Query prefix | none | `Represent this sentence for searching relevant passages: ` |
| Document prefix | none | none |
| Training | Contrastive with in-batch negatives (symmetric cross-entropy over cosine × 20) on 1.17B pairs from 290 dataset files, including amazon-qa (2.45M pairs) and MS MARCO triplets | RetroMAE pretraining, then contrastive learning on large-scale pairs (temperature 0.01). No English dataset is named: the C-Pack paper (arXiv 2309.07597) says only that the English set has "200M text pairs", built like the Chinese C-MTP and released with it (the model card links BAAI-MTP). Neither describes the English fine-tuning data |
| ESCI test exposure | None possible: the weights predate ESCI's 2022 release, and the published training-data list has no ESCI | Can't be ruled out: released after ESCI and its test labels went public, and its training data names no source and is unchecked. **Possibly test-contaminated** (plan §2.3) |

The two models have the same architecture and size. Comparing them isolates the training recipe (data, objective, pooling, instructions), not capacity.

**Steps** (`zeroshot.run_biencoder` → `score_split` → `score_candidates`):

1. **Rows.** Take every judged `(query_id, product_id)` of the split from `runs.candidates(split)`. Attach the raw `query` string and the raw `product_title` from `prepared/us_products.parquet`. A null title becomes `""`, but that rule never fires: no judged row in any split has a null title.
2. **Prefix.** For bge, prepend the instruction to every query. Titles never get a prefix.
3. **Deduplicate on model inputs.** Map each distinct string to the token-id sequence the model actually sees, through `model.preprocess`, the same call `encode()` makes. That step lowercases, strips accents and truncates at `max_seq_length`. Strings with the same token ids are one input, encoded once through their smallest string.
4. **Encode.** Embed the distinct inputs in fp32: weights in float32, `torch.set_float32_matmul_precision("highest")` (no TF32), batch size 256. Inputs go in sorted order, through a resumable cache of 16,384-string shards.
5. **Score.** For each distinct (query input, title input) pair, compute cos = q·d / (|q| |d|) in float64 from the fp32 vectors. Then gather the scores back to the rows by `(query_id, product_id)`.
6. **Write.** `runs.write_run(..., protocol="A")` validates exact coverage of the judged candidates, nulls, NaN/inf and duplicates, then stores `score` as Float64. The sidecar records:
   - a description built from the spec: the exact query and title inputs (bge's names its instruction), the anchor and the ESCI test exposure;
   - the recipe: model id, revision, query and text fields, prefixes, truncation, dedupe rule, normalization, dtype, matmul precision;
   - model facts: modules, pooling, `max_seq_length`, dimension, attention kernel, library versions;
   - the device (kind and name), the batch size and the shard-cache salt;
   - tie statistics, shard counts (how many came from the cache) and timings.

**Commands.** Each prints `DONE`, or `PARTIAL` when the budget runs out (rerun the same command to resume):

```bash
uv run esci zeroshot biencoders --model minilm-l12 --splits train,dev,test --max-minutes 8
uv run esci zeroshot biencoders --model bge-small --splits train,dev,test --max-minutes 8
```

Add `--force` to rewrite files that are already current. A forced job that ends `PARTIAL` is repeated with the same command, `--force` included, and continues where it stopped (A4).

The systems are `L2-minilm-l12-zs` and `L2-bge-small-zs`.

## A3. Every deviation from the source, and why

SQID's text says only: the query text and product title are the inputs, cosine similarity is the score, the models are used as-is, and Terrier computes nDCG with the corrected S/C mapping. Everything else below is our choice.

| Item | SQID | Ours | Why | Effect |
|---|---|---|---|---|
| Inputs | query text + product title | raw `query` + raw `product_title` | It's what they state. We don't use `query_norm` or `text.py`'s cleaned template: any cleaning would be confounded with the reproduction | none intended |
| Similarity | cosine | cosine, in float64 from fp32 vectors | Same function. Both models end in a Normalize module, so cosine equals the dot product here anyway | none |
| Model revision | not stated | pinned `a50ef00` | Reproducibility. The pinned commit only touched docs; the weights date from 2021-08-30, so they are the weights SQID could have used | none expected |
| Truncation | not stated | the model's default, 128 tokens | It's the model's shipped config and its training length. Only 12 of 476,278 distinct titles across the three splits exceed 128 tokens (median 26, p99 61, max 235) | at most 12 titles |
| Prefix | not stated | none | all-MiniLM was trained without instructions | none |
| Library | not stated (2024 era) | sentence-transformers 6.2.0, transformers 5.21.0, torch 2.14.1+cu130 | What's installed | expected to be float-level only; not measured against an old install |
| Precision | not stated (ST default is fp32) | fp32 weights, no TF32, float64 scores | Tie-aware metrics. See A4 | none vs fp32 |
| Ties in the metric | not stated (Terrier). trec_eval-style tools break ties by a fixed document order | expected value over tied orderings (our evaluator, McSherry & Najork 2008) | Project rule: every metric is tie-aware, so the number doesn't depend on product ids | only queries with exact ties: 652 tied groups across the 8,956 test queries (A6). Small, not measured (est.) |
| Identical model inputs | not addressed | one embedding per distinct token sequence | Makes "the model can't tell them apart" an exact tie by construction. See A4 | changed within-query order in 1 of 16,820 train queries, 0 dev and 0 test; scores moved by at most 2.5e-7 |
| Splits | test only | train, dev, test | train for LTR features (no cross-fitting needed), dev for analysis | n/a |

bge-small has no published ESCI anchor; it is our addition. Its recipe follows BAAI's model card: the instruction on queries, none on passages, [CLS] pooling, normalized embeddings. The card says v1.5 also works without the instruction, at "a slight degradation". We keep it because ESCI queries are short retrieval queries, the case the instruction is documented for. Its training data has not been checked against the US Task-1 test, so any test number for it is labeled "possibly test-contaminated" (A8).

For models that require prefixes, such as e5's `query: ` / `passage: `, leaving them off is a silent bug. TREC 2023's near-zero zero-shot e5 and bge numbers are likely such setup errors, which is why we never cite them as "dense fails".

## A4. Design choices in the code

**Encode distinct inputs, not rows.** Train has 337,293 judged rows but only 286,696 distinct title strings, which are 286,565 distinct model inputs. Encoding each once is faster. More importantly, every occurrence of an input then gets the same vector.

**Why dedupe on token ids rather than strings.** The first version deduplicated on raw strings. On train, 100 within-query groups tied exactly even though their title strings differ. They tie because the uncased tokenizer maps them to the same ids: `"HELLO WORLD"`, `"  Hello   World "` and `"héllo world"` all become `[101, 7592, 2088, 102]`. One such group, in one train query, came out *not* tied, by 2.6e-13.

The cause is batch composition. `encode()` sorts each call's strings by character length and pads each batch to its longest member. Two strings with identical token ids can land in batches of different padded widths. Different shapes pick different kernel tilings, and the fp32 rounding differs.

The fix is to key on what the model sees, via `model.preprocess`. Identical inputs now get one embedding and tie exactly. `tied_groups_with_different_inputs` is 0 on every split for both models. Representatives are the smallest string per group, and the distinct set is sorted, so nothing depends on row order.

**Why the scores are float64 and the encoder is fp32.** Every metric is tie-aware, so precision decides how many ties exist. Here is what storing the same dev cosines at lower precision would do (`analyze.py`, agent-run):

| Stored as | MiniLM: dev queries with ≥1 tie | rows in ties | bge-small: dev queries with ≥1 tie | rows in ties |
|---|---|---|---|---|
| float64 (as written) | 208 (5.1%) | 0.73% | 208 (5.1%) | 0.73% |
| float32 | 209 | 0.73% | 208 (one extra tied group) | 0.73% |
| float16 | 1,041 (25.6%) | 3.82% | 1,742 (42.8%) | 7.53% |
| bfloat16 | 2,975 (73.1%) | 21.30% | 3,801 (93.4%) | 39.32% |

Every float64 tie is between identical model inputs. In bf16, a tie-aware nDCG would mostly be measuring the quantization. bge is hit harder because its cosines sit in a narrow band: [0.284, 0.968] on dev, against [-0.128, 1.000] for MiniLM. So for bge, a fixed number of mantissa bits buys fewer distinct values. Even float32 storage merges one pair per model on dev, which is why the cosine is computed and stored in float64.

TF32 is off. The brief allowed it, but on 33M-parameter models the cost of full fp32 is about a minute per split.

**Resumable, budgeted encoding.** Shards hold 16,384 strings each. A shard's file name carries a fingerprint: sha256 of the cache salt plus the exact strings in that shard. The salt (`cache_salt`) is a sha256 over everything else that can change an embedding's bits:
- the recipe;
- the loaded model's facts: library versions, attention kernel, float32 matmul precision, `max_seq_length`;
- the device: kind and name, plus the thread count on CPU;
- the batch size.

So a cached shard is reused only for the same strings under the same settings. A job resumed under any other setting re-encodes instead of mixing shards. The sidecar records the salt and counts the shards that came from disk (`n_cached_query_shards`, `n_cached_doc_shards`), so a run file built partly by an earlier invocation says so.

The time budget is checked between shards. When it runs out, the command prints `PARTIAL` and the next call resumes from disk. Once a split's run file is written, its shards are deleted (`--keep-embeddings` keeps them).

Why the batch size is in the salt: batch composition alone moves fp32 embeddings in their last bits. The review compared the raw-string pass with the final one, which batched the titles differently: 1.5–1.9% of scores differed, by up to 2.5e-7. The first version of the cache keyed shards on model id@revision, `max_seq_length`, dtype and device only. The same review found that the first MiniLM train and test files had taken their query embeddings from shards an earlier scratch job wrote. The query strings and batches were identical, so it was harmless: a fresh forced rerun reproduced every file byte for byte (see Determinism). Under different settings, though, nothing would have flagged it, and the sidecar would have described only the last process.

**Staleness by recipe, and `--force`.** A split is skipped only if its sidecar's stored recipe equals the current `BiEncoder.recipe()`. Changing any recipe field, such as the prefix or the dedupe rule, makes the run stale automatically. `--force` rewrites current files too.

A forced job records the splits it has rewritten in `artifacts/zeroshot/{model}@{rev}/force.json`. Repeating the same command (same model, recipe, splits, device and batch size) after `PARTIAL` continues the job and rewrites only what's left; `DONE` deletes the file. Any other forced command starts a new forced job. That job replaces `force.json` only once it has rewritten a split, so a forced call that rewrites nothing, such as one the GPU lock refuses, leaves the earlier job's progress intact.

The first version restarted every forced repeat from the first split, because shards are deleted once a split's file is written. Forced jobs that need several invocations are not rare. On CPU, the review measured about 360 titles/s for MiniLM on 8 threads, so train alone takes about 13 minutes. On the GPU, a lock wait counts against `--max-minutes`. Such a job could redo its first split on every repeat and never finish. The fixed version was exercised for real: the forced bge-small rewrite below ended `PARTIAL` after a 357 s lock wait, and its repeat rewrote only test.

**GPU discipline.** All CUDA work runs inside `gpu.lock(...)`. If the lock refuses (another job past the wait, another session's hold in the shared ledger, or the memory preflight), the command prints `GPU UNAVAILABLE` and exits 3. It does not print `PARTIAL`, because a caller that loops until `DONE` must stop and report rather than spin (architecture.md).

**Determinism.** After the review fixes, all six run files were rewritten with `--force` (2026-10-28, 18:04–18:16 UTC). Every shard was freshly encoded (0 from the cache), and every parquet came out byte-identical to the earlier one: the same six sha256 (A6). Batches depend only on the sorted set of distinct inputs, never on row order.

## A5. How the code was checked

Default `tests/test_zeroshot.py` (synthetic, CPU, ~3 s). The job-level tests run the real `run_biencoder` → `write_run` path on a tiny prepared ESCI tree in a temporary `ESCI_DATA`, with a fake model and 2-string shards:

| Test | What it proves |
|---|---|
| `test_scores_align_with_query_and_product_ids` | A shuffled frame gets, per (query_id, product_id), exactly the cosine of a fake encoder's vectors (1e-12). The original order gives bit-identical scores |
| `test_identical_titles_get_identical_scores_even_with_a_batch_sensitive_encoder` | With an encoder whose output depends on batch position, identical titles under one query still tie exactly. The tie statistics count it |
| `test_strings_that_are_one_model_input_share_one_embedding` | With a lowercasing key, "Wireless Mouse" and "WIRELESS MOUSE" are encoded once and tie. Without the key, the same jittery encoder breaks the tie: the bug the key prevents |
| `test_model_inputs_depend_only_on_the_set_of_texts` | Representatives and codes don't depend on input order |
| `test_each_distinct_string_is_encoded_once_and_only_queries_get_the_prefix` | One encode call per side, sorted strings, prefix on queries only |
| `test_model_specs_match_the_rung_definition` | Ids, system names, prefixes, 40-hex revisions |
| `test_the_sidecar_description_names_the_inputs_and_the_test_exposure` | bge's description names its query instruction and says "possibly test-contaminated"; MiniLM's says raw query and carries the 0.8292 anchor |
| `test_encode_sharded_stops_on_budget_and_resumes_from_cached_shards` | Budget stop returns None; resume reuses shard 0 from disk and counts it; another salt doesn't reuse it |
| `test_cache_salt_covers_every_setting_that_can_move_embedding_bits` | The model, recipe, batch size, TF32, attention kernel, a library version, `max_seq_length` and the device each change the salt; dict order doesn't |
| `test_a_resumed_job_reuses_cached_shards_only_under_the_same_encoder_settings` | A job stopped after two shards and resumed at another batch size re-encodes everything. Resumed at the same settings, it reuses the two shards, encodes each shard once overall, and the sidecar counts the two |
| `test_a_repeated_forced_job_continues_instead_of_starting_over` | A forced job stopped after train, repeated, rewrites only dev and test. A forced call that rewrites nothing leaves the job intact; `DONE` removes `force.json`; other settings start over |
| `test_a_refused_gpu_lock_is_reported_not_partial` | A lock refusal raises `GpuUnavailable`, and the CLI exits 3 without printing PARTIAL or DONE or leaving a `force.json` |
| `test_within_query_spearman` | Hand-computed rho: 1 for query 1, -√3/2 for query 2, undefined for query 3 |

Under `-m data` (they also run in a plain `pytest`; about 35 s with the review's file):

| Test | What it proves |
|---|---|
| `test_candidate_texts_cover_the_dev_candidates_exactly` | Every judged dev row gets a query and a title, with no nulls |
| `test_real_model_input_key_and_ties_on_cpu[minilm-l12, bge-small]` | Runs each pinned model on CPU from the local HF cache (skips if it's missing). The input key, which the tie guarantee rests on, matches the real tokenizer: case, spacing and accent variants merge; bge's instruction is part of the input; and truncation sits exactly at `max_seq_length` (a difference in the last kept token, 126 for MiniLM and 502 after bge's 8-token instruction, splits the key; one in the first dropped token doesn't). Identical titles tie exactly, above a mismatched one |
| `tests/test_l2_biencoders_review.py` (the review's file) | On the six written files: exact coverage and the current recipe; the sidecar's description, test exposure and cache salt match the spec and the recorded settings; exact ties only between identical token sequences (its own tokenizer call); an independent fp32 CPU recompute within 1e-5 |

Beyond the tests:
- `write_run` checks exact coverage of the judged candidates, NaN/inf and duplicates on every file.
- The dev sanity check is clearly positive: Spearman 0.217 and 0.244, positive on 75–78% of queries. Scores misaligned with their (query_id, product_id) would give about 0, as random scores do (-0.0004).

## A6. Numbers measured on DONG (agent-run, 2026-10-28)

**Environment:**
- RTX 5070 Ti 16 GB (driver 616.92), CUDA 13.0 build of torch, Python 3.12.14.
- Library versions as in A3.
- The machine was shared with other agents' jobs, so treat timings as upper-ish.

**Runtime.** Seconds per split, from the sidecars of the forced rewrite with the fixed code (every shard freshly encoded, none from the cache):

| Model | Split | Tokenize (keys) | Encode titles | Encode queries | Split total | Title inputs/s |
|---|---|---|---|---|---|---|
| MiniLM | train | 23.7 | 69.1 | 2.3 | 99.0 | 4,150 |
| MiniLM | dev | 10.6 | 14.8 | 0.4 | 26.4 | 5,241 |
| MiniLM | test | 14.2 | 34.4 | 1.2 | 50.6 | 4,757 |
| bge-small | train | 23.8 | 54.9 | 2.0 | 82.6 | 5,216 |
| bge-small | dev | 5.4 | 17.3 | 0.4 | 23.5 | 4,483 |
| bge-small | test | 12.5 | 28.9 | 1.5 | 44.0 | 5,648 |

- **Whole command,** all three splits including model load: 221 s for MiniLM and 186 s for bge-small in the first pass, with no lock wait. The forced rewrite took 273 s for MiniLM, 81 s of it waiting for the GPU lock. bge-small took two invocations: `PARTIAL` after 499 s (357 s of lock wait), then 95 s (38 s of lock wait) for test.
- **Full-catalog extrapolation (est.):** at ~5,000 titles/s, the 1,215,854-product US catalog would take about 4 minutes per model in fp32. In float32 its embeddings would take 1,215,854 × 384 × 4 B = 1.87 GB.

**Sanity check, no evaluator.** This is the within-query Spearman correlation between score and gain (E 1, S 0.1, C 0.01, I 0), with average ranks for ties, then the mean over queries. Every train and dev query has at least two distinct labels and at least one Exact, so no query is undefined.

| | dev mean ρ (se) | dev median | dev queries with ρ > 0 | train mean ρ (se) |
|---|---|---|---|---|
| random scores (seed 0) | -0.0004 | 0.000 | 49.4% | n/a |
| L2-minilm-l12-zs | 0.2173 (0.0049) | 0.2420 | 75.1% | 0.2223 (0.0024) |
| L2-bge-small-zs | 0.2442 (0.0048) | 0.2769 | 77.8% | 0.2503 (0.0024) |
| oracle (gain order, ties broken by tiny jitter) | 0.7979 | 0.8402 | 100% | n/a |

- n = 4,068 dev and 16,820 train queries.
- The oracle sits below 1 because gains repeat within a query while scores don't.
- **Paired, bge minus MiniLM:** +0.0269 on dev (naive SE 0.0031, not clustered; bge higher in 53.8% of queries, equal in 5.5%) and +0.0280 on train (SE 0.0016).
- This is a sanity check, not the rung's metric. nDCG and its confidence intervals come from `evaluator.py` and `stats.py`.

**Mean cosine by label on dev:**

| Label (n rows) | MiniLM | bge-small |
|---|---|---|
| E (35,619) | 0.5288 | 0.6950 |
| S (29,152) | 0.4988 | 0.6709 |
| C (3,666) | 0.4750 | 0.6681 |
| I (13,923) | 0.3778 | 0.6034 |

Both models order the label means E > S > C > I. bge barely separates S from C.

**Spearman by ESCI sampling source on dev.** Slices for analysis only; `source` is never a feature:

| source | dev queries | MiniLM | bge-small |
|---|---|---|---|
| other | 3,266 | 0.2247 | 0.2488 |
| parse_pattern | 350 | 0.2176 | 0.2584 |
| negations | 334 | 0.1240 | 0.1623 |
| behavioral | 104 | 0.2495 | 0.2816 |
| nlqec | 14 | 0.4521 | 0.4818 |

Negation queries are the weakest slice for both models: 0.124 and 0.162, against 0.225 and 0.249 on "other". That fits a single-vector model, where "energy bar without nuts" embeds close to nut bars. It's a hypothesis for the negation work (L7's targeted fix), not a measured nDCG result.

**Ties, as written:**

| Split | Tied within-query groups | of which different title strings | of which different model inputs |
|---|---|---|---|
| train | 1,056 | 100 | 0 |
| dev | 262 | 32 | 0 |
| test | 652 | 64 | 0 |

The counts are identical for both models. Both use the same uncased BERT vocabulary (byte-identical `vocab.txt`), and no two titles under one query differ only past token 128.

**Run files.** All are in `ESCI_DATA/runs/A/{split}/`; sha256 from the sidecars. The sidecars were rewritten by the fixed code (2026-10-28, 18:04–18:16 UTC); the parquet bytes are unchanged from the first pass:

| File | Rows / queries | sha256 |
|---|---|---|
| train/L2-minilm-l12-zs | 337,293 / 16,820 | `dba52cfd5f106cafb316dc3693cf19870d9329f06c616258b91dd663de0c499d` |
| dev/L2-minilm-l12-zs | 82,360 / 4,068 | `faee30091bd8fdf3061b87878182f0f1133597d8a1fd23715418a215aface055` |
| test/L2-minilm-l12-zs | 181,701 / 8,956 | `7262aa6dbabde38162393bf6137e9474f63440ccc95ffeac709a3feb2fbe95ef` |
| train/L2-bge-small-zs | 337,293 / 16,820 | `64c43806ef4fd43b0b51b6b9b2a9e783323a7d43d7f82481d2b55fdbe2b60617` |
| dev/L2-bge-small-zs | 82,360 / 4,068 | `f7e9c10285f66de69f356470fd7b33c1e3687841a9b68bfd7b3d9172727aa6d2` |
| test/L2-bge-small-zs | 181,701 / 8,956 | `b0b0b3152523e544960bd01fa87b220d5bbf5cbb0f6ed9f950bc4989afeb8053` |

## A7. The test read (orchestrator only)

L2 has one test read before the families: the declared exception `anchor:all-MiniLM-L12-v2-zero-shot` in `sealing.DECLARED_EXCEPTIONS`. It is allowed because it selects nothing: the recipe is frozen before the read, and the read compares that one frozen system with a published number.

**What the read evaluates:** `test/L2-minilm-l12-zs` and nothing else, once, through the ledger, with that file's sha256 recorded. bge-small's test file holds scores only, so that a family can include it. Its test number exists only if a pre-registered family (`prereg/prereg.yaml`) names it. Computing it during the anchor read would be an undeclared test read.

**The gate** is the plan's week-2 exit criterion, "0.8292 reproduced within ±0.002": tie-aware full-list nDCG under `linear_corrected`, averaged over the 8,956 test queries, inside [0.8272, 0.8312]. There is no wider window. The ±0.003 window belongs only to the L0 closed-form random check (`commands/anchor.py`, `GATE_TOLERANCE`). Report the number exactly as computed, with n and the gain table. Never round it into a pass: 0.8271 is a miss.

**On a miss,** the week-2 exit criterion has failed. Write it up: the measured number, the gap, n, the gain table and the dev diagnostics below. The other rungs don't wait on it, since every one of them is tuned on dev.

A miss here is not handled like an L4 miss, though. For L4 the plan says "write it up and continue", because "random and 0.8292 already validate the evaluator". The plan's week-6 checkpoint then requires "the anchors pass: random and 0.8292, with L4 either within ±0.01 or written up" before any add-on. Only L4 may be written up instead of passing. So a miss here stops the add-ons at that checkpoint.

**Diagnose on dev and train only, and never change the recipe because of the test number.** There is no second read for this rung: no re-scoring with another tie rule, title field, truncation or prefix. A recipe chosen after seeing the test number is selection on test, and the read would stop being an exception. None of these checks reads test labels again:
1. **Gain mapping and evaluator.** The L0 random gate's result (read once, under its own declared exception) and the evaluator's unit tests.
2. **Tie handling.** On dev, compare our tie-aware nDCG with ties broken by product id, as trec_eval-style tools do. The gap sizes what tie handling can do to a number like this one. The test file's tie count needs no labels: 652 tied within-query groups across 8,956 queries (dev: 262 across 4,068).
3. **Input text.** On dev, measure how much plausible variants, such as another title field or extra fields, move nDCG. That sizes the input-text explanation for a miss. It never replaces the frozen recipe.
4. **Library numerics.** Least likely. Batch composition moves scores by about 1e-7, and an independent fp32 CPU recompute agrees within 1e-5 (`tests/test_l2_biencoders_review.py`).

## A8. Questions an interviewer will drill on

**Why bother with a zero-shot bi-encoder when you have cross-encoders?**
It is the published anchor (0.8292) that checks the whole pipeline end to end. It is the cheapest semantic baseline. And it is the same kind of model as the dense retriever and a feature for the LTR stage. A rung you can reproduce is worth more than one you can't.

**What exactly is "query plus title"? Do you concatenate them?**
No. A bi-encoder encodes them separately: one vector for the query, one per title. The score is their cosine. Concatenating them would make it a cross-encoder (L3).

**Why cosine, not dot product?**
all-MiniLM was trained on cosine similarity (normalized mean-pooled embeddings, scale 20). Both models end in a Normalize module, so cosine and dot product coincide here. For a model trained with unnormalized dot product, such as the msmarco dot models, you'd use the dot product.

**Why a prefix for bge and none for MiniLM?**
Each follows its model's documented interface. bge's card recommends the instruction on queries and none on passages. It says v1.5 degrades only slightly without it, but short retrieval queries are exactly the documented case. all-MiniLM was trained without instructions, so it gets none. Prefixes are part of a model's interface, not a tuning knob. For models that require them, like e5's `query: ` / `passage: `, leaving them off is a silent bug.

**Why raw titles rather than your cleaned template?**
Reproduction. The rung exists to land near a published number, and any input change would be confounded with "did we reproduce it". Field ablations (title + brand + color, etc.) belong to later rungs.

**Why not use `query_norm`?**
SQID used the query text. The uncased tokenizer lowercases and strips accents anyway, so the only differences would be NFKC folds. Keeping the raw text keeps the reproduction clean.

**Why fp32? bf16 is faster.**
Because every metric is tie-aware. Storing the same dev cosines in bf16 would put at least one artificial tie in 73% of MiniLM's dev queries and 93% of bge's. The tie-aware nDCG would then mostly measure quantization. fp32 costs about a minute per split on a 33M model.

**How do you know the scores line up with the right products?**
- Unit test: a shuffled frame and a known fake encoder, checked to 1e-12 per (query_id, product_id).
- `write_run` refuses any file that doesn't cover exactly the judged candidates.
- The dev Spearman is clearly positive (0.22–0.24 against -0.0004 for random scores). Misaligned scores would give about zero.

**What's the tie story?**
Exact ties happen only between identical model inputs: duplicate listings, or titles differing in case, spacing or accents. We encode each distinct token sequence once, so those tie exactly by construction. The evaluator then credits the expected value over tied orders. Before that change, fp32 batch-composition noise broke one such tie by 2.6e-13.

**Is it really zero-shot?**
- **all-MiniLM-L12-v2: yes on labels and queries, no on domain.** Its weights date from 2021-08-30, before ESCI's 2022 release, and its published training-data list has no ESCI. But its 1.17B training pairs include 2.45M Amazon product question–answer pairs.
- **bge-small-en-v1.5: we can't rule it out.** It was released 2023-09-12, after ESCI went public with its test labels in 2022. No source of its English training data is named. The model card and the C-Pack paper (arXiv 2309.07597) say only that 200M English text pairs were built like the Chinese C-MTP and released with it (BAAI-MTP). Neither describes the English fine-tuning data, and we have not checked any of it for ESCI.

The plan's rule for outside models (§2.3) applies: a model whose training data hasn't been checked to exclude the US Task-1 test is labeled "possibly test-contaminated". Every test claim about bge-small carries that label, and the run sidecars say so. The same uncertainty touches dev and train, which come from ESCI's public train split: if its data held ESCI, its dev numbers would be inflated and its train-split features would not be out-of-sample. Nothing suggests it did; it just can't be ruled out. For MiniLM, by contrast, we can say it was never fit on ESCI judgments.

**Why can train-split scores feed LambdaMART without cross-fitting?**
Cross-fitting guards against a model scoring queries it was trained on. A zero-shot model was trained on no ESCI query, so there's nothing to guard against. That is checked for MiniLM and assumed for bge-small, whose English training data names no source.

**The anchor read is free. Why not read bge-small's test number at the same time?**
Because that read would select something. The MiniLM read is a declared exception only because it compares one frozen system with a published number. A bge number would tell us which encoder is better on test, the kind of fact that steers later choices such as the dense retriever's encoder. So bge's test number is read only if a pre-registered family names it. The tolerance is fixed in advance for the same reason: ±0.002, the plan's, not a window picked after the fact.

**Why is everything between 0.75 and 0.86?**
The candidates are Amazon's own top results: 43% of dev judgments are Exact, and the lists are short. The gains of S and C are tiny, and the discount decays slowly. So random already scores 0.748, and the whole ladder lives in a narrow band. That is why the project leans on paired bootstraps and minimum detectable differences rather than eyeballing differences.

**What does a Spearman of 0.22 mean?**
It is a smoke test, not a quality metric. It spans -0.0004 for random scores to 0.80 for a perfect ordering on dev; repeated gains cap it below 1. It weighs every pair equally, including S vs I, which annotators often confuse. nDCG, by contrast, is driven by where the Exacts land. Use it to catch broken pipelines, not to rank systems.

**Where will a bi-encoder fail?**
Wherever a single vector loses structure. Negation ("without nuts") is the measured case: on dev negation queries the Spearman is 0.12–0.16, against 0.22–0.25 on the "other" queries. Numeric and unit constraints, and near-duplicate titles that differ in one attribute, are the other likely cases.

**Same size, different scores: what differs between MiniLM and bge?**
The architecture and parameter count are identical, so the difference is training data, objective, pooling ([CLS] vs mean) and the query instruction. On dev, bge's paired Spearman is +0.027 higher (naive SE 0.003). Whether that shows up in nDCG at a meaningful size is for the evaluator and the paired bootstrap.

**How long does it take, and what about the full catalog?**
- About 4,100–5,700 title inputs/s in fp32 on the 5070 Ti (A6), roughly 1–2 minutes per split.
- The 1.2M-title US catalog would take about 4 minutes per model, and 1.87 GB of float32 embeddings (est.).
- On the 2-vCPU serving host, only the query encoder runs online. Product embeddings are built offline.

## A9. Things not to say

- "We reproduced 0.8292." Not until the ledgered test read lands inside ±0.002, and only with the measured number.
- "A miss on 0.8292 is fine, like a miss on L4." The plan lets only L4 be written up instead of passing. A 0.8292 miss stops the add-ons at the week-6 checkpoint (A7).
- "bge beats MiniLM on ESCI." The Spearman gap is a sanity check. Claims need tie-aware nDCG with a paired, clustered bootstrap. A test claim about bge also carries "possibly test-contaminated".
- "bge-small is zero-shot on ESCI." Its training data names no source, and the model postdates ESCI's release. Say we can't rule out exposure.
- "L2 measures our retriever." Protocol A reranks Amazon's judged candidates. Retrieval over the catalog is Protocol B, on a different scale.
- "The bi-encoder never saw product text." It saw Amazon QA pairs; it never saw ESCI labels.
- "Dense models fail on product search (TREC 2023)." Those near-zero zero-shot numbers are most likely missing-prefix setup errors.
- "Ties don't matter with continuous scores." 5% of dev queries have an exact tie even at float64, and bf16 would tie 73–93%.

---

# Part B. L3: zero-shot cross-encoders

*To be written by the L3 agent: ms-marco-MiniLM-L6/L12-v2 (CPU), bge-reranker-v2-m3 (GPU), ranked on logits, with the same structure (purpose, exact recipe, deviations, design choices, checks, measured numbers, interview questions, things not to say).*
