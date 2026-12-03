# LambdaMART: what this implementation does

Agent-written (2026-10-30). Source: `src/esci_search/ltr.py`. This is an implemented, CPU-trained
Protocol A baseline and a Protocol B pool reranker. It does not claim to be the entire original
full-catalog, cross-fitted, teacher-distilled ranking experiment.

## Objective and gain mapping

LightGBM's LambdaMART learns boosted regression trees from pairwise ranking preferences within
query groups. A swap receives more weight when it changes discounted cumulative gain more.
Labels are integers `I=0, C=1, S=2, E=3`; their gains are explicitly `[0, 0.01, 0.1, 1]`.
Leaving LightGBM's default exponential gains would optimize a different relevance scale.
`lambdarank_truncation_level=50` covers the typical judged list and avoids training only for
the first ten positions when full-list nDCG is the principal metric.

The configuration is fixed before this continuation's dev evaluation: 160 trees, learning rate
0.05, 31 leaves, L2 regularization 1, minimum leaf 20, feature and row subsampling 0.9. Three seeds
give variation in that subsampling. Training uses two CPU threads. This is one fixed
configuration per feature set, not a dev hyperparameter search or an early-stopped fit.

The relevant primary documentation is [LightGBM parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html#label_gain)
and [LGBMRanker](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRanker.html).

## Features and inference contract

The lexical model uses 33 pointwise features. It reads only the query and the cleaned product
title, brand, color and bullets. Features include token overlaps/coverage, title Jaccard and
phrase matching, text lengths, missing fields, brand matching, color/number/size agreement and
conflict, query number/unit/negation flags, and negated-term violations in title/all four fields.
Tokenization and negation semantics come from the shared `text.py` module. Controlled color,
size and unit vocabularies pass through that same tokenizer before matching (orange/orang,
large/larg and ounces/ounc cannot silently miss because the two sides used different forms).

This compact model does not include the existing catalog-IDF BM25F features. It is a lexical
feature baseline, not a claim that a tuned BM25F/LTR funnel was reproduced. The optional cosine
variant adds the two existing registered zero-shot L2 scores (BGE-small and MiniLM-L12).
Those L2 scores use raw titles. They must not be substituted with catalog-template dense
scores at serving time: the inputs and therefore the feature meanings differ. The default
served model is lexical-only so this mismatch is impossible.

No feature uses ids, label statistics, the `source` sampling tag, role, list size, row order,
or a normalization over candidate scores. The feature names pass the existing default-deny
leakage allowlist. Synthetic tests change labels/source, relabel ids, reverse inputs, and
remove candidates while requiring unchanged scores/features for retained pairs. These are
feature isolation tests, not a substitute for the whole project's broader leakage audit.

Color and size vocabularies are small rules. Number agreement checks text values, not physical
unit equivalence or pack-count semantics. A common number anywhere in the fields may be an
accidental match; an apparent conflict may describe another attribute. These are imperfect
features for a tree to combine, not authoritative product constraints. No post-score hard
filter is applied.

## Train/dev separation

`train()` reads only `runs.labels('train')` and the role=train candidate pairs. Dev labels are
used later by the central evaluator, never passed to fitting or early stopping. Training is
grouped by query id after sorting the keys; the ids locate groups and are excluded from X.

The optional L2 features are zero-shot and did not fit the ESCI labels. A learned L4 or teacher
training score is deliberately excluded: feeding an in-sample prediction into another trained
model would leak that query's labels. `score(split='train')` refuses to export in-sample L5 run
files. A downstream learner that needs L5 train scores must first add genuine query-level
cross-fitting; changing that refusal is not cross-fitting.

## Protocol B and unjudged products

The same lexical model can score a full-catalog retrieval pool. `score(protocol='B',
input_system=...)` reads the pool's candidate ids, hydrates query/catalog text, predicts scores,
and writes a Protocol B run through the central run validator. It never reads sealed labels.
It can rerank unjudged products because prediction needs no label.

Training remains on Protocol A judgments; no unjudged retrieval product is relabeled I. This
leaves a distribution shift between judged lists and retrieved pools. A future pool-trained
model needs explicit low-weight pseudo-negatives, or judged-only learning with its selection
bias documented. The current B scores must be assessed with pool recall, judged coverage and
DCG bounds, not described as an unbiased catalog nDCG result.

The bounded launch experiment uses the first 200 B-bm25 retrieval items, scores that pool, and
retains the first 50 per query. Its run sidecar records both K values and the exact input hash.
`ltr score --protocol B` uses a bounded command handler with configurable `--input-k` and
`--output-k` (defaults 200 and 50), a `--max-minutes` budget and resumable hundred-query shards.
The cache is identified by input run, query/catalog files, model, feature code and command code
hashes; changed inputs produce a different cache, and corrupt completed shards are refused.
Only complete runs are exported. The lower-level library `ltr.score(protocol='B',...)` reranks
the entire supplied pool; callers needing the bounded funnel should use the command handler.

## Persistence and reproducibility

Models are under `ESCI_DATA/models/L5/lexical-s{seed}.txt` (cosine and noneg variants use distinct
names). Each JSON sidecar records its model checksum, feature schema, code/text signature,
train row/query counts, data/feature hash and fixed fitting settings. Loading verifies the
model bytes and feature schema and refuses changed feature code. Missing inference features,
non-finite values, duplicate candidate pairs, missing catalog products and incomplete cosine
coverage fail explicitly. An empty candidate frame returns an empty, typed result.

Feature caches are outside the repository under `artifacts/ltr/features`. They carry hashes of
the candidate file, cleaned catalog file, feature/text implementation and optional cosine run
bytes. Model inference is the same `build_features` plus `load_model().predict` path used by
the offline scorer.

## Commands

```bash
uv run esci ltr train
uv run esci ltr score --split dev
uv run esci ltr train --cosines
uv run esci ltr score --split dev --cosines
uv run esci ltr train --no-negation
uv run esci ltr score --split dev --no-negation
uv run esci ltr score --protocol B --input-system B-bm25 --seeds 1 --input-k 200 --output-k 50 --max-minutes 7
```

The default seeds are 1, 2, 3. Test prediction is permitted with `--split test` because it reads
only unlabelled candidate text. Test evaluation still requires the project's sealed access
workflow. The negation ablation drops the three query-negation/violation features; it does not
drop ordinary lexical tokens such as the content word that happened to be negated.

## Explain it back

1. Why do integer labels 0,1,2,3 require an explicit `label_gain` table?
2. What does LambdaMART change when two products swap at positions 1 and 2 versus 40 and 41?
3. Why is query id a valid group key but an invalid model feature?
4. Why is an in-sample teacher score unsafe even if the training labels are not literal columns?
5. How could candidate-list normalization improve dev and fail the candidate-subset test?
6. Why does an A nDCG gain not prove an improvement in full-catalog retrieval?
7. What can the number-conflict rule get wrong, and how would you measure that on dev?
8. Why does a three-seed mean alone not establish a procedure-level improvement?
