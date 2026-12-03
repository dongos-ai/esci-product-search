# 2026-10-30: CPU LambdaMART, matched negation ablation (agent-run)

Implemented `ltr.py`, `commands/ltr.py`, `tests/test_ltr.py`, and `docs/study/ltr.md`.
No GPU was used and no sealed labels were opened. Fitting uses only role=train human judgments:
16,820 queries / 337,293 pairs. All reported metrics below use the existing corrected,
tie-aware evaluator on **dev**, 4,068 queries / 82,360 judged pairs, gains E=1, S=0.1, C=0.01, I=0.

Fixed fit: LightGBM 4.7.0 LambdaMART; 160 trees; 31 leaves; learning rate .05; L2=1;
minimum leaf 20; row/feature subsampling .9; truncation 50; two CPU threads; seeds 1,2,3.
No early stopping, no dev fitting, one fixed fit configuration per feature set. There are three
current feature sets and three superseded pre-fix feature sets whose dev results were also
observed: six feature configurations observed during this continuation, with seeds as procedure
replicates. The correction normalizes the controlled color/size/unit vocabularies with the same
tokenizer/stemmer as query/document text; regression tests cover orange, large and ounces.
All nine current models and A dev runs were refit after that correction.

## Protocol A results

| Feature set | Seed | Full-list nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---:|---:|---:|---:|---:|
| Lexical + negation (33 features) | 1 | .8421316824 | .7332576499 | .2464961366 | .6037264717 |
| Lexical + negation | 2 | .8423848802 | .7331470724 | .2465466370 | .6029604752 |
| Lexical + negation | 3 | .8417059165 | .7330216792 | .2478128877 | .6022304669 |
| Lexical + two zero-shot cosines (35 features) | 1 | .8534299793 | .7516282186 | .2236066948 | .6192335744 |
| Lexical + two zero-shot cosines | 2 | .8543809230 | .7528498268 | .2242882896 | .6187827761 |
| Lexical + two zero-shot cosines | 3 | .8537816299 | .7521662195 | .2226781617 | .6184648183 |
| Lexical without negation (30 features) | 1 | .8373904380 | .7242932013 | .2535313907 | .5914115466 |
| Lexical without negation | 2 | .8370882122 | .7249444088 | .2549689617 | .5919995268 |
| Lexical without negation | 3 | .8372962840 | .7249484308 | .2552751309 | .5904595640 |

All nine A dev run files were written through `runs.write_run`, with exact judged-pair coverage.
Systems: `L5-lambdamart-s{1,2,3}`, `L5-lambdamart-cosine-s{1,2,3}` and
`L5-lambdamart-noneg-s{1,2,3}`. The median-dev seed of the lexical group is **1**;
the cosine group's median is **3**, and the no-negation group's median is **3**.
The default library path and final serving model use corrected lexical-s1.
Current feature signature: `a627f356e9f0811e688b835d1740424737a56e265e0f84ba3fa5d05cacff2e9b`.

The cosine variant consumes the existing registered zero-shot raw-title L2 runs. Its inputs
are not identical to a catalog-template dense encoder. The lexical model is the serving
variant; no cosine-serving quality claim is made.

## Targeted negation feature ablation

The slice is the **320 dev queries** for which the shared parser returns a negated term.
The ablation drops `query_has_negation`, `neg_term_in_title`, and `neg_term_in_all`, with all
other fitting settings matched by seed. These are descriptive dev comparisons, not a sealed,
pre-registered confirmatory test. No error-taxonomy annotation is implied.

| Seed | nDCG with negation features | nDCG without | Paired difference | 95% paired cluster-bootstrap CI |
|---|---:|---:|---:|---:|
| 1 | .8224066232 | .7687364912 | +.0536701320 | [.0427957889, .0646761797] |
| 2 | .8257180171 | .7685808784 | +.0571371387 | [.0461424313, .0682446122] |
| 3 | .8229267081 | .7675314952 | +.0553952129 | [.0447181100, .0662424408] |

Bootstrap: `stats.cluster_paired_bootstrap`, B=10,000, seed=0, cluster=query_norm; unadjusted
two-sided bootstrap p=.00019998000199980003 for each seed (the attainable bootstrap floor).
The full-dev paired nDCG effects are +.0047412444, +.0052966680, +.0044096325.
Intervals do not account for researcher selection of this feature set/slice.

## Reproduction and validation

```bash
uv run esci ltr train
uv run esci ltr score --split dev
uv run esci ltr train --cosines
uv run esci ltr score --split dev --cosines
uv run esci ltr train --no-negation
uv run esci ltr score --split dev --no-negation
uv run pytest tests/test_ltr.py tests/test_reporting.py tests/test_leakage.py -q
```

Validation: **341 passed, 1 skipped** across those three test files before the final feature
correction (24.46 s). After bounded-B and controlled-vocabulary regressions were added,
**12 LTR tests passed** (2.06 s). The earlier skip was the existing pre-registration test because
`prereg/prereg.yaml` had not been written; no committed pre-registration is claimed. The
orchestrator reran the complete suite after the correction: **1,634 passed**. Ruff check passed on the two new
source modules and the LTR test. New tests cover source/label isolation, candidate subset and
id invariance, strict pair/cosine coverage, empty/OOV input, corrected label gains, actual
learning, persisted parity, tamper rejection, train-only fitting and in-sample export refusal.

Models and features remain outside git under `ESCI_DATA/models/L5` and `artifacts/ltr/features`.
Model sidecars carry data/feature hashes, model checksums, feature schema, code/text signature,
training counts and settings. A model loaded with missing features or a changed implementation
is refused. No train run files are exported: learned training scores require cross-fitting.

## B-bm25 top-200 -> lexical LTR -> top-50

The bounded funnel takes B-bm25 rank<=200, predicts with the corrected median-dev lexical seed
1, and retains at most 50 items per query. The input holds **796,256 pairs over 4,053 nonempty
query pools**. Fifteen of the 4,068 dev queries have no B-bm25 items and remain part of the
evaluator's query population. The orchestrator's central evaluation records the completed final
`B-ltr-lexical-s1` run, source/model hashes, stage survival, recall and DCG bounds.

The run sidecar records the exact B-bm25 input hash, model hash, feature signature and K values.
No unjudged retrieval item is used as a training negative. The seeded ranker was trained only
on the 337,293 judged train pairs. Catalog quality requires the central Protocol B evaluator's
recall, judged-coverage and DCG-bound tables; the A nDCG numbers above cannot describe it.

The checked-in CLI reproduces the bounded operation and supports budgeted resume:

```bash
uv run esci ltr score --protocol B --input-system B-bm25 --seeds 1 --input-k 200 --output-k 50 --max-minutes 7
```

The bounded-B tests enforce output K, query coverage, no label reads, cache reuse and corrupt
shard refusal; a zero time budget returns PARTIAL before data access. No Protocol A nDCG gain
proves an unbiased catalog ranking improvement: unjudged products require bounds and the
narrower ranking stage can lose relevant retrieval items.

## Superseded evidence

Before the controlled-vocabulary correction, nine A fits and a seed-1 bounded B run were
completed, and a seed-2 B job was interrupted. Those models, A/B runs and feature caches are
preserved outside the active run glob under
`ESCI_DATA/prior-snapshots/ltr-before-vocab-20261030`, with a STATUS file marking them
superseded. Their B files were removed from active B/dev so central reports cannot mix feature
versions. Only corrected models/runs appear in the current A tables above.
