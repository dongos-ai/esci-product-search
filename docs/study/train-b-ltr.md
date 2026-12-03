# Ranker paired with the learned retriever

The learned encoder trains on role=train normalized-query fold0 (train-A). This separate
ranker trains on fold1 (train-B), using the same `esci-fold-v1` assignment. It preserves every
fold1 human judgment and every fold1 query, including a query with no retrieved products.
For each query, its pool is the union of those human pairs and the learned fixed-fusion
top200. Unjudged retrieved pairs receive an explicitly **assumed** gain0/weight0.1 target;
human E/S/C/I grades retain corrected gains1/.1/.01/0 and weight1. Assumptions never become
human-I labels.

The pool format is `esci-train-b-ltr-pool-v1`, split `train-B`, with whole-query Parquet
shards. A complete flag means complete fold1 coverage. This is not a complete full-train
student pool, and the frozen student pool reader rejects its format. Do not substitute it
for `B-hybrid-rrf-k200` when training the fixed-v1 student.

The producer checks the learned input run's captured bytes and sidecar, exact all-train query
population (including explicit empty-query accounting), consecutive ranks, fixed fusion
settings and complete checkpoint/index/calibration context. The prepared data, cleaned
catalog and duplicate map must match the encoder's prospective registered data sources.
Canonical query normalization is checked before fold selection. This prevents a changed
query_norm field from moving an encoder training query into the ranker's fold.

The pool contract records every source hash, fold salt, exact fold1 IDs/text digest, human
and assumed target policy, learned checkpoint/index context and feature signature. Shards
are parsed from the exact bytes checked by their hash. Validation reconstructs each expected
query union from source inputs, so consistently rehashing a pool after deleting a human
pair/query, changing a grade or inserting a fold0 pair still fails. Source and shard paths
are restricted to their intended roots.

## Produce, prepare and fit

Use a verified selected learned fusion run, whose name comes from
`retriever_evaluation.system_names(context)`. The following are future commands with paths
and selected checkpoint names to fill in; this implementation task ran only small synthetic
fixtures. Real jobs wait for the learned candidates and an approved CPU/RAM window.

```powershell
.venv\Scripts\python.exe -m esci_search.cli train-b-ltr pool --input-system <B-trained-hybrid-arm-sN-checkpoint16> --out <artifacts>/train-b-selected-pool --query-shard-size 50 --max-minutes 7 --memory-gib 3
.venv\Scripts\python.exe -m esci_search.cli train-b-ltr prepare --pool <artifacts>/train-b-selected-pool --shard-rows 8192 --max-minutes 7 --memory-gib 3
.venv\Scripts\python.exe -m esci_search.cli train-b-ltr train --cache <printed-feature-cache> --seeds 1,2,3 --max-minutes 7 --memory-gib 3
```

Repeat an identical PARTIAL command to resume checked shards or complete seeds. The CLI
enforces two numeric threads and a Windows 3 GiB process private-commit cap by default.
Compact native candidate key/rank/score columns are read once; no all-pool Python document
list is built. Features are constructed in bounded row shards with only candidate products
hydrated from native cleaned catalog columns. Numeric Parquet shards feed float32 memmaps
and the existing checked LightGBM binary Dataset implementation. LightGBM can copy memory;
the real large-pool working-set/commit peak remains to be measured. The cap is not a measured
peak or a serving benchmark. Memory counters are recorded in completed pool/feature/model
metadata.

All33 features use the frozen lexical/title/attribute/negation math. Grades, confidence
weights, candidate ranks/scores, IDs, dataset origin and teacher values never enter the
feature matrix. Confidence weights enter the training objective aligned to exact keys.
Query-group boundaries are reconstructed from the ordered verified pool and compared
exactly before training; matching the group count and total rows alone is insufficient.
Complete caches also recheck every feature shard's keys, target class and weight against
the source pool. Numeric feature values remain protected by their recorded checksums.

The fixed fit requests160 LambdaRank boosting rounds, gains `[0,.01,.1,1]`, truncation50,
31 leaves, learning rate.05, two threads and seeds1/2/3. There is no dev early stopping or
new iteration grid. Actual built iteration count is recorded alongside the requested160.
One shared seed0 histogram-binning cache supports varying tree/feature/bagging seeds, matching
the existing fused LTR convention. A budget is checked between complete fits and shards;
it does not interrupt a tree fit midway. All stages use single-writer locks.

Models live in `ESCI_DATA/models/L5-train-b/<pool-identity20>/lexical-sN.txt`. Their manifests
include the full pool/feature/source contracts and these top-level serving fields:

| Field | Meaning |
|---|---|
| `paired_dense_index_id` | Exact learned graph identity |
| `paired_fusion_params` | Exactly weights,rrf_k,deduplicate,ef_search,template,dense_index_id |
| `paired_clusters_sha256` | Exact catalog duplicate-map bytes used by fusion |
| `encoder_context` | Registered arm/seed, training/checkpoint, index and calibration context |
| `catalog_sha256` | Cleaned feature catalog snapshot |
| `training_fold` / `encoder_training_fold` | 1 / 0 |

The fusion `template` is the dense document template `tbc`; lexical retrieval's `tbcb`
template is recorded separately. Model loading captures the booster text bytes and validates
both metadata seed and training-contract seed against the requested seed. Copying a seed2
model/manifest into a seed1 filename is rejected. The ordinary frozen `ltr.Ranker.predict`
interface remains usable, and the serving bundle loader enforces declared asset pairing.

## Export and choose the median seed

```powershell
.venv\Scripts\python.exe -m esci_search.cli train-b-ltr score --model-dir <printed-model-directory> --protocol A --split dev --seeds 1,2,3 --max-minutes 7
.venv\Scripts\python.exe -m esci_search.cli train-b-ltr score --model-dir <printed-model-directory> --protocol B --split dev --input-system <same-learned-system-name> --seeds 1,2,3 --output-k 50 --max-minutes 7
```

Use `--split test` only for label-free score production after the candidates/models are
frozen. The scorer never calls a label API. It decodes candidate columns only, builds features
in whole-query blocks, verifies model/input/cache hashes and checks exact A coverage or B
cutoff coverage before central run publication. The unchanged A/dev writer's coverage
validator physically decodes the shared train/dev table; the metadata discloses this.
Those labels are not used for predictions. Test candidates use a separate label-free file.

Protocol A retains every judged candidate. Protocol B reranks the actual learned-fusion
top200 and retains50 by default, including explicit empty-query scope. A mismatched learned
index, fusion parameter, duplicate-map provenance, checkpoint context or catalog snapshot
is refused. Runs have separate names:
`L5-train-b-ltr-<pool-identity20>-sN` and `B-train-b-ltr-<pool-identity20>-sN`. V1 runs/models
remain unchanged. Score shards are resumable and parsed from captured checksummed bytes.

After all three A/dev runs are evaluated, choose the median **unrounded full-list nDCG**
seed. If several seeds equal the median value exactly, choose the lower seed. The helper
`median_dev_seed({1: value1, 2: value2, 3: value3})` applies this fixed rule without reading
judgments. This is separate from the learned encoder's prospectively registered dense-only
arm/seed selection. No dev metric was observed or selected in this implementation task.

The final pipeline uses the fixed-v1 student with a learned encoder and freshly fitted
train-B LambdaMART. A difference between final bundles is therefore a pipeline contrast,
not a pure encoder attribution. Measure candidate-distribution shift and preserve the v1
pipeline as its own comparator. Test judgments still require the committed prospective
family procedure; generating score files does not authorize a family read.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest tests/test_train_b_ltr.py -q
.venv\Scripts\python.exe -m ruff check src/esci_search/train_b_ltr.py src/esci_search/commands/train_b_ltr.py tests/test_train_b_ltr.py
```

Fixtures exercise tiny real three-seed LightGBM fits and A/B dev/test prediction exports,
all four human grades and Float32 weights, empty retrieval, source/fold/query provenance,
consistently rehashed pool/cache corruption, exact query groups/targets/weights, requested
seed swaps, inference pairing/catalog mismatch, metadata/ID perturbation invariance,
expired budgets, partial reuse and CLI discovery. They load no real project models, catalog,
queries, train labels or sealed test labels, and execute no CUDA.
