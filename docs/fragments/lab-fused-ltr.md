# Fused-candidate L5 LambdaMART

The separate `augmented_ltr.py` implementation preserves the nine existing judged-only LTR
artifacts and their feature signature. It consumes the student-format immutable train pool:
all human-judged train pairs union the frozen hybrid retrieval top200. Human grades retain
E/S/C/I gains 1/.1/.01/0 and weight1. Retrieved unjudged pairs receive an explicitly **assumed**
gain0, weight.1 target. This assumption is not a human judgment or evidence of irrelevance.

`load_projected_pool` intentionally duplicates only `student.load_pool`'s format, train split,
Parquet SHA, canonical contract identity and row-count checks. A regression compares its
output/metadata to the actual student reader on a small pool. Column projection omits both
`doc` and `teacher_doc`, avoiding all-pool copies of long product text. Additional guards
require exact complete current train query IDs/text/normalization, every human judgment with
its unchanged grade/weight, and correct assumed-zero weights. The frozen retrieval source,
prepared train file, catalog, pool metadata/bytes, feature implementation and new source are
all hashed into the feature-cache contract.

Only frozen lexical/query/title/attribute/negation features enter the model. Keys are used
for joins/order; grades, weights, origins, retrieval scores/ranks, teacher predictions and
dataset source metadata are excluded. Perturbation tests alter those extra input columns and
remap query IDs while preserving identical feature values. No learned teacher feature is
used, so no in-sample teacher prediction is substituted for an out-of-fold feature.

`esci fused-ltr` has three CPU-only actions:

```powershell
.venv\Scripts\python.exe -m esci_search.cli fused-ltr prepare --pool <immutable-pool-directory> --max-minutes 7
.venv\Scripts\python.exe -m esci_search.cli fused-ltr train --cache <completed-feature-cache> --seeds 1,2,3 --iterations 160 --max-minutes 7
.venv\Scripts\python.exe -m esci_search.cli fused-ltr score --split dev --protocol A --seeds 1,2,3
.venv\Scripts\python.exe -m esci_search.cli fused-ltr score --split dev --protocol B --input-system B-hybrid-rrf --input-k 200 --output-k 50 --seeds 1,2,3 --max-minutes 7
```

Repeat a PARTIAL preparation/scoring command with identical inputs to resume. All CLI actions
enforce a Windows **3 GiB process commit limit** and two numeric threads. This is a commit
limit, not a measurement of resident RAM; process working-set/commit peaks are separately
recorded. Feature construction uses numeric Parquet shards and a bounded per-shard Python
token dictionary. The projected pool and columnar catalog remain native columnar tables;
there is no all-pool Python record list. The fit constructs float32 numpy memmaps, then a
checked LightGBM binary Dataset, recording memory after construction and after fits.
LightGBM can copy data, so measured peaks and successful completion remain necessary evidence.
Run one preparation/training writer per cache directory: the memmaps and binary Dataset are
single-writer artifacts. The CLI fits seeds serially; parallel seed processes are unsupported.

The fixed-budget fit is LambdaRank with corrected `label_gain=[0,.01,.1,1]`, truncation50,
160 boosting iterations, 31 leaves, learning rate.05 and two threads. It passes confidence
weights aligned to the same exact cached key order as features/labels/groups. One shared
seed0 histogram-binning cache supports model tree/feature/bagging seeds1/2/3; this limitation
is explicit in model metadata. Budget checks occur between complete fits and feature/query
shards; one indivisible fit can extend past the requested deadline. There is no dev early
stopping or partial-tree model export.

Models live under `ESCI_DATA/models/L5-fused/lexical-sN.txt`, with hashed JSON metadata, and
load through the existing `ltr.load_model`/`ltr.Ranker` serving interface. Protocol-A names are
`L5-fused-lambdamart-sN`. Protocol-B names are `B-fused-ltr-sN`, reranking actual hybrid top200
and retaining top50. Input bytes/ranks/query coverage and cached output shards are checked.
Both protocols construct features in bounded query shards; Protocol A retains every judged
candidate and never invokes the old whole-population LTR feature-cache builder.
No in-sample train score run is exported. Dev/test scoring reads candidate inputs without
test labels; final test metrics still require the prospective ledgered family procedure.

Synthetic verification includes actual three-seed LightGBM fits, serving-model loading,
complete A coverage, B cutoff/rerank behavior across shards, label-read refusal during score,
expired budgets, changed/corrupt source caches, Float32 class/weight representation and
malformed retrieval ranks. The earlier 200-case audit concerns the corrected judged-only
baseline, not this new fused-pool model.

## Full-train real-data fit

The frozen zero-shot-v1 hybrid gate passed on dev before this fit. Its full-train pool contains
**3,528,804 pairs / 16,820 queries**, comprising 337,293 human judgments and 3,191,511 explicitly
assumed unjudged zeros. The pool identity is
`9e2ed0791bb9400a2e36c81dad62f4cec4433913931e1f0e7c15a245b2f47f14`.
The model source froze at
`44a3c133022e0edbe53ae337049f046a210ec19ad3d7927f13164b2dcd4e3094`.

All 33 features were built in 431 bounded shards through three resumable processes, each with
an enforced 3 GiB process commit cap and two threads. The maximum recorded preparation peak
working set was **1,727,504,384 bytes**, peak commit **2,177,433,600 bytes**. Original per-process
manifest snapshots are retained under the feature cache's `execution-snapshots/` directory.
All three complete 160-iteration fits succeeded; their shared process peak working set was
**789,495,808 bytes**, peak commit **556,077,056 bytes**. File-backed memmap resident pages and
private commit are different quantities. CPU affinity was unrestricted for these operations;
they are not the isolated HTTP load-test measurements.

| Seed | Boosting fit seconds | Dev full-list nDCG | Dev nDCG@10 |
|---:|---:|---:|---:|
| 1 | 51.0108 | 0.826942199125309 | 0.7025853416746403 |
| 2 | 50.6884 | 0.8265159838242101 | 0.7013635472018325 |
| 3 | 50.0709 | 0.8262620226648371 | 0.7007733477082558 |

Fit seconds exclude feature generation and the initial memmap/binary Dataset construction.
The frozen median-unrounded-dev rule selects **seed 2**, with exact ties assigned to the lower
seed. Exact metrics and model/run hashes are in
[`results/augmented_ltr_dev.json`](../../results/augmented_ltr_dev.json). This changed training
procedure lowers judged-list dev nDCG from the judged-only lexical median's 0.842132 to
0.826516. It does not establish a catalog ranking gain; Protocol B outcomes require their
separate incomplete-judgment bounds and retrieval-survival evaluation. No test labels were
opened for these fits, scores or dev selection.

The catalog comparison uses the same content-cluster credit, corrected gains and 4,068 dev
queries for every system. The selected RRF has DCG@10 lower/upper bounds
**1.034956 / 4.039059**; fused seeds 1/2/3 yield **1.024608 / 4.113178**,
**1.027063 / 4.113003**, and **1.024604 / 4.112997**. The median seed therefore lowers the
observed lower bound by 0.007893 and raises the upper bound by 0.073944. These dev point
estimates do not support a both-bounds improvement over RRF. The larger interval reflects
incomplete judgments; its upper endpoint is not a measured relevance score. The reranker
returns 50 candidates from the actual retrieved 200, while RRF returns 500, so recall metrics
above depth 50 on the reranker are explicitly retained-50 recall. The JSON preserves both
plain-product and content-cluster tables, labeled separately, with the duplicate-map SHA.

Scoring was a single-writer campaign with frozen models, candidate inputs and catalog. The
frozen scorer verifies resumed shard hashes before a later separate final read and records
source/model hashes after loading; it does not provide an atomic immutable snapshot against
concurrent file replacement. No such replacement was observed or authorized in this campaign.
Current artifacts and inputs are checked again at the prospective freeze, and the ledgered
evaluation independently verifies the exact run bytes before opening judgments. This ownership
assumption is a reproducibility limit of this scorer, not a claim of general concurrent-writer
safety. The separate newer legacy scorer uses exact captured shard bytes and a loaded-model
metadata/hash agreement check.

All three seeds have complete A/dev, B/dev, A/test and B/test score files. Each A/test run
contains 181,701 candidate pairs across 8,956 queries; each B/test run contains 447,800 rows
across those 8,956 queries. Test score production did not decode judgments. The post-score
current-byte audit in `results/augmented_ltr_freeze_audit.json` checked all 12 run hashes and
their input/model/source/catalog contracts, all 431 numeric feature shards, and the immutable
pool bytes/metadata. It is a freeze audit under the ownership assumption above, not an
additional test evaluation or a claim about test ranking quality.
