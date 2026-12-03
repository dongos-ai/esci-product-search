# Full-catalog dense and fusion campaign, 2026-10-30

Agent-written continuation. Status: full catalog embeddings/index, ANN calibration and the ten-configuration dev selection
are complete. Frozen v1 train/dev retrieval runs are written. The shared training-pool writer
is being made memory bounded. The measurements below are descriptive dev evidence; test
judgments remain sealed.

The other portfolio session held the GPU for `reward-hack-patching frontier-lr-run5`; the
orchestrator reported 98% utilization, about 11.6 GB allocated and an expected release at 21:41
local. This campaign used CPU instead of attempting to bypass that reservation.

The pinned encoder, revision, cleaned `tbc` text and fp32 normalization are unchanged. CPU serving
and ANN-query calibration retain two threads. Bulk embedding/index construction now accepts an
explicit `--offline-threads` override of at most eight; that override enters artifact identity.
The default and existing artifact recipes remain unchanged. No partial artifact is silently
reinterpreted as a different device, thread count or batch ordering.

Warm CPU scaling on the same first 2,048 catalog texts, batch 256:

| Threads | Seconds | Documents/second |
|---:|---:|---:|
| 2 | 29.6452643 | 69.0835467 |
| 4 | 20.0827768 | 101.9779297 |
| 8 | 12.1305484 | 168.8299599 |

One eight-thread full-catalog invocation encoded 58,880 documents in 480.8 seconds and committed
57,344 canonical rows before returning `PARTIAL`. It remains preserved separately. Its 122
documents/second overall throughput showed that the small first-text benchmark was optimistic.

Padding was then measured on 2,048 later catalog products, canonical offset 50,000, eight threads,
batch 256. Catalog-order batches took 15.5240278 seconds (131.9245254 documents/second); sorting
the texts by descending character length before batching took 9.6748550 seconds (211.6827591/s).
After restoring canonical vector order, maximum absolute fp32 embedding difference was
2.086162567138672e-7. Character-length buckets reduce padding; they do not change text, truncation
or product mapping. This ordering is an explicit cache-keyed option, `--length-buckets`.

The active recipe uses eight bulk threads, batch 256, shards 8,192 and length buckets at
`ESCI_DATA/artifacts/dense/bge-small-v1.5-tbc-cpu-o8-b256-s8192-length`. Earlier two/eight-thread
catalog-order partial directories and the queued GPU directory are retained. The first 16,384
rows of this recipe took 65.5 seconds including startup; this is progress, not a full-catalog
throughput claim. Repeat the same bounded build arguments until `DONE`.

Before computing dev fusion metrics, the orchestrator approved this fixed exploratory grid:
lexical weight 1, dense weight in `{0.25, 0.5, 1, 2, 4}`, RRF constant 60, crossed with content
deduplication off/on. These are ten explicit trials. Select highest clustered DCG@10 lower bound,
then clustered judged-Exact pool recall@200, then earlier grid order. No judged-ID preference is
allowed in candidate fusion. The selected weights, deduplication, template and ANN breadth must
also enter the serving manifest and the train candidate-pool recipe.

`esci hybrid calibrate` measures HNSW against exact fp32 vectors on 256 seeded dev-query strings,
at efSearch 500/750/1000/1500/2000. It selects the smallest tested breadth reaching mean
tie-credited recall@500 >= 0.95. Its warm two-thread timing excludes encoder, HTTP and queueing;
it cannot establish the whole-stage or deployed-host SLA. `esci hybrid tune` writes all trial
runs and plain/clustered dev tables, with 10,000 paired bootstrap replicates clustered by
normalized query. `esci hybrid fuse` applies the frozen selection to saved train/dev catalog
runs without reading judgments. Query ANN breadth is now part of retrieval-run identity.

The dev report must retain both DCG bounds, pool recall@100/200/500, judged@10 and paired
comparisons with tuned catalog BM25. Pool recall is biased by Amazon's judgment pool and is not
a lower bound on true catalog recall. Dev intervals following selection are descriptive. If
dense/fusion fails the original both-bounds decision rule, report that result and take the
declared fine-tuned bi-encoder branch; do not label a negative result an improvement.

The final dense index identity now includes the actual FAISS asset checksum as well as its
recipe. Multithread HNSW construction may change graph bytes across rebuilds, so recipe identity
alone cannot safely identify cached retrieval runs. Resume journals retain a separate recipe
identity; published run provenance binds the completed graph.

Verification after these additions: 34 targeted dense/bundle tests passed in 20.61 seconds;
Ruff passed. Tests include canonical vector order after bucketing, cache recipe separation,
actual FAISS exact calibration, all ten fusion trials, frozen train application without labels,
changed ANN-breadth rejection, source checksums and bundle snapshot compatibility.

At 20:48 local the active recipe had committed 172,032 of 1,215,854 vectors (14.15%). Its latest
bounded invocation added 81,920 committed rows in 481.6 seconds. This later-catalog rate was
slower than the short diagnostic; the orchestrator was told that a GPU handoff after the foreign
reservation could still save time. CPU work continues pending that scheduling decision.

Completed v1 measurements:

All 1,215,854 catalog vectors were embedded under one properly acquired CUDA lease in 439.1 seconds, including startup. CPU HNSW32 construction took 378.8 seconds with eight bulk threads. The final index is 2,198,444,042 bytes; its content-bound id is `8daaf8d0c7e163ef23930ebc151246d83f894af083b4dd12b226731f6a7ab1b5`. Earlier CPU partials remain separate and are not mixed into this index.

The 256-query seeded dev ANN calibration used the exact same stored fp32 vectors in IndexFlatIP. Search timings are warm two-thread ANN-only times on shared DONG, with no affinity guarantee; encoder, HTTP, queueing and cold startup are excluded.

| efSearch | Mean recall@500 | Search p95 ms |
|---:|---:|---:|
| 500 | 0.923554687 | 3.865375 |
| 750 | 0.953859375 | 5.194650 |
| 1000 | 0.967171875 | 6.773350 |
| 1500 | 0.978960938 | 10.495050 |
| 2000 | 0.985156250 | 13.863900 |

The prospectively declared smallest tested breadth with mean recall >=0.95 selects **750**, not the failing default 500. This is a sampled approximation gate, not relevance evidence or a whole-stage latency claim.

The following grid uses all 4,068 dev queries and `linear_corrected` gains. Both evaluation modes are shown. Content suppression in serving and cluster-aware evaluation are separate operations.

| Dense weight | Content dedup | Plain lower | Plain upper | Cluster lower | Cluster upper | Cluster E-pool@200 | Cluster E-pool@500 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.25 | off | 1.020705 | 4.040828 | 1.018813 | 4.022378 | 0.609348 | 0.707944 |
| 0.5 | off | 1.034058 | 4.039730 | 1.032623 | 4.019879 | 0.635639 | 0.723023 |
| 1 | off | 1.031280 | 4.049341 | 1.029350 | 4.024913 | 0.644802 | 0.728489 |
| 2 | off | 1.011875 | 4.072105 | 1.009824 | 4.039699 | 0.638640 | 0.724782 |
| 4 | off | 0.991722 | 4.091838 | 0.989864 | 4.054908 | 0.606141 | 0.711453 |
| 0.25 | on | 1.019854 | 4.041295 | 1.021395 | 4.040682 | 0.609935 | 0.708084 |
| 0.5 | on | 1.033227 | 4.039790 | 1.034956 | 4.039059 | 0.636310 | 0.723363 |
| 1 | on | 1.030035 | 4.049654 | 1.032549 | 4.049035 | 0.645675 | 0.729172 |
| 2 | on | 1.009422 | 4.072618 | 1.012606 | 4.071782 | 0.639303 | 0.725552 |
| 4 | on | 0.989506 | 4.092367 | 0.992953 | 4.091310 | 0.607375 | 0.712053 |

The fixed rule selects lexical/dense weights **(1,0.5)**, RRF constant **60**, content deduplication **on**, candidate depth **500** and fusion depth **200**, with the `tbc` dense template and efSearch **750**. No judged-id preference is used.

| Evaluation | System | DCG lower | DCG upper | E-pool@200 | E-pool@500 |
|---|---|---:|---:|---:|---:|
| plain | BM25 | 0.946993 | 4.028352 | 0.582875 | 0.670895 |
| plain | Dense alone | 0.903349 | 4.138549 | 0.573950 | 0.667618 |
| plain | Selected fusion | 1.033227 | 4.039790 | 0.632408 | 0.719041 |
| clustered | BM25 | 0.945003 | 4.012366 | 0.582769 | 0.670983 |
| clustered | Dense alone | 0.901262 | 4.095739 | 0.573884 | 0.667474 |
| clustered | Selected fusion | 1.034956 | 4.039059 | 0.636310 | 0.723363 |

Paired 95% intervals below use 10,000 bootstrap replicates, seed0, clustered by normalized query (4,068 clusters). Because the model was selected on these same dev queries, these intervals are descriptive and are not confirmatory significance claims.

| Evaluation | Selected minus BM25 | Difference | 95% interval |
|---|---|---:|---|
| plain | dcg@10_lower | +0.086234 | [+0.073185, +0.099197] |
| plain | dcg@10_upper | +0.011438 | [-0.002531, +0.026210] |
| clustered | dcg@10_lower | +0.089953 | [+0.076976, +0.102929] |
| clustered | dcg@10_upper | +0.026694 | [+0.012115, +0.041944] |

The agreed operational decision rule was fixed before tuning as **fusion versus BM25 at both point bounds**; it passes. Clustered intervals are positive at both bounds, while the plain upper-bound interval crosses zero. Dense alone has a worse lower bound than BM25, so it must not be described as a standalone win. The literal original dense-alone condition and the original full add-on/F2 scope are retained: the orchestrator has directed completion of the train-A fine-tuned bi-encoder negative ablation, with a fresh train-B LTR and separate v2 namespaces. V1 remains frozen.

B-dense dev was written in115.2 seconds CPU; B-dense train has16,820 queries and8,410,000 rows, written in463.0 seconds. Memory-bounded frozen RRF application to train/dev took27.1 seconds, with peak working set2,656MB and private commit3,013MB. A first unchanged student-pool build exceeded its enforced5GiB cap before any pool directory was created. The compatible query-sharded writer then completed the real frozen hybrid pool in36.3602171 seconds, peaking at1.423GiB working set and1.676GiB commit under the same5GiB native limit.

The published full-train v1 pool has3,528,804 pairs across16,820 queries: all judged train pairs union frozen hybrid top200. Its3,191,511 unjudged pairs carry explicitly assumed gain0 and weight0.1, while human grades retain weight1. Pool identity is `9e2ed0791bb9400a2e36c81dad62f4cec4433913931e1f0e7c15a245b2f47f14`; pairs SHA256 is `637fa0a3652a76136c223f2f7a0c64b29857becb86125b33a198eb2ff63dd4c2`. Preparation source, query-shard hashes, progress and full stdout are retained. Both downstream agents received this exact artifact; no duplicate heavy pool build was run.

Frozen test candidate retrieval completed without opening test labels or computing test metrics. BM25 took24.9039585 seconds, dense took255.2109862 seconds, and saved-rank fusion took12.1508435 seconds. Settings remain the dev-selected weights(1,0.5), RRF60, deduplication on and efSearch750. BM25 has41 empty/OOV queries; dense and hybrid cover all8,956 query IDs. These are candidate counts, not test quality evidence.

| Test candidate run | Rows | Nonempty queries | SHA256 |
|---|---:|---:|---|
| B-bm25 | 4,355,358 | 8,915 | `9ff7275b01e9eab998e09f30f4095d8286e0dc2cc4a6b09d7497358fff11bd84` |
| B-dense | 4,478,000 | 8,956 | `3829f206c9441df0a4f55c099d25f6051b149ce6e7c18bcd3290ec3679c19134` |
| B-hybrid-rrf | 4,477,154 | 8,956 | `a305ab1e7e89dfb54ee0206855b8273f69d4af72ece7dd5c6e8a6a67052d4091` |

All three test jobs ran on CPU2 with a5GiB Windows process commit cap. The dense job peaked at3.742GiB working set and4.994GiB commit, close to that cap. The fusion job peaked at1.238GiB working set and1.370GiB commit. These bulk-run measurements establish neither an isolated-cloud latency SLA nor a final deployed funnel result.

The query encoder is now independently packaged at `ESCI_DATA/models/query-encoder/bge-small-v1.5-local-fp32`. It contains the exact consumed local model/tokenizer files and a checksummed manifest. Its source identity `20a7b633b071f69d406d1682b1800cdb80e8809f81a0df36005789a802d5021f` matches the snapshot retained with the index. The eager CPU wrapper uses only that local path, with no HF-cache/network fallback or remote module code. Three actual tiny-model offline/tampering/custom-module tests pass; the real pinned-model package smoke also passes. This is the unchanged fp32 query recipe, not an unmeasured int8 claim.

The additive learned-encoder index contract preserves every existing base key and graph identity. A learned graph requires an explicit `expected_encoder` contract containing actual model/tokenizer file digests and cannot fall back to the base query model. Current ST6 saved module paths and its CLS configuration are whitelisted alongside the legacy pinned layout. A completed tiny training checkpoint has been exported, reloaded locally, embedded and indexed with real FAISS; mismatched/default query encoders are refused. Combined dense, bundle, local-query and retriever checks passed57 tests in16.29 seconds, with Ruff clean.
