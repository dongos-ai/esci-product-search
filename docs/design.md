# Product search: design and limits

## Product and labels

The shopper should see relevant, constraint-compatible products on the first screen. Purchases per search session would be the production outcome. ESCI supplies human relevance grades, so Exact-P@4 and Irrelevant@4 serve as offline relevance endpoints. The dataset emphasizes hard queries and leaves ordinary traffic performance unmeasured.

Amazon's official train/test split is preserved; normalized-query hashes carve dev from official train. Train has 16,820 queries, dev 4,068, test 8,956. Cleaned title, brand, color and bullets supply model inputs. Test labels remain behind ledgered access. Source, labels, split membership, IDs and catalog order never become features.

## Training

LambdaMART fits train human judgments with gains `[0,.01,.1,1]`, truncation 50, two CPU threads and seeds 1/2/3. Pointwise features cover overlaps, lengths, missing fields, brand/color/size/number compatibility and parsed negation. The no-negation variant is a matched ablation. A separate candidate-only model uses frozen zero-shot raw-title cosine scores; those cannot be substituted for the catalog encoder's different template.

The original LambdaMART fits Amazon's judged candidate distribution. A separate three-seed model now fits the frozen union of all human training pairs and retrieved top200, explicitly treating unjudged pairs as assumed-I with weight0.1. These are assumptions, not human labels. Its median-dev checkpoint scores .8265 judged-list nDCG versus .8421 for the judged-only lexical model. On matched clustered catalog units it improves the upper DCG bound while decreasing the lower bound relative to RRF. The recipe does not establish a ranking-stage win.

Teacher code cross-fits normalized-query folds before producing student targets. Student training verifies fold provenance, exact key coverage, source code, pool and checkpoint hashes. The full teacher, both fold teachers, their judged-pair scores and **3,528,804** augmented FP32 targets are complete. Target validation found zero overlap between the teacher training and scoring queries. The original augmented-candidate MarginMSE experiment uses that pool, a matched label twin and a judged-only distilled control. The earlier judged-only KL+BCE recipe remains distinct. Missing teacher artifacts cause refusal.

As of November 17, 2026, all 24 student fits and their canonical CUDA FP32 dev/test score pairs passed verification. The fixed primary selection chose distilled seed 3 and kept the label fallback inactive after the teacher-retention gate failed. Seven verified dev ablations include three-seed mean full-list nDCG differences of **+.017790** for distillation, **−.000469** for judged-only training, **+.006234** for binary BCE, **+.003299** for gain MSE and **−.001111** for four-class cross-entropy. Each report defines its matched reference. TBCB averaged +.002485 and TBCD +.001051 dev nDCG across the matched seeds, with positive effects for all three seeds in each field comparison. [Student receipt](../results/completion/final-receipts/student_evaluation.json)

## Funnel and serving

The measured CPU baseline retrieves 500 products lexically from 1,215,854 catalog rows, hydrates the first 200 and scores their features with lexical LambdaMART. The served seed is the median-dev lexical seed. The optional int8 cross-encoder reranks only the first 20; its logits never numerically mix with the remaining LTR scores. At most ten products return.

The base hybrid implementation embeds a pinned BGE-small catalog template, builds HNSW32, probes against exact inner-product search and uses weighted reciprocal-rank fusion. It has all 1,215,854 catalog embeddings and complete train/dev/test candidates. Dev selected weights [1,.5], RRF constant 60, content deduplication and efSearch 750, with ANN recall@500 .9539. Fusion selection used 10 configurations, so its dev intervals are selection affected. All nine train-A retriever fits have full catalog embeddings and all 60 CPU follow-up stages passed. The fixed rule selected mined seed 2. Its ONNX query encoder achieved recall@500 .9619 on the registered 256 queries at the paired efSearch 500. Train-B uses the fold1 human-pair union with learned top200, assumed unjudged gain 0 and weight 0.1. The fixed three-seed A/dev median rule selected ranker seed 3. [Retriever receipt](../results/completion/final-receipts/retriever_evaluation.json)

The v1 operating grid completed 27 quality tasks and 36 timing measurements. The selected K20, length-128 FP32 reference failed the quality screen. The learned v2 bundle `8b8a2e35563449f890e547da` preserves that experimental scorer setting and pairs mined seed 2 with Train-B ranker seed 3. It retrieves 500, fuses 200, reranks 20 and produced label-free heads for all 4,068 dev and 8,956 test queries, with zero empty or fallback queries. [Operating grid](../results/operating_point_selection.json) · [Final serving receipt](../results/completion/final-receipts/final_serving_runs.json)

The final development funnel uses offline stage candidates and the actual engine's cross-encoder head. Parallel lexical retrieval adds products between the dense-500 and fused-200 stages. The Train-B-50 to cross-encoder-20 comparison adds zero products. Its survival statistics describe these candidate sets. The v1 grid contains the recorded stage-removal comparison. [Final dev funnel](../results/funnel/dev.md)

The FastAPI process binds to loopback. Inputs are limited to 256 characters, result count to ten and one active request. Excess work gets 429. Health reports readiness and bundle identity. Metrics report aggregate requests/errors/saturation/empty results without raw query logging. Stage timing is measured; no Internet deployment or authentication is implied.

## Evaluation

Protocol A scores exactly the judged candidates. Protocol B reports catalog pool recall, judged@10 and DCG bounds; neither substitutes for the other. Unjudged products explain the wide catalog bounds. Metrics share one tie-aware evaluator. CIs resample normalized-query clusters, while three seeds describe procedure variability. Dev was reused for development, so its intervals are descriptive.

The CPU reproduction driver resumes data/index/tuning stages, fits three LTR seeds and their no-negation ablation, writes dev evidence and builds a serving bundle. Its DONE status covers the CPU release. Confirmatory reads require a genuine committed preregistration and frozen artifacts; there is no retroactive preregistration here.

Both held-out families completed once under the same committed joint registration, using 8,956 test queries, corrected linear gains and 10,000 query-cluster bootstrap replicates. The FP32 operating-point student's full-list nDCG increased from .83653 for tuned BM25 to .86666. Irrelevant@4 decreased from .25093 to .20552, an 18.1% relative reduction. Teacher noninferiority failed at margin .004884 with observed student-minus-teacher difference −.01512. The student retained 66.6% of the teacher's gain over BM25, with conditional 95% interval 62.2–71.0%. [Family 1](../results/confirmatory/family1.md)

The canonical CUDA distilled-versus-label-twin contrast gave +.01841 nDCG. The separate int8-versus-FP32 operating-point comparison passed equivalence within ±.001221, with observed difference −.000327. Each comparison applies to its frozen checkpoint and execution setting. The registered test against the README-recipe model was noninferiority and passed, with observed difference +.01206. [Family 1 aggregate](../results/confirmatory/family1.json)

For catalog evaluation, learned dense retrieval improved the lower DCG@10 endpoint by +.05633 over base dense and the upper endpoint by +.05864. The final v2 pipeline improved the lower endpoint by +.15047 over BM25, with simultaneous 97.5% interval [+.13283,+.16832], and the upper endpoint by +.14574. Holm decisions apply to the lower endpoints. The upper endpoints provide descriptive corroboration, and unknown catalog gains remain partially identified. The full-pipeline contrast combines retrieval and ranking changes. [Family 2](../results/confirmatory/family2.md)

The public power record copies the frozen development-pair variance, margins and planned query populations. MDD values express detectability under those assumptions. Public starting-checkpoint exposure to ESCI remains unresolved. [Power](../results/power.json) · [Model provenance](model-provenance.md)

## Immutable assets and rollout

Bundles copy lexical arrays, catalog fields and optional LTR/dense/ONNX assets. The content-derived identity pins their combination, precision and settings. A checked local query-encoder package binds the actual tokenizer/model bytes to the catalog index, including learned encoders; serving needs no Hugging Face cache or model download. Startup checks file closure, checksums and text/tokenizer fingerprints. Models additionally check feature/encoder identities. Atomic rename publishes verified staging assets. A mismatch prevents startup.

An eventual deployment should shadow a new bundle, compare canaries, empty rates, score distributions and latency, swap only after checks, and retain the previous intact bundle for rollback. Encoder changes require re-embedding, ANN recalibration and LTR compatibility review. Streaming freshness/upserts remain a production gap.

## Failures and fallbacks

| Condition | Behavior |
|---|---|
| Empty/oversized/malformed request | Reject before ranking |
| No lexical vocabulary matches | Empty list, counted; optional dense retrieval may recover |
| Dense runtime failure | Record fallback and use lexical retrieval |
| Corrupted/mismatched bundle or model | Refuse load/request; rebuild from pinned inputs |
| Cross-encoder unavailable | Explicitly deploy the lexical→LTR bundle |
| New product | Text features work without label priors; freshness still needs engineering |
| Negation/number parser mistake | Inspect dev slice; parser flags remain fallible evidence |
| Overload | Return 429; bound work/memory per request |
| Shared GPU reserved | Stop CUDA work and continue independent CPU work |
| Negative held-out result | Publish it; never tune against held-out examples |

## Timing and cost

Benchmark outputs include wall p50/p95/p99, process CPU-ms/query and the hypothetical reserved capacity `2 × wall_ms/query`. The historical baseline HTTP campaign used two verified SMT siblings of one Zen 5 core and a 16-GiB Windows process cap. It recorded 3,300 requests, including 702 HTTP 429s. The final v2 sweep used the same resource limits. At 1/2/5 Poisson QPS it served 837/685/502 of 1,000 requests, rejected 163/315/498 with 429, and measured successful-response p95 of 303/316/292 ms. Read latency together with admission rate. [Final HTTP aggregate](../results/loadtest/20261117T163737Z-348f71.json)

The same v2 bundle passed functional Linux checks in WSL2 under a two-CPU, 12-GiB cgroup. Checks covered ordinary HTTP requests, one occupied search slot, deliberate loaded-component faults and shutdown. The service and cgroup drained and were removed. These local measurements leave cloud throughput and billing unmeasured. Docker builds and Hugging Face Hub publication remain separately authorized follow-ups. [Linux verification](../results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json) · [Local compute attribution](cost-attribution.md)

Agent-written, 2026-10-30. See the README, generated reports and lab notes for exact measurements.
