# Hard-query product search on a CPU

> This public snapshot includes the implementation and study results. Local deployment captures and raw logs were omitted. Machine identifiers in retained evidence were anonymized. Historical checksums describe the original research artifacts.

Shopping search should put relevant products on the first screen, including hard queries with attributes or exclusions. This project implements catalog retrieval, LambdaMART, an optional int8 cross-encoder, and a corrected, tie-aware evaluation stack.

**Local experiments completed November 17, 2026.** The full teacher and both fold teachers completed training and scoring. Excluded-fold FP32 targets cover **3,528,804 pairs** with checked coverage and zero teacher/scoring-query overlap. All **24 student fits**, their canonical dev/test score pairs and **seven three-seed development ablations** passed verification. [Student receipt](results/completion/final-receipts/student_evaluation.json)

The final isolated CPU suite passed **2,286 tests**, with 152 data/GPU tests excluded and six expected failures. Ruff and desktop/mobile report checks passed. [Final verification](results/completion/final-verification.json)

The fixed development rule selected distilled seed 3. Its teacher-retention gate failed and the label fallback stayed inactive. The v1 grid completed 27 quality tasks and 36 timing measurements. The selected K20, length-128 FP32 reference failed the quality screen. That recorded failure remains part of the completed experiment. [Student selection](results/student_checkpoint_selection.json) · [Operating grid](results/operating_point_selection.json)

All **nine learned retrievers** embedded **1,215,854 products** per fit and completed **60 CPU follow-up stages**. The fixed rule selected mined seed 2, followed by Train-B ranker seed 3. Its ONNX query encoder passed the registered 256-query ANN probe with recall@500 **.9619** at efSearch 500. The immutable learned v2 bundle `8b8a2e35563449f890e547da` completed label-free serving runs for all 4,068 dev and 8,956 test queries, a Windows HTTP sweep and a Linux functional smoke test. [Retriever receipt](results/completion/final-receipts/retriever_evaluation.json) · [Final serving receipt](results/completion/final-receipts/final_serving_runs.json)

## Held-out results

Both frozen families completed once under joint registration `2d1ba385…`, using **8,956 test queries**, corrected linear gains and **10,000 query-cluster bootstrap replicates**. Holm adjustment applies within each registered family. Intervals remain conditional on the chosen checkpoints and configurations. [Registration summary](results/final_registration_summary.json)

| Registered comparison | Held-out result |
|---|---|
| FP32 student versus tuned BM25, Irrelevant@4 | .25093 → .20552, a **4.54 percentage-point reduction**, or **18.1% relative** |
| FP32 student versus tuned BM25, full-list nDCG | .83653 → .86666, **+.03013**, simultaneous 99.375% interval [+.02635, +.03396] |
| Teacher versus strongest recorded zero-shot reranker, nDCG | **+.02196**, Holm-adjusted p=.0014 |
| FP32 student versus teacher, nDCG noninferiority | **Failed** at margin .004884, difference **−.01512** |
| FP32 student versus README-recipe model, nDCG noninferiority | **Passed**, observed difference **+.01206** |
| Canonical CUDA student versus matched label twin, nDCG | **+.01841**, Holm-adjusted p=.0014 |
| Int8 versus FP32 operating-point student, nDCG equivalence | **Passed** within ±.001221, observed difference **−.000327**, Holm-adjusted p=.0024 |

The FP32 operating-point student retained **66.6%** of the teacher's nDCG gain over BM25, with a conditional 95% interval of **62.2–71.0%**. The canonical CUDA contrast and ONNX operating-point contrasts cover their recorded execution settings. The teacher noninferiority failure and the earlier quality-screen failure both remain in the record. [Family 1](results/confirmatory/family1.md)

The learned dense retriever improved clustered catalog DCG@10's lower endpoint by **+.05633** against base dense retrieval, with a corroborating upper-endpoint change of **+.05864**. The full v2 pipeline improved the lower endpoint by **+.15047** against BM25, with simultaneous 97.5% interval **[+.13283, +.16832]** and upper-endpoint change **+.14574**. Both formal lower-endpoint comparisons passed Holm adjustment at p=.0004. The upper endpoints provide descriptive corroboration. Incomplete catalog judgments limit the identifiable true-gain ordering. [Family 2](results/confirmatory/family2.md)

The power artifact preserves frozen **development-based detectability**, registered margins and query populations. Its MDD values describe sensitivity under those assumptions. Public starting-checkpoint exposure to ESCI remains unresolved. [Power](results/power.json) · [Model provenance](docs/model-provenance.md)

## Measured dev results

All candidate-reranking rows use **4,068 development queries** and corrected linear gains `E=1, S=.1, C=.01, I=0`. These are selection-affected development results. Fixed reference anchors were scored through logged declared exceptions.

| Judged-candidate system | Full nDCG | Exact-P@4 | Irrelevant@4 |
|---|---:|---:|---:|
| Expected random, integrated over ties | .7432 | .4279 | .3540 |
| Untuned BM25F | .8201 | .5626 | .2620 |
| Tuned BM25F | .8318 | .5807 | .2505 |
| Zero-shot MiniLM-L12 raw-title cosine | .8244 | .5616 | .2478 |
| Zero-shot BGE-small raw-title cosine | .8364 | .5861 | .2381 |
| Zero-shot MiniLM-L6 cross-encoder | .8329 | .5780 | .2519 |
| Zero-shot MiniLM-L12 cross-encoder | .8310 | .5741 | .2525 |
| Zero-shot BGE reranker v2-m3 | .8558 | .6244 | .2320 |
| Fine-tuned README recipe, seed 2 | .8528 | .6180 | .2264 |
| Lexical LambdaMART, three-seed mean | .8421 | 0.6030 | 0.2470 |
| LambdaMART + zero-shot cosines, three-seed mean | .8539 | 0.6188 | 0.2235 |
| Lexical LambdaMART without negation, three-seed mean | .8373 | 0.5913 | 0.2546 |
| Fused-pool LambdaMART, median-dev seed 2 | .8265 | .5733 | .2750 |
| Fine-tuned four-class teacher, seed 1 | .8807 | .6721 | .1983 |

The [teacher dev gate](results/teacher-gate-dev.json) passes against the strongest zero-shot reranker: full-list nDCG difference **+.0249**, paired 95% query-cluster interval **[+.0214,+.0285]**. This is conditional on the fitted teacher and development selection. [The results page](report/index.html) separates these comparisons from catalog retrieval, serving capacity and incomplete experiments.

Negation-feature dev gains are +.00474 / +.00530 / +.00441 nDCG across the three matched seeds. The registered secondary slice comparison also found a lower violation@1 rate for the fixed negation model. The raw-title cosine feature model remains a separate candidate-only experiment. BGE's training-data provenance leaves possible ESCI exposure unresolved. [Secondary slice results](results/confirmatory/family1.md)

Three current feature configurations and three superseded configurations were observed during the correctness fix; seeds are replicates. That development history is another reason these intervals are descriptive.

Training the fused-pool model with explicitly assumed unjudged negatives did not improve judged-list quality under this recipe. That result is retained alongside the older judged-only model; it does not establish which individual training choice caused the decrease. Public checkpoint exposure to ESCI is unverified; see [model provenance](docs/model-provenance.md).

Full-catalog BM25 finds **67.09% of judged Exact products at 500**, with **28.26% judged@10**. Its DCG@10 bounds are **0.9470-4.0284**. Those wide bounds reflect incomplete judgments; they are separate from the candidate-only nDCG table.

With content-cluster credit applied consistently to both systems, the selected RRF fusion has DCG@10 bounds **1.0350-4.0391**, versus BM25 **0.9450-4.0124**. HNSW recall@500 against exact search is **.9539** at selected efSearch=750. The new fused-pool ranker at top50 gives **1.0271-4.1130**: a lower lower-bound and higher upper-bound than RRF, so it does not dominate. These are development selections, not held-out catalog wins. [Fusion evidence](results/hybrid_full_dev.json) and [matched-unit ranker evidence](results/augmented_ltr_dev.json) preserve the plain/clustered distinction.

[Generated evidence](results/completion/evaluation.md) contains the current ladder, descriptive query-cluster bootstrap intervals, paired changes and three-seed summaries. ESCI has no clicks, purchases, prices, stock or traffic: these metrics cannot establish improved conversion.

[CPU timing](results/serving_latency.json) records host, bundle identity, p50/p95/p99, process CPU-ms/query and per-stage timing. This is an in-process shared-desktop measurement, with no enforced two-vCPU affinity, HTTP queueing or cloud billing. The Python feature extractor dominates.

The historical HTTP baseline pins the worker to two SMT siblings of one Zen 5 core and enforces a 16-GiB process cap. At 1/2/5 offered Poisson QPS, 919/847/693 of 1,000 requests succeeded and the remaining responses were HTTP 429. Successful-response p95 was 235/236/215 ms, which must be read together with those rejection rates. This baseline is a named local proxy. Compute attribution reports measured resource units with unset dollar prices. [Baseline HTTP](docs/fragments/lab-loadtest.md) · [Compute attribution](docs/cost-attribution.md)

The **final v2** Windows loopback sweep used the same server CPUs 14/15 and a 16-GiB process cap. At 1/2/5 offered Poisson QPS, **837/685/502 of 1,000** requests succeeded, with **163/315/498 HTTP 429s** and successful-response p95 **303/316/292 ms**. The Linux smoke loaded the same bundle in WSL2 under a two-CPU, 12-GiB cgroup and passed HTTP, busy-slot, deliberate component-fault and shutdown checks. The sweep measures local capacity and the Linux run establishes functional behavior. [Final HTTP](results/loadtest/20261117T163737Z-348f71.json) · [Linux verification](results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json)

The final dev funnel is an offline stage diagnostic. A parallel lexical branch adds products between dense retrieval and fusion, and the actual cross-encoder head keeps 20 of the Train-B ranker's 50. The v1 grid retains the measured stage-removal experiment. [Final funnel](results/funnel/dev.md)

[200 reviewed dev cases](results/error_analysis/L5-lambdamart-s1-vs-L1-bm25-tuned-v2.md) contain 150 LambdaMART losses and 50 wins against tuned BM25. Four assistants inspected the supplied product/grade evidence; this is not independent human adjudication. Counts describe the stratified sample. [Standalone figures](results/figures/) include the current dev ladder, seed spread, catalog bounds, HTTP tradeoff and a clearly synthetic 2,000-replicate A/A check.

## Run it

Run these commands from the repository root. Python 3.12 and [uv](https://docs.astral.sh/uv/) are used. Data/models/bundles live outside git under `ESCI_DATA`, default `~/esci-data`. The dataset download is approximately 1.16 GB; indexes/models require additional space.

```powershell
uv python install 3.12
uv sync --all-extras --frozen
uv run esci reproduce --max-minutes 8
```

Repeat the same command after `PARTIAL`. It checkpoints completed stages and resumes unfinished indexing/tuning. `DONE` means the **CPU baseline + LambdaMART release**, not the separate GPU research campaign. First-time data preparation and one training stage can exceed the soft budget.

For an existing installation:

```powershell
uv run esci eval --B 10000
uv run pytest -q -m "not data and not gpu"
uv run esci bundle --ltr "$HOME/esci-data/models/L5/lexical-s1.txt"
```

The bundle command prints an absolute directory. Seed 1 is the median-dev lexical seed after the controlled-vocabulary fix. Use the printed directory here:

```powershell
uv run esci search --bundle "ABSOLUTE_BUNDLE_DIRECTORY" "red running shoes" --k 5
uv run esci serve --bundle "ABSOLUTE_BUNDLE_DIRECTORY" --port 8000
uv run esci benchmark --bundle "ABSOLUTE_BUNDLE_DIRECTORY" --queries 100
```

To serve the completed learned bundle on this checkout, read its verified path from the final status record.

```powershell
$finalBundle = (Get-Content results/completion/status.json -Raw | ConvertFrom-Json).final_bundle.path
uv run esci search --bundle $finalBundle "red running shoes" --k 5
uv run esci serve --bundle $finalBundle --port 8000
```

Open [the local API demo](http://127.0.0.1:8000/docs), or POST `{"query":"red running shoes","k":5}` to `/search`. `/health` identifies the bundle; `/metrics` exposes aggregate counts without query text. The server binds to loopback, accepts one active search and returns 429 at capacity.

An optional bundle `--scorer` argument accepts an exported model directory. Cached MiniLM-L6 exports are explicitly **pretrained baselines**. The complete length-32/64/128 diagnostics separate judged-list equivalence from the robust catalog comparison: unknown catalog judgments prevent establishing the latter at the chosen margin. Neither a parity probe nor an endpoint-proxy TOST establishes unknown-label equivalence. The default CPU release excludes the cross-encoder.

## Commands

| Command family | Responsibility |
|---|---|
| `data download/verify/prepare`, `audit`, `text` | Official inputs, splits, sealed labels, field audit, cleaning, duplicates and slices |
| `bm25 index/tune/runs` | Catalog-statistics BM25F candidate baseline |
| `lexical postings/tune/build/retrieve` | Full-catalog lexical retrieval |
| `hybrid build/retrieve/report` | Pinned BGE, HNSW32, exact-index probe, weighted RRF |
| `ltr train/score` | Corrected-gain LambdaMART, optional frozen cosine features |
| `teacher train/score/gate` | Cross-fitted four-class teacher and dev gate |
| `student pool/pool-score/train/score/export/trace/quantization-gate` | Checked augmented pools and cross-fitted targets, matched MarginMSE arms, target/field ablations, fp32/int8 and actual serving-batch checks |
| `loadtest`, `errors`, `launch-aa`, `figures`, `funnel` | Isolated local HTTP evidence, reviewed taxonomy, synthetic A/A, figures and stage survival |
| `confirmatory family1/family2` | Prospectively frozen, ledgered aggregate evaluation with checked quarantine resume |
| `eval`, `ladder`, `power`, `runs manifest` | Verified evidence, seeds, uncertainty, power and run inventory |
| `bundle`, `search`, `serve`, `benchmark` | Immutable local assets, requests and CPU timing |

Long model/index jobs use `--max-minutes` and report `PARTIAL` or `DONE`. Every CUDA path takes the shared GPU lock. A foreign reservation is a refusal, not a reason to bypass it.

## Evaluation controls

- Train: 16,820 queries / 337,293 pairs. Dev: 4,068 / 82,360. Test: 8,956 / 181,701.
- Amazon's official train/test split is preserved; normalized-query hashes carve dev from official train. Models fit train only. Dev chooses configurations.
- Labels, source, split, IDs and catalog order are excluded from features. IDs are join keys.
- Learned scores used in training require out-of-fold provenance. Optional candidate cosine scores are zero-shot.
- Protocol A scores exactly the judged candidates. Protocol B reports catalog pool recall, judged fraction and DCG bounds. The augmented label arm explicitly assumes unjudged gain0 at weight0.1; evaluation keeps those judgments unknown.
- The matched student contrast changes both target supervision and relative unjudged pair weighting. It tests the specified recipe package, not the isolated effect of soft targets. [Exact loss scope](docs/fragments/lab-student-weighting.md).
- Metrics are tie-aware. Query-cluster intervals and training-seed variability answer different questions.
- Test access goes through `sealing.open_test_qrels`. Confirmatory reads require committed preregistration, a clean tree and an unused family. No retroactive preregistration was fabricated.
- Bundles copy assets and verify hashes and text/tokenizer fingerprints at load. Rebuild when components change.

## Reproduction and follow-ups

The cached CPU reproduction completed all 16 stages in a byte-identical private source tree with physical input copies. Verification covered 91 cached numeric runs and preserved the original 148,400-file protected union. The receipt scopes this result to cached lexical/LTR reproduction and copied neural numeric evidence. [Reproduction receipt](results/completion/final-receipts/source_reproduction.json)

Docker image builds, paid cloud deployment and Hugging Face Hub publication remain unrun and require separate authorization. Optional TREC and paid-judge studies remain outside this local campaign. Independent human adjudication and shopper-impact experiments are follow-ups. [Local completion and optional work](docs/remaining-experiments.md)

## Design and authorship

[Design and failure modes](docs/design.md), [interview guide](docs/interview.md), [architecture](docs/architecture.md), and [study guides](docs/study/) explain the decisions and limitations.

Implementation after scaffold commit `a1dbb6f`, including this continuation, is **AI-agent written at the owner's request**. Measurements marked agent-run were executed by an assistant. The stale hand-written-by-you claims were removed. Understand and independently reproduce the work before representing it as your own engineering judgment.

Sources: [Amazon ESCI](https://github.com/amazon-science/esci-data) (Apache-2.0; consult current data-use terms), [LightGBM parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html), [FAISS](https://github.com/facebookresearch/faiss), [ONNX Runtime quantization](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html), [Sentence Transformers](https://www.sbert.net/).
