# Lab notes

A dated record of what was run, on what, and what came out. Entries marked *agent-run* were executed by an AI assistant; re-run them yourself before quoting any number.

## 2026-10-28: Environment, data, first int8 probe (agent-run, laptop)

### Environment

- **Machine:** Windows 11 laptop, AMD Ryzen AI 5 340 (Family 26 Model 96), 12 logical CPUs, no CUDA.
- **Python:** 3.12.16 via uv 0.13.6. `uv.lock` pins everything.
- **Library versions:** torch 2.14.1+cpu, transformers 5.21.0, sentence-transformers 6.2.0, onnx 1.23.2, onnxruntime 1.31.1, faiss 1.15.1, lightgbm 4.7.0, bm25s 0.3.15, pytrec_eval 0.5.11, polars 2.1.0, pyarrow 26.0.0, numpy 2.5.4.
- **uv gotcha:** an earlier, interrupted uv-managed Python install left `cpython-3.12.16` without `python.exe`, and `uv sync` failed with "Missing expected target directory for Python minor version link". `uv python install 3.12.16 --reinstall` fixed it.
- **Smoke test:** `uv run esci smoke` passed 8/8.
  - ONNX export works through the legacy TorchScript exporter (`dynamo=False`). That exporter is deprecated as of torch 2.9; try `dynamo=True` in week 5.
  - The HF cache warns that symlinks need Windows Developer Mode, so it falls back to copying files. This is harmless and costs only disk space.

### Data

- **Downloads:** the official files, at sizes exactly as expected:

  | File | Bytes | sha256 |
  |---|---|---|
  | `shopping_queries_dataset_examples.parquet` | 51,286,808 | `4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a` |
  | `shopping_queries_dataset_products.parquet` | 1,108,857,465 | `25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265` |
  | `shopping_queries_dataset_sources.csv` | 1,682,802 | `a5fed8ecc016443de40bf3c63098f0e3f23bbe4daa4236f1c38b8c3184778c50` |

- **`esci data verify`:** all 11 ESCI README counts match exactly, including 2,621,288 judgments in total, 20,888 / 8,956 US Task-1 train/test queries and 1,215,854 US products. No US Task-1 row lacks a product, no (locale, product_id) key is duplicated, and no query_id appears in both splits.
- **`esci data prepare`:**

  | Split | Queries | Rows |
  |---|---|---|
  | Train | 16,820 | 337,293 |
  | Dev | 4,068 (19.5% of train queries; target 20%) | 82,360 |
  | Test (labels sealed) | 8,956 | 181,701 |

  Every query has a sampling-source tag.

### Int8 probe

**Setup:**
- Zero-shot `cross-encoder/ms-marco-MiniLM-L6-v2` on the first 150 dev queries by query_id: 4,448 pairs, 29.7 candidates per query.
- Query + title, max_len 64.
- One query per batch, matching serving.
- ONNX Runtime with 2 intra-op threads, on the laptop.

Each int8 variant is compared against the fp32 ONNX model, which matches torch to within 5e-6:

| Variant | max \|Δlogit\| | mean \|Δlogit\| | Kendall τ within query | top-1 changed | median ms/query |
|---|---|---|---|---|---|
| fp32 (control) | 0.000 | 0.000 | 1.000 | 0/150 | 358 |
| int8, per-channel weights | 0.922 | 0.133 | 0.959 | 12/150 | 153 |
| int8, per-tensor weights | 1.616 | 0.193 | 0.942 | 23/150 | 155 |
| int8, per-channel + reduce_range | 1.232 | 0.138 | 0.956 | 15/150 | 147 |
| uint8 weights (U8U8), per-channel | 0.861 | 0.129 | 0.957 | 13/150 | 254 |
| ORT pre-processed + int8, per-channel | 0.922 | 0.133 | 0.959 | 12/150 | 129 |

fp32 logits on these pairs range from −11.5 to 8.9.

**Reading:**
- Per-channel int8 is the best of the dynamic variants: about 2.3× faster than fp32, and the top-1 product changes on 8% of queries.
- reduce_range and uint8 weights don't help on this CPU.
- ORT pre-processing (with `skip_symbolic_shape=True`; full symbolic inference fails on this graph) leaves the scores unchanged and is a bit faster.
- The fp32 timing fits the FLOP model. About 30 pairs × ≤64 tokens × ~22 MFLOP comes to roughly 40 GFLOP in ~0.36 s, about 115 GFLOP/s on 2 threads.

**Caveats:**
- This is a zero-shot model, not the distilled student.
- It ran on the laptop, not the named serving host.
- 150 queries is not the full dev set, and no nDCG has been computed yet.

The real test is week 5's TOST at δ_int8, using your evaluator on the full dev set, with serving batching.

## 2026-10-30: CPU release completion and remaining research gates (agent-run, DONG)

Continued the pre-existing dirty checkout; no previous work was discarded and no commits/pushes were made. Restored the missing uv-managed Python 3.12.14 interpreter. The environment imports torch 2.14.1+cu130, polars 2.1.0 and LightGBM 4.7.0. The initial broad CPU suite exposed an incorrect teacher optimizer test: AdamW has the configured LR until warmup is attached. The corrected test checks both states.

Implemented pinned dense/HNSW32/RRF retrieval; train-only LambdaMART and cosine/negation ablations; student KL+BCE fitting/resume and immutable fp32/int8 export; local bundle/search/FastAPI/benchmark commands; checksum-verified dev evaluation and a bounded CPU reproduction driver. See the three lab fragments `lab-hybrid.md`, `lab-ltr.md`, `lab-student.md` for focused execution evidence and limitations. New implementation is agent-written.

Generated L1 train/dev run files and built the selected full-catalog lexical index (k1=.9, b=.75). Its score/index arrays matched bm25s bit for bit on 20,000 products. B-bm25 dev contains 1,978,022 returned rows for the full 4,068-query evaluation population, with 15 queries returning none. Pool Exact recall@500=.6709, judged@10=.2826, DCG@10 bounds [.9470,4.0284]. Exact outputs are in results/completion/evaluation.json.

Trained three lexical LambdaMART models, three matched no-negation models and three candidate-only zero-shot cosine feature models, strictly on 337,293 train pairs / 16,820 queries. Corrected full-list dev nDCG: lexical [.8420430915,.8421520300,.8421543005]; no-negation [.8378199559,.8380528987,.8376957591]; cosine [.8529596973,.8534822178,.8535967335]. Lexical seed2 is the median-dev serving seed. The matched negation slice has 320 parser-flagged dev queries; deltas are about+.0529,+.0539,+.0515 with positive descriptive paired bootstrap intervals. This is not held-out evidence.

The CPU reproduction driver completed against the current caches with B=10,000, validating the actual command chain through baseline/index/LTR/ablation/eval/bundle/manifest. This is a cached reproduction, not an empty-cache download/retraining campaign. Its output bundle is recorded in results/local_bundle.json. The generated report includes seed summaries, paired ablations, Protocol B bounds and stage survival. A mechanically sampled error audit remains explicitly unadjudicated.

Local serving smoke searches passed for lexical-only, lexical+LTR, and lexical+LTR+pretrained-int8 bundles. The last is a pretrained baseline experiment, not a trained distilled student. Final default CPU timing uses the median lexical seed2 bundle and is recorded in results/serving_latency.json (100 dev queries, 10 warmups). CPU affinity is not restricted to two vCPUs; HTTP/queueing/cloud cost are excluded. Concurrent project work can affect these indicative measurements.

Independent integration review found and fixed manifest setting/asset bypass, incompatible component publication, a stale dense snapshot combination, and completed-stage output deletion. Regression fixtures use actual tiny bm25s/FAISS components. Student review fixed parity validation accepting NaN/negative values. Every deployed asset and setting is now covered by the content identity, publication exercises component loaders, catalog/cleaning snapshots must agree, and reproduction stages have readiness checks.

The real dense GPU job was refused by the shared ledger: `Project review [798dc6], reward-hack-patching (WSL2): frontier-parity2-20261030; start 2026-10-30 17:10; expected end about 17:40`. No bypass or retry loop was attempted. Full-catalog dense embeddings, teacher/cross-fit training, three-seed student/twin efficacy, serving-candidate int8 equivalence, registered test reads and named-host load tests remain outstanding. The README distinguishes this CPU release from the unfinished original research campaign. No sealed labels were read in this continuation.

The final fresh CPU suite output is retained in results/completion/verification.txt; data/GPU tests are excluded, skips/xfails are visible. The real pinned BGE CPU smoke and real cached MiniLM-L6 fp32/int8 export passed their component checks; neither implies full-catalog or trained-student quality.

Final attribute review found that controlled color/size/unit vocabulary words were compared with stemmed tokens. The corrected code normalizes those vocabularies through the same tokenizer, with a regression for orange/large/ounce. Earlier LTR measurements/bundles above and in the initial lab-ltr fragment are superseded by a complete nine-fit refit. Prior models/runs/features and B results are preserved under ESCI_DATA/prior-snapshots/ltr-before-vocab-20261030. The corrected lexical median-dev seed is 1, not 2. Use the final results/local_bundle.json and generated evaluation.json for current evidence.

After this feature fix, the fresh full default CPU suite passed: 1,634 passed, 1 skipped, 152 data/GPU deselected, 6 strict expected parser-limit failures, 4 legacy-export/tracing warnings (112.89 s). No test failures. The exact output is in results/completion/verification.txt. A real HTTP smoke returned 200 for /health, /search and /metrics; the test server was stopped afterward.

Final corrected release verification: the CPU reproduction driver again printed DONE with B=10,000, including the cached B200→LTR→50 operation for median seed1, final evaluation, immutable bundle and manifest. Corrected bundle ID: 8f8008334982e4e30731fad1. Final B LTR returns 200,435 rows; its DCG@10 bounds are [1.0108,4.1074], judged@10=.2732 and Exact recall@50=.4331, with all4,068 queries represented by evaluation. Bounds still overlap widely with lexical retrieval; no unbiased catalog improvement is asserted. The final100-query CPU benchmark measured p95=265.63683ms, p99=300.48074ms and241.71875CPU-ms/query on the shared desktop. These measurements are indicative and exclude HTTP/queueing/cloud cost.


## Integrated research execution, 2026-10-31

The first six-hour reservation released normally with12 of24 full student fits and all3,528,804 augmented targets complete. It saved1,400 steps of the next gain-MSE fit. The tested execution candidate was then fast-forwarded to674876e; all373 reviewed file bytes match Git and the integration manifest. Seven core training/retrieval sources retain their pre-run hashes. Actual-checkout CPU verification passed2,282 tests, with1 skip,152 data/GPU deselections and6 expected parser xfails; source bytes were unchanged and Ruff passed. Full logs, native6-GiB resource limits and the integration chain are in `results/completion/reviewed-integration-verified.json`. These checks do not establish canonical scoring, final serving quality or completed research. Both final comparison families remain unopened. Queued foreign GPU projects get bounded turns before the next ESCI scoring/training block.


## Primary checkpoint and grid handoff, 2026-10-31

Scalar CPU/CUDA FP32 parity passed64 dev queries/1,304 pairs at1e-5 absolute+relative tolerances: maximum absolute score difference5.81145e-7, no changed query rankings in that probe. All six primary/control canonical dev/test score pairs completed; no test judgments were read. The registered selector chose distilled seed3, paired controlseed3 and label-medianseed3. Primary dev nDCG is.8629287, label.8449483; teacherNI failed at the unchanged.0036633 margin. All three trained32/64/128 paired exports succeeded with synthetic FP32 errors below2.35e-7; this is not quality equivalence. The first actual assembly preflight caught compact-versus-spaced JSON identity checks in the completion helpers. Five affected checks now match frozen student producers, with actual-function golden regressions,63 focused tests and independent reviews; no core model/policy changed. The canonical36-build plan is pinned by `results/completion/operating-grid-assembly-handoff.json`. All quality/timing measurements remain pending at this handoff.
