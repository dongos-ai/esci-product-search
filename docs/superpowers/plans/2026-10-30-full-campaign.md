# Full empirical campaign continuation

User instruction: "do it until fully complete". Continue the original registered-evaluation project after the CPU release; do not treat a busy GPU as completion.

Authority: `../../../..//search-portfolio-plan.md`, `../../architecture.md`, and the previous completion ledger. Preserve the current checkout and all superseded evidence. Local Git commits needed to freeze evidence are authorized reversible development work; public publishing/paid cloud require separately available access.

- [x] Confirm current GPU reservation and queue a fair bounded esci block without bypassing it.
- [x] Reproduce all fixed declared anchors through the ledger: random, MiniLM zero-shot and three-seed README reproduction. All pass.
- [x] Add exact pre-CE serving traces for batch-composition-sensitive quantization evaluation.
- [x] Complete pinned full-catalog embeddings, ANN calibration, train/dev/test retrieval and dev fusion selection, including the original fine-tuned-retriever branch.
- [x] Complete strongest zero-shot rerankers and the full/cross-fit teacher. Measure the teacher dev gate.
- [x] Complete the original matched augmented MarginMSE student, label twin and judged-only control across three seeds. Retain the prior KL experiment as a distinct recipe.
- [x] Train/rerank on the actual fused candidate distribution with checked label/pseudo-label provenance. Record the v1 stage-removal grid and the separate final-v2 offline stage funnel.
- [x] Export fp32/int8 and measure serving-candidate quality equivalence and K/length operating-point tradeoffs.
- [x] Complete named-local-host HTTP Poisson/concurrency/cold-start measurements, raw logs, uncertainty and resource accounting. Keep final cost-publication refresh in release assembly.
- [x] Review 150 dev losses and 50 wins with explicit analyst provenance and taxonomy; measure targeted fixes.
- [x] Freeze comparison families, margins, choices and artifact hashes prospectively. Commit the validated source/prereg/manifest and perform one ledgered read per final family.
- [x] Produce Holm/CI, seed, shrinkage, gain-sensitivity and failure analyses. Complete the immutable v2 bundle and scoped cached reproduction.
- [x] Finish final report/figure regeneration, desktop/mobile inspection, source-suite validation and the release commit.

Execution ownership: hybrid agent owns dense/index/fusion; student agent owns teacher/student/pool/export; audit agent owns load-test harness; root owns tracing, error analysis, final evaluation/registration, integration and GPU scheduling. GPU blocks must respect the shared ledger and foreign jobs; CPU work proceeds concurrently. All results may be negative; completion requires measured evidence, not passing a performance target.

Important decisions: the public dataset has no behavioral outcomes; no conversion claim. Optional TREC and paid LLM judge remain subject to the original cut/gating rules. An assistant-reviewed error taxonomy is not falsely described as independent human annotation. The final family read waits for prospective freeze and clean-tree checks; anchor exceptions do not open exploratory test tuning.

## Completion evidence, November 17, 2026

The [student receipt](../../../results/completion/final-receipts/student_evaluation.json) records 24 complete fits/pairs and seven DEV ablations. The [retriever receipt](../../../results/completion/final-receipts/retriever_evaluation.json) records nine fits/catalog embeddings, 60 CPU stages, selected mined seed 2, Train-B seed 3 and paired ONNX/ANN/fusion evidence. The [serving receipt](../../../results/completion/final-receipts/final_serving_runs.json) pins full dev/test heads, Windows HTTP and functional WSL2/Linux checks for bundle `8b8a2e35563449f890e547da`.

The joint registration `2d1ba385…` preceded both completed held-out reads. The FP32 student improved full-list nDCG by +.03013 over tuned BM25 and reduced Irrelevant@4 by 18.1% relative. Teacher noninferiority failed, while fixed int8/FP32 equivalence passed. Both Family 2 lower-endpoint tests passed Holm adjustment and upper endpoints agreed in direction. The selected v1 quality-screen failure remains recorded. [Family 1](../../../results/confirmatory/family1.md) · [Family 2](../../../results/confirmatory/family2.md)

Cached CPU reproduction completed 16 stages with verified physical copies and protected original bytes. Docker, paid cloud and Hugging Face Hub publication remain unrun and separately authorized. Optional TREC and paid-judge work stays cut. [Reproduction receipt](../../../results/completion/final-receipts/source_reproduction.json)

## Historical execution snapshot, October 30 evening

The entries below preserve the evidence available at that checkpoint. The November 17 receipts above record the completed stages.

- All 200 exact sampled query IDs reviewed by four assistants, with immutable evidence digest. Multi-label cause counts are sample descriptions, not population prevalence; suspected label noise is not adjudicated truth. The three-seed negation-feature ablation is already measured on dev.
- Baseline actual HTTP sweep completed at 1/2/5 offered QPS: 919/847/693 successes of 1,000, all other responses HTTP 429, no transport or semantic errors. Named local host, two SMT threads of one Zen 5 core, 16-GiB process cap; retain acceptance rates beside success-conditioned latency. Final learned hybrid bundle still requires its own measurement.
- Synthetic 2,000-replicate user-clustered A/A: naive session analysis false-positive rate 0.2305; user delta method 0.0515. Explicit synthetic provenance retained.
- All three teacher fits are complete. The full model's dev/test predictions are saved; fold scoring is running. The teacher dev gate passed: nDCG .880682 versus the strongest recorded L3 .855772, paired difference .024910 with95% interval [.021372,.028513]. This does not isolate a causal fine-tuning effect across different starting architectures.
- Standalone PNG/SVG figures generated from source-linked dev aggregates, local HTTP evidence and synthetic A/A; visual inspection passed. Final efficacy/Pareto figures await completed experiments.
- Joint-family evaluation now binds exact parsed preregistration bytes, run bytes, query population and analysis code; mutation/concurrency guards reject before consuming a read. No real final family opened.
- Base catalog embeddings, exact ANN calibration, development fusion selection and train/dev/test retrieval are complete. The learned-retriever branch remains9 fits plus fresh indexes and paired train-B ranking.
- The full3,528,804-pair student input digests were checked with bounded streaming, including all3 field templates. The24 full fits remain pending teacher targets. Actual pseudo-label scoring will use explicit FP32/highest and8,192-pair shards; the shard size is part of the target contract. The older512-pair command examples are a different, unused full-pool cache recipe.
- The measured teacher-minus-BM25 dev gain is .0488443. The original budget rule gives delta_total .00488443, delta_distill .00366332 and delta_int8 .00122111. `results/compression_budget_dev.json` records source hashes; the joint registration is not yet frozen.
- The local static results page passed desktop,390px phone and keyboard-table-scroll QA. Its artifact snapshots distinguish partial research stages, conditional HTTP latency and rejection, and catalog identification bounds.
