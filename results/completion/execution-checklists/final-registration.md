# Final empirical execution and joint registration checklist

Completed on November 17, 2026. The final learned bundle passed full DEV/TEST serving, Windows HTTP and Linux functional validation. Both held-out families completed once from joint registration `2d1ba38592a0fce7078153d9975dc0e994344bcb612a977c116e0bdedaed0267`. The four final receipts, frozen registration summary and generated report record the completed scopes. The execution instructions below retain the reviewed procedure and historical recovery context. [Final serving receipt](../final-receipts/final_serving_runs.json) · [Registration summary](../../final_registration_summary.json) · [Report](../../../report/index.html)

Prepared by an independent source/metadata audit on 2026-10-31. Reviewed candidate: `C:/Users/researcher/.codex/worktrees/esci-release-check`, HEAD `674876e62a6b7ff26dd96c544dd336c43f713054`. This file contains future commands, not execution receipts. No model, CUDA job, final family, test judgment, broad test suite, installation or service was run for this audit.

The candidate contains the required workers. There is no missing core implementation that blocks the final workflow. Pending selected checkpoints, runs, exports, measured grid, final bundle, registration and aggregates are future empirical artifacts. The four final public receipts/status merge below remain deliberate release assembly, not an automatic consequence of a controller's DONE marker.

## 1. Establish the actual execution tree and finished campaign

- Wait for the current original GPU controller and children to exit before integrating reviewed source. Preserve its original source/policy archive and ledger. Do not copy candidate files into a running frozen campaign.
- Integrate/review the candidate in the original project before future commands. `config.REPO_ROOT` is derived from the imported source file; using candidate PYTHONPATH would write results/registration in the worktree. Use the original source explicitly after integration.
- Require all 3 completed teachers, 24 full student recipes and 9 full retriever fits. Check final stop steps, registered recipe/fingerprint and weights; profiles, smoke fits, partial checkpoints and partial targets are not complete fits.
- Require the full augmented excluded-fold FP32 target contract, correct held-out query folds and all rows. Preserve the original matched pretrained scalar head and MarginMSE recipe. Full-teacher scores cannot replace excluded-fold targets.
- Require uniform canonical CUDA-FP32 scoring under the frozen backend policy. Scalar and four-class numeric gates each require at least 64 complete CPU/CUDA query comparisons with the fixed tolerance and recorded ranking/tie/top-1 differences. Canonical names retain `-cuda-fp32`. CPU/ONNX caches do not fill those roles.
- Reserve an actual CPU/RAM window before each heavy follow-up. Identical clean PARTIAL may resume; a source, hash, provenance, GPU-ownership or parity refusal requires diagnosis, not a blind retry. Existing per-child budgets are cooperative.

Future PowerShell setup, from the original project:

```powershell
$repo = "C:/Users/researcher/Downloads/dong's projects/dongs-projects/esci-search"
$py = "$repo/.venv/Scripts/python.exe"
Set-Location -LiteralPath $repo
$env:PYTHONPATH = "$repo/src"
$env:ESCI_DATA = 'C:/Users/researcher/esci-data'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '2'
$env:POLARS_MAX_THREADS = $env:RAYON_NUM_THREADS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
```

If another reviewed mixed GPU block is needed after the current one exits, the implemented opt-in controller is:

```powershell
& $py scripts/run_research_block.py --directory <FRESH_SOURCE_BOUND_BLOCK_DIR> --wait-minutes 90 --block-minutes 360 --child-minutes 8 --include-student-scores
```

This covers checked training/embedding/canonical scoring, not dev relevance evaluation, ANN, ONNX, the final grid or final project completion. A new source identity requires a new block directory.

## 2. Complete dev selection, learned candidates and paired train-B LTR

Require six original augmented scalar student dev/test canonical pairs before selecting the primary/control. All 24 recipe dev/test scores are needed for the full planned ablation/seed report before its final freeze. Select using the exact receipt producer:

```powershell
& $py scripts/select_student_checkpoint.py --output results/student_checkpoint_selection.json
```

It selects the unrounded median-dev primary distilled seed S; F1.6 keeps the label twin at the same S. A conditional label fallback uses the label arm's own median only under the declared teacher-NI/strictly-better-dev rule, and records its reason. Do not substitute a target-ablation fresh head for the matched MarginMSE twin.

For the nine retriever fits/embeddings, the existing serialized CPU follow-up handles index/calibrate/dev retrieval/fusion/report/verification, fixed selection, then selected train/test retrieval/fusion and local learned package. Use a fresh source-bound directory after integration and repeat bounded blocks until actual receipts complete:

```powershell
& $py scripts/run_retriever_cpu_block.py --directory <LEARNED_CPU_CAMPAIGN_DIR> --child-minutes 8 --max-children 1 --wait-minutes 0
```

Its completion excludes train-B fitting and query ONNX. Selection must use all nine learned-DENSE reports: arm mean clustered lower, 1e-12 tie then upper then registered arm order, then that arm's median seed. Reuse the exact registered 256 ANN query IDs/digest and the frozen fusion recipe; no new fusion search. Require `results/retriever_finetuned_selection.json` and selected learned train/dev/test dense+fusion runs. Their exact names come from `retriever_evaluation.system_names(context)`, not guessed checkpoint prefixes.

Then fit only fold1/train-B judgments UNION that selected learned fusion top200. The encoder trained fold0/train-A. Keep this namespace distinct from the full-train v1 pool:

```powershell
& $py -m esci_search.cli train-b-ltr pool --input-system <SELECTED_B_TRAINED_HYBRID_NAME> --out <TRAIN_B_POOL_DIR> --query-shard-size 50 --max-minutes 7 --memory-gib 3
& $py -m esci_search.cli train-b-ltr prepare --pool <TRAIN_B_POOL_DIR> --shard-rows 8192 --max-minutes 7 --memory-gib 3
& $py -m esci_search.cli train-b-ltr train --cache <PRINTED_FEATURE_CACHE> --seeds 1,2,3 --max-minutes 7 --memory-gib 3
& $py -m esci_search.cli train-b-ltr score --model-dir <PRINTED_MODEL_DIR> --protocol A --split dev --seeds 1,2,3 --max-minutes 7 --memory-gib 3
& $py -m esci_search.cli train-b-ltr score --model-dir <PRINTED_MODEL_DIR> --protocol B --split dev --input-system <SAME_SELECTED_HYBRID_NAME> --seeds 1,2,3 --output-k 50 --max-minutes 7 --memory-gib 3
```

Verify all human fold1 pairs/queries, assumed-I weight0.1, exact target/weight/group alignment and measured memory. Choose LTR's three-seed median unrounded A/full-list dev nDCG using `train_b_ltr.median_dev_seed`; its documented exact-median tie uses the lower seed. The model's `paired_dense_index_id`, exact `paired_fusion_params` and `paired_clusters_sha256` must match the actual graph/fusion/map in serving. Encoder selection and LTR median selection are separate.

Useful final dev-only refreshes, in their own resource window:

```powershell
& $py -m esci_search.cli eval --B 10000 --output results/completion/evaluation.json
& $py -m esci_search.cli ladder --split dev --B 10000 --max-minutes 8
```

## 3. Exact exports, full operating grid and selected score runs

Require the completed checkpoint-selection receipt with an explicit raw 64-lowercase-hex SHA. Null/missing receipt pins are refused before any receipt read. Preserve the existing two K50 pre-CE parents and all 4068 dev queries, including empties; no-LTR lineage may remove only the declared LTR model/sidecar. Exports must come from the actual selected completed student:

```powershell
& $py -m esci_search.cli student export --source <SELECTED_STUDENT_FINAL_DIR> --out <EXPORT_LEN32> --trained-student --threads 2 --max-length 32
& $py -m esci_search.cli student export --source <SELECTED_STUDENT_FINAL_DIR> --out <EXPORT_LEN64> --trained-student --threads 2 --max-length 64
& $py -m esci_search.cli student export --source <SELECTED_STUDENT_FINAL_DIR> --out <EXPORT_LEN128> --trained-student --threads 2 --max-length 128
```

Use the reviewed stdlib assembly helper with all exact request pins (selection, parents, prefixes, three export manifests and reference run/sidecar hashes):

```powershell
& $py results/completion/grid-assembly-helper/assemble_grid.py plan --request <APPROVED_ASSEMBLY_REQUEST> --out <ASSEMBLY_PLAN>
& $py results/completion/grid-assembly-helper/assemble_grid.py build-one --plan <ASSEMBLY_PLAN> --task-id <ACTUAL_TASK_ID>
& $py results/completion/grid-assembly-helper/assemble_grid.py stage --plan <ASSEMBLY_PLAN> --out <GRID_STAGING_MANIFEST>
& $py -m esci_search.cli operating-grid plan --manifest <GRID_STAGING_MANIFEST> --out <GRID_EVIDENCE_DIR>
```

`build-one` runs once per task in separate bounded processes. `plan` only writes argv. Execute its reviewed nine paired A conditions, six exact derived prefixes, 18 selected-K catalog FP32/int8 gates and 36 timing calls, retaining actual receipts. The A wrapper owns dev namespaces, binds the complete raw export contract and scores actual query-local K batches. Both precisions/lengths cannot be inferred from a same-graph run. Gate DONE means computation complete, not equivalence passed.

```powershell
& $py -m esci_search.cli operating-grid score-a --manifest <GRID_STAGING_MANIFEST> --cell-id <CELL_ID> --out <GRID_EVIDENCE_DIR> --cpus 8,9 --memory-gib 4 --max-minutes 8
# After filling all completed proof/output hashes, freeze the final input bytes before timing:
& $py -m esci_search.cli operating-grid benchmark --manifest <FROZEN_GRID_MANIFEST> --cell-id <CELL_ID> --out <GRID_EVIDENCE_DIR> --cpus 14,15 --memory-gib 12 --max-minutes 8
& $py -m esci_search.cli operating-grid aggregate --manifest <FROZEN_GRID_MANIFEST> --out <GRID_EVIDENCE_DIR>
```

Timing needs the verified SMT pair free of task-owned interference; each cell captures all266 real calls and drops10 warmups. Require all36 resolved cells with actual measured/refused/failed evidence, not invented metrics. Archive the exact complete `selection.json` and `sources.json`; publish the selected aggregate at `results/operating_point_selection.json` with its source identity. Negative goals may resolve a study; pending prerequisites cannot. A v2 learned final bundle does not inherit v1 grid quality/latency passing claims.

The selected pair's **test** exports use existing frozen `student score`; grid wrapper ownership is DEV-only. Use the selected completed A proof's verified private export, exact K/cap/tag and source/hash guards before/after both children. The exact `operating-grid-x<raw-export-SHA20>` tag comes from the proof; do not reconstruct from semantic JSON or graph hash:

```powershell
& $py -m esci_search.cli student score --variant <V> --seed <S> --experiment original-hybrid-aug --splits test --export-dir <SELECTED_PROOF_PRIVATE_EXPORT> --batch-size <K> --score-tag <EXACT_PROOF_TAG> --threads 2 --max-minutes 8
& $py -m esci_search.cli student score --variant <V> --seed <S> --experiment original-hybrid-aug --splits test --export-dir <SAME_PRIVATE_EXPORT> --batch-size <K> --score-tag <SAME_TAG> --int8 --threads 2 --max-minutes 8
```

These have separate `-test` caches and decode no test judgments. Require complete A keys and matching dev/test training/scoring provenance. Also produce selected learned-LTR A/B test scores with the same `train-b-ltr score` interface above and `--split test`; do not evaluate them against held labels yet.

## 4. Actual final immutable bundle, engine runs and HTTP

For a selected learned runtime, export/check its actual query encoder separately; the learned CPU controller's `package` stage produces the local HF package, not ONNX:

```powershell
& $py -m esci_search.cli query-onnx export --source <SELECTED_LEARNED_QUERY_PACKAGE> --out <LEARNED_QUERY_ONNX_DIR> --threads 2
& $py -m esci_search.cli query-onnx parity --source <SAME_LOCAL_QUERY_PACKAGE> --package <LEARNED_QUERY_ONNX_DIR> --out results/query_onnx_final_parity.json --queries 64 --threads 2
```

Retain source/package/index identity and current runtime closure; check actual text-only ANN/exact recall on the same registered256 query IDs using `retrieval_dense.calibrate_ann(index, queries, encoder=OnnxQueryEncoder(...), ef_values=policy['ann']['ef_values'], k=policy['ann']['k'], target_recall=policy['ann']['minimum_mean_recall'])`. The existing base-ANN execution script is hardcoded historical evidence, not a learned-model command. The generic API exists; a parameterized metadata-only driver is release execution, not a new model feature. Do not silently retune frozen fusion breadth from deployment results.

Build from the exact selected branch assets, pairing metadata and operating condition. `--fp32` is required for FP32; omit it for int8:

```powershell
& $py -m esci_search.cli bundle --lexical <SELECTED_LEXICAL_DIR> --ltr <PAIRED_MEDIAN_LTR_TXT> --dense <SELECTED_DENSE_INDEX_DIR> --query-encoder <MATCHING_QUERY_ONNX_DIR> --fusion <MATCHING_COMPLETED_FUSION_SELECTION_JSON> --scorer <SELECTED_CE_EXPORT_DIR> --retrieve-k 500 --fuse-k 200 --rerank-k <K> --output <BUNDLE_OUTPUT_ROOT> <OPTIONAL_--fp32>
& $py -m esci_search.cli serving-run --bundle <EXACT_FINAL_BUNDLE_PATH> --split dev --system <UNIQUE_FINAL_B_SYSTEM> --max-minutes 8
& $py -m esci_search.cli serving-run --bundle <SAME_BUNDLE_PATH> --split test --system <SAME_B_SYSTEM> --max-minutes 8
```

Require actual engine heads/full ties, full query population/empty-query proof, no pilot limit/fallback and unchanged bundle/source/runtime. `catalog-rerank` offline runs are useful context but cannot substitute for the actual final engine run. Preserve v1 as a separate comparator. A learned final pipeline changes candidates and train-B LTR, so it is not pure encoder attribution.

Run the reviewed final-selected Linux smoke only after root approves the exact final request/source closure. Use the integrated original harness at `$repo/deploy/validation/final-selected-linux-smoke/windows-launch.py.txt`; closure SHA is `ca1f9dd33f3b902d9037d94f588ba49ba00317d9de358acb04647dca875a94e7`. The historical worktree path in the frozen `commands.example.json` is illustrative only; leave that closure member unchanged. Bind the actual request's `source_root` to the original `$repo`, with a flat relative-path/SHA map of every current `src/**/*.py` file. The launcher's own location selects its `deploy/runtime.py`, so both launcher and requested source root must belong to the original checkout.

```powershell
& $py -B -P <HARNESS_WINDOWS_LAUNCH_PATH> --request <APPROVED_FINAL_REQUEST_JSON> --request-sha256 <EXACT_RAW_REQUEST_SHA> --harness-closure-sha256 ca1f9dd33f3b902d9037d94f588ba49ba00317d9de358acb04647dca875a94e7 --out C:/Users/researcher/esci-data/validation --execute
```

This enforces fresh >=14GiB Windows+WSL memory, own2CPU unit/12GiB cap/private loopback/read-only bundle/capdrop, one actual load/startup proof and actual ASGI shutdown plus manager pre-stop measurements. It is functional Linux smoke, not Docker/capacity validation. No diagnostic bundle rerun is needed.

The separate final Windows HTTP campaign is:

```powershell
& $py -m esci_search.cli loadtest --bundle <SAME_FINAL_BUNDLE_PATH> --requests 1000 --qps 1,2,5 --closed-requests 100 --max-minutes 40 --bootstrap 1000
# If clean PARTIAL, add --resume <EXACT_PRINTED_JOB_DIR> with every setting unchanged.
```

Require complete actual report/identity, server resource proof, cold start, fallback/fault checks, CPU/graph-memory costs, acceptance/429/error rates beside success-conditioned p95/p99/CIs. No cloud SLA/bill or actual Docker image build is inferred. Final report must identify the measured final bundle, not8f8008/63077 diagnostic evidence.

## 5. Freeze every intended test source before the first family

Create `prereg/selection.json` with exactly six keys: `roles`, `operating_choice`, `selected_seeds`, `dev_trial_counts`, `evidence`, `descriptive_runs`. All16 roles must appear in the first three role dictionaries:

- A roles: served, teacher, best_l3, readme, distilled, label_twin, fp32_student, int8_student, bm25_A, fix, no_fix.
- B roles: fused, bm25_B, finetuned_dense, base_dense, final_pipeline.
- Fixed names: `A/L1-bm25-tuned`, `B/B-bm25`, `A/L5-lambdamart-s1`, `A/L5-lambdamart-noneg-s1`, `B/B-dense`. F2.1 learned role is `B/B-trained-dense-*`, not fusion.
- Primary distilled and matched twin use canonical `-cuda-fp32` names and the same primary S. Served is exactly one ONNX FP32/int8 member; both compression members share actual served seed, checkpoint, length, K and raw-export tag. A served label fallback needs the actual recorded reason.
- Positive dev-trial counts must reflect actual attempted selection, not be copied from fit counts. Preserve27,360 distinct BM25 scorers/28,800 grid points,10 fusion trials,9 learned fits,24 student fits and the actual36-cell screen as separate selection facts. Use null selected seeds only for genuinely unseeded names.
- Evidence maps safe names to exact local JSON path/raw SHA pairs. Include actual checkpoint and learned selections, completed operating-point/quantization evidence, final immutable bundle and complete final run provenance, and planned ablation/seed summaries. Builder archives exact config/evidence bytes.
- Freeze every intended extra in `descriptive_runs` now, with family/system/actual parsed seed/positive dev_trials. Include planned L0–L7 references, other seeds, matched/target/field/judged-only controls and v1/v2 pipeline context only when both dev/test files are complete. Pilots, missing-test configurations and excluded-fold helpers do not fill final roles. No later added run can silently acquire another held-label read.

The completed reproduction used a private physical source/data copy. The read-only identity probe at `results/completion/recovery-20261031/reproduction-identity-probe-20261101T062751Z.json` (SHA256 `15f3cdeac044f12738ae97ef5425588d07e3a27a4eae349732841e97548717fa`) found current identity `abbbab7364b19d8094769e317fe283dd541e50c643e148388e4145262eee4617` and preserved journal identity `b780606d03b0502e4a889de90bb489f33ce4c333bd2f4a1ad20006dfa6ce6226`. This mismatch made the conservative in-place skip route unavailable. The source-reviewed physical input inventory `results/completion/recovery-20261031/cached-reproduction-private-copy-source-inventory-v1.json` (SHA256 `eea99212b78a9805d89ccc4b20f2d7a223600809aa4382808b46b048b50dbfd6`) supplied the private route after actual membership, cache readiness, disk space and path containment checks. The probe and inventory alone were not reproduction evidence.

Completed milestone: the actual `-B -m esci_search.cli reproduce --B 10000 --max-minutes 8` command in the original virtual environment reached `DONE` with all 16 genuine stages and drained naturally at `2026-11-02T00:28:11.5144415Z`. [Root acceptance](../recovery-20261031/private-cached-reproduction-root-acceptance-20261102T0054Z.json), SHA256 `f8b86ec65fdbfee220a104f9fdf2842e91f48c4bfda61ce3f88b915b355d15ed`, binds the actual launch and final acceptance `82cffb451c678cb42204a8589e013c3c3fc449586ce904c600e330691c9a6609`. All 91 numeric runs matched their frozen originals: 90 matched byte for byte, and `B/dev/B-ltr-lexical-s1` differed only in serialization with exact pair/rank/schema equality and maximum absolute score difference 0. The private bundle is `8f8008334982e4e30731fad1`; 375 copied inputs used without modification and the 107-file source/configuration closure remained unchanged.

The separate after-proof checked all 148,400 original protected files, 138,026,689,849 bytes, unchanged. Its receipt SHA256 is `1b7520e864078b616c37881e96ef50bccfb05b726e6272fb42c2daab6ec4f0cd`; root acceptance is `fa51868d59bb916dd6253d288cf85e207d257d39d38204b8cb0d1dd593c717d5`, and its parent drained naturally at `2026-11-02T00:50:31.4949557Z`. This completes cached CPU lexical/LTR reproduction with copied NN numeric evidence. It establishes no fresh NN retraining, held-out-label evaluation, cloud result or whole-project completion.

The instructions below remain documentation for a future separately admitted reproduction. **Do not rerun this completed private pipeline or its initial preflight, and do not mutate its accepted pointers or journal.** The first joint frozen registration still waits for all remaining real experiments, final serving evidence and intended numeric sources.

For this reproduction command, set CWD and PYTHONPATH to the byte-identical private source and ESCI_DATA to its physical private data copy, then verify imported source paths and `config.REPO_ROOT` before any writer. Freeze and copy every current A/dev and B/dev numeric/sidecar pair. Archive the old absolute `local_bundle.json` pointer separately and require the private publisher to create its own pointer under the private bundles root. Preserve original source and asset hashes before/after. The pre-route runbook bytes are archived at `results/completion/recovery-20261031/final-registration-before-private-route-20261101T0644Z.md.txt` (SHA256 `9d63c3bab51e3be7970d20694b58359516c10f9acf4e5d8887af1821cdaf76f0`).

For a future reproduction, use its own resource window. First wait for every development-run writer, including canonical student and learned/serving publication, to become idle. Validate cached BM25 train/dev configurations and index identities, the lexical B/dev index and run, catalog freshness, and all six default L5 model/feature/training identities. Capture the original expected protected hashes from checkpoint selection, grid assembly, completed A/B proofs, parent/prefix traces and actual bundle asset maps, together with prepared data, cleaned catalog/duplicate map and frozen sources/policies. Existing A proofs pin `A/dev/L1-bm25-tuned` run and sidecar; grid assembly pins the B BM25 sidecar. A cache mismatch must stop for review before a writer replaces those anchors.

```powershell
& $py -B -m esci_search.cli reproduce --B 10000 --max-minutes 8
```

Within such a future campaign, repeat only a clean PARTIAL with identical settings until all stages are checked. This validates the cached baseline/LTR release, not full student/retriever retraining. It can rewrite baseline development run sidecars when its source-bound stage journal resets: `pipeline.run_stages` reruns actions after an identity change, `ltr.score` calls `runs.write_run`, and that writer records the current Git commit and timestamp. Therefore finish reproduction before the joint source freeze, validate its outputs, and do not rerun it after preparing the registration. Preserve the separate final bundle pointer because this command writes its historical `local_bundle.json`.

After execution, require every original protected hash to remain unchanged before reusing grid proofs or preparing registration. Refreshes of unpinned L5 development sidecars are expected if their stages execute; they do not alter copied immutable parent-bundle assets. Record before/after pointers and hashes for the expected mutable `results/local_bundle.json`, `results/runs_manifest.json` and `results/completion/evaluation.json`. A changed protected anchor requires diagnosis and valid downstream evidence regeneration; changing only receipt SHA fields does not repair lineage. Do not hand-edit the reproduction journal to manufacture cached stage completion. If protected mutations cannot be excluded, use a separate byte-identical source tree and private data copy; changing `ESCI_DATA` alone does not isolate result outputs because `config.REPO_ROOT` comes from imported source.

Before preparation, all selected and descriptive dev/test numeric files+sidecars must exist, validate full A keys/B ranks and complete empty-query populations, and have matched model/scoring provenance. Require catalog clean/duplicate-map/test-candidate hashes unchanged. The builder reads dev labels only and label-free test candidates; it derives primary IDs excluding train-seen normalized queries, text/source slices, all four gain tables, margins and exact dev comparison/power tables.

```powershell
& $py scripts/prepare_preregistration.py --config prereg/selection.json
& $py -m pytest -q tests/test_reporting.py::test_committed_joint_registration_lists_fixed_families
```

The focused registration test reads only the prepared JSON and checks the fixed family schema; it was skipped in the earlier CPU suite because registration did not exist yet. Require it to pass now. Do not use `power --update-prereg` on the joint JSON registration, or publish the generic planning-power output as final actual power. Follow `final-power-adapter.md` after the real registration and both family aggregates are available. A positive teacher-minus-BM25 gain is required; `delta_total=.1*gain`, `delta_distill=.75*delta_total`, `delta_int8=.25*delta_total`. Inspect actual conservative cluster-aware power; do not invent a larger margin or claim an underpowered screen is resolved. Formal F1 NI uses delta_total; the earlier checkpoint dev screen uses delta_distill.

Review exact prepared `prereg/prereg.yaml` and `prereg/prereg-inputs/`: F1 Holm8, F2 Holm2, separate secondary Holm4, bootstrap10,000/seed0, corrected gains, full primary normalized-query population, cluster-credit B primary/upper corroboration/plain-B descriptive separation. Both joint families and every descriptive source must pass `_sources` before publication. Freeze actual UTC; no backdating.

Commit the reviewed registration, archives and all intended project changes **in the original nested project**, then require `git status --porcelain` empty. Preserve the exact registration bytes and all seven analysis-code hashes (`confirmatory`, `sealing`, `stats`, `evaluator`, `runs`, `text`, `reporting`). A new source change after preparation invalidates its analysis identity. Existing user authorization to finish covers the final reads once these concrete prerequisites are satisfied; no extra permission question replaces them.

## 6. One ledgered read per family; aggregate-only resume

```powershell
& $py -m esci_search.cli confirmatory family1
```

The boundary revalidates both joint families, full run bytes/populations, exact current prereg SHA and auxiliary hashes before the shared ledger append, then parses the same captured qrels buffer. Never read the sealed file directly. Require `results/confirmatory/family1.json` and `.md`, complete quarantine manifest and one family1 ledger entry. Quarantined per-query metrics remain sealed. A consumed read without complete quarantine requires diagnosis; do not delete it or reopen labels.

Commit family1 aggregates and append-only ledger so the tree is clean again. Do not change the joint registration. Then:

```powershell
& $py -m esci_search.cli confirmatory family2
```

Require exact8 F1/2 F2 comparisons,4 secondary comparisons, same registration SHA and same ledger-bound qrels SHA in both aggregates. The two family read commits may differ. Rerunning an already complete family uses only verified quarantine; it does not grant another label read. Negative effects/NI/TOST failures remain valid results and do not justify new post-test tuning.

## 7. Last refresh, four public receipts and final status merge

Run final dev/report refreshes before freezing public status. The cached CPU reproduction check must already be complete before joint registration, as required in section5; do not rerun it here or rewrite registered runs/sidecars. Preserve its actual earlier verification receipt and the separate final bundle identity:

```powershell
& $py scripts/report_campaign_status.py
& $py scripts/cost_attribution.py --load-report results/loadtest/20261031T002609Z-387258.json --load-report <FINAL_COMPLETED_HTTP_JSON> --output results/cost_attribution.json
```

Refresh only closed project GPU ledger blocks, without overlapping reservation/child double-counts; retain unknown electricity/cloud-dollar prices as null.

The host's 2026-11-01 01:00-01:59 local hour has both UTC-04:00 and UTC-05:00 interpretations, as verified through Windows `TimeZoneInfo`. The frozen GPU writer records local minute timestamps without offsets. Preserve the original shared ledger bytes. If a later reservation crosses this clock change, reconcile its row against actual aware-UTC/monotonic reservation brackets, worker timestamps and release receipts before summing costs; naive local sorting can report false overlap or a reversed interval. Use a separately archived, source-linked UTC accounting view when needed, disclose the conversion and minute precision, and keep actual reserved wall hours separate from active GPU time. Do not change the frozen GPU or cost-generation source to repair historical evidence.

After the **last** campaign-status refresh, root assembles four actual public receipt JSONs: `student_evaluation`, `retriever_evaluation`, `final_serving_runs`, `source_reproduction`. Each needs:

```json
{"status":"complete","scope":"ACTUAL VERIFIED SCOPE","prerequisites_passed":true,"source_hashes":{"results/ACTUAL_SMALL_AGGREGATE.json":"EXACT_SHA256"}}
```

Use nonempty exact hashes of small public JSON aggregates <=8MiB, rooted under repo `results`; not raw requests, labels, giant models or made-up success booleans. Child aggregates must document the actual readiness checks. Scope student evaluation to the checked24-fit scores/seed/ablation evidence, retriever evaluation to checked9 dev fits plus selected train/test/index/fusion, final serving to actual immutable dev/test heads and final HTTP/Linux evidence, and reproduction to the verification actually performed. Docker remains unbuilt unless an actual later authorized build exists.

Merge these rows into `results/research_campaign.json.stages`, each with `id`, `status:'recorded'`, receipt `evidence` and raw `sha256`, while retaining the real3/24/9 fit records and existing stages. `report_campaign_status.py` currently recreates only legacy stages and `status:'in_progress'`; **do not run it after this merge**, or repeat the merge from verified receipts afterward. No core change is needed for this release step.

Update `results/completion/status.json.final_bundle` with actual bundle_id/branch/serving_system/path, and `.final_http.evidence` with the repo-relative completed HTTP aggregate (record its actual SHA too). Here `branch` identifies the measured model pipeline (for example, `learned-v2` in `tests/test_final_report.py`), not the Git branch: the page prints it as the actual final HTTP branch. Bundle IDs must agree with the HTTP identity and actual serving run. Set final status only to observed scopes; a v1 grid is not a measured v2 final bundle.

Create `results/final_registration_summary.json` from the actual registration and read provenance: format `esci-registration-summary-v1`, exact `prereg_sha256`, actual `joint_registration_git_commit` (verify that commit contains those registration bytes), all16 `roles`, and copied `selected_seeds`/`dev_trial_counts`. The first family's recorded read commit can establish the actual frozen commit; do not use an invented/current unrelated HEAD.

Refresh the development evaluation and regenerate the evidence figures and page. The standalone HTTP plot depicts the lexical baseline. The final page reads the v2 HTTP results from the pinned final status.

```powershell
& $py -B -m esci_search.cli eval --split dev --B 10000 --output results/completion
& $py -B -m esci_search.cli figures --evaluation results/completion/evaluation.json --loadtest results/loadtest/20261031T002609Z-387258.json --launch results/launch_aa.json --output results/figures
& $py -B scripts/build_results_page.py --root $repo --data-root $env:ESCI_DATA --out (Join-Path $repo 'report')
```

Require the page's source manifest/receipt chain, present primary and descriptive family evidence, measured36-cell selection, actual3/24/9 fits and final HTTP identity before claiming campaign evidence recorded. Update README/design/interview notes from those exact artifacts, retain AI authorship/assistant-review disclosure, and inspect desktop/mobile output. No hosting/publication is included. Commit final public results/ledger/docs; retain sealed caches outside the repository.
