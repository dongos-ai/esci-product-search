# Learned retriever → Train-B LambdaMART → actual v2 serving

Read-only API/source handoff, AI-agent written 2026-10-31. Reviewed candidate:
`C:/Users/researcher/.codex/worktrees/esci-release-check`, HEAD `674876e`.
No model imports, prepared-data/qrels reads, tests, metrics, CUDA, network or empirical
commands ran for this handoff. These are future commands, not completed evidence.
The only requested original-tree write is this checklist. Keep original `src/`/`scripts/`
frozen until the active GPU controller exits; root reviews and integrates before execution.

## Distinct fixed choices

1. **Retriever:** all nine registered arm/seed fits; choose the arm by three-seed mean
   clustered learned-DENSE DCG@10 lower, then upper/tie order; its median seed uses the
   registered `(clustered lower, seed)` middle. Fixed fusion is reported separately.
2. **Train-B ranker:** fit seeds1/2/3 on normalized-query fold1; choose its own median
   corrected full-list A/dev nDCG with the helper below. This is not the encoder's seed.
3. **Student/operating point:** preserve the actual selected v1 trained checkpoint,
   export cap, K and precision. No second24-fit student campaign or new quality grid.

V2 changes the encoder and freshly fitted ranker. It is a pipeline contrast, and its actual
latency/quantization/distribution-shift evidence cannot be inherited from the v1 bundle.

## 1. Complete the existing CPU retriever controller

After the nine real full-fit GPU embedding manifests are complete, run from the integrated
repository with `ESCI_DATA=C:/Users/researcher/esci-data` and `PYTHONPATH=<integrated-repo>/src`:

```powershell
& $python scripts/run_retriever_cpu_block.py --directory results/completion/retriever-cpu-20261116 --max-children 1 --child-minutes 8 --wait-minutes 0
```

The live original campaign already has verified receipts in
results/completion/retriever-cpu-20261116. The bounded Windows launcher
results/completion/run-learned-cpu-campaign.py adds a system commit check to each child
while the original controller checks physical memory and validates its receipts.
Continue the same directory with this command.

~~~powershell
$campaign = "results/completion/retriever-cpu-20261116"
& $python -B -P results/completion/run-learned-cpu-campaign.py --max-children 1 --execute
~~~

Repeat only clean PARTIAL/waiting-input/waiting-RAM states with identical source/policy/paths.
`refusal.json` or `needs-granularity.json` stops the sequence for review. Exit0 alone is not
readiness. Require `progress.json.status == complete` and checked receipts for all60 stages.
The controller performs nine graph/calibration/dev-dense/dev-fusion/report/reverification
sequences, the exact nine-fit choice, selected train/test candidates, and the HF query-package
source check. It does not perform ONNX query conversion or Train-B ranker fitting.

Its native limits are12GiB/free14GiB for graph/calibration and8GiB/free10GiB for the other
stages. Graph construction uses8 offline threads on logical CPUs0–7; all query/model/search
work uses2 threads. Preserve the exact registered256 ANN texts, recall≥.95 and fixed ef grid.

From `results/retriever_finetuned_selection.json`, obtain the matching `entries[]` row by
`selected_arm`/`selected_seed`. Use that row's actual `training_directory`, checkpoint identity,
`dense_index_id`, `dense_ef_search`, calibration hash and plan identity. Do not choose again.

```text
trainingDir = selected entry.training_directory
checkpoint16 = selected entry.checkpoint_identity[:16]
denseDir = ESCI_DATA/artifacts/dense/trained-{arm}-s{seed}-{checkpoint16}
learnedDense = B-trained-dense-{arm}-s{seed}-{checkpoint16}
learnedHybrid = B-trained-hybrid-{arm}-s{seed}-{checkpoint16}
hfQuery = trainingDir/query-encoder
onnxQuery = trainingDir/query-encoder-onnx-fp32
```

Require complete learned dense/hybrid central run+sidecar pairs for train/dev/test, with
query populations16,820/4,068/8,956 and explicit no-result counts. The hybrid sidecars must
retain `fit`, `paired_dense_index_id`, `paired_fusion_params`, `clusters_sha256` and
`lexical_template: tbcb`. Test candidates are label-free; do not open test judgments.

## 2. Convert the selected local query package and check actual ONNX ANN behavior

Use a fresh bounded CPU process, numeric threads2 and affinity outside14/15. Query export
and numeric parity load local CPU training libraries. The later bundle uses the ONNX-only
runtime. Reserve a separate12GiB/free14GiB window for the exact ANN probe.

```powershell
& $python -m esci_search.cli query-onnx export --source $hfQuery --out $onnxQuery --threads 2
& $python -m esci_search.cli query-onnx parity --source $hfQuery --package $onnxQuery --out results/completion/query-onnx-learned-parity.json --queries 64 --threads 2
```

The CLI parity sample is not a substitute for the registered256-query ANN probe. For a
root-reviewed CPU one-off, the existing API sequence is:

```python
plan = retriever_evaluation.load_prospective()
dense_dir, fit = retriever_evaluation._calibrated_context(training_dir, plan)
encoder = query_onnx.OnnxQueryEncoder(onnx_query, threads=2)
index = retrieval_dense.DenseIndex.load(
    dense_dir, threads=2, expected_encoder=encoder.encoder_contract
)
queries = retriever_evaluation.calibration_queries(retrieval_lexical.query_table("dev"), plan)
record = retrieval_dense.calibrate_ann(
    index, queries, encoder=encoder, ef_values=plan["ann"]["ef_values"],
    k=plan["ann"]["k"], target_recall=plan["ann"]["minimum_mean_recall"],
    output=separate_onnx_ann_report,
)
retriever_evaluation.check_calibration(record, fit["dense_index_id"], plan)
```

Record the ONNX package/source/manifest identities and exact input hashes with that report.
Require the actual serving encoder to pass recall at the exact efSearch already paired with
the candidate runs/ranker. If the numerical implementation changes the minimum passing ef
or fails at the paired setting, stop for explicit lineage review; do not silently patch only
bundle efSearch. Keep the original HF `ann-calibration.json` intact: replacing it invalidates
the verified dev reports, selection and candidate identities.

The learned `encoder-source.json` must retain the controller's `index_id`, original
`files_identity`, learned `encoder_contract`, and **HF parent** `query_package_identity`.
Do not replace that parent ID with the ONNX package's own ID. The ONNX package carries its
own identity and the matching parent/source proof; serving checks both separately.

## 3. Build only the separate Train-B pool, features and three rankers

There is no `scripts/train_b_ltr.py`. The command is `esci train-b-ltr` and the implementation
is `src/esci_search/train_b_ltr.py`. Each CLI stage enforces2 numeric threads and the requested
native3GiB cap. Arrange affinity outside14/15 and a fresh available-RAM window externally;
this CLI does not implement the retriever controller's free-RAM waiting gate.

```powershell
& $python -m esci_search.cli train-b-ltr pool --input-system $learnedHybrid --out $pool --query-shard-size 50 --max-minutes 7 --memory-gib 3
& $python -m esci_search.cli train-b-ltr prepare --pool $pool --shard-rows 8192 --max-minutes 7 --memory-gib 3
# Set $featureCache to the exact printed complete feature-cache path.
& $python -m esci_search.cli train-b-ltr train --cache $featureCache --seeds 1,2,3 --max-minutes 7 --memory-gib 3
```

Repeat identical PARTIAL calls until `pool.json`, `features.json`, group/shard checks and all
three models are complete. `jobs.report` returns0 even for PARTIAL: inspect actual outputs.
The pool is all fold1 human pairs/queries union learned top200, assumed unjudged gain0/weight.1.
It is not the fixed-v1 full-train student pool. The fixed fit uses160 rounds, no dev early
stopping/new grid. Model path is
`ESCI_DATA/models/L5-train-b/<pool.json identity[:20]>/lexical-sN.txt`, with `.json` sidecars.

## 4. Score all three dev seeds; freeze the ranker median explicitly

```powershell
& $python -m esci_search.cli train-b-ltr score --model-dir $rankerDir --protocol A --split dev --seeds 1,2,3 --query-shard-size 50 --max-minutes 7 --memory-gib 3
& $python -m esci_search.cli train-b-ltr score --model-dir $rankerDir --protocol B --split dev --input-system $learnedHybrid --seeds 1,2,3 --output-k 50 --query-shard-size 50 --max-minutes 7 --memory-gib 3
```

Names are `L5-train-b-ltr-<pool-identity20>-sN` for A and
`B-train-b-ltr-<pool-identity20>-sN` for B. A keeps every judged candidate; B reranks learned
top200 and exports50. These offline B ranker files are not final cross-encoder serving runs.

The existing dev report command is `esci ladder --split dev --systems <the three A names>
--B 10000 --no-negation --max-minutes 7`. It writes `results/dev/ladder.json`; preserve the
prior report and retain a dedicated hashed copy for this branch. Read the **unrounded** values
`report["systems"][system]["metrics"]["ndcg"]["mean"]`, with corrected gains, complete4,068-query
coverage and matching run hashes. If using `esci eval` instead, the same endpoint is
`evaluation.json["systems"][system]["aggregates"]["ndcg"]`.

Pass exactly `{1: seed1_value, 2: seed2_value, 3: seed3_value}` to
`train_b_ltr.median_dev_seed`. It takes the middle numeric value, then the **lowest seed equal
to that value**; all three exact ties choose seed1. Do not substitute the generic ladder
`seed_groups` median, which sorts `(value,seed)` and can choose seed2 in an all-tie case.
Do not feed nDCG@10, catalog bounds, rounded Markdown values or the encoder selection score.

Publish a small root-reviewed median receipt with all three values, full A/dev query scope,
actual run and raw sidecar SHA256s, chosen model/text/sidecar SHA256s and source hashes.
Hash the actual sidecar bytes independently: the historical ladder row's `sidecar_sha256`
field is populated from its declared run checksum and is not a raw sidecar-file checksum.
Call `train_b_ltr.load_model(rankerDir, seed=chosen_seed)` before bundling; the ordinary
serving loader shares its feature/prediction interface but is not this full training validator.

Produce that receipt with the reviewed completion helper after archiving the actual
10,000-replicate ladder. Supply its raw digest from the archived file.

~~~powershell
& $python -B -P results/completion/learned-release-receipts.py median --campaign $campaign --feature-cache $featureCache --model-dir $rankerDir --ladder $archivedLadder --ladder-sha256 $archivedLadderSha --out $medianReceipt
~~~

The verified inputs include all three A/B development ranks and the selected train fused
pool source. The helper uses a native 3 GiB limit and two numeric threads.

Freeze the chosen seed before label-free test score production. Use the same `score` commands
with `--split test --seeds <chosen seed>`; preserve all-three test runs too if they are part
of the prospectively intended descriptive inventory. Never add a test-selected seed later.

## 5. Publish one derived learned serving-fusion envelope

Publish the checked envelope with the reviewed completion helper. Pass the raw digest
of the verified median and ANN receipts. The v1 selection SHA below identifies
results/operating_point_selection.json for the original measured grid.

~~~powershell
$v1OperatingSha = "1d73ca79b24737a5981850401d5ca8926c2106406de12be5b7bc60c89ddd78a7"
& $python -B -P results/completion/learned-release-receipts.py fusion --campaign $campaign --median $medianReceipt --median-sha256 $medianSha --ann $verifiedAnnReceipt --ann-sha256 $verifiedAnnSha --parity $verifiedNumericParity --query-package $onnxQuery --operating-sha256 $v1OperatingSha --out $learnedServingFusionJson
~~~

Use bundle_inputs from the published receipt to construct the immutable v2 command.
`retriever_evaluation.frozen_fusion(plan, fit)` returns the correct fixed selected settings,
but the learned candidate sidecar is not the bundle `--fusion` envelope. The original
`hybrid_full_dev.json` still names the base index and must not be overwritten/reused as v2.

After `_calibrated_context` and fixed-v1 source checks succeed, the minimal new JSON is:

```json
{
  "done": true,
  "split": "dev",
  "gain_table": "linear_corrected",
  "selected": {
    "weights": [1.0, 0.5], "rrf_k": 60, "deduplicate": true,
    "candidate_k": 500, "fuse_k": 200, "k": 500,
    "ef_search": "ACTUAL_PAIRED_CALIBRATED_INTEGER",
    "template": "tbc"
  },
  "source": {
    "dense_index_id": "ACTUAL_SELECTED_LEARNED_INDEX_ID",
    "clusters_sha256": "ACTUAL_REGISTERED_DUPLICATE_MAP_SHA256"
  }
}
```

The placeholders make this example non-executable. Derive `selected` from the existing
`frozen_fusion` return value, not hand-entered tuning values. Derive `source` from the verified
selected hybrid sidecar/fit and registered cluster map. Preserve fixed weights/RRF/dedup and
lexical `tbcb`; fusion `template:tbc` means the dense encoder document template.

Before atomic one-off publication, require:

- Exact selection identity/nine checked report receipts and current selected training context.
- Valid selected dense manifest/index/product mapping and original HF package/source record;
  passing separate ONNX numeric/ANN proof at the paired setting.
- Selected learned train/dev/test run bytes and sidecars with the same fit/index/calibration;
  actual BM25 dev/source index and the pinned original v1 fusion JSON.
- `paired_dense_index_id`, complete `paired_fusion_params` and `paired_clusters_sha256` from
  the chosen ranker exactly equal the intended bundle settings and actual full map bytes.
- Current cleaned catalog and lexical source/cleaning/tokenizer identities.

Retain source SHA dependencies in a publication receipt: original v1 fusion JSON and
retriever prospective JSON; selected nine-fit choice and relevant report/verification receipt;
training.json; dense manifest/calibration/source record; selected hybrid raw run+sidecar;
BM25 raw run+sidecar and lexical manifest; full duplicate map; chosen Train-B pool/features
manifests, median receipt, model+sidecar; HF/ONNX query manifests plus ONNX proof reports;
the root one-off's own source and consumed API sources. Use existing validators for heavy
model/index/export asset hashes, record the actual identities, and recheck protected inputs
before publishing. Do not turn self-declared JSON into an unchecked pairing proof.

## 6. Build v2 with the actual fixed-v1 student export, then run the real engine

Use the actual selected v1 bundle's lexical index and trained student scorer directory,
selected cap/K/precision. Replace dense/query assets and use the freshly chosen Train-B LTR:

```powershell
& $python -m esci_search.cli bundle --lexical $v1Lexical --ltr $chosenRankerFile --dense $denseDir --query-encoder $onnxQuery --fusion $learnedServingFusionJson --scorer $selectedV1Scorer --retrieve-k 500 --fuse-k 200 --rerank-k $selectedV1K
# Add --fp32 exactly when the actual selected operating point uses FP32; default is int8.
```

Run one process under the native12GiB cap with fresh≥14GiB free and2 numeric threads.
Validate the returned immutable manifest/asset closure and actual bundle ID. The builder
loads the engine before atomic publication; do not keep additional engines resident.
The loader enforces exact learned index/fusion/cluster pairing. Keep the new bundle separate
from v1. Its latency is unmeasured even if the v1 point passed its timing screen.

```powershell
& $python -m esci_search.cli serving-run --bundle $v2Bundle --split dev --system $v2System --max-minutes 8
& $python -m esci_search.cli serving-run --bundle $v2Bundle --split test --system $v2System --max-minutes 8
```

Use a fresh v2 system/cache namespace with no `--max-queries` pilot. Repeat only clean
PARTIAL. Require full4,068/8,956 query/empty-query proofs, actual bundle ID/runtime/source
closure and complete CE heads without fallback. The existing writer caches include the
bundle/runtime identity, so old v1 traces or16-query pilots are not a v2 substitute.

If evaluating FP32/int8 on the changed candidate distribution, create a fresh actual v2
pre-CE maximum-K trace, derive the selected-K prefix, and run the existing `trace-prefix gate`
with the same paired student export and frozen margins. Do not reuse v1 prefix/gate caches.
Use actual v1/v2 engine dev runs to measure the pipeline/candidate shift; preserve those
reports before any committed family read. Final HTTP/Linux smoke and actual final-bundle
acceptance/latency evidence are separate, not supplied by offline candidate scoring.

## Registration fields after actual evidence exists

`roles.finetuned_dense = B/<selected learnedDense>`, `roles.base_dense = B/B-dense`, and
`roles.final_pipeline = B/<actual complete v2 serving system>`. Include intended learned
fusion, Train-B and v1 actual-serving references as family-aware descriptive entries before
the first family read. Freeze actual source/run/bundle/proof hashes and truthful trial units.
Retriever9 fits, ranker3 seeds and v1 operating36 cells are different levels; do not add them
into an invented independent-trial count. Future final-pipeline role/trial values stay null
until their actual scope is resolved and root semantically reviews the joint request.
