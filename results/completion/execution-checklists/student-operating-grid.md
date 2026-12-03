# Student selection → export → operating-grid execution checklist

Read-only source/metadata audit against release candidate `674876e62a6b7ff26dd96c544dd336c43f713054`.
These commands have **not** been executed by this audit. No models, run Parquet, qrels or
relevance metrics were read. Root must review this checklist before execution and integrate
the reviewed candidate only after the original GPU reservation ends.

## 0. Freeze the actual runtime and resource windows

The original checkout currently lacks the grid modules and comparison-clarification JSON.
Do not point a real assembly request at that incomplete runtime. After integration, use one
runtime checkout for selection, export, assembly and measurement; preserve its source bytes.
The candidate has the required three policies, compression-budget/hybrid anchors, fixed
request sample and descriptive comparison clarification.

All eight source hashes in the actual pre-CE parent declaration match the candidate:
query_onnx9a635…, serving5a05…, student7fd042…, textb449…, ltr4a53…, lexicale84c…,
densef8c899… and dense_query48df…. Recheck the complete declaration against the actual
integrated runtime before reuse, including query_onnx.py; source drift requires review.
The two K50 parents and all six prefixes already exist. Their reuse remains subject to the
producer/reader's full lineage, current-runtime, byte and population checks.

Use the existing environment, without installs. Example variables for the **integrated**
original checkout follow; change `$Runtime` only if root deliberately executes the entire
chain from another reviewed runtime, and update the assembly request consistently.

```powershell
$Runtime = "C:/Users/researcher/Downloads/dong's projects/dongs-projects/esci-search"
$Python = Join-Path $Runtime '.venv/Scripts/python.exe'
$Data = 'C:/Users/researcher/esci-data'
$Helper = Join-Path $Runtime 'results/completion/grid-assembly-helper/assemble_grid.py'
$Selection = Join-Path $Runtime 'results/student_checkpoint_selection.json'
$Campaign = Join-Path $Data 'artifacts/operating-grid/v1'
$Assembly = Join-Path $Campaign 'assembly'
$Staging = Join-Path $Campaign 'inputs-staging.json'
$Frozen = Join-Path $Campaign 'inputs-frozen.json'
$Quality = Join-Path $Campaign 'quality'
$Evidence = Join-Path $Campaign 'evidence'
$Request = Join-Path $Campaign 'assembly-request.json'
Set-Location -LiteralPath $Runtime
$env:PYTHONPATH = Join-Path $Runtime 'src'
$env:ESCI_DATA = $Data
$env:CUDA_VISIBLE_DEVICES = ''
$env:POLARS_MAX_THREADS = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = $env:RAYON_NUM_THREADS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'

# Fresh-process resource prefix for CPU CLI actions without their own cap/affinity flags.
# This is an execution wrapper, not a change to scoring or batching.
$CappedCLI = "from esci_search.loadtest import cap_memory,pin; cap_memory(4); pin([8,9,10,11]); import runpy; runpy.run_module('esci_search.cli',run_name='__main__')"
```

Only clean PARTIAL results may be resumed with identical inputs. Stop any source/checksum,
model, policy, lock, capacity or numerical refusal; do not silently raise caps or change
batching. Export and individual bundle builds are indivisible, without a cooperative wall
deadline. Reserve their resource window through publication. Profile actual memory before
automating repeated heavy children.

## 1. Produce the actual primary checkpoint-selection receipt

Required first: the three original augmented TBC/64 MarginMSE distilled fits and three label
fits are complete, and all six have full canonical CUDA-FP32 **dev and label-free test** runs
with validated scalar CPU/CUDA parity, exact recipes, caches and source/runtime proofs.
The selector's existing CPU-only readiness helper validates these; exit0 from a previous
worker alone is insufficient. Remaining target/field fits need not finish before this choice,
but all24 canonical pairs remain required for the intended final descriptive freeze.

```powershell
& $Python (Join-Path $Runtime 'scripts/select_student_checkpoint.py') --output $Selection
```

This CLI enforces native4GiB, affinity8–11 and two numeric threads. It reads dev judgments
for the registered choice, validates test **scores only**, and never opens test judgments.
Missing prerequisites return pending/exit3. Verify a complete immutable
`esci-student-checkpoint-selection-v1` receipt and capture its actual raw SHA256.
Do not choose the seed, fallback or checkpoint by hand.

Dependencies include the three exact student/operating/scoring policies, pinned development
compression-budget anchors, teacher/BM25 dev runs, prepared train/dev bytes, six finished
training summaries/weights, six canonical dev/test run pairs and parity/cache/source proofs.
The audit found no selected receipt in either checkout yet; that is an expected prerequisite.

## 2. Export the same selected trained weights at32/64/128

Derive the source from the actual receipt. Use the model's `final` directory, **not** its
parent training directory. These are inference-cap ablations of one trained64 checkpoint.

```powershell
$Choice = Get-Content -LiteralPath $Selection -Raw | ConvertFrom-Json
$Variant = $Choice.choice.serving_variant
$Seed = [int]$Choice.choice.serving_seed
$FinalModel = Join-Path $Data ("models/L7/{0}-s{1}-original-hybrid-aug/final" -f $Variant,$Seed)
foreach ($Length in 32,64,128) {
    $Export = Join-Path $Data ("models/serving-student-v1/l{0}" -f $Length)
    & $Python -c $CappedCLI student export --source $FinalModel --out $Export `
      --trained-student --max-length $Length --threads 2
    if ($LASTEXITCODE -ne 0) { throw 'Export failed; stop for review.' }
}
```

Omit `--reduce-range`: this grid's fixed export contract requires false. Each export contains
both FP32 and per-channel dynamic-int8 graphs, immutable tokenizer assets, synthetic parity,
training provenance and a full manifest. Synthetic export parity is not a quality pass.
Capture each actual **raw manifest** SHA; graph bytes alone do not identify cap/tokenization.
All three requested future export manifests are absent at this audit snapshot.

## 3. Prepare, review and execute the36 bundle-assembly tasks

`results/completion/grid-assembly-request-draft.json` is intentionally
`incomplete_not_executable`, with selection/export pins null. Do not pass that outer draft
to the helper. Save a **new** standalone `request` object as `$Request`, with format
`esci-grid-assembly-request-v1`, the integrated `runtime_repo`, actual Python/data paths,
actual selection SHA and all three actual raw export-manifest SHAs. Preserve the exact
parent/prefix and teacher/L4/BM25 pins in the draft after checking their current bytes.

The draft already pins:

- parent declaration SHA `74f28b392b9c8c3e59102b52a29424dda547ddf4221a354fbb9f4e5b280c8f22`;
- prefix declaration SHA `40d22e9442ae08d9a60c0b90dfb3d62156bbd743370ba2ae840d7ae3123c936b`;
- full teacher, canonical L4 seed2 and B-bm25 dev run/sidecar identities.

```powershell
& $Python $Helper plan --request $Request --out $Assembly
# Inspect plan.json before launching any task.
& $Python $Helper build-one --plan (Join-Path $Assembly 'plan.json') --task-id ltr-k10-l32-fp32
```

The last command is **one** explicit coordinate. Execute all36 task argv arrays from
`plan.json`, one fresh child at a time, retaining actual logs and receipts. Each child requires
native12GiB, affinity0–13, two numeric threads and at least14GiB free physical RAM. It returns
`waiting_memory`/exit3 before the bundle API if unavailable. A real build/validation error
stops execution. There is no automatic all36 launcher or wall-time bound in this helper.

Each built bundle must preserve the exact parent non-CE assets/settings. Only CE export,
rerank K and precision vary; the LTR-deleted parent already supplies the alternate upstream.
Completion requires all36 checked `receipts/<task-id>.json` files, not the plan alone.

```powershell
& $Python $Helper stage --plan (Join-Path $Assembly 'plan.json') --out $Staging
& $Python -m esci_search.cli operating-grid plan --manifest $Staging --out $Quality
```

Staging is immutable and intentionally has null future A run/proof and B gate report hashes.
The helper has no later checksum-finalization action. `commands.json` is argv only; no jobs
are launched by planning.

## 4. Produce nine paired A conditions and18 paired catalog gates

Use the nine entries with stage `A paired cap/batch scores and diagnostic gate` from
`$Quality/commands.json`. A concrete generated command has this form:

```powershell
& $Python -m esci_search.cli operating-grid score-a --manifest $Staging `
  --cell-id ACTUAL-CELL-ID --out $Quality --cpus 8,9 --memory-gib 4 --max-minutes 8
```

Each K/length command produces both precisions, giving18 distinct complete A conditions.
The wrapper owns a full-export-bound private namespace and always uses actual batch K.
Retain `$Quality/a-scores/<cell-id>.json` and its global proof/private-export/cache paths.
Inspect `status`, not exit0 alone: jobs.report also returns0 for clean PARTIAL. Resume that
same invocation only after a clean PARTIAL, without adopting untracked dev runs/caches.

The two parent traces and six prefixes are already complete. Do not rerun retrieval merely
because the generated plan lists their creation commands. Reuse only after the existing
strict source/lineage validators accept them. Use the18 `actual selected-K paired catalog
gate` entries from the same command plan. For a resource-bounded CLI child, insert the
existing `$CappedCLI` prefix before that entry's CLI arguments; the generated gate flags are:

```powershell
& $Python -c $CappedCLI trace-prefix gate --trace ACTUAL-SELECTED-K-PREFIX `
  --export-dir ACTUAL-PAIRED-EXPORT-IN-CELL-BUNDLE --out ACTUAL-GATE-REPORT.json `
  --raw-dcg-margin ACTUAL-FROZEN-POLICY-RAW-MARGIN `
  --proxy-ndcg-margin ACTUAL-FROZEN-POLICY-PROXY-MARGIN `
  --B 10000 --threads 2 --max-minutes 8
```

Take actual margin values and paths from the generated argv; do not use the old illustrative
raw margin. Every gate makes fresh actual per-query batches at its K. A DONE marker means
the calculation finished; its verdict may fail. Keep negative gate evidence. Do not replace
selected-K inference by truncating K50 scores. No36 full retrieval passes are required for
grid quality: the checked actual pre-CE prefixes plus paired scores supply full heads, ties
and empty-query coverage. Final selected engine runs remain separate.

## 5. Finalize a NEW manifest, then REPLAN timing

This is the real manual execution handoff still required; no existing source/helper silently
fills these fields. Root must assemble and review a new `$Frozen` JSON after quality jobs:

1. For each of nine completed A result files, copy its returned `runs.fp32` and `runs.int8`
   records verbatim into the matching `cell.a`. Match K, length, selected training identity
   and full export SHA from the checked proof. Each result fills four cells: two precisions
   across both upstream states. Preserve full run/sidecar/proof/export checksums.
2. For each of18 completed paired prefix reports, capture the actual report byte SHA in
   `cell.quantization.sha256` for both precision cells sharing that upstream/K/length.
   Preserve the private score/proof files; a standalone rehashed report is insufficient.
3. Keep every bundle/export/selection/reference/cluster and parent/prefix identity unchanged.
   All36 cells, all18 distinct A conditions and all18 paired reports must be represented.
   Preserve failed statistical verdicts rather than treating them as failed production.
4. Save `$Frozen` at a **new path**. Do not overwrite the helper's immutable initial staging
   manifest or any proof's private initial-copy bytes. Archive the actual frozen SHA.

```powershell
& $Python -m esci_search.cli operating-grid plan --manifest $Frozen --out $Evidence
```

**Do not execute the first plan's timing argv.** They point to `$Staging`. Benchmarks archive
their exact input manifest, and aggregate rejects a different manifest. Only the new plan's
36 timing commands point to the final frozen evidence manifest. There is no need to rerun
completed A/gate jobs merely because the second plan also lists them.

## 6. Run36 complete fixed-sample timing attempts, then aggregate

Run the36 entries with stage `actual fixed-sample in-process benchmark` from
`$Evidence/commands.json`, one fresh process per cell:

```powershell
& $Python -m esci_search.cli operating-grid benchmark --manifest $Frozen `
  --cell-id ACTUAL-CELL-ID --out $Evidence --cpus 14,15 --memory-gib 12 --max-minutes 8
```

Keep unrelated owned work off14/15. On this host these are two SMT threads of one physical
core; describe the measured scope accurately. The unchanged benchmark makes10 warmups plus
the frozen256 ordered requests, retaining266 actual responses. It does not sum stage p95s.
The measurement is local in-process with null acceptance rate, not HTTP/cloud/SLA evidence.
A budget PARTIAL returns0, preserves the incomplete attempt and requires a whole new fixed
sample; do not splice partial timings. Source/asset refusal stops the sequence. Genuine
recorded attempt failures retain null metrics and explicit evidence.

```powershell
& $Python -c $CappedCLI operating-grid aggregate --manifest $Frozen --out $Evidence
```

The aggregate reads dev evidence and recomputes existing statistical/quality functions without
loading a model. It has no CLI budget; reserve a separate CPU/RAM window. Stop a cap refusal
for review. Inspect `selection.json`, not exit0 alone: complete requires36 resolved attempts,
and a complete experimental outcome need not pass quality/timing goals. Selection may remain
null if no admissible point exists. Preserve `sources.json` and the final result SHA.

## 7. Separate final selected A/test and actual-engine requirements

The grid A wrapper owns **dev** namespaces only. Its guide's warning against unwrapped owned
tags should be understood for those dev runs. It does not produce the selected operating
point's label-free A/test pair. Once the actual point is selected, use the existing frozen
student scorer for **test only**, with both precisions sharing the selected complete A proof's
private export, exact cap/K and full-export-derived tag. Recheck/archive that proof and every
private asset before and after the children; do not alter the dev namespace or use a different
tokenizer/export with the same graph bytes.

Derive the actual values from `$Frozen`, `$Evidence/selection.json` and the selected cell's
complete A proof; do not substitute the canonical batch20 model-comparison run.

```powershell
# $PrivateExport = <selected cell.a.proof parent>/export
# $K = selected cell.k; $Tag = actual proof.contract.score_tag
# $Variant/$Seed remain the actual chosen serving checkpoint.
& $Python -c $CappedCLI student score --variant $Variant --seed $Seed `
  --experiment original-hybrid-aug --splits test --export-dir $PrivateExport `
  --batch-size $K --score-tag $Tag --threads 2 --max-minutes 8
& $Python -c $CappedCLI student score --variant $Variant --seed $Seed `
  --experiment original-hybrid-aug --splits test --export-dir $PrivateExport --int8 `
  --batch-size $K --score-tag $Tag --threads 2 --max-minutes 8
```

Repeat only clean PARTIAL until each complete test candidate run/sidecar exists and is checked.
Names must equal the selected paired A/dev names in the test split. This is CPU ONNX, not
canonical CUDA-FP32 bulk scoring. A uses full judged-list candidate order; its TOST does not
substitute for catalog unknown-label equivalence.

The selected FP32/int8 comparison must use the actual served member's weights, length, K and
tag, regardless of whether the canonical primary/twin comparison used HF64/CUDA chunks20.
The actual selected v1 and learned v2 bundles still need full actual-engine B/dev and
label-free B/test `serving-run` production, final selected HTTP rejection/latency evidence,
and the prospective joint family freeze. An int8 common v1/v2 operating point needs the
separate registered v2 robust recheck; otherwise follow the common-FP32 fallback policy.
Grid completion alone does not complete these later requirements or authorize a label read.

## Audit conclusion

No incompatible selector/export/assembly/grid API signature was found in this candidate.
The remaining execution wiring is explicit and manual: finish/check the six canonical pairs,
produce the choice and three exports, fill the standalone request, execute36 assembly workers,
run9 A/18 gate jobs, finalize a new proof-filled manifest, replan36 timings, aggregate, then
produce the selected A/test pair and final actual-engine runs. There is no hidden all-in-one
launcher or proof-finalizer. No command in this checklist has been run by the audit.
