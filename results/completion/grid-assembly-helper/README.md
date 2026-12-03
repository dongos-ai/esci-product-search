# 36-cell bundle assembly handoff

Task-owned helper, outside `src/` and `scripts/`. It is excluded from the frozen research
source set, and records its own bytes plus input/runtime-source hashes in every assembly
plan/build receipt. No actual selection, export, bundle build, labels or measurements ran
during implementation. The tests use metadata-only temporary fixtures and a fake bundle API.

The original declared parent/prefix receipts are:

- `results/completion/v1-pre-ce-parents.json`
- `results/completion/v1-pre-ce-prefixes.json`

The selected-checkpoint receipt and all three completed paired exports must exist before
planning. Missing inputs return exit3 and produce no36-cell substitute. Invalid inputs return
exit2. No checkpoint/seed/field-template choice or statistical gate is made by this helper.

Required input hashes are strict64-character lowercase hexadecimal SHA256 strings. Selection,
parent/prefix declarations, all three export manifests, and each reference run/sidecar are
validated before any referenced input is opened. Explicit null, missing, boolean, uppercase,
nonhex and wrong-length pins refuse; a non-executable draft request must not be sent to the
helper. Nested parent/prefix manifest hashes also cannot disable verification with null.
Internal metadata observation omits the optional checksum argument; explicitly passing null
is rejected. This is separate from the intentional null future A/quantization/proof fields in
the initial staging output.

## Request

Create a request JSON from the shape below. Every checksum must come from the actual file.
`request.example.json` is a copyable placeholder template and intentionally cannot run until
its required paths/checksums are replaced with actual inputs.
The paths are placeholders, not ready inputs. `runtime_repo` must be the reviewed integrated
checkout containing the ONNX-query serving path and the operating-grid modules. Do not use
the still-frozen original checkout before root integrates those sources.

```json
{
  "format": "esci-grid-assembly-request-v1",
  "runtime_repo": "ABSOLUTE-INTEGRATED-REPOSITORY",
  "data_root": "C:/Users/researcher/esci-data",
  "python": "ABSOLUTE-EXISTING-VENV/Scripts/python.exe",
  "selection": {"path": "ACTUAL-student_checkpoint_selection.json", "sha256": "ACTUAL-SHA256"},
  "parents": {"path": "ACTUAL-v1-pre-ce-parents.json", "sha256": "ACTUAL-SHA256"},
  "prefixes": {"path": "ACTUAL-v1-pre-ce-prefixes.json", "sha256": "ACTUAL-SHA256"},
  "exports": {
    "32": {"path": "ACTUAL-PAIRED-EXPORT-DIRECTORY-L32", "manifest_sha256": "ACTUAL-SHA256"},
    "64": {"path": "ACTUAL-PAIRED-EXPORT-DIRECTORY-L64", "manifest_sha256": "ACTUAL-SHA256"},
    "128": {"path": "ACTUAL-PAIRED-EXPORT-DIRECTORY-L128", "manifest_sha256": "ACTUAL-SHA256"}
  },
  "references": {
    "teacher": {"system": "L6-teacher", "sha256": "ACTUAL-DEV-PARQUET-SHA256", "sidecar_sha256": "ACTUAL-JSON-SHA256"},
    "l4": {"system": "L4-readme-s2", "sha256": "ACTUAL-DEV-PARQUET-SHA256", "sidecar_sha256": "ACTUAL-JSON-SHA256"},
    "bm25_b": {"system": "B-bm25", "sha256": "ACTUAL-DEV-PARQUET-SHA256", "sidecar_sha256": "ACTUAL-JSON-SHA256"}
  },
  "bundle_output": "ABSOLUTE-REVIEWED-BUNDLE-OUTPUT-DIRECTORY",
  "gate_output": "ABSOLUTE-FUTURE-PAIRED-GATE-REPORT-DIRECTORY"
}
```

Reference sidecars are taken from `<data_root>/runs/{A|B}/dev/<system>.json`, with the exact
declared hashes. No alternate L4 median is inferred. The helper reads only sidecar metadata
while planning; staging streams numeric run hashes without parsing predictions or labels.

## Execution after review

Using the existing reviewed Python environment, invoke the helper by its absolute path:

```powershell
$env:PYTHONPATH = Join-Path $runtimeRepo 'src'
& $python $helper plan --request $request --out $assemblyDirectory
```

`plan.json` holds exactly36 deterministic task IDs and explicit argv arrays. It pins the
original request and rederives the same plan on every build/stage replay, so manually changing
and rehashing a plan cannot replace an unchanged request's assets or output. Source additions,
deletions and changed metadata are detected through rederivation and current byte checks.
Plan/stage import only standard-library modules. Both upstreams use one selected checkpoint,
the same three exports and the same18 A inference conditions.

Review the task list, then run one task argv in one fresh subprocess per resource window.
The helper never spawns all36 builds or retains36 engines in one process:

```powershell
& $python $helper build-one --plan $planPath --task-id ltr-k10-l32-fp32
```

Each actual worker hides CUDA, sets numeric/Rayon threads to2, enforces/readbacks a native
12-GiB process-commit cap and affinity0–13, then requires at least14GiB free physical memory
before loading the bundle API. Low memory returns `waiting_memory`/exit3 without an engine
or completed receipt. It does not wait, retry, kill other tasks or modify the GPU ledger.
Retry only clean `waiting_memory` or genuinely missing upstream inputs with the identical
request/plan. An actual build failure, validator refusal or changed-source error stops the
sequence for root review; do not broaden inputs, adopt partial assets or loop on a refusal.
`build_bundle` has no cooperative deadline; one build is indivisible and no wall-time bound
is claimed. Keep the resource window through its atomic publication.

The worker uses the existing full selected-training validator, paired-export validator and
`serving.build_bundle` exactly once for an unfinished coordinate. Arguments come from its
actual parent: lexical index, dense index, query encoder, fusion selection, optional LTR,
retrieve/fuse depths; only selected scorer, K and precision vary. `verify_bundle` checks the
actual asset bytes before and after construction. The resulting non-CE settings and complete
asset map must equal the parent after removing only CE assets, precision and rerank K. Thus
products, raw graph/query assets, cluster map, fusion and LTR model/sidecar bytes stay exact.
The copied scorer manifest and full graph/tokenizer asset map must match the raw export.

`receipts/<task-id>.json` appears only after those checks and a final input/source recheck.
It binds the plan identity, coordinate, source hashes, actual bundle ID/manifest SHA, raw export
SHA and enforced resources. Completed reuse verifies the current bundle assets without calling
the builder or loading an engine. Atomic create permits identical publication and refuses a
different existing receipt. Builder failures retain the existing builder's diagnostic staging
directory; this helper performs no cleanup or automatic retries.

## Input staging after all36 actual builds

```powershell
& $python $helper stage --plan $planPath --out $stagingManifest
```

This is the **initial staging** manifest. Staging requires all36 complete matching build
receipts and current bundle/scorer metadata.
It emits `esci-operating-grid-inputs-v1`, including actual bundle/export checksums,
`operating_grid.cell_id`-compatible identities, exact raw-manifest `operating-grid-x...` A tags,
the six prefix/two-parent records, explicit dev references and the copied cluster-map identity.
A run/sidecar/proof checksums and paired quantization-report checksums remain null. No metric,
gate verdict, timing or measured/completed-grid status is invented.

Staging rechecks small metadata and receipts rather than rehashing every large bundle asset;
the actual worker and subsequent reviewed grid consumers perform those full asset checks.
This local receipt system is not a signed attestation against fabrication of every input.
Use the reviewed grid `plan`/A/prefix-gate/benchmark producers for later measurements. Those
commands and any final selection remain outside this helper. Freeze completed evidence under
a separate new immutable manifest path after the actual proof records are populated, before
benchmarks. Root owns that final filled manifest. `assemble_grid.py` never updates proof
placeholders or replaces initial staging in place; the metadata-only finalizer below can
populate a new manifest from completed, explicitly pinned records.

## Finalize checked metadata after A scores and catalog gates

`finalize_evidence.py` reduces transcription of36 cells after the nine paired `score-a`
computations and18 paired catalog gate computations finish. It makes no scientific choice,
generates no scores and changes no verdict. All nine A proofs must retain the exact same
initial staging bytes: leave the helper's staging file immutable while those jobs run.

Its request is `esci-grid-evidence-finalization-request-v1` with:

- `staging: {path, sha256}` for the actual initial staging manifest;
- `a_scores: [{path, sha256}, ...]` with exactly nine complete CLI result JSON files under
  the quality output's `a-scores` directory;
- `catalog_gates: [{path, sha256}, ...]` with exactly18 complete paired report JSON files
  at the paths already declared in staging.

Every pin must be an actual64-character lowercase hexadecimal SHA256. Missing, null,
duplicate, aliased, partial or mismatched records refuse before a new output is published.
The finalizer checks the assembly/selection metadata, producer source identity, actual A
origin/copy/private-export/run-sidecar metadata, full raw export identity and selected-K
paired prefix/private-export metadata. Each A pair fills four cells; each catalog report
fills two precision cells. False gate verdicts are accepted and preserved without re-ranking.

Root may assemble the request without transcribing condition mappings. After checking each
worker actually finished, hash the nine A results and the18 paths from FP32 staging cells:

```powershell
$stage = Get-Content -LiteralPath $stagingManifest -Raw | ConvertFrom-Json
$aRecords = @(Get-ChildItem -LiteralPath (Join-Path $qualityOutput 'a-scores') -Filter '*.json' |
  Sort-Object Name | ForEach-Object {
    @{path=$_.FullName; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
  })
$gateRecords = @($stage.cells | Where-Object precision -eq 'fp32' | ForEach-Object {
    @{path=$_.quantization.path; sha256=(Get-FileHash -LiteralPath $_.quantization.path -Algorithm SHA256).Hash.ToLowerInvariant()}
  })
$finalization = @{
  format='esci-grid-evidence-finalization-request-v1'
  staging=@{path=$stagingManifest; sha256=(Get-FileHash -LiteralPath $stagingManifest -Algorithm SHA256).Hash.ToLowerInvariant()}
  a_scores=$aRecords
  catalog_gates=$gateRecords
}
$finalization | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $finalizationRequest -Encoding utf8
& $python (Join-Path (Split-Path $helper) 'finalize_evidence.py') `
  --request $finalizationRequest --out $NEWFrozenManifest
```

Use an output that does not exist. Even an identical existing output is refused. Source
mutation, a different selection/export/K/proof, a protected output location or an incomplete
condition set also refuses. The CLI prints the actual new file SHA and status
`populated_pending_core_validation`. Standard-library JSON/source I/O only is used: no model
or core execution modules import, no numerical run/cache data or qrels are opened, and no
statistics are recomputed. Metadata presence is not a full numeric/asset/coverage attestation.

**Regenerate the grid command plan against the new manifest before timing:**

```powershell
& $python -m esci_search.cli operating-grid plan --manifest $NEWFrozenManifest --out $timingOutput
```

Run only that new plan's36 timing commands. The old plan points at initial staging and must
not be used for final timings. The existing core aggregate remains authoritative for actual
numeric cache/model bytes, full populations, source/runtime coherence and scientific gates.

Finalizer verification receipt:21 synthetic tests passed in22.76s under a native1GiB process
commit cap, affinity6–7 and two numeric threads. Fresh free physical RAM was4,497,399,808bytes;
measured peak private commit was37,429,248bytes. Ruff passed. Tests cover all36 mappings,
preserved false verdicts, strict pins before input reads, duplicates, wrong recipes/exports/
receipt aliases/prefix K, immutable output refusal and source drift at publication. Import
and file-open guards forbid model/array/dataframe imports and non-metadata reads during the
finalizer call. The explicit-null capture regression was watched RED before its sentinel fix.
Root's source review found no blocker. No real finalization, model, grid or label job ran.

## Synthetic verification

Run the focused test with the integrated grid source, or the isolated grid worktree until
integration, on `PYTHONPATH`. Tests use a native1-GiB cap, two threads and CPUs6–7.37
tests passed in7.85s, including the actual current grid metadata reader and pure identity/name
helpers, resource gating, changed inputs, self-rehashed plan refusal, all36 receipt coverage,
post-build source mutation, parent product/LTR-sidecar identity and single-build reuse. The
actual bundle/model API is replaced only in the worker-boundary fixture. Ruff is checked
separately. These tests establish no empirical export, inference, retrieval or latency result.
The six explicit-null acceptance regressions and20 failfast/type/direct-reader cases were
watched RED before the fix, then passed. No core grid source or generic Snapshot semantics
were changed by this helper correction; pending measurement placeholders remain allowed.

For the implementation check, `PYTHONPATH` was
`C:/Users/researcher/.codex/worktrees/esci-operating-grid/src`. The runtime CLI/test environment
must instead point to the chosen integrated `runtime_repo/src` when root executes the handoff.
Root independently reviewed all helper code, API signatures and actual parent/prefix metadata
and found no blocker. No actual helper plan or build was run on the real inputs.

## Producer-specific JSON identity correction

The first real assembly-plan attempt refused the valid selected student summary because the
helper had applied its default-spaced JSON digest to a student recipe. Frozen
`student._digest` uses compact JSON (`sort_keys=True, separators=(',', ':')`). The synthetic
fixtures had used the helper's spaced encoding and therefore masked this integration error.
The refused plan produced no model or inference result.

The correction adds a separate `student_digest`; the existing `digest` remains unchanged.
The complete audit of identity boundaries is:

| Identity | Frozen producer | Encoding used by completion helpers |
| --- | --- | --- |
| Student training fingerprint | `student._digest`, called by training | Compact |
| Paired student export identity | `student.export_onnx` via `student._digest` | Compact |
| Parent/prefix serving trace identity | `serving_trace_prefix` via `student._digest` | Compact |
| Prefix-gate private input identity | `serving_trace_prefix._gate_inputs` via `student._digest` | Compact |
| Checkpoint-selection receipt identity | `select_student_checkpoint.py` | Default spaced |
| Bundle identity | `serving.bundle_identity` | Default spaced |
| Grid/upstream/cell identities and A-proof namespace | `operating_grid.digest` | Default spaced |
| Assembly plan/build receipt identities | This helper's existing `digest` | Default spaced |

Only the three assembly validation calls and the finalizer's two trace/private-input calls
switch to compact encoding. A-proof identities, full raw manifest hashes, source hashes,
selection rules, cell mappings, request checksum/null guards and immutable-publication
semantics stay as before. The ANN completion helper uses controller/selection identities
from spaced producers, so its frozen bytes do not change.

The regression tests first observed both errors at the recipe boundary: a correct compact
recipe was refused, while a self-consistent wrong-spaced training summary and selection
receipt was accepted. Tests then observed the compact prefix, export, finalizer trace and
private-gate identities being refused before each corresponding correction. Their retained
`*-digest-red.log` files record those failures. Fixtures now use the actual producer's
encoding; a separate golden test binds both encodings to literal minimal JSON byte hashes
and the real frozen `student._digest` / `operating_grid.digest` functions. Wrong-spaced
rehashed recipe, prefix and export metadata must refuse. The original strict-pin and
explicit-null regressions remain in the focused suite.

After the correction, both focused files passed: **63 tests in 35.16s**, under an enforced
native 1-GiB process commit cap, CPUs 6–7, two numeric threads and hidden CUDA. Peak private
commit was 104,865,792 bytes and peak working set 79,601,664 bytes. The combined harness wall
time was 35.488s. `student-digest-green.log` and `student-digest-ruff.log` retain the actual
returned output; Ruff passed for the two helpers and both focused test files. This was a
synthetic metadata-only check, with no model, real assembly plan/build, Parquet, qrels, GPU
or quality evaluation. Existing training/export/selection receipts and core source files
were not edited. The corrected helper is pending root's independent review before another
real plan attempt.
