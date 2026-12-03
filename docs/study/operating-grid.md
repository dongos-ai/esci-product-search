# Fixed development operating grid

This runner prepares and checks the prospective 36-point development experiment. No actual
grid, model inference, GPU work or real-label evaluation was run while implementing it. The
original policy and 256-request sample remain byte-identical. The descriptive delete-LTR gap
denominator is recorded before measurements in `results/operating_point_comparison_clarification.json`.

The grid has two upstream states, K10/20/50, deployment lengths32/64/128 and FP32/int8. Every
cell uses the same selected original MarginMSE checkpoint, trained at64 tokens. Extra inference
lengths are deployment ablations. The checkpoint comes from the reviewed
`scripts/select_student_checkpoint.py` receipt; this runner cannot choose a different seed,
target, field template, checkpoint or label fallback.

## Inputs and order of work

Use the root-reviewed receipt `esci-student-checkpoint-selection-v1`, its exact SHA256, and its
declared serving variant/seed/fingerprint. `reason` must equal `choice.fallback_reason` exactly,
including null when the primary distilled model is retained. The receipt reader checks its
identity, canonical CUDA-FP32 backend/tag, three policies, actual chosen summary/weights/recipe
and every listed current source checksum. It refuses sealed-label paths. Receipt completion
does not claim that all24 fits or the serving grid are complete.

Prepare one immutable paired FP32/int8 export per length using existing `student export`.
Build36 immutable bundles with the existing builder: common retrieval/index/query encoder,
fusion, products, clusters and selected weights; toggle the paired LTR stage, K, export length
and precision. No frozen serving/student source changes are needed. Record actual bundle IDs
and manifest checksums. Use the same ONNX query package and upstream assets throughout.

Two complete pre-CE K50 traces may be prepared before the student finishes. A no-CE parent is
accepted only when all later non-CE settings/assets are identical and its explicit TBC template
matches the selected export. The proof removes only CE assets/path, precision and rerank K;
catalog hydration, lexical/dense/query assets, fusion, LTR and cluster bytes stay exact. A source
change that invalidates the frozen trace runtime requires a new trace.

Derive six exact prefixes from those two parents with the existing `trace-prefix derive`.
Run18 paired prefix gates (upstream × K × length). Each gate makes fresh actual selected-K
batches for both precisions. Never truncate K50 predictions to claim K10/K20 measurements.
The independent Protocol A computation needs18 complete dev runs too: K × length × precision.
The new `operating-grid score-a` wrapper delegates each pair to the unchanged
`protocol_a_quantization_gate(..., batch_size=K)`. It snapshots the export privately, owns the
cache namespace and records a full export-bound completion proof. A canonical batch20 run is
usable only when its actual condition is K20 and it has the required export proof.

The operational tag is exactly `operating-grid-x<first20hex of raw export-manifest SHA256>`.
The full SHA remains in cell inputs and execution receipts. Both precisions share it. Different
caps/padding recipes can share identical graph bytes; the frozen writer's older identity alone
cannot distinguish those inputs. The reader requires the exact generated checkpoint/length/K/
precision/tag name, coherent export contract/identity, selected source and tokenizer checksums.
Pre-existing untracked A runs/caches refuse adoption. Canonical `cuda-fp32` names and the frozen
student writer stay unchanged.

Grid catalog quality is derived from the checked prefix scores, sorted by score then product
ID, keeping the entire CE head and every legitimate empty query. It reuses the existing
tie-aware evaluator and cluster map. This saves36 repeated catalog-retrieval passes. Optional
actual `serving-run` files can be supplied and must exactly match those heads and scores.
**The final selected v1/v2 dev and label-free test runs still require the actual engine path.**

## Manifest

Use format `esci-operating-grid-inputs-v1`. Below is the shape of one cell; a valid manifest
contains all36 unique coordinates. Replace placeholders with actual paths/checksums. No example
value below is a measured result.

```json
{
  "format": "esci-operating-grid-inputs-v1",
  "checkpoint_selection": {"path": "ABSOLUTE-RECEIPT.json", "sha256": "ACTUAL-SHA256"},
  "checkpoint": {
    "variant": "distilled", "seed": 2, "experiment": "original-hybrid-aug",
    "training_fingerprint": "ACTUAL-RECEIPT-FINGERPRINT", "reason": null
  },
  "references": {
    "teacher": {"system": "L6-teacher", "sha256": "ACTUAL-SHA256", "sidecar_sha256": "ACTUAL-SHA256"},
    "l4": {"system": "ACTUAL-FROZEN-L4-SYSTEM", "sha256": "ACTUAL-SHA256", "sidecar_sha256": "ACTUAL-SHA256"},
    "bm25_b": {"system": "B-bm25", "sha256": "ACTUAL-SHA256", "sidecar_sha256": "ACTUAL-SHA256"}
  },
  "clusters": {"path": "ABSOLUTE-DUPLICATE-MAP.parquet", "sha256": "ACTUAL-SHA256"},
  "parent_bundles": {"ltr": "ABSOLUTE-NO-CE-PARENT-BUNDLE", "no_ltr": "ABSOLUTE-DELETED-LTR-PARENT-BUNDLE"},
  "cells": [{
    "upstream": "ltr", "k": 10, "length": 32, "precision": "fp32",
    "bundle": "ABSOLUTE-CELL-BUNDLE", "bundle_id": "ACTUAL-24-CHARACTER-ID",
    "bundle_manifest_sha256": "ACTUAL-SHA256", "checkpoint": "ACTUAL-RECEIPT-FINGERPRINT",
    "export_manifest_sha256": "ACTUAL-FULL-RAW-EXPORT-MANIFEST-SHA256",
    "cell_id": "GENERATE-WITH-cell_id",
    "a": {
      "system": "ACTUAL-FULL-GENERATED-A-SYSTEM-NAME",
      "sha256": "ACTUAL-SHA256", "sidecar_sha256": "ACTUAL-SHA256",
      "proof": "ABSOLUTE-COMPLETED-A-PROOF.json", "proof_sha256": "ACTUAL-SHA256",
      "export_manifest_sha256": "ACTUAL-FULL-RAW-EXPORT-MANIFEST-SHA256"
    },
    "quantization": {
      "parent_trace": "ABSOLUTE-LTR-K50-PARENT-TRACE", "trace": "ABSOLUTE-LTR-K10-PREFIX",
      "path": "ABSOLUTE-LTR-K10-L32-PAIRED-REPORT.json", "sha256": "ACTUAL-SHA256"
    }
  }]
}
```

Generate each ID with `operating_grid.cell_id(cell)` after recording its actual bundle ID and
checkpoint fingerprint. It binds upstream, K, length, precision, bundle and checkpoint. Both
upstreams must reference exactly the same18 A conditions. Both precisions must reference the
same paired report per upstream/K/length, all lengths share the same six prefixes, and all
prefixes share one of the two declared K50 parents.

An optional `b` field is `{system, sha256, sidecar_sha256, cache}` for an actual full-dev
`serving-run`. Its final Parquet, sidecar, progress proof and every query JSON/Parquet must
agree; omitted/extra queries, unproved empty queries, fallbacks and altered heads refuse.

The teacher/BM25 references and duplicate-map hash must match the original policy's pinned
development anchors. The L4 reference must be the frozen reproduced L4. The reader recomputes
the teacher and cluster-credit BM25 anchor means to detect a changed development population.
The original anchor JSON files must therefore be available alongside the copied exact policy.

During A preparation, output checksum/proof fields may be null while exact generated system
names and bundle/export inputs are fixed. `score-a` retains initial staging-manifest bytes
privately and returns both completed `runs` records; copy those complete records to both
precisions in both upstream states. PARTIAL is unusable for quality. Filling output checksums
later does not invalidate its recorded execution inputs.

The private owner fixes the initial input-copy SHA and producer origin cell when created;
PARTIAL resume rejects a changed copy. On replay the reader independently reconstructs the
required policy, runtime, model, export, report and both A run/cache closures. Each private
tokenizer/graph asset is protected directly, regardless of entries in the receipt's source
list. A receipt with omitted mandatory sources refuses. Sealed-label roots and the filename
`us_test_qrels.parquet` are rejected before hashing a supplied source path.

Freeze the completed evidence manifest before benchmarking. Each cell archives its exact bytes
and receipt, and later aggregation rejects a different manifest. Use a fresh reviewed campaign
directory for changed inputs; never overwrite a completed selection.

## Commands

These are unexecuted examples from the integrated repository. The managed worktree uses the
existing main-repository environment; it does not install dependencies. Reserve the CPU/RAM
window before real execution, and keep task-owned workloads off the measured SMT pair.

```powershell
$gridManifest = 'C:/Users/researcher/esci-data/artifacts/operating-grid/v1/inputs.json'
$gridOutput = 'C:/Users/researcher/esci-data/artifacts/operating-grid/v1/evidence'
$env:POLARS_MAX_THREADS = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = $env:RAYON_NUM_THREADS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
& ./.venv/Scripts/python.exe -m esci_search.cli operating-grid plan --manifest $gridManifest --out $gridOutput
```

`commands.json` contains argv lists only: nine paired A commands, two parent traces, six
prefixes,18 actual paired catalog gates and36 timing calls. It launches nothing and claims no
completion. `parent_bundles` preserves precomputed no-CE parents; omitting it uses the selected
K50/64/FP32 bundles as parents. Review command paths and actual exported system names. The
existing workers use `--max-minutes 8`; repeat only clean PARTIAL with identical arguments and
stop every refusal/error. A gate's DONE marker means its computation finished, not that its
statistical verdict passed. Record the completed artifact checksums in the final manifest.

One paired A condition runs as:

```powershell
& ./.venv/Scripts/python.exe -m esci_search.cli operating-grid score-a `
  --manifest $gridManifest --cell-id ACTUAL-CELL-ID --out $gridOutput `
  --cpus 8,9 --memory-gib 4 --max-minutes 8
```

This invokes CPU ONNX inference with a native commit cap and two allowed logical CPUs. The
complete returned records include generated names, full raw export SHA, run/sidecar SHA and
execution-proof SHA. A partial call retains its verified private export and ownership proof
for resuming. The reader rechecks numeric shards and the completed receipt. Do not invoke an
unwrapped student scoring command with these owned operational tags.

Run each timing cell in a separate process:

```powershell
& ./.venv/Scripts/python.exe -m esci_search.cli operating-grid benchmark `
  --manifest $gridManifest --cell-id ACTUAL-CELL-ID --out $gridOutput `
  --cpus 14,15 --memory-gib 12 --max-minutes 8
```

The Windows runner enforces the native process-commit cap and exact verified SMT pair, sets
numeric/Rayon threads to2, and uses unchanged `serving.benchmark(..., warmup=10, repeats=1)`.
Its delegating proxy archives all266 actual responses in order, discards exactly ten warmups,
and validates every returned bundle ID. Interrupted samples are retained as separate attempts;
a retry runs the whole fixed sample instead of splicing timings. CPU/wrapper wall includes
archive overhead; pipeline latency uses the unchanged engine's end-to-end total. Stage p95s
are never added. The outer runner verifies affinity; the unchanged benchmark's own enforcement
field describes the library's behavior. Process memory includes validation and engine loading.

After all measured/resolved attempts, run the aggregate in a separately authorized CPU window:

```powershell
& ./.venv/Scripts/python.exe -m esci_search.cli operating-grid aggregate --manifest $gridManifest --out $gridOutput
```

For a bounded manual child, set the same thread environment before imports, use the existing
`loadtest.cap_memory`/`loadtest.pin`, then call `operating_grid_evidence.aggregate`. The aggregate
has a fixed36-cell input and compacts paired caches to IDs/norms/scores. It performs no model
inference. Do not start it alongside a constrained-memory training/load process without a
resource window.

The official timing manual API is `configure_resources([14,15],12)`, then
`benchmark_manifest(manifest_path, cell_id, output, max_minutes=8)` in one child process. This
checks the selected receipt before calling the lower-level benchmark wrapper.

## Decisions and limits

Aggregation captures and parses identical run/cache bytes, verifies full dev coverage and
current code/runtime/model/template/batch identities, reconstructs numeric paired arrays, and
recomputes A NI/TOST plus the existing catalog quantization metrics. A consistently edited
report boolean cannot override those observations. Private prefix/export namespaces must match
the exact trace and export proof. Source changes stop publication.

The A margins are dimensionless full-list nDCG. The catalog robust screen uses its independently
registered plain-product raw-DCG margin; endpoint proxy TOST remains descriptive. Cluster-credit
DCG lower/upper means govern catalog selection goals. Every int8 point must pass both mandatory
quantization screens even in an experimental fallback. Teacher/L4 and catalog quality goals,
the timing screen and the exact global-max/tie order follow the original policy.

`selection.json` is complete only after36 unique resolved attempts. Pending, failed and refused
points have null metrics; resolved failures carry actual attempt evidence. Selection uses only
measured admissible cells, and an incomplete grid has no selected winner. Failed goals remain
visible through `selection_kind`; a completed grid is not a passing deployment goal or final
project completion. `sources.json` records protected source hashes, and its checksum is bound
by the selection report.

Delete-LTR output includes18 same-K comparisons and six nearest observed pairs with common
length/precision. The symmetric gap is `abs(a-b)/mean(a,b)`, labeled matched latency only at
≤10%. It never interpolates quality. These repeated dev screens and the256-request in-process
sample are selection diagnostics, with no HTTP acceptance or cloud SLA claim. Each cell's
`acceptance_rate` is null. Final HTTP rejection/conditional-latency evidence and the selected
actual-engine dev/test runs remain separate requirements before the final family freeze.

Synthetic verification covers selection edge cases, partial/failed outcomes, exact request
capture, altered/rehashed reports and cache contracts, receipt/source drift, selected-K batches,
empty queries and a complete small artifact roundtrip using existing frozen writers and stats.

The final required-input check additionally rejects missing, null or malformed checkpoint
receipt hashes before reading the receipt. Internal unpinned captures and pending A/quantization
output fields keep their separate roles. The focused suite now passes114 tests under a native
2-GiB cap, two numeric threads and affinity8–11; nine new negative cases cover this guard.
Independent source review confirmed the seven-line change and unchanged frozen trainers.
The final focused suite passed105 tests in93.08s with two numeric threads, logical affinity8–11
and a native2GiB cap (peak private commit150,425,600bytes); Ruff passed. This is synthetic
implementation evidence, not a measured operating grid or final deployment result.
