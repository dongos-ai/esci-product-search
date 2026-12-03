# Bounded learned-retriever CPU controller

Implementation plan, AI-agent written. No empirical jobs have run under this controller.

- [x] Archive/pin source and exact retriever-policy bytes before resource waiting.
- [x] Serialize CPU-only bounded workers: HNSW8 offline threads, all query/model/search2;
  native12/8-GiB commit caps,14/10-GiB free-RAM gates and affinity outside14/15.
- [x] Verify each registered full fit and completed GPU embedding before index/calibration;
  preserve existing same256-query ANN gate and fixed fusion. Missing inputs remain pending.
- [x] Obtain one separately recomputed B10000 report receipt per fit, then apply the unchanged
  `select_quality` arithmetic to all nine exact checked reports with matching baselines.
- [x] Produce selected train/test dense/fused candidates and validate the existing HF query
  package/source record. No train-B, student fitting, GPU operation or held-out judgments.
- [x] Test source drift, missing inputs, partial workers, resource configuration, corrupt
  receipts/reports and exact original selection equivalence; request independent review.

Index/retrieve/fuse use existing cooperative budgets. Calibration/report are indivisible
existing APIs:8 minutes is a cooperative target with30-second serialization grace, not a
hardwall guarantee. A completed call exceeding that window is recorded `needs_granularity`
and stops scheduling; no automatic hardkill/retry loop or false complete claim is allowed.
Root must review/extend bounded API granularity before another attempt at that blocked stage.

Selection deliberately does not call the all-nine `select_fits` recomputation in one child.
Each report is created, then separately recomputed with `report_fit(B=10000,
verify_existing=True)`. Its source-bound receipt pins exact output/input bytes. Final selection
rechecks those records/current trusted artifact closures and calls the original pure selection
helper. The report must disclose this procedure; it does not claim a simultaneous all-nine rerun.

The reviewed cache-fix module/test were copied byte-exact from `esci-retrieval-cache-review`:
module SHA`babb4d9fbf86ed9c6da0ff276094b13d54b2ebfbfc018290ece3a0c04088faea`,
test SHA`c1d5b2c9bb6efa7ae6c30f6115182fcb7dc5e806cca1a20a84a73b0fa28eb30d`.
No mathematical routine or original running checkout is edited; the reviewed cache fix is
the byte-exact exception copied above.

## Invocation after review and upstream completion

From the integrated checkout, using its existing reviewed environment:

```powershell
.venv/Scripts/python.exe scripts/run_retriever_cpu_block.py --directory results/completion/retriever-cpu-v1 --max-children 1 --child-minutes 8 --wait-minutes 0
```

Repeat the same directory and arguments for resumable progress. A block defaults to one
child; up to64 may be explicitly requested. Memory waiting is bounded to the requested
0–360 minutes. Source/policy capture happens before waiting. This controller does not claim
a hard total wall-time limit: existing unbudgeted calibration/report calls may overrun their
cooperative target. No real calibration, report, selection or candidate job was launched
during implementation. Only `--help` is safe before the intended empirical resource window.

There are exactly60 planned stages: index, calibrate, dev dense, dev fixed fusion, report
creation, report recomputation for each of nine fits; one joint selection; selected dense and
fusion train/test runs; and a selected local HF query-package/source-record check. The GPU
embedding producer already creates the local query package. It is reused/validated, not
replaced by the base model. A completed embedding whose package is missing is corruption.

HNSW workers use logical CPUs0–7 with8 offline construction threads. Other workers use
CPUs6–7 and two numeric/model/search threads. Both omit14/15. These masks describe logical
CPU placement, not dedicated physical-core isolation. Every worker enforces/readbacks a
native Windows process-commit cap before numerical imports and checks free physical RAM
again. The environment hides CUDA and forces local/offline model lookup. No GPU lock or
ledger is claimed because no GPU command exists in this schedule.

## Exact selection correspondence

| Existing `select_fits` step | Controller equivalent |
| --- | --- |
| `_calibrated_context` for each fit | Same function; current full-fit, model, index and ANN gate binding |
| Read report; require format/split/fit/policy/identity/code/artifact closure and both B=10000 | `selection_from_checked` applies those exact fields to captured report bytes; `_report_artifacts` derives current trusted paths |
| Recompute `report_fit(...verify_existing=True)` inside all-nine loop | Each fit has a separate completed `verify` stage and exact report-byte receipt; selection checks those receipts and all artifact hashes |
| Same zero-shot-dense baseline plus query/qrels/count/gain population across fits | Same identity over `baseline` and `population` fields |
| Build entry from fit, plain/clustered dense metrics and report identity/hash | Same entry keys; fusion is not selected |
| `select_quality`, then `_identity` and `_json` | Unchanged pure helper, same digest and the actual `retrieval_dense._json` writer |

The unit fixture's complete output equals the existing pure selector's output, including
three-seed means,1e−12 tie handling, fixed arm order, median seed and all descriptive procedure
evidence. No test or held-out metric enters choice. Different checkpoint/data/source bytes
refuse instead of inheriting a prior receipt.

## Receipts, refusal and missing inputs

`source-closure.json` and `runtime-source/` retain exact source/policy bytes. Stage receipts
under `receipts/` contain source identity, task/context and actual input/output file hashes.
Required paths are derived from the registered task and current manifests rather than a
receipt's arbitrary claim. Sealed paths are refused before reading. Hashes may be deduplicated
only inside one `done_keys` snapshot. Every before/after-child snapshot rehashes actual bytes,
including same-size writes with restored Windows mtime and creationtime. No stat-only cache
crosses a worker boundary; this deliberately costs graph I/O. Run and sidecar digests come
from the same captured buffers checked together. Inputs and outputs are rechecked before
any completed receipt is issued. The parent is pinned to logical CPUs6–7 before large hashing.
Calibration and train/dev retrieval pin `us_train_dev.parquet`; test retrieval pins the
label-free `us_test_candidates.parquet`. Fusion also pins its actual dense and BM25 numeric
files/sidecars, frozen v1 selection JSON and duplicate-map bytes. These paths are required
on receipt replay, so removing a dependency and rehashing a receipt cannot hide its change.

Report/verification readiness additionally derives the full `_report_artifacts` closure from
the current validated fit and calibrated graph, including dev numeric runs, baselines,
prepared population, frozen fusion/map and evaluation sources. It does not trust the paths
declared inside a saved report. Selection requires all nine exact dev reports, their separate
verification receipts and those receipts' required inputs. Each replay reconstructs the
same pure nine-report selection and compares the complete persisted JSON and receipt context.
Rehashing an edited arm/seed choice cannot replace that computation. Downstream scheduling
uses the captured recomputed choice, without rereading a mutable selection path. These are
local integrity/provenance checks, not a signed attestation against arbitrary fabrication of
every artifact and receipt. They do not repeat the B10000 evaluation on each replay.

`progress.json` distinguishes partial work, waiting inputs, waiting RAM and complete CPU
follow-up. Exit0 is not a readiness substitute. The last completed stage may produce an
artifact before a controller interruption; its worker is never abandoned in the background,
and existing atomic worker caches are reused. Source additions/deletions/changes refuse.

An ANN gate/method/worker refusal writes `refusal.json`; an observed8-minute+30-second overrun
writes `needs-granularity.json`. Both stop automatic scheduling and are preserved on the next
invocation. They do not become completed receipts. Root must review the actual limitation
and choose a separately reviewed recovery/new run directory; the script offers no tolerance
relaxation, extra grid or repeated hardkill loop. Partial budgeted workers and memory drops
remain retryable in the same directory.

Independent source review and regression fixes are complete. The original report candidate files
remain byte-identical to the previous handoff. Synthetic tests run on CPUs6–7 under1GiB;
neither these tests nor the copied cache tests establish empirical full-catalog readiness.

Current verification:36 controller tests passed, including review regressions for captured
output bytes, output postchecks, stat-preserving changes across workers, parent pin order,
query/fusion input closure, rehashed selection edits, missing report dependencies, captured
selection use, memory drops and the exact60-stage schedule. The combined
controller/cache-fix/evaluation/reporting suite passed153 tests in11.62 seconds under a native1-GiB cap;
one existing test skipped for absent `prereg/prereg.yaml`, and the actual tiny-model roundtrip
was deliberately deselected. Ruff and CRLF-aware Git whitespace checks passed. A real
published anchor aggregate was reused only under root's earlier explicit authorization.
No actual controller worker, model, full-catalog calibration, CUDA or held-out-label job ran.
