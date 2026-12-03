# Selected learned ONNX query: registered ANN probe

Prepared for a future authorized CPU run. No learned model, index or Parquet job was run while preparing this helper. It follows the executed base wrapper's exact-vs-HNSW procedure, using the current core validators for the selected learned pair. It does not replace the original HF calibration.

The helper is `results/completion/learned-query-ann.py`. Its default action checks small metadata and the pinned source closure; only `--execute` imports numerical APIs or loads the query encoder/index. There is no retry loop, GPU use, quality evaluation, seed selection, or serving-setting update. A postponed run has exit code 3 and writes no output. Refusal is exit 2; a measured failed ANN gate is exit 1.

## Required inputs

Supply one JSON request with exactly these keys. This is a non-executable outline: replace every path and hash placeholder with reviewed actual values before hashing the request. Every declared SHA must be 64 lowercase hexadecimal characters; null and omitted checksums refuse.

```json
{
  "format": "esci-learned-query-ann-request-v1",
  "repo_root": "C:/ABSOLUTE/esci-search",
  "data_root": "C:/ABSOLUTE/ESCI_DATA",
  "training_directory": "C:/ABSOLUTE/SELECTED_FULL_FIT",
  "wrapper_sha256": "ACTUAL_HELPER_SHA256",
  "out": "C:/ABSOLUTE/esci-search/results/query_onnx_selected_learned_ann.json",
  "source_closure": {
    "path": "C:/ABSOLUTE/CPU_CAMPAIGN/source-closure.json",
    "sha256": "ACTUAL_COMPLETED_CPU_CAMPAIGN_SOURCE_CLOSURE_SHA256"
  },
  "selection": {
    "path": "C:/ABSOLUTE/esci-search/results/retriever_finetuned_selection.json",
    "sha256": "ACTUAL_VALIDATED_NINE_FIT_SELECTION_SHA256"
  },
  "parity": {
    "path": "C:/ABSOLUTE/esci-search/results/SELECTED_LEARNED_ONNX_PARITY.json",
    "sha256": "ACTUAL_PASSING_NUMERIC_PARITY_REPORT_SHA256"
  },
  "frozen_sample": {
    "path": "C:/ABSOLUTE/esci-search/results/retriever_prospective_selection.json",
    "sha256": "ea3c235cae2793971fdb2203101017b61bea60c064e59d2d5ed5d13aa941b618"
  },
  "query_source": {
    "path": "C:/ABSOLUTE/ESCI_DATA/prepared/us_train_dev.parquet",
    "sha256": "ACTUAL_REGISTERED_TRAIN_DEV_SHA256"
  },
  "index": {
    "path": "C:/ABSOLUTE/SELECTED_LEARNED_DENSE_DIRECTORY",
    "manifest_sha256": "ACTUAL_SELECTED_DENSE_MANIFEST_SHA256"
  },
  "reference_source": {
    "path": "C:/ABSOLUTE/SELECTED_FULL_FIT/query-encoder",
    "manifest_sha256": "ACTUAL_ORIGINAL_HF_QUERY_MANIFEST_SHA256"
  },
  "onnx_package": {
    "path": "C:/ABSOLUTE/SELECTED_LEARNED_ONNX_DIRECTORY",
    "manifest_sha256": "ACTUAL_CONVERTED_ONNX_MANIFEST_SHA256"
  }
}
```

The source closure must be the structured `source-closure.json` from the existing CPU retriever campaign, with current `src/`, `scripts/` and prospective policy hashes. A source change, addition or deletion refuses. This completion-only helper is separately pinned by its own SHA and the externally supplied request SHA. The selected receipt must already have been checked by the CPU campaign; the helper checks its identity, exactly nine declared arm/seed entries, the unchanged pure dense selection rule, and the selected fit's actual full training/index/calibration context. It does not rerun the nine dev quality reports.

The learned HF query package must already exist. The selected index's `encoder-source.json` must retain its original HF `query_package_identity` and matching index ID. The ONNX package must validate against that exact HF parent and learned encoder contract. The helper reuses `retriever_evaluation._calibrated_context`, `dense_query.validate_local_package`, `query_onnx.validate_package` and `serving._query_source`; it never substitutes a base encoder or overwrites source records. Existing package readiness is a prerequisite, not a request to export a missing package.

The prior numeric parity report must come from the existing query-ONNX parity command, with its adjacent `<report>.vectors.npz` proof intact. The helper checks its exact source/package/code/query contract and recomputes the proof's statistics with the original `query_onnx._comparison`. It loads no reference HF model and performs no new parity inference. The parity sample (64, 128 or 256 dev queries) is distinct from the registered ANN probe, which always uses the original 256 explicit IDs and actual text-row digest.

## Commands

Use the original project venv. After filling a separate request file, calculate its SHA from its actual bytes and pass that literal value:

```powershell
& .venv/Scripts/python.exe -B -P results/completion/learned-query-ann.py `
  --request C:/ABSOLUTE/learned-ann-request.json `
  --request-sha256 ACTUAL_REQUEST_SHA256
```

That command checks small metadata and current source files, writes nothing, and reports `metadata_checked_not_executed`. It does not establish numerical or full-asset readiness. For the actual authorized probe, use the identical request and add `--execute`.

Execution enforces a native 12-GiB process commit cap, affinity logical CPUs 0–13, numeric/Rayon/Polars threads 2, offline local-only HF access, and hidden CUDA before numerical imports. It checks at least 14 GiB free physical RAM before runtime validation, then checks again after full source/package/index/input hashing immediately before the large encoder/index allocations. Insufficient RAM postpones; it does not wait or kill another process. Run in a fresh process; the process exits after this single probe.

Only the `role`, `query_id`, and `query` columns are projected from the frozen train/dev Parquet. `calibration_queries` binds the original 256 IDs to the registered text digest. `retrieval_dense.calibrate_ann` evaluates only the frozen efSearch grid 500/750/1000/1500/2000 at k=500, with mean recall target .95 and its existing exact/tie-credit method. It receives no output path, so it cannot replace `ann-calibration.json`.

## Read the new output

The requested output must be a new separate JSON under `repo_root/results`; existing files and protected input trees refuse. Publication creates a new file atomically. Source and captured asset hashes are checked again before publication.

Inspect `recall_gate_passed`, `minimum_passing_ef_search`, all `settings`, the original `paired_hf_ef_search`/`paired_hf_recall`, and `ready_for_unchanged_pairing`. `paired_hf_recall` is this run's **ONNX-query recall at the original HF-paired efSearch**, not the historical HF-query recall. If ONNX's minimum passing efSearch differs from the HF-paired value, the helper records that difference and makes no setting change. A passing recall gate alone does not authorize declaring the original learned LTR/fusion pairing unchanged. A failed gate has `status: failed_ann_gate`; the core best-effort fallback is never presented as a passing minimum.

The output records exact query IDs, source/request/helper/asset hashes, package and selected-fit identities, actual thread/provider readbacks, native memory counters, and elapsed time. ANN timing covers warm in-process search only, excluding encoder, HTTP, queueing and cold load. It establishes no relevance benefit or service SLA.

## Preparation checks

```powershell
& .venv/Scripts/python.exe -B -P results/completion/learned-query-ann.py --self-test
& .venv/Scripts/ruff.exe check results/completion/learned-query-ann.py --output-format concise
```

The seven stdlib-only tests cover argument defaults, strict checksums, no-write argument checks, protected/previous outputs, the low-memory no-runtime-import boundary, failed-validation exit status, and cap/affinity/CUDA/thread enforcement with a fake resource helper. The exit-status regression was observed failing before its fix. These tests do not load NumPy, models, indexes, Parquet, labels or CUDA, and they do not establish actual learned ANN recall. Independent source review is required before the real run.
