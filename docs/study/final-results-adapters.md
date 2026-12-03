# Final aggregate report adapters

Implementation plan and guide. AI-agent written; no new measurements are supplied here.

The report keeps the existing static layout, local DejaVu fonts, colors and source snapshots.
It reads aggregate JSON only. Statistical tests, training, sealing and run producers remain
unchanged. A recorded negative result completes an experiment without becoming a passed gate.

## Plan

- [x] Test actual synthetic confirmatory output, primary/secondary Holm decisions, power,
  retained gain, four gain tables, dev-to-test shrinkage and served-export role separation.
- [x] Add aggregate-only page adapters, explicit pending states, full 24-fit context and
  conservative completion checks. Keep original canonical CUDA/CPU scores separate from exports.
- [x] Test and implement the agreed 36-cell operating-point adapter and standalone Matplotlib
  PNG/SVG figures. Plot measured cells only; show refused/failed cells and their reasons.
- [x] Run bounded focused tests/Ruff, regenerate synthetic complete/pending QA pages, inspect
  desktop/mobile, request independent review, and leave integration to root after its controller exits.

## Inputs

Existing defaults remain: `results/completion/evaluation.json`, `results/research_campaign.json`,
`results/hybrid_full_dev.json`, `results/augmented_ltr_dev.json` and the baseline HTTP/precision
aggregates already used by the generator. New adapters consume `results/confirmatory/family1.json`,
`results/confirmatory/family2.json`, `results/power.json` and
`results/operating_point_selection.json`. They never call the evaluator or open sealed metrics.
Family schemas are taken from `confirmatory.evaluate_family` and exercised with its synthetic
fixture. Primary clustered catalog credit and plain catalog sensitivity stay distinct.

`results/final_registration_summary.json` has format `esci-registration-summary-v1`, the exact
`prereg_sha256`, `roles`, `selected_seeds`, `dev_trial_counts`, and
`joint_registration_git_commit`. Role-specific trial counts are displayed separately from
the 24 student and 9 retriever training attempts. Missing values remain unrecorded.

`results/completion/status.json` may provide `final_http.evidence` and `final_bundle` with
`bundle_id`, `path`, `branch`, and `serving_system`. The final HTTP aggregate must match that
actual final bundle, which can be a learned branch with a different bundle ID from the v1 grid.
Historical baseline HTTP remains separate. The report never loads either bundle or a model.

## Completion and checked receipts

Completion requires all three teacher, 24 student and nine retriever complete fit records;
unique registered arm/recipe/seed groups; F1.1–F1.8 and F2.1–F2.2; the same joint-registration
and qrels byte identities in both families; a resolved grid; the actual final HTTP/bundle pair;
the registration summary; and all eight stages below. A failed quality goal does not block
experiment completion. A failed method prerequisite does.

Required stage IDs are `hybrid_retrieval`, `augmented_ltr`, `error_review`,
`teacher_quality_gate`, `student_evaluation`, `retriever_evaluation`, `final_serving_runs`, and
`source_reproduction`. Every recorded stage needs `evidence` (a repository-local results JSON)
and its exact `sha256`. The last four also use this root-approved receipt envelope:

```json
{"status":"complete","scope":"the checks actually performed",
 "prerequisites_passed":true,"source_hashes":{"results/checked-receipt.json":"SHA256"}}
```

The page copies and checksums the summary and each directly named small JSON receipt (8 MiB
maximum per receipt). It does not follow raw model/data hashes inside those child receipts.
Root's actual method validators establish heavy artifact bytes, coverage and counts before
issuing these summaries. Source/reproduction scope must state its limits; a cached local CPU
check does not establish empty-cache, Colab, Docker or cloud reproduction.

`scripts/report_campaign_status.py` now adds retriever counts and per-fit records through
the existing CPU-only `fit_context`/`trained_checkpoint` checks, without loading model tensors.
Missing registration stays pending; profile, smoke, partial, invalid and swapped-arm/seed
artifacts cannot become complete fits. The old tracker keys are retained.

## Operating-point producer contract

Root approved format `esci-operating-point-selection-v1`, `split: dev`,
`status: partial|complete`, `selected_cell_id: string|null`, and `cells`.
Every cell has `cell_id`, `k` (10/20/50), `length` (32/64/128), `precision` (fp32/int8),
`upstream` (ltr/no_ltr), `status` (pending/measured/refused/failed), `failure_reason` (string/null),
`bundle_id`, `p95_ms`, `protocol_a_ndcg`, `clustered_dcg_lower`, `clustered_dcg_upper`,
`goals: {quantization, quality, timing}`, `timing_scope: in_process`,
`acceptance_rate: null`, and `source_hashes: {artifact_path: sha256}`.
Unmeasured numeric fields are null. FP32's quantization goal is null. Complete means all
36 combinations are resolved; failed or refused exports resolve cells without invented values.
The selected cell must be measured with actual bundle, timing and both protocol metrics.
Optional producer context is retained in the source snapshot. No pass is inferred from selection.

The grid p95 is an in-process percentile. Final HTTP acceptance, rejection and conditional
successful-response p95/CI remain separate measurements. A green NI goal does not establish
true catalog superiority under unknown labels.

## Reproduction

Use the existing reviewed environment and run `python scripts/build_results_page.py --root REPO
--out OUTPUT --data-root ESCI_DATA`. Missing aggregates remain pending. Figures are generated
from the exact captured aggregate objects and saved as PNG/SVG; no model is loaded.
All final comparisons remain conditional on frozen checkpoints, development trial counts and
the registered primary population. Training-seed ranges are not query-cluster confidence intervals.

For isolated QA, the original report's 23 files were copied byte-for-byte to this worktree;
`report/input-copy-manifest.json` records their verified hashes. Original files were not edited.
The already-published anchor aggregate was separately copied with explicit root authorization;
its SHA256 is `2ade2cad74c8f314b7eb365f925822912496d27ee704b54a373967c5c69edc27`.

Verification: 63 focused tests passed under a native 1-GiB cap, two numeric threads and CPU
affinity 6–7. One existing reporting test skipped because this isolated checkout has no
`prereg/prereg.yaml`; no test was deselected. Ruff and CRLF-aware Git whitespace checks passed.
An independent agent reviewed the adapters without reading real family data and found no
substantive blocker. Synthetic pending/populated pages are under `report/qa-pending` and
`report/qa-populated`; Chrome desktop/mobile captures and DOM-width measurements are under
`report/qa-screenshots`. At 390 px the viewport and document width are both 390 px, with wide
tables scrolling within their own containers. The approved original CSS bytes are unchanged.

The copied baseline page, synthetic QA pages, browser profiles and anchor QA input are not
new empirical results or production artifacts. Integrate only the named source, tests and
this guide, then regenerate the production report from actual completed aggregate evidence.
No installation, model/CUDA job, public hosting or real family-label read was performed here.
