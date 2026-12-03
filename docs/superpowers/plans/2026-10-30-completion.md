# ESCI completion implementation plan

> **For agentic workers:** Use subagent-driven-development. Preserve existing uncommitted work; do not commit unrelated files.

**Goal:** Complete the existing product-search implementation with reproducible retrieval, ranking, deployment and evaluation commands, and report only measured evidence.

**Architecture:** Keep the existing corrected evaluator and run-file contracts. Add dense retrieval/RRF, a feature-based LambdaMART ranker, student training/export, and a local search service. Dev drives choices; sealed labels remain behind the existing access controls.

**Tech stack:** Python 3.12, polars/numpy, bm25s, sentence-transformers, FAISS, LightGBM, PyTorch, ONNX Runtime, FastAPI.

**Spec:** `../../../../search-portfolio-plan.md` and `../../architecture.md` (the existing plan and architecture govern this continuation).

## Global constraints

- Preserve all pre-existing dirty/untracked implementation.
- Work in this checkout, whose uncommitted implementation is required; do not isolate away that work.
- Agent-written provenance and study guides; no implied human authorship.
- No test-label reads outside sealing; no invented performance or external deployments.
- CPU verification may run while other portfolio chats use the shared GPU. Respect the GPU ledger.
- Existing long-job budget/checkpoint conventions apply.

## Review focus

- Ranking ties, empty/OOV queries, malformed inputs and candidate coverage.
- Train/dev separation and out-of-fold scores for learned training features.
- Cache/manifest mismatches and corrupted deployment assets.
- Unjudged retrieval items and the distinction between candidate reranking and catalog retrieval.
- Timing scope, CPU resources, concurrency and bounded serving requests.

## Tasks

- [x] Restore the copied environment and record baseline tests.
- [x] Add `retrieval_dense.py`, hybrid RRF commands and tests; synthetic ANN/exact parity and model/cache identity checks.
- [x] Add `ltr.py`, commands/tests and study guide; train-only fitting, corrected gains, dev selection and three seeds.
- [x] Add student loss/training and ONNX export, commands/tests and study guide; no hidden teacher fallback.
- [x] Add local search/API, bounded requests, immutable validated bundles and latency/cost measurement.
- [x] Add one-command evaluation/reproduction with honest artifact status and baseline/ablation tables.
- [x] Recompute available CPU real-data evidence, run relevant tests and review integration.
- [x] Replace stale README, add concise design/interview guide and record remaining experiment limitations exactly.
- [ ] Original full empirical campaign: dense catalog, teacher/student fits and comparisons, int8 quality equivalence, confirmatory reads and named-host load tests. GPU work was refused by the foreign reservation; see `docs/remaining-experiments.md`.

## Execution ledger

- 2026-10-30: Located the existing build. README is stale; substantial modules are uncommitted. Current request authorizes finishing them.
- Ruling: Continue in place because isolating HEAD would omit most of the project; preserve existing work and avoid commits until validated.
- Ruling: A runnable implementation and a completed empirical campaign are distinct deliverables. Report missing long GPU/cloud experiments explicitly.
- CPU release verified: full suite 1,634 passed, 1 skipped, 152 deselected, 6 expected parser-limit failures; changed orchestration additionally passed targeted tests. Ruff passed on the new modules.
- Review fixes: asset/settings identity and closure; component/catalog compatibility; deleted-output readiness; finite ONNX parity validation; controlled attribute vocabulary stemming. All nine LTR fits were repeated after the feature correction, and stale artifacts were archived.
- Corrected lexical median seed is 1. Final bundle, timing and catalog run use that model. The CPU reproduction command completed with B=10,000 using current caches, including catalog top200→LTR→top50 evaluation and the final manifest.
- No sealed-label access, Git commits/pushes, cloud deployment or paid service use occurred in this continuation.
