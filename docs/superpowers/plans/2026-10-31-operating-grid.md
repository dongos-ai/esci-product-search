# Operating grid evidence implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task by task. No commits or real model/data jobs are authorized in this worktree.

**Goal:** Produce checked evidence and deterministic prospective selection for the fixed 36 development operating points.

**Architecture:** New modules wrap existing immutable bundles, exact serving runs and paired prefix caches. They reuse the unchanged evaluator, statistical tests and `serving.benchmark`; selection never derives latency by adding stage percentiles or invents relevance observations.

**Tech Stack:** Python, Polars, NumPy, existing ESCI evaluation/serving contracts and file locks.

**Spec:** `results/operating_point_prospective_policy.json` (SHA3611c8f5...), exact frozen request sample (SHAaae3546d...), and the parent task specification.

## Global constraints

- Isolated detached worktree from cf443c3; original source/scripts remain untouched.
- Exactly 2 upstream states × K10/20/50 × length32/64/128 × FP32/int8, one chosen trained64 checkpoint.
- Eighteen full-dev Protocol A runs use their actual batch K; canonical batch20 runs cannot stand in for other K.
- Full-dev B quality comes from checked exact prefixes with fresh actual per-K CE batches, optionally crosschecked against actual full-head serving runs; K50 predictions cannot be truncated to claim smaller-K inference.
- Plain raw-DCG robust margins and cluster-credit selection metrics remain distinct.
- Tests use synthetic data only, pools2 and bounded CPU memory; no models, CUDA, real labels or grid execution.

## Review focus

- Consistently rehashed wrong cache inputs, order, template or omitted/empty queries must refuse.
- Source/policy/export changes before or during a call must refuse reuse and publication.
- Unmeasured/failed/refused cells retain null metrics and cannot enter selection.
- All 36 unique cells must be resolved before a result is complete.
- Int8 failing either mandatory gate stays excluded from every fallback.

## Tasks

- [x] Add synthetic failing policy/grid/selection tests; implement pure strict selection and delete-LTR comparisons.
- [x] Add captured-byte evidence readers and synthetic mutation/coverage tests; reuse evaluator/NI/TOST/robust gate logic.
- [x] Add benchmark proxy tests against unchanged benchmark, including exact sample order, ten discarded warmups and source drift; implement immutable per-cell call archives and recovery checks.
- [x] Add CLI and guide for explicit bundle/run/gate orchestration; add prospective descriptive gap clarification.
- [x] Run focused synthetic tests and Ruff; request independent review before any real invocation.

## Verification

The final focused command covered the four new operating-grid test modules plus existing
`test_serving_trace_prefix.py` and `test_serving_runs.py`: **105 passed in93.08s**. The process
used two numeric threads, logical affinity8–11 and a native2GiB cap; measured peak private
commit was150,425,600bytes. Ruff passed for all seven new Python files. Independent review
reproduced and drove regressions for file-shaped LTR sidecar lineage, same-graph cross-length
A reuse, mandatory A proof sources/private assets, and sealed-label filename aliases. The
final snapshot remains subject to the reviewer's closure and combined integration checks.
All tests used synthetic fixtures. No actual model, CUDA, real grid or real relevance run was
executed in this worktree.
