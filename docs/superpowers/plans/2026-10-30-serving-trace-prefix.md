# Serving trace prefix implementation plan

> For agentic workers: use test-driven development and verify each task before completion.

**Goal:** Derive exact full-dev pre-CE top-K traces from one frozen explicit maximum-K trace,
then reuse the existing per-query FP32/int8 gate without repeating retrieval.

**Approved scope:** New files only. Do not change frozen `student.py` or load a real engine,
model or real gate until the root agent grants a CPU window. These commands are dev-only.

- [x] Add synthetic tests using the actual frozen trace writer/reader with a fake engine.
  Cover prefix rows/docs/order, short and empty queries, full population, immutable replay,
  runtime/bundle/parent drift, consistently rehashed corrupt children, and actual selected-K
  per-query calls through the existing quantization gate.
- [x] Watch the new tests fail before adding implementation.
- [x] Add `serving_trace_prefix.py` with `derive`, `load`, and `quantization_gate`.
  Read and hash metadata/Parquet from captured byte buffers; verify the existing student
  reader agrees. Require a full-dev explicit maximum-K root trace. Validate against the
  current projected dev query population, the bundle manifest and runtime identity.
- [x] Preserve the student trace format. Add a contract entry pinning the parent path,
  manifest byte SHA, pairs SHA, identity, maximum K, selected K and producer source SHA.
  Validate a loaded child against the exact current parent prefix, including all text and
  scores. Reject a different existing output rather than overwriting it.
- [x] Add a thin auto-discovered `trace-prefix derive|gate` command. The gate validates the
  child and frozen student reader, calls the existing gate on the selected-K trace, and
  publishes a report only after source closure is rechecked. Keep parent evidence unchanged.
- [x] Run focused tests and Ruff, request independent read-only review, then document the
  K10/20/50 x length32/64/128 x FP32/int8 workflow and its dev-only interpretation.

The root agent approved the interfaces and the full-population/prefix contract in chat.
Grid execution, export selection, retrieval freezing and performance claims remain separate
empirical steps. A prefix does not reuse already scored K50 predictions: the existing gate
must invoke each scorer on one actual query-prefix batch.

Independent review found and verified fixes for export-recipe cache isolation, prepared
label-source provenance and private export ownership. The final reviewer independently ran
29 focused synthetic tests (3.83s), with Ruff clean and no remaining blocker in this scope.
No real engine, model, trace, judgment evaluation or operating-point grid was run.
