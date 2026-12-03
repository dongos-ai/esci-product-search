# Dev serving-trace operating points

Freeze the actual engine's pre-cross-encoder K50 candidate head once. The new `trace-prefix`
command derives exact K10/K20/K50 prefixes from that same trace, so retrieval, fusion and LTR
are not repeated for each K. Each candidate retains its original product ID, order, document
text and upstream score. Short candidate lists remain short; empty queries remain part of
the full dev population.

This is dev operating-point evidence. It neither opens test judgments nor registers a test
comparison. A smaller K changes the actual cross-encoder batch and must be scored again:
dynamic int8 results can depend on the other pairs in that batch. Truncating predictions
already computed for K50 would not measure the K10 or K20 serving operation.

## Freeze and derive

Run a real freeze only in an approved CPU/RAM window, after the final immutable upstream
bundle and source/runtime are fixed. The following paths are examples to replace with the
selected bundle and new artifact directories; these commands have not been run on real data
as part of implementing this helper.

```powershell
.venv\Scripts\python.exe -m esci_search.cli student trace --bundle <immutable-bundle> --out <artifacts>/final-prece-k50 --k 50 --max-minutes 7
```

Repeat an identical PARTIAL freeze command until DONE. Omit `--max-queries`: pilot traces are
deliberately rejected by this evaluator. An explicit maximum K is required. Keep old traces
as historical artifacts; an upstream serving source, runtime, query population or bundle
change needs a new parent freeze directory, rather than changing a manifest to bypass
validation. A change confined to this prefix producer requires new derived directories;
the parent can still be reused when its own upstream contract remains valid.

```powershell
.venv\Scripts\python.exe -m esci_search.cli trace-prefix derive --parent <artifacts>/final-prece-k50 --out <artifacts>/final-prece-k10 --k 10
.venv\Scripts\python.exe -m esci_search.cli trace-prefix derive --parent <artifacts>/final-prece-k50 --out <artifacts>/final-prece-k20 --k 20
.venv\Scripts\python.exe -m esci_search.cli trace-prefix derive --parent <artifacts>/final-prece-k50 --out <artifacts>/final-prece-k50-prefix --k 50
```

Derivation is CPU-only metadata/Parquet work. It loads no engine, index, catalog or model.
An existing identical child is validated and reused; another operating point at the same
path is refused. Nonempty incomplete output directories are refused, rather than silently
repaired. Use one writer per output; the command also takes a nonblocking prefix writer lock.

The original student's v1 trace format remains usable by its frozen reader. The child's
contract additionally records the parent path, exact parent manifest byte SHA, pairs SHA,
parent identity/max-K, selected K, document template and prefix-producer source SHA. The new
loader checks both its captured byte buffers and the original student reader, validates the
current projected full-dev query population, and compares every child row with the exact
parent prefix. A child that is consistently rehashed after changing documents, order or a
query's supposedly empty status is still rejected. The same checks run before a gate and
again before its final report is published.

The full prepared train/dev Parquet byte SHA is captured and checked around evaluation,
alongside the projected query population. This records the actual dev judgment source and
detects a label-only edit that leaves query text unchanged. Hashing this file does not decode
its labels; only the existing dev gate reads judgments. Frozen runtime source paths are also
protected inputs. A changed source cannot replace an earlier snapshot digest silently.

The gate receives a private exact-byte copy under
`<child>/prefix-gate-inputs/<short-combined-identity>/`. Its resumable score cache lives there.
The namespace combines the full trace and captured export-manifest identities, with their
full values checked in `inputs.json`; short directories keep Windows cache paths manageable.
This separates exports that share graph hashes but differ in tokenizer, score recipe or
other export assets, which the unchanged base gate's narrower cache key does not distinguish.
The private byte copy prevents a change to the original child between preflight and the frozen gate's own read
from leaving wrong-input predictions reusable after the input is restored. Existing private
copies must match exactly; altered copies and score-cache checksums are refused. Keep these
inputs under the helper's single-writer ownership, rather than editing them directly.

The same namespace contains an independent `export/` copy of every manifest-listed ONNX,
tokenizer and configuration asset, preserving exact captured manifest bytes. Original and
copied exports are validated; the unchanged gate loads only that private copy. These are
ordinary byte copies, not hard links or additional model executions. First use adds disk
space and verification I/O per trace/export combination. Both PARTIAL and DONE paths recheck
the original inputs, private copies, prepared source and runtime before allowing resume or
publishing a report. A changing original export therefore cannot leave another export's
scores reusable under the captured identity.

Bundle compatibility checks the already frozen bundle manifest and its identity, not a new
retrieval execution. When the bundle has a scorer, its document-template manifest must be a
hash-checked bundle asset. The gate requires the export's template to match those parent
documents. Reusing a tbc trace for a tbcb/tbcd export would otherwise silently test the wrong
input. The full bundle asset verification happened during the original engine load; this
helper does not re-read multi-gigabyte index/model assets merely to derive a prefix.

## Run the selected-K gate

Prepare length32/64/128 exports of the same selected full student using the existing export
command. The model's trained maximum length remains separate from these deployment length
ablations. For each K and length, use the **new wrapper** rather than calling the old gate
directly: the wrapper enforces the additional parent-prefix and export-manifest contract.

```powershell
.venv\Scripts\python.exe -m esci_search.cli trace-prefix gate --trace <artifacts>/final-prece-k10 --export-dir <exports>/length64 --out results/operating-point-k10-l64.json --raw-dcg-margin 0.01 --B 10000 --threads 2 --max-minutes 7
```

The raw-DCG margin above is an illustrative explicit argument, not a newly approved margin.
Choose and freeze the substantive margin before running the real grid. An optional
`--proxy-ndcg-margin` adds the existing endpoint-proxy diagnostic; it does not establish
equivalence under incomplete judgments. The robust shared-unknown-label DCG difference gate
is the existing student's calculation, unchanged by this helper.

Evaluate K10/K20/K50 against length32/64/128. Each of the nine gate commands evaluates both
FP32 and int8, giving 18 operating points. The existing gate calls each scorer on one whole
query's selected candidates and maintains separate identity-checked score caches. Repeat
identical PARTIAL gate commands to resume. Prefix, export and runtime changes are refused;
no cached K50 predictions are reused as smaller-K predictions. All-empty traces can be
represented, but the existing gate refuses them because there are no pairs to compare.

Final reports include the existing metrics, empty-query count and model hashes plus
`prefix_provenance`, `prefix_export_manifest_sha256`, and `operating_point` (K, deployment
maximum length, threads and precision comparison). The private gate input path/full identity
and `dev_label_source_path`/`dev_label_source_sha256` are also recorded.
`prefix_gate_export_path` identifies the protected export actually loaded.
Write reports outside the parent/child trace and export directories so an output cannot
overwrite an input or its resumable cache. A success/DONE status means the report was
produced; the report itself determines whether equivalence passed. Operating-point quality,
actual HTTP latency/rejection rate and memory need their separate measurements before
selecting the final deployment configuration. This helper does not establish a latency or
cloud service-level claim.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest tests/test_serving_trace_prefix.py -q
.venv\Scripts\python.exe -m ruff check src/esci_search/serving_trace_prefix.py src/esci_search/commands/serving_trace_prefix.py tests/test_serving_trace_prefix.py
```

The fixtures use the actual frozen trace writer/reader and gate with fake engines/scorers,
so they execute no CUDA, real model, real engine or real judgment read. They cover exact
prefix/order/docs, short/empty queries, full population, immutable replay, parent/bundle/
runtime changes, consistently rehashed corrupt children, field-template mismatch, final
report refusal after source drift, label-only source edits, protected input/output paths,
export-tokenizer cache separation, CLI discovery and actual selected-size query batches.
