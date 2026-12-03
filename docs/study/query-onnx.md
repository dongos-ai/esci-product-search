# A local ONNX query encoder

The historical hybrid bundle used a local Sentence Transformer on CPU to encode each query.
It still needed Torch. The new package exports that same checked BGE encoder to FP32 ONNX;
serving uses ONNX Runtime, Rust tokenizers and NumPy. The cross-encoder's separate student
export remains unchanged. This is an inference implementation change, not a new trained
retriever or a quantized dense encoder.

## What must agree

The original path cleans the query, prepends the pinned BGE instruction, tokenizes with
right padding and longest-first truncation at512, takes the BERT CLS vector, and normalizes
it. The source model has a Normalize module and its encode call requests normalization
again. Export preserves those two operations; runtime applies the same final checked
float64-norm/float32-vector conversion used by the catalog retrieval code.

The original catalog vectors and HNSW graphs are retained. Numerical agreement does not
guarantee identical approximate-neighbor membership, so the actual serving encoder still
needs the unchanged256-query ANN calibration against exact search before its final runs.

## Export and check

Use the existing full development environment; export/parity explicitly load local CPU
training libraries. They do not use CUDA or fetch a model. Replace the example paths with
the actual base or selected learned local package:

```powershell
$querySource = 'C:/Users/researcher/esci-data/models/query-encoder/bge-small-v1.5-local-fp32'
$queryExport = 'C:/Users/researcher/esci-data/models/query-encoder/bge-small-v1.5-onnx-fp32'
.venv/Scripts/python.exe -m esci_search.cli query-onnx export --source "$querySource" --out "$queryExport" --threads 2
.venv/Scripts/python.exe -m esci_search.cli query-onnx parity --source "$querySource" --package "$queryExport" --out results/query-onnx-base-parity.json --queries 64 --threads 2
```

The CLI's parity sample is a seed0 permutation of ascending unique dev query IDs, without
replacement. It captures the prepared Parquet bytes and projects role/query fields before
collection. No relevance labels are decoded.64/128/256-query samples are supported; this is
a numerical check, not relevance evaluation or a production workload.

Every component must satisfy `abs(onnx-reference) <= 1e-5 + 1e-5*abs(reference)`.
The report stores input identities and a checksummed paired-vector NPZ proof. Cached
reports are checked against those exact arrays and recomputed statistics. Failed/missing
package parity is refused. No tolerance is relaxed after failure, and passing is not
described as bitwise identity. Active CPU autocast is refused.

## Provenance and immutability

Export first copies and verifies the original HF package into a private input snapshot.
The published package contains the ONNX graph, exact original tokenizer JSON and original
source manifest. File sizes plus the original manifest reconstruct the consumed HF source
identity and learned-encoder contract. The original HF weight file is not needed at runtime.
Input snapshots are retained beside exports for diagnosis/provenance; they are not bundled.

Validation checks the complete asset set, runtime versions, original tokenizer byte hash,
source/parent identity, fixed precision/shape and passing parity. External tensor files and
custom graph operators are refused. Runtime consumes the same graph/tokenizer byte buffers
that validation checked. Rust tokenization is serial; numeric/ONNX threads are explicit.

The bundle binds both the actual ONNX package identity and query runtime source SHA. A
runtime change requires a new bundle. This also protects the frozen student's existing
trace API without modifying its training-source fingerprint. Serving-run metadata includes
the new module directly. Learned bundles require the source record at build/load time and
must match the original encoder, index and parent package; missing proof fails before search.
Historical HF query packages remain supported in a full environment.

The original base index captured its entire HF snapshot before local query packages
existed. Its source record therefore has no parent-package ID. For that pinned base
encoder only, the loader reconstructs the full filename/hash/size identity and checks
the encoder ID and revision against the validated ONNX package. Learned indexes still
require their exact parent-package ID. An existing but mismatched parent ID never falls
back to the historical-snapshot path.

## Actual base validation, 2026-10-31

The exported base package is
`558ef82c2982b028ed5e2a9145832d95d73373ec4b643e94251ee486cd7db118`.
The fixed64-query dev comparison passed with maximum vector-component error
`1.7881393432617188e-7`. The registered256-query ANN/exact check passed with
recall@500 `0.9538515624999999` at unchanged efSearch750; the smallest passing
registered setting remains750. No relevance labels entered either check.
See `results/query_onnx_base_parity.json`, its paired-vector proof and
`results/query_onnx_base_ann.json`.

A separate diagnostic bundle, `63077ac36c18261bd53fa691`, successfully loads the full
base catalog, historical lexical LTR and pretrained cross-encoder through this ONNX
query runtime without importing training libraries. It is not the selected trained
student or final learned-retriever bundle. Its build used a12-GiB Windows process
commit cap and peaked at7,231,115,264 bytes of private commit; this is a bundle-load
check, not a latency measurement. The actual execution report is
`results/completion/query-onnx-diagnostic-bundle.json`.

The separately reviewed isolated Linux environment also passed the same64-query
vector comparison. `deploy/LINUX-VALIDATION.md` records installation, source and
network-namespace evidence and the narrower scope of that check.

## Verification scope

Tests include a real dynamic ONNX graph, an actual tiny384-dimensional BERT export and
comparison with the original Sentence Transformer path, complete-query cleaning/padding/
truncation, immutable reuse, modified tokenizer/parity/source records, learned-index pairing,
runtime-source drift and a real tiny BM25/FAISS hybrid in a fresh process where training
dependencies are absent and attempted imports fail. These fixtures are not empirical ESCI
results. Real base/learned exports, numerical reports and ANN results must be recorded
separately before final serving evidence.

The export uses the explicit legacy/dynamic-axis path documented by
[PyTorch](https://docs.pytorch.org/docs/stable/onnx). The CPU session follows the explicit
thread controls in [ONNX Runtime's documentation](https://onnxruntime.ai/docs/performance/tune-performance/threading.html).
The code and this guide were written by AI agents under the project's attribution policy.
