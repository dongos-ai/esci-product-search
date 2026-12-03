# Dense retrieval and RRF completion, 2026-10-30

Agent-written implementation adds pinned BGE-small fp32 full-catalog embedding shards,
budgeted resumable FAISS HNSW32 construction, exact-index approximation probes, deterministic
weighted reciprocal-rank fusion, optional catalog-content deduplication, reusable serving
objects and `esci hybrid build|retrieve|report`. Final retrieval outputs use Protocol B through
`runs.write_run`; no retrieval path reads judgments. Only the dev report reads dev labels.

Cache manifests bind encoder revision, template, query instruction, catalog SHA-256, cleaning
fingerprint, canonical product mapping, library versions and batch/device settings. Asset
checksums, identity validation and versioned checkpoints reject stale/corrupt cache reuse.
CPU is the default with at most two threads. Opt-in CUDA runs entirely inside the shared lock;
a foreign-session hold refuses immediately.

Verification: synthetic tests use real FAISS HNSW/FlatIP, on-disk embeddings and checkpoints.
They cover rank fusion and ties, repeated ids, catalog-cluster suppression, zero/nonfinite
vectors, wrong dimensions, budget/resume, altered manifests, index corruption, query-shard run
writing with unjudged products, encoder reuse and lock lifetime (the lock test uses a fake model
and does not touch the GPU). The CLI help exposes build, retrieve and report.

Pinned real-model CPU smoke, local Hugging Face cache, 2 threads, 3 document strings and one
query: embeddings shape (3,384), unit norms within fp32 rounding. Query `water bottle` ranked
`bottle` 0.7866628170013428, `book` 0.579258382320404 and `coat` 0.45898064970970154.
Exact-index recall@3 was 1.0; maximum same-item score error was 1.1920928955078125e-7.
Wall time was 11.76 seconds including cold model load. This is an integration smoke, not a
throughput benchmark or relevance result.

The orchestrator attempted a bounded real full-catalog CUDA build. The shared GPU ledger
identified another session's hold (`frontier-parity2-20261030`, 17:10-17:40), so the lock refused;
there was no retry. Only an empty full-catalog embedding manifest/product mapping was created.
No full dense run, catalog ANN-recall measurement, chosen fusion weight or retrieval-quality
improvement is claimed. Remaining empirical steps are full embedding/HNSW completion, query
ANN/exact comparison, dev dense/fusion retrieval and dev report. Any BGE test result must retain
the existing possibly-test-contaminated qualification; test labels were not read here.
