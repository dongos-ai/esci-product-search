# Dense catalog retrieval and reciprocal-rank fusion

Agent-written (2026-10-28), completed 2026-10-30. Implementation: `retrieval_dense.py`;
CLI: `esci hybrid build|retrieve|report`. This is Protocol B: candidates come from the
catalog, including products with no judgment for the query.

The encoder is `BAAI/bge-small-en-v1.5`, pinned at
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, producing 384-dimensional fp32 vectors.
Documents use the existing cleaned `tbc` template with field labels. Short queries receive
`Represent this sentence for searching relevant passages: `; documents receive no instruction.
The model truncates at 512 tokens. BGE's external training data has not been audited to exclude
ESCI: any eventual test claim must say **possibly test-contaminated**.

For document vector d and query vector q, normalize each by its Euclidean length. Then
q dot d equals cosine similarity. FAISS `IndexHNSWFlat(384, 32, METRIC_INNER_PRODUCT)` stores
those vectors. HNSW32 gives each graph node up to 32 neighbors at upper layers (FAISS uses a
larger base layer). Construction breadth defaults to 200; search breadth defaults to 500 and
is raised if requested k exceeds it. These defaults are engineering choices, not a measured
optimal operating point. Products enter in ascending product-id order.

Approximate nearest neighbors can miss true neighbors. `parity_probe` reconstructs the
identical stored fp32 vectors into an exact `IndexFlatIP`, compares ANN top-k with the exact
kth-score threshold, and measures same-item cosine score error. Equal-score boundary items
receive credit with tolerance 1e-6. This avoids penalizing interchangeable duplicate vectors.
The build probe uses a seeded sample of catalog vectors as queries. Its recall is an ANN
implementation check; real shopper-query ANN recall still needs a separate experiment.
It does not measure semantic relevance or replace dev ranking evaluation.

For retriever i, weight w_i and product p at unique one-based rank r_i(p), fusion computes

`RRF(p) = sum_i w_i / (60 + r_i(p))`.

Absent products contribute zero. Raw BM25 and cosine scales never mix. Repeated product ids
within one retriever contribute once and consume one unique rank. Equal fused scores sort by
product id, so enumeration order does not become a hidden relevance signal. Default weights
are (1, 1); weights and the rank constant are fixed until an explicitly recorded dev selection.

Optional duplicate suppression operates **after** product-level RRF. It uses only the existing
catalog-content cluster map and retains the highest fused member of each cluster. It never
selects a judged member, never checks a relevance label, and never changes representatives for
a query based on judgments. Suppression may return fewer than k items because it does not
fetch beyond the configured candidate budget. It defaults off; compare the enabled variant
on dev before selecting it. Evaluation's duplicate-credit convention is a separate choice.

The default artifact directory is `ESCI_DATA/artifacts/dense/bge-small-v1.5-tbc/`:

- `embeddings.json`: encoder revision, query instruction, document template, catalog bytes hash,
  cleaning fingerprint, ordered product-id hash, library versions, device, batches and shard size.
- `product_ids.parquet` and `embeddings-*.npy`: immutable canonical mapping and normalized shards.
  Every committed asset has a SHA-256 digest. A shard commits only after the whole shard finishes.
- `index-progress.json` and a versioned checkpoint: resumable HNSW additions, saved every 32,768
  added documents or at a budget boundary. Interrupted additions since the last checkpoint redo.
- `manifest.json` and `index.faiss`: published only after all catalog vectors are added and the
  exact probe finishes. Loading verifies identity, index and mapping checksums and catalog identity.

Reusing a cache with a changed recipe raises instead of mixing embeddings. Use a new directory
for a different recipe. CUDA is opt-in and every CUDA model load, forward and unload holds
`gpu.lock(..., wait_minutes=0)`. A bulk session retains the model inside one lock and moves it
back to CPU before releasing the lock. CPU is the default; CPU paths explicitly use at most two
threads. Budget checks occur between encoder batches and index additions; a single batch,
checkpoint write or parity probe may finish after the deadline.

Typical commands from the repository root:

```powershell
uv run esci hybrid build --device cpu --max-minutes 8
uv run esci hybrid retrieve --mode dense --splits dev --max-minutes 8
uv run esci hybrid retrieve --mode hybrid --splits dev --max-minutes 8
uv run esci hybrid report
```

Repeat a bounded command until it prints `DONE`; `PARTIAL` is a successful resumable stop.
Both retrieval modes currently load the selected lexical index as part of the shared retriever,
so complete `esci lexical tune` and `esci lexical build` first. Retrieval writes checksum-verified
query blocks and then calls `runs.write_run` for `B-dense` or `B-hybrid-rrf`. A matching final run
is verified and skipped on repeats. Report reads only dev judgments, uses `linear_corrected`
gains, and reports the project's pooled recall and DCG-bound metrics. Unknown catalog relevance
stays unknown; Protocol A candidate-reranking nDCG is not substituted for catalog retrieval quality.

`HybridRetriever.search(query, k)` and `DenseIndex.search_text(query, k)` return ordered
`(product_id, score)` pairs. `DenseIndex.search(matrix, k)` returns product-id and cosine matrices.
The default text encoder is retained after first use so warm serving does not reload the model.
The HTTP layer supplies input bounds and concurrency control; these library objects are intended
to run under that single-request gate.

Questions to be able to answer: Why normalize before inner-product search? Why does approximate
recall need a separate measurement from ranking quality? What does a cutoff tie mean in an ANN
probe? Why does RRF ignore raw scores? Why can catalog dedup reduce candidate coverage? Which
manifest changes invalidate embeddings versus only the HNSW index? Why is a query's judged pool
not the serving candidate set? What additional experiment would establish retrieval quality?

On 2026-10-30, synthetic tests exercised actual FAISS HNSW and exact indexes, RRF, resume,
identity mismatches, corrupted assets and unjudged serving outputs. A local-cache CPU smoke
encoded three document strings with the pinned real BGE, then correctly retrieved the water
bottle for `water bottle`; exact recall was 1.0@3 and max score error 1.1920928955078125e-7.
This tiny smoke establishes integration, not catalog quality. Full-catalog embeddings/index,
shopper-query ANN recall, dev fusion selection and full retrieval quality remain empirical work.
