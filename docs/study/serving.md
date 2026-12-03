# Serving and reproduction

Agent-written, 2026-10-30. `serving.py` copies assets into an unpublished staging directory, hashes every file and the settings, verifies closure and atomically renames to a content-derived bundle ID. Load rechecks identity, assets and text fingerprints. This detects accidental corruption and mixed components; it is not a signature proving an external publisher's authenticity.

Search hydrates only retrieved products before LTR feature extraction. Retrieval has at most 500 rows, LTR 200 and optional cross-encoding 20. CE logits order that prefix; the remaining rows keep their earlier order. Sigmoid would saturate and invent ties, so raw logits are returned.

`benchmark` times warm in-process search and process CPU consumption. A percentile from 100 requests is indicative, especially p99. It excludes network/HTTP, request queues and cold startup; thread counts do not enforce two-vCPU affinity. `reserved_2vcpu_ms_per_query` is a capacity calculation, not a measured bill.

`pipeline.run_stages` writes a completed-stage checkpoint only after success. False means partial and stops the chain. An exception propagates, preserving earlier work. Input/code identity changes restart orchestration; component caches separately verify their own identities. The driver is scoped to lexical+LTR reproduction, never claims that GPU experiments ran.

Be able to explain: why hash settings as well as files; what partial work may be reused; why the stage driver cannot infer success from exit 0 alone; how feature/encoder changes invalidate assets; and why latency under no load cannot establish a production SLA.
