# Development funnel survival

development diagnostics; judged Exact pool is incomplete and teacher membership is not catalog ground truth

| Stage | Candidates/query | Empty queries | Judged Exact survival | Judged-pool teacher top10 survival |
|---|---:|---:|---:|---:|
| RRF500 | 499.8 | 0 | 0.7190 | 0.7058 |
| RRF200 | 200.0 | 0 | 0.6324 | 0.6161 |
| FusedLTR50 | 50.0 | 0 | 0.4382 | 0.4154 |
| FusedLTR20 | 20.0 | 0 | 0.3375 | 0.3078 |

teacher top10 within the human-judged candidate pool, with expected membership at score ties

These are per-query means. Empty retrieval is retained; queries without a judged Exact are excluded only from Exact survival. Intervals and excluded counts are in JSON. Stage timing is measured separately by the HTTP harness.
