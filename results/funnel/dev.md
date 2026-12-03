# Development funnel survival

development diagnostics; judged Exact pool is incomplete and teacher membership is not catalog ground truth

| Stage | Candidates/query | Empty queries | Judged Exact survival | Judged-pool teacher top10 survival |
|---|---:|---:|---:|---:|
| learned_dense500 | 500.0 | 0 | 0.6926 | 0.6766 |
| learned_fusion200 | 200.0 | 0 | 0.6521 | 0.6359 |
| paired_train_b_ltr50 | 50.0 | 0 | 0.4429 | 0.4210 |
| actual_v2_ce_head20 | 20.0 | 0 | 0.3425 | 0.3139 |

teacher top10 within the human-judged candidate pool, with expected membership at score ties

These are per-query means. Empty retrieval is retained; queries without a judged Exact are excluded only from Exact survival. Intervals and excluded counts are in JSON. Stage timing is measured separately by the HTTP harness.
