# student-judged-only: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-distilled-s{seed}-original-judged-cuda-fp32` minus `L7-distilled-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | -0.001189 | [-0.0031, +0.0007] |
| 2 | +0.000937 | [-0.0009, +0.0028] |
| 3 | -0.001155 | [-0.0031, +0.0007] |

Three-fit mean effect -0.000469; seed SD 0.001218, seed SE 0.000703.
Seed consistency rule supported: False.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
