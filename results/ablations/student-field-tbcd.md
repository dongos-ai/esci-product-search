# student-field-tbcd: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-distilled-s{seed}-original-hybrid-tbcd-cuda-fp32` minus `L7-distilled-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | +0.000837 | [-0.0003, +0.0020] |
| 2 | +0.001541 | [+0.0003, +0.0028] |
| 3 | +0.000774 | [-0.0004, +0.0020] |

Three-fit mean effect +0.001051; seed SD 0.000426, seed SE 0.000246.
Seed consistency rule supported: True.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
