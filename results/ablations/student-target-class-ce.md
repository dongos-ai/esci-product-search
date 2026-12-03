# student-target-class-ce: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-label-twin-s{seed}-original-hybrid-class-ce-cuda-fp32` minus `L7-label-twin-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | -0.001849 | [-0.0040, +0.0003] |
| 2 | +0.000141 | [-0.0021, +0.0024] |
| 3 | -0.001625 | [-0.0037, +0.0005] |

Three-fit mean effect -0.001111; seed SD 0.001090, seed SE 0.000629.
Seed consistency rule supported: False.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
