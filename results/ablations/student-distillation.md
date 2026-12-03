# student-distillation: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-distilled-s{seed}-original-hybrid-aug-cuda-fp32` minus `L7-label-twin-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | +0.017542 | [+0.0146, +0.0206] |
| 2 | +0.017846 | [+0.0149, +0.0208] |
| 3 | +0.017980 | [+0.0150, +0.0210] |

Three-fit mean effect +0.017790; seed SD 0.000225, seed SE 0.000130.
Seed consistency rule supported: True.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
