# student-field-tbcb: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-distilled-s{seed}-original-hybrid-tbcb-cuda-fp32` minus `L7-distilled-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | +0.002297 | [+0.0007, +0.0039] |
| 2 | +0.002911 | [+0.0014, +0.0045] |
| 3 | +0.002246 | [+0.0006, +0.0039] |

Three-fit mean effect +0.002485; seed SD 0.000370, seed SE 0.000214.
Seed consistency rule supported: True.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
