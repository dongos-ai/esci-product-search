# student-target-gain-mse: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-label-twin-s{seed}-original-hybrid-gain-mse-cuda-fp32` minus `L7-label-twin-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | +0.003130 | [+0.0012, +0.0050] |
| 2 | +0.003161 | [+0.0013, +0.0051] |
| 3 | +0.003606 | [+0.0017, +0.0055] |

Three-fit mean effect +0.003299; seed SD 0.000266, seed SE 0.000154.
Seed consistency rule supported: True.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
