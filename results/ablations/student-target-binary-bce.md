# student-target-binary-bce: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L7-label-twin-s{seed}-original-hybrid-binary-bce-cuda-fp32` minus `L7-label-twin-s{seed}-original-hybrid-aug-cuda-fp32` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | +0.005669 | [+0.0038, +0.0076] |
| 2 | +0.007111 | [+0.0051, +0.0091] |
| 3 | +0.005923 | [+0.0040, +0.0079] |

Three-fit mean effect +0.006234; seed SD 0.000770, seed SE 0.000444.
Seed consistency rule supported: True.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 2; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
