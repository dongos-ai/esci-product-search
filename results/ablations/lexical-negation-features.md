# lexical-negation-features: development seed analysis

selection-affected development analysis; no held-out or multiplicity-adjusted claim

All differences are `L5-lambdamart-s{seed}` minus `L5-lambdamart-noneg-s{seed}` on ndcg.

| Seed | Difference | Query-cluster 95% CI |
|---|---:|---:|
| 1 | +0.004741 | [+0.0034, +0.0062] |
| 2 | +0.005297 | [+0.0039, +0.0067] |
| 3 | +0.004410 | [+0.0031, +0.0058] |

Three-fit mean effect +0.004816; seed SD 0.000448, seed SE 0.000259.
Seed consistency rule supported: True.

query uncertainty conditional on these three fits, not an ensemble ranking and not uncertainty over retraining

Observed recipes in this analysis: 6; seeds are replicates. Match the actual training recipes before attributing an effect to a specific factor.
