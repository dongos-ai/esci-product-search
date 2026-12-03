# Synthetic launch-design check

simulation validates an analysis method under stated assumptions; not observed search conversion

Replicates=2000; assumptions={'users_per_arm': 2000, 'sessions_per_user': 8, 'conversion_probability': 0.05, 'intra_user_correlation': 0.25, 'user_randomized': True, 'nominal_alpha': 0.05, 'outcome_model': 'Beta-Binomial per-user propensity; independent users'}; design effect=2.750.

| Analysis | False-positive rate | Binomial 95% CI |
|---|---:|---:|
| naive | 0.2305 | [0.2122, 0.2496] |
| user_delta | 0.0515 | [0.0422, 0.0621] |

## Illustrative sample sizes

All sizes are per arm, conditional on the declared baseline, MDE, ICC and hypothetical CUPED reduction.

| Relative MDE | IID sessions | With user clustering | With assumed CUPED |
|---|---:|---:|---:|
| relative_mde_2pct | 752,700 | 2,069,925 | 1,034,963 |
| relative_mde_5pct | 122,121 | 335,832 | 167,916 |
