# Negation-feature fix: literal constraint endpoint

selection-affected development ablation; lexical compatibility is fallible and supplied grades can conflict with literal constraints

Scored 308 checkable development queries; omitted 12 negation queries with no checkable term.

| Seed | With fix | Without fix | Difference | Paired 95% CI |
|---|---:|---:|---:|---:|
| 1 | 0.0325 | 0.3831 | -0.3506 | [-0.4048, -0.2970] |
| 2 | 0.0292 | 0.3994 | -0.3701 | [-0.4240, -0.3162] |
| 3 | 0.0325 | 0.4026 | -0.3701 | [-0.4240, -0.3162] |

Lower violation is better. Query-cluster intervals are conditional on each trained checkpoint; seed variation is reported separately in JSON. No held-out result or human-adjudicated intent label is implied.
