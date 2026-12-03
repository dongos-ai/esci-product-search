# Dev ladder (Protocol A)

Generated 2026-11-17T15:45:44Z by `uv run esci ladder --split dev` (git f5b70329dce8, agent-run). Split: dev, n = 4,068 queries (4,068 normalized-query clusters), 82,360 judged pairs. Gain table: linear_corrected (E 1, S 0.1, C 0.01, I 0). Every metric is tie-aware (evaluator.evaluate_frame); Irrelevant@4 is the probability that the top 4 holds an Irrelevant item (lower is better).

CIs: 95%, cluster bootstrap over query_norm, B = 10,000, seed 0; one-sample CIs are percentile intervals (stats.cluster_bootstrap_mean); paired differences use stats.cluster_paired_bootstrap. These are dev numbers: tuned systems carry selection optimism, and nothing here is a test result or a gate.

L0-random is closed-form random: an in-memory all-tied run over the judged candidates, which the tie-aware evaluator scores at exactly the closed-form expectation.

## Systems

| System | Rung | Seed | nDCG [95% CI] | nDCG@10 [95% CI] | Irrelevant@4 [95% CI] | Exact-P@4 [95% CI] (queries excluded) | Dev configs |
|---|---|---|---|---|---|---|---|
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | L5-train-B | 1 | 0.8251 [0.8201, 0.8300] | 0.6981 [0.6912, 0.7049] | 0.2857 [0.2720, 0.2996] | 0.5716 [0.5619, 0.5812] (0 excl.) | n/a |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | L5-train-B | 2 | 0.8256 [0.8206, 0.8306] | 0.6985 [0.6915, 0.7054] | 0.2850 [0.2713, 0.2990] | 0.5728 [0.5631, 0.5823] (0 excl.) | n/a |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | L5-train-B | 3 | 0.8253 [0.8203, 0.8303] | 0.6980 [0.6910, 0.7049] | 0.2820 [0.2683, 0.2959] | 0.5718 [0.5621, 0.5813] (0 excl.) | n/a |

Dev configurations tried (source):

- L5-train-b-ltr-ce343cba2671764dda2b-s1: n/a (not recorded (sidecar has no n_dev_configs))
- L5-train-b-ltr-ce343cba2671764dda2b-s2: n/a (not recorded (sidecar has no n_dev_configs))
- L5-train-b-ltr-ce343cba2671764dda2b-s3: n/a (not recorded (sidecar has no n_dev_configs))

## References

- closed-form random (L0): not present yet
- tuned BM25 (L1-bm25-tuned): not present yet
- best L3 on dev: not present yet
- L4 comparator, median-dev seed: not present yet
- Key systems (one per rung; slices and the negation rate): L5-train-b-ltr-ce343cba2671764dda2b-s3

## Seed groups

Median-dev seed rule: the seed whose dev full-list nDCG (linear_corrected, tie-aware, all dev queries, unrounded) is the median of its group; an exact tie goes to the lower seed number; with an even number of seeds, the lower of the two middle values.

| Group | Metric | Per seed | Mean | SD | SE |
|---|---|---|---|---|---|
| L5-train-b-ltr-ce343cba2671764dda2b-s* | nDCG (full list) | s1 0.825143, s2 0.825612, s3 0.825346 | 0.825367 | 0.000235 | 0.000136 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | nDCG@10 | s1 0.698140, s2 0.698545, s3 0.698048 | 0.698244 | 0.000265 | 0.000153 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | Irrelevant@4 | s1 0.285713, s2 0.285029, s3 0.281994 | 0.284245 | 0.001979 | 0.001143 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | Exact-P@4 | s1 0.571637, s2 0.572757, s3 0.571759 | 0.572051 | 0.000615 | 0.000355 |

- L5-train-b-ltr-ce343cba2671764dda2b-s*: median-dev seed s3 = L5-train-b-ltr-ce343cba2671764dda2b-s3.

## Ablation 10: the four gain tables

Full-list nDCG under each table; gap = corrected minus swapped. The linear gap's CI is a paired bootstrap of the same run under the two tables.

| System | linear_corrected | linear_swapped | exp_corrected | exp_swapped | Gap, linear [95% CI] | Gap, exp | Gap, linear, nDCG@10 |
|---|---|---|---|---|---|---|---|
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | 0.8251 | 0.8047 | 0.8183 | 0.8027 | +0.0204 [+0.0190, +0.0219] | +0.0156 | +0.0212 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | 0.8256 | 0.8054 | 0.8188 | 0.8034 | +0.0202 [+0.0188, +0.0217] | +0.0155 | +0.0211 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0.8253 | 0.8050 | 0.8185 | 0.8030 | +0.0204 [+0.0189, +0.0218] | +0.0156 | +0.0213 |

Pairs of systems whose order flips between the corrected and swapped tables: linear 0, exponential 0 (among the key systems: linear 0, exponential 0).

## Slices (key systems)

Slice sizes on dev (queries): negation 320, number_unit 393, long 577, hard 1,006, not_hard 3,062, source:behavioral 104, source:negations 334, source:nlqec 14, source:other 3,266, source:parse_pattern 350.

### L5-train-b-ltr-ce343cba2671764dda2b-s3

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8007 [0.7820, 0.8185] | 0.6323 [0.6052, 0.6592] | 0.4539 [0.3992, 0.5078] | 0.5594 [0.5243, 0.5941] |
| number_unit | 393 | 0.8349 [0.8191, 0.8502] | 0.7220 [0.6990, 0.7438] | 0.2074 [0.1679, 0.2481] | 0.5785 [0.5459, 0.6107] |
| long | 577 | 0.8159 [0.8022, 0.8293] | 0.6886 [0.6696, 0.7071] | 0.2718 [0.2360, 0.3083] | 0.5440 [0.5178, 0.5701] |
| hard | 1,006 | 0.8228 [0.8126, 0.8328] | 0.6941 [0.6794, 0.7087] | 0.2868 [0.2596, 0.3151] | 0.5679 [0.5479, 0.5873] |
| not_hard | 3,062 | 0.8262 [0.8205, 0.8318] | 0.6994 [0.6917, 0.7071] | 0.2804 [0.2648, 0.2965] | 0.5730 [0.5620, 0.5842] |
| source:behavioral | 104 | 0.8509 [0.8280, 0.8724] | 0.6807 [0.6415, 0.7184] | 0.2767 [0.1923, 0.3654] | 0.6596 [0.6050, 0.7119] |
| source:negations | 334 | 0.7855 [0.7664, 0.8039] | 0.6107 [0.5824, 0.6376] | 0.5023 [0.4495, 0.5569] | 0.5314 [0.4962, 0.5655] |
| source:nlqec | 14 | 0.5969 [0.4864, 0.7077] | 0.4374 [0.3048, 0.5629] | 0.7143 [0.5000, 0.9286] | 0.3214 [0.1607, 0.5000] |
| source:other | 3,266 | 0.8270 [0.8215, 0.8326] | 0.7109 [0.7036, 0.7181] | 0.2635 [0.2487, 0.2787] | 0.5635 [0.5528, 0.5746] |
| source:parse_pattern | 350 | 0.8492 [0.8358, 0.8620] | 0.6775 [0.6540, 0.7005] | 0.2289 [0.1861, 0.2727] | 0.6712 [0.6397, 0.7025] |

## Negation violation rate (dev)

Skipped: --no-negation.

## Run files

| System | sha256 (first 16) | Sidecar created (UTC) |
|---|---|---|
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | cd597e795d552898 | 2026-11-17T15:42:04Z |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | 0b01520fa4d87c06 | 2026-11-17T15:42:04Z |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0081d1d487a848aa | 2026-11-17T15:42:04Z |
