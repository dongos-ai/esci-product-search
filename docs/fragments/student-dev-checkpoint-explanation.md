# Explaining the current student checkpoint choice

**Interim DEV evidence, affected by selection and conditional on these fitted checkpoints.**
The [selection receipt](../../results/student_checkpoint_selection.json) reports
`test_labels_read: false`. This explanation uses its published aggregates and the
[token-audit JSON](../../results/student_token_audit.json); it adds no statistical analysis
or held-out result.

The selector evaluated canonical CUDA FP32 scores on 4,068 development queries, using
corrected-linear full-list nDCG. Rounded for display:

| Training seed | Augmented KD | Matched label twin |
| --- | ---: | ---: |
| 1 | 0.863416 | 0.845874 |
| 2 | 0.862434 | 0.844587 |
| 3 | 0.862929 | 0.844948 |

The fixed rule sorts unrounded dev means, then seed, and takes the middle entry. It selects
KD seed 3 and keeps label seed 3 as its matched control. Choosing the highest-scoring KD
seed would depart from that rule.

KD3's recorded teacher-retention check **fails**. The student-minus-teacher difference is
**−0.01775346**, with a **90% interval [−0.02057614, −0.01501625]**. The frozen distillation
loss allowance is **δ = 0.0036633224 nDCG**. For noninferiority, the lower interval bound must
clear the allowed-loss boundary, −δ. Here the interval lies below that boundary, consistent
with the receipt's `passed: false`.

The positive KD-versus-label dev contrast answers a different comparison. KD3 can score above
its label twin while still falling short of the teacher-retention target. The receipt records
label-median minus primary-KD as **−0.01798045**. The fallback rule permits the label checkpoint
only when the primary teacher check fails **and** the label's own median scores above the
primary KD checkpoint. The second condition fails here, so the selector retains KD3 and
records `fallback_reason: null`. The teacher-retention gate remains failed. Keeping this
checkpoint for export and operating-point evaluation waives no model-quality requirement
and establishes no deployment or test outcome.

The teacher interval comes from 10,000 paired query-cluster bootstrap replicates for that
fixed selected checkpoint. It describes query-sampling uncertainty after dev selection.
The table's three fitted seeds describe training variation; the interval does not combine
that variation into a procedure-level guarantee. The full teacher supplies the reference;
fold models f0/f1 supply out-of-fold targets for queries they did not train on. Those roles
do not provide independent full-teacher seed replicates.

The matched student comparison changes supervision in two linked ways. KD uses cross-fitted
teacher expected-gain margins with uniform pair weights. The label twin uses human gains
and assumed-zero targets for retrieved unjudged items, downweighting pairs involving those
assumptions. The shared pool records their relative weight as 0.1. The loss normalizes by
total pair weight, so that value does not imply a fixed reduction in each batch's gradient.
The contrast concerns this joint target-and-weighting recipe. It cannot isolate a causal
effect of soft targets alone; see the [weighting explanation](lab-student-weighting.md).
External starting-checkpoint exposure to ESCI also remains unaudited, as documented in
[model provenance](../model-provenance.md).

The primary checkpoints trained with the `tbc` template and a 64-token cap. The
[operating-point policy](../../results/operating_point_prospective_policy.json) fixes inference
caps of 32, 64 and 128 using the same trained weights. The changed caps are deployment
ablations; they do not represent training at those lengths or establish a preferred export.

The completed MiniLM tokenizer audit covers 3,528,804 train candidate-pair rows per template
at cap64 with `longest_first` truncation:

| Template | Mean uncapped pair tokens | Pairs exceeding 64 tokens | Capped IDs changed from TBC |
| --- | ---: | ---: | ---: |
| `tbc`: title, brand, color | 45.7224 | 9.7779% | 0.0000% |
| `tbcb`: TBC plus bullets | 192.6826 | 82.0751% | 77.2044% |
| `tbcd`: TBC plus description | 152.5563 | 54.6075% | 47.6265% |

These counts weight candidate-pair rows, rather than products or queries in equal shares.
Pair lengths include the query and special tokens. Adding a field changes both content and
the content that fits the token budget; the changed-ID fractions also rule out assuming
that clipping removes all added-field differences. Interpret a field ablation under that
combined input change. The audit measures no quality effect or training memory, covers the
student tokenizer rather than the ModernBERT teacher tokenizer, and supplies no percentiles
or cap32/cap128 truncation rates. See the [audit scope](../study/student-token-audit.md) and
[training/export distinction](lab-student-full.md#export-and-deployment-ablations).

Evidence pins: selection JSON SHA256
`5b761b7dcec6843fc8caf129e2f45cf26055483458ac0782f1ae48118864f273`;
token-audit JSON SHA256
`a6e9a8cdeaa7cafaf8f34799cbdd2300881b896a535b78a954b545823ed5183a`.
The selection receipt's completion status covers this checkpoint choice; it makes no final
grid, full campaign, or held-out-family completion claim.
