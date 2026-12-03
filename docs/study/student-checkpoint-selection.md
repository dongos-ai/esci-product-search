# Choose the checkpoint before the serving grid

The fixed student campaign has eight recipes and three seeds per recipe. The served
checkpoint starts with the original augmented TBC/64 MarginMSE distilled recipe. It
does not start with whichever target or field ablation happens to score highest.

`scripts/select_student_checkpoint.py` implements the already-declared choice from
`results/student_prospective_selection.json` and
`results/operating_point_prospective_policy.json`. It requires the three primary
distilled runs and three matched label runs. Each must have completed actual training
and complete, parity-qualified canonical CUDA FP32 dev/test candidate scores. The
existing controller validates those bytes, model/recipe contracts, per-device parity
proof and source/runtime identities on CPU; this helper never discovers or uses CUDA.
Test candidate scores contain no judgments, and no test metric is calculated here.

For each arm, sort `(unrounded full-list dev nDCG, seed)` and take the middle of three.
The primary distilled seed is S. The F1.6 label control keeps exactly S even when the
label arm's own median is a different seed. Under a three-way exact tie, the declared
middle-of-sorted-pairs rule chooses seed2.

The helper recomputes the primary's teacher noninferiority screen using the existing
query-cluster statistics, B10000/seed0 and the frozen distillation margin. It verifies
the teacher/BM25 anchor run hashes and the original margin derivation. A label fallback
requires both a failed primary NI screen and strictly greater dev nDCG from the label
arm's own median. It records that reason and the failed primary goal. It does not
change the matched control, target recipe, field template or margin.

Run from the integrated repository after those six canonical scores exist:

```powershell
.venv/Scripts/python.exe scripts/select_student_checkpoint.py
```

The CLI enforces a4-GiB Windows process commit cap, affinity8–11, two numeric threads
and hidden CUDA devices. Missing prerequisites return pending/exit3 without publishing
a selection. Changed policies, corruption and provenance mismatches refuse execution.

The immutable output is `results/student_checkpoint_selection.json`, format
`esci-student-checkpoint-selection-v1`. It records primary/matched/label-median/served
seeds, the actual NI decision, six unrounded dev means, training and checkpoint
identities, both splits' run hashes, fixed policy hashes and all captured source/input
hashes. A second call must reproduce the same report; it cannot overwrite a changed
choice. Recheck the recorded sources before the operating grid and joint registration.
Publication holds an output-specific file lock, validates the complete report identity
and rechecks captured source bytes inside that lock. Concurrent writers cannot replace
an earlier choice. An output cannot overwrite a captured input, source or model file.

Completion of this receipt means the primary/control checkpoint choice is ready. The
remaining target/field fits,36-point grid, final serving runs and held-out families
retain their separate completion requirements. These development screens are affected
by reuse and selection; they are not multiplicity-adjusted held-out conclusions.

Tests cover the exact median/tie rule, strict two-condition fallback, different
matched/own-median controls, invalid evidence, an actual synthetic Parquet/run/evaluator
pipeline, immutable JSON reuse and a training-summary mutation during final validation.
They also exercise competing publishers, source changes before publication and a
modified choice attempting to reuse an older report identity.
The implementation and this guide are AI-agent written.
