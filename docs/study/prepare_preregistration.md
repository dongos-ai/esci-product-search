# Preparing the joint prospective registration

`scripts/prepare_preregistration.py` prepares the existing schema-version-1 JSON registration
(JSON is valid YAML 1.2). It does not commit, execute a family, read test judgments or claim
the project is complete. Root must review the actual selections and evidence, commit the
registration with a clean working tree, and separately authorize each final family read.

Run only after every selected dev **and label-free test score run** is complete:

```powershell
uv run python scripts/prepare_preregistration.py --config prereg/selection.json
```

The default output is `prereg/prereg.yaml`; `--out` can prepare a separate candidate JSON/YAML
file. No real registration was generated when implementing this builder. Tests use synthetic
dev labels and label-free synthetic test candidates; final evaluation APIs are forbidden.

The input has exactly six keys:

```json
{
  "roles": {"served": "A/ACTUAL-SYSTEM", "teacher": "A/ACTUAL-SYSTEM"},
  "operating_choice": {"rerank_k": 20, "max_length": 64, "precision": "fp32", "selection_rule": "actual documented dev rule"},
  "selected_seeds": {"served": 1, "teacher": null},
  "dev_trial_counts": {"served": 3, "teacher": 1},
  "evidence": {"operating_point": {"path": "../results/ACTUAL-SELECTION.json", "sha256": "ACTUAL-64-CHARACTER-SHA256"}},
  "descriptive_runs": [{"family": "family1", "system": "A/L0-random", "selected_seed": null, "dev_trials": 1}]
}
```

This abbreviated shape is illustrative, not a runnable selection. Fill **every** role below
in `roles`, `selected_seeds` and `dev_trial_counts` with actual frozen artifacts and trial counts.
Use `A/system` or `B/system`, never an unqualified name. A selected seed must match the system
name; use explicit `null` for an unseeded system. Evidence paths are local JSON files, relative
to the input config unless absolute. Their supplied SHA256 must match their exact bytes.

| Protocol | Required roles |
|---|---|
| A | served, teacher, best_l3, readme, distilled, label_twin, fp32_student, int8_student, bm25_A, fix, no_fix |
| B | fused, bm25_B, finetuned_dense, base_dense, final_pipeline |

`bm25_A=A/L1-bm25-tuned`, `bm25_B=B/B-bm25`, `fix=A/L5-lambdamart-s1` and
`no_fix=A/L5-lambdamart-noneg-s1` are fixed. F2 requires a `B/B-trained-dense-*` learned-DENSE
run against `B/B-dense`, not a fusion run substituted under either role.

The primary augmented distilled checkpoint uses its three-seed median dev full-list nDCG seed,
S (unrounded corrected-linear values; sort by value then seed and take the middle). F1.6 uses
the label twin at the **same S**, even if the label arm's own median differs. This is why the
input is `selected_seeds`, not `median_seeds`. The output records that rule explicitly.
Matched arms must both use the full fixed MarginMSE recipe and the same pretrained scalar
head, initial source, learning rate, weight decay, soft batch cap, temperature, data, text,
schedule, stop step and implementation. Only variant, teacher, alpha and experiment may differ.
Target-ablation/fresh-head label models cannot stand in for this mechanistic control.

`served` must be an L7 run and exactly one of `fp32_student`/`int8_student`. The pair must use
its actual recorded training fingerprint/recipe, inference length, per-query batch size and
score tag. Both are separately named ONNX runs, for example `...-onnx-l32-b10-fp32` and
`...-onnx-l32-b10-int8`. Their serving cap/batch may differ from the canonical HF64 runs used
by the separate distilled/twin contrast. A label fallback may be served after dev selection;
its own checkpoint seed governs the compression pair. It requires a nonempty
`operating_choice.fallback_reason` and root's final semantic review. Serving is not silently
forced to use the distilled checkpoint.

`descriptive_runs` freezes every additional reference needed by the one permitted family read:
the complete L0–L7 ladder (including non-best L3, cosine LTR and judged-only students) and any
fixed-v1/v2 B pipeline context. Each entry names `family1` or `family2`, a safe `A/system` or
`B/system`, its actual `selected_seed` (or null) and positive `dev_trials`. Empty is allowed for
minimal synthetic fixtures. Duplicate entries for the same family/system refuse. Extras get
the same dev/test byte, sidecar, coverage and cross-split provenance checks as primary roles,
and are included in that family's frozen run hashes. Their dev aggregates/selection metadata
are recorded; they add **no** formal comparison or Holm hypothesis. Include them before the
first read; adding an unregistered reference afterward would require another label read.

The builder derives `delta_total=0.1*(teacher-BM25)_dev`, `delta_distill=0.75*delta_total` and
`delta_int8=0.25*delta_total` from corrected-linear full-list dev nDCG. Nonpositive teacher gain
refuses the requested NI/TOST registration. F1 has exactly eight comparisons (including two
NI tests at `delta_total` and quantization TOST at `delta_int8`), F2 exactly two catalog
comparisons; each family has alpha .05. TREC is omitted. The separate secondary Holm family
has S1 parser negation, S2 `source=parse_pattern`, S3 `source=behavioral`, and S4 checkable
negation violation@1 for the fixed matched seed-1 pair. Bootstrap settings are B=10,000/seed0.

Primary test IDs exclude every normalized query string seen in train. Slice IDs come from
query text and source tags, not test labels. The registration freezes all four gain tables,
cluster-credit B evaluation, descriptive plain B/clustered A, per-comparison dev differences
and cluster-aware conservative Holm power, per-system dev aggregates, source hashes, selection
counts, auxiliary snapshots and the retained-gain request. Upper catalog bounds corroborate
the lower-bound comparisons descriptively; they are not extra primary hypotheses.

Every dev/test run is checked against its exact bytes and sidecar, including protocol,
system, split, counts, A coverage and B rank continuity. Both joint families also pass the
existing `confirmatory._sources` boundary before publication. B runs may have legitimate empty
queries; explicit producer population/empty-query proofs are checked when present. Dev/test
recorded model and scoring provenance must agree. The selected checkpoint/configuration
remains the inferential unit: these conditional tests do not replace the three-seed procedure
analysis or eliminate dev selection bias.

Input JSON/evidence are archived beside the registration in `prereg-inputs/`, with exact hashes.
All source and data hashes are rechecked before writing; freeze time is the actual UTC clock
and cannot be supplied/backdated. A shared access-ledger lock prevents racing a final read.
The builder refuses after either final family was read, refuses replacing a different frozen
registration, and checks archive bytes on an identical replay. Hash equality establishes
artifact identity; root's semantic review must still establish that the recorded selection
rules and trial counts describe the experiments actually performed.

Focused verification:

```powershell
uv run pytest tests/test_prepare_preregistration.py -q
```
