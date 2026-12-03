# Release integration checklist

Independent metadata/source audit, 2026-10-31 04:36:59 UTC; BM25 gap closed at the
timestamp recorded in `results/completion/bm25-test-runs.json`. This is a release checklist,
not a preregistration input or permission to read either final test family. No final-family
read, test judgment access, test metric calculation, CUDA work, model load or training was
performed for this audit. The BM25 completion used label-free test candidates only.

## Active campaign and checkpoint integration

The active block is `results/completion/research-blocks/20261031T042350Z-48064`.
Its completion scope is checked training/profile/embedding artifacts, not project completion.
The fixed student policy was declared at 04:14:38 UTC with zero full fits complete. It
explicitly records 24 fits; the campaign source contains exactly eight recipes × three seeds:

| Recipe | Target/objective | Fields | Candidate pool |
|---|---|---|---|
| original-hybrid-aug label twin | human/assumed labels, MarginMSE | tbc | augmented |
| original-hybrid-aug distilled | excluded-fold teacher, MarginMSE | tbc | augmented |
| original-judged distilled | excluded-fold teacher, MarginMSE | tbc | judged only |
| original-hybrid-binary-bce label | binary BCE, fresh head | tbc | augmented |
| original-hybrid-gain-mse label | gain MSE, fresh head | tbc | augmented |
| original-hybrid-class-ce label | four-class CE, fresh head | tbc | augmented |
| original-hybrid-tbcb distilled | excluded-fold teacher, MarginMSE | tbcb | augmented |
| original-hybrid-tbcd distilled | excluded-fold teacher, MarginMSE | tbcd | augmented |

Every recipe uses seeds 1/2/3, one full epoch, soft batch cap32, lr2e-5, two threads and
length64. The original MarginMSE matched arms retain the same pretrained scalar head;
the three target ablations use fresh heads. Prior KL and CPU smoke recipes are separate.
The 24-fit count is deliberate, not an expansion discovered after observing development scores.

Observed execution matches that schedule. The real retriever profile is a nondeployable
10-step mined/seed1 CUDA timing fit with the registered pool, schedule, algorithm and package
identities. Its metadata says `profile-complete`, not a completed quality fit. The first student
is the full `label-s1-original-hybrid-aug` recipe with stop_at16,820. Its first eight-minute
child returned PARTIAL at step8,394 and its next session resumed at exactly8,394; the audit
snapshot observed step10,800. Its fingerprint remained unchanged. Its teacher field is null,
as required for the label twin. A partial checkpoint is not a completed fit.

A follow-up metadata check found the final summary created at04:42:14 UTC: status complete,
16,820 steps, 3,528,804 training pairs and16,820 queries, with that same fingerprint and the
full unchanged recipe. The completed summary is pinned in the audit JSON. Canonical scoring
was handed to the student lane after the short BM25 CPU job exited.

The augmented pool contains 3,528,804 pairs/16,820 queries, with identity
`9e2ed0791bb9400a2e36c81dad62f4cec4433913931e1f0e7c15a245b2f47f14` and pair-file SHA
`637fa0a3652a76136c223f2f7a0c64b29857becb86125b33a198eb2ff63dd4c2`.
The fixed controller order is: timing profile → three label twins → augmented out-of-fold
FP32 target scoring → remaining21 student fits → nine learned retriever fits → nine catalog
embedding jobs. Follow-up CPU ANN, evaluation, ONNX, trace, bundle and load jobs are outside
that block's completion claim.

- [ ] Each completed student has a verified final summary, full stop step and current
  source/data/text/query-order/optimizer/head contract; partial files never fill final roles.
- [ ] Before distilled augmented fits, `teacher-e1/targets.json` and its verified target file
  must exist for the entire pool. At this snapshot they were intentionally still pending.
  The score stage must use f0/f1 only on excluded normalized-query folds, full FP32 logits,
  length320 and the fixed8192-row shard recipe. The full teacher is not an OOF substitute.
- [ ] Preserve the full/f0/f1 teacher fingerprints and checkpoint/score contracts in completed
  students. Existing human OOF train-score counts are169,093+168,200=337,293; these do not
  establish completion of the much larger augmented target pool.
- [ ] Choose the learned dense arm with the frozen nine-fit rule, then its median seed;
  calibrate the same256 ANN queries and keep the fixed-v1 fusion recipe. The timing profile
  and old CPU smoke fits are excluded from that selection.
- [ ] Train the separate learned-candidate fold1 LTR only after selected learned train
  candidates exist. Verify encoder/index/fusion/cluster pairing in its pool, models and bundle.
  Comparing final bundles then includes candidate and LTR changes, not a pure encoder effect.

## Required role map

All names below are qualified as `protocol/system`. “Ready” means both dev/test parquet
and sidecar were present in the metadata inventory, not that this audit re-ran the full
preregistration validation. The builder must still verify exact bytes, complete populations,
sidecars and cross-split provenance. Pending names are patterns, not selected systems.

| Role | Concrete existing reference or required future artifact | Status |
|---|---|---|
| served | actual selected L7 ONNX length/K/precision/scoretag run | pending |
| teacher | A/L6-teacher | ready |
| best_l3 | A/L3-bge-reranker-v2-m3, current recorded dev winner | ready |
| readme | A/L4-readme-s2, median corrected dev full-list nDCG | ready |
| distilled | A/L7-distilled-sS-original-hybrid-aug, canonical HF64 | pending |
| label_twin | A/L7-label-twin-sS-original-hybrid-aug, same S | pending |
| fp32_student | selected checkpoint's matched ONNX FP32 run | pending |
| int8_student | same checkpoint/length/K/scoretag, ONNX int8 run | pending |
| bm25_A | A/L1-bm25-tuned | ready; test gap closed |
| fix | A/L5-lambdamart-s1 | ready; fixed S4 seed |
| no_fix | A/L5-lambdamart-noneg-s1 | ready; fixed S4 seed |
| fused | B/B-hybrid-rrf, frozen v1 fusion reference | ready; root semantic review |
| bm25_B | B/B-bm25 | ready |
| finetuned_dense | B/B-trained-dense-{arm}-s{seed}-{checkpoint16} | pending |
| base_dense | B/B-dense | ready |
| final_pipeline | actual immutable final bundle's complete B evaluation run | pending |

README median inputs are .8518879570971369/.8528466249280391/.8529441171630886 for
seeds1/2/3. Primary distilled seed S is instead the middle of sorted(unrounded dev nDCG,
seed) for its own three seeds. Use that same S for the matched label and judged-only controls,
regardless of their own median. Independent recipe references use their own declared median;
the targeted fix pair remains seed1. Served must be exactly one compression-pair member.
A dev-selected label fallback needs the explicit operating-choice reason and semantic review.

Use null selected seed for unseeded system names, including B-dense and B-hybrid-rrf; an
implementation sidecar's seed0 does not turn their names into fitted seed0 references.

## Additional descriptive runs to freeze before the first read

Use the following concrete ready inventory to decide every intended extra now. Add only
references beyond the roles to `descriptive_runs`, with actual positive dev-trial counts and
the seed parsed from each name. An entry freezes a run; it does not add a formal hypothesis.

| Family | Ready additional references | Purpose |
|---|---|---|
| family1 | A/L0-expected-random; A/L1-bm25-untuned | complete lexical ladder |
| family1 | A/L2-minilm-l12-zs; A/L2-bge-small-zs | zero-shot bi-encoder anchors |
| family1 | A/L3-msmarco-minilm-l6; A/L3-msmarco-minilm-l12 | non-best zero-shot rerankers |
| family1 | remaining A/L4-readme-s1/s3; A/L4-readme-h400-s1/s2/s3 | seed and head-size context |
| family1 | A/L5-lambdamart-s2/s3; A/L5-lambdamart-noneg-s2/s3 | matched fix seed robustness |
| family1 | A/L5-lambdamart-cosine-s3 | zero-shot cosine feature reference |
| family1 | A/L5-fused-lambdamart-s1/s2/s3 | explicit assumed-I augmented LTR context |
| family2 | B/B-hybrid-rrf; B/B-fused-ltr-s1/s2/s3 | fixed-v1 candidate/funnel references |

Pending L7 descriptors should include the canonical primary's other seeds, same-seed
label twins, the same-S judged-only control, intended target/field arm medians and their
procedure-level three-seed dev evidence. Add learned dense/fusion and train-B LTR context
in family2 only after complete selected dev and label-free test runs exist. Record actual
final-bundle B runs separately from offline candidate reranking.

Do not silently use these incomplete historical pairs as descriptive test references:

- L5-lambdamart-cosine-s1/s2 have dev only; seed3 is the existing complete reference.
- The six pretrained L3 ONNX length/precision diagnostics have dev only. Their development
  selection evidence remains valid without creating extra test references.
- L6-teacher-f0/f1 have dev only and are excluded-fold training helpers, not the full teacher.
- L4-readme-full-s1/s2/s3 have test only. Preserve their published-recipe anchor history;
  the internal-train/dev-compatible canonical L4-readme-s1/s2/s3 are already complete.
- The ten RRF trial names and old B-ltr-lexical-s1 have dev only. Use the frozen canonical
  B-hybrid-rrf selection, not ten redundant test configurations.
- Sixteen-query pilots remain artifacts-only; they cannot fill full-population roles.

## Hypothesis and evidence closure

The frozen builder currently requests these exact tests; do not silently describe all as
one-sided superiority:

| Comparison | Endpoint | Test/direction |
|---|---|---|
| F1.1 served–BM25 A | irrelevant@4 | superiority, lower better |
| F1.2 served–BM25 A | full-list nDCG | superiority, higher better |
| F1.3 teacher–best L3 | full-list nDCG | superiority, higher better |
| F1.4 served–teacher | full-list nDCG | NI, delta_total |
| F1.5 served–README | full-list nDCG | NI, delta_total |
| F1.6 primary distilled–matched label | full-list nDCG | two-sided |
| F1.7 int8–FP32 | full-list nDCG | TOST, delta_int8 |
| F1.8 fused–BM25 B | clustered DCG@10 lower | two-sided |
| F2.1 learned dense–base dense | clustered DCG@10 lower | two-sided |
| F2.2 final pipeline–BM25 B | clustered DCG@10 lower | two-sided |

F1 Holm8 and F2 Holm2 each have alpha .05. Separate secondary Holm4 consists of three
served–BM25 A nDCG NI comparisons (parser negation, parse_pattern, behavioral) and fixed
L5seed1–nonegseed1 checkable violation@1 superiority, lower better. Upper catalog endpoints
corroborate descriptively; plain B and clustered A remain explicitly separate units.

- [ ] Build the input with exactly roles, operating_choice, selected_seeds, dev_trial_counts,
  evidence and descriptive_runs. Cover all16 roles in both seed and count dictionaries.
- [ ] Freeze the actual dev-only operating point, complete selection evidence JSON hashes,
  served checkpoint, both export manifests, immutable bundle and complete test score runs.
  Selected-K quantization must use real per-query prefix batches, not truncated K50 scores.
- [ ] Attribute tuning effort honestly: BM25 has27,360 distinct scorers/28,800 raw grid
  points, RRF has10 trials, current teacher gate compares9 L3 configurations, learned dense
  has9 declared quality fits, and the student campaign has24 fits before the attempted
  operating-point grid. Role counts need semantic review; do not fabricate a grid count.
- [ ] Derive margins from actual teacher–BM25 dev nDCG: delta_total=.1×gain,
  delta_distill=.75×delta_total and delta_int8=.25×delta_total. Positive gain and resolved
  conservative cluster-aware power are required before registering the NI/TOST claims.
- [ ] Freeze the unseen-train normalized-query population, exact text/source slices, all four
  gain tables, auxiliary catalog/candidate hashes, joint family sources and descriptive runs.
  Bootstrap settings are10,000/seed0. Preserve empty B queries in every complete population.
- [ ] Review the actual prepared registration and archived evidence, commit with a clean tree,
  then execute the ledgered final family reads under the owner's existing instruction to
  complete the project. This audit has not generated that artifact; a new permission prompt
  is not a substitute for the required prospective freeze and source validation.
- [ ] After final selection, rerun actual immutable-bundle loopback HTTP load tests and refresh
  closed-ledger cost attribution. Publish rejection/error rates beside success-conditioned
  latency. Historical8f8008 results are a baseline, not the final bundle or a cloud SLA.

The metadata inventory and provenance snapshot are in
`results/completion/release-integration-audit.json`. This checklist records a point in time;
active training progress will continue beyond it.


## Final local branch integration

The original checkout is on `agent-build`; local `main` still points to scaffold commit `a1dbb6f` and is an ancestor of the completed work. There are no remotes. After all GPU/CPU workers have exited and the full authorized study and release verification are complete, fast-forward local `main` to the reviewed project commits and leave the checkout on `main`. Preserve all study/family registration bytes and commits. Do not check out the old scaffold while a source-frozen worker is active; update the ref to the identical reviewed tree before switching, or wait until all workers are finished. Confirm ancestry and a clean tree before integration. No public push is implied.
