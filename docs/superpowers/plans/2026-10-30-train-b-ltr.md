# Train-B LambdaMART implementation plan

**Goal:** Train a new lexical ranker on normalized-query fold1, paired with the learned
retriever trained on fold0. Preserve every v1 source/model/run and the frozen33-feature math.

New files: `train_b_ltr.py`, `commands/train_b_ltr.py`, `tests/test_train_b_ltr.py`, and a study
guide/lab fragment. This is a distinct sharded LTR pool format, never a full-train student pool.

- [x] Write synthetic fold0/fold1/dev/test fixtures and watch missing implementation fail.
- [x] Build whole-query pool shards: every fold1 human pair union learned fixed-fusion
  top200; explicit assumed-I gain0/weight.1. Validate exact source/query/target/weight coverage.
- [x] Bind captured candidate/sidecar/prepared hashes, learned checkpoint/index/calibration
  context, exact fusion settings, cluster SHA and frozen feature/source signatures.
- [x] Build bounded numeric feature shards and exact global query groups. Reuse frozen
  target conversion,33 lexical feature math and memmap/LightGBM Dataset construction.
- [x] Fit three fixed160-round LambdaRank seeds with corrected gains, truncation50 and
  two threads. Save separate models with required top-level serving pairing fields.
- [x] Export bounded label-free A/B dev/test scores in new names, enforcing exact learned
  input pairing, hashes, all-query scope and resumable checksummed shards. A includes every
  judged candidate; B reranks200 and retains50 by default.
- [x] Verify focused tests/Ruff, obtain independent review and record CLI/source hash.

Real learned candidate production, fitting, dev selection and test scoring are separate
future runs. This task executes synthetic CPU fixtures only. Median LTR seed uses unrounded
dev A full-list nDCG, with exact-value ties assigned to the lower seed. The fixed-v1 student
plus learned encoder and freshly trained ranker is a pipeline contrast, not pure encoder
attribution.
