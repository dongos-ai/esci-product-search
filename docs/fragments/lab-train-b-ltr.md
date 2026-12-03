# Fresh ranker for the train-A learned retriever

The new `train_b_ltr.py` / `esci train-b-ltr pool|prepare|train|score` branch trains on
normalized-query fold1, paired with the selected learned encoder trained on fold0. Its
separate `esci-train-b-ltr-pool-v1` query-sharded pool preserves every fold1 human pair/query,
union learned fixed-fusion top200. Unjudged pairs remain explicit assumed gain0/weight.1
targets. The pool is not a full-train student pool and cannot masquerade as one.

The encoder's original registered prepared/catalog/cluster source bytes, exact query scope,
learned run/sidecar hashes and checkpoint/index/calibration/fusion context are bound into
the model. Required serving fields are `paired_dense_index_id`, `paired_fusion_params` and
`paired_clusters_sha256`. The33 lexical features and target/Dataset primitives are reused
from frozen source. Three fixed160-round corrected-gain LambdaRank seeds use truncation50
and two threads, with bounded numeric shards, memmaps and a checked binary Dataset.

Independent review reproduced accepted seed-swapped artifacts and consistently rehashed
wrong query-group boundaries/target classes. Regression tests watched those failures before
fixes. Complete caches and training now reconstruct exact ordered keys/targets/weights and
query groups from the verified source pool; requested and manifest/contract seeds must match.
The reviewer independently ran all15 focused tests with Ruff clean and found no remaining
substantive blocker in scope. Tests use tiny real CPU LightGBM models plus synthetic inputs.

Real learned candidates, large-pool memory/fit measurements, dev seed choice and final score
exports remain separate future runs. This implementation did not read real data or sealed
judgments, run CUDA or modify frozen v1 models/source/runs. The fixed-v1 student plus learned
encoder and fresh train-B ranker is a pipeline contrast, not pure encoder attribution.
The guide is `docs/study/train-b-ltr.md`.
