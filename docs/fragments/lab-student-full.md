# Original student campaign preparation, 2026-10-30

Agent-written. This extends the earlier judged-only KL implementation toward the original
experiment. It does not claim that student fitting or confirmatory gates are complete; the
parent's separate teacher ledger records the completed full teacher and scheduled fold fits.

## Implemented recipes

- The legacy/default scalar `kl-bce` recipe remains explicit and reproducible.
- `--objective margin-mse` restores the original scalar within-query margin objective. It
  compares every unordered candidate pair within a normalized query, using squared error
  between student and target score differences. Teacher targets are detached.
- The original three arms are augmented distilled, matched augmented label twin, and
  judged-only distilled control, each selectable with seeds 1/2/3. The two augmented arms
  have exactly the same query/candidate pool, initialization, ordering and optimizer recipe.
  The judged-only control keeps the same training query population with fewer candidates.
- Augmentation is the **union of all human-judged training pairs and retrieved top-200**.
  A union can contain more than 200 products for a query. Retrieval ranks determine pool
  membership only; they are not student input features.
- Human labels retain corrected gains and weight 1. Unjudged items have explicitly recorded
  assumed gain 0 / label weight 0.1 for the label twin. They are never represented as human
  Irrelevant judgments. Margin pair weight is the smaller of its two row weights. The
  distilled arm instead uses out-of-fold teacher scores for every row, with unit weight.
- Optional label-target ablations are `binary-bce`, `gain-mse`, and `class-ce`. Every target
  ablation gets a fresh seeded head, preventing a retained scalar head versus fresh class
  head from being mistaken for a target effect. Four-class output order is E/S/C/I; ranking
  uses corrected expected gain computed from raw logits in float64.
- Existing shared templates `t`, `tbc`, `tbcb`, `tbcd` support field ablations. Training stays
  capped at 64 tokens. Teacher inputs remain its recorded `tbcb` recipe.
- Every new objective/pool/template experiment requires a named `--experiment`, reflected in
  model/run paths. Source, candidate, text, teacher, seed, order and code fingerprints refuse
  reuse under a different experiment. Swapping lexical and hybrid pools requires a new
  experiment identity; a lexical pool is never called hybrid.

## Cross-fitted augmented targets

`student pool-score` scores all augmented pairs with the fold teacher that excluded their
normalized query. The full teacher is not an accepted pseudo-label source. Validation checks
the complete current train query set, exact teacher training-query fold hashes, checkpoint
hashes, key coverage, scored-fold identity and finite scores. This includes every unjudged row.

Shards resume under a contract binding pool bytes, both checkpoint hashes, both teacher
training fingerprints/max lengths, teacher source hashes, student scorer source hash and
scoring recipe. The reader reconstructs the current contract and refuses code/recipe drift;
it does not merely trust the saved proof. Fold query disjointness is checked again on load.

The first eager fused-pool preparation exceeded a native 5 GiB commit cap before producing
an artifact. Preparation now drives all judged query IDs in sorted shards of 100 queries,
retaining OOV queries, hydrating only each shard's wanted products and appending Parquet row
groups. Exact original Float32 gains, Float64 weights, row order and semantic query/text/CSV
hashes are regression-tested, including Unicode, quoted multiline strings and overlaps.
Completed query shards have checksums; `--max-minutes` returns PARTIAL under a `.building`
directory. Only a complete manifest/parquet is atomically published. Source retrieval and
catalog hashes are checked before and after construction. Completed reuse verifies the
immutable inputs and Parquet footer/count without eagerly loading the full pool.

Pseudo-label scoring loads only IDs/query norms for the independent fold proof and streams
teacher text batches from Parquet. Held-out rows accumulate to the same exact score-shard
size and order across arbitrary Arrow/row-group boundaries, so this changes memory use,
not scoring batches. Full pool hashes are checked before and after scoring. Completed shards
reuse without loading a model or taking the GPU lock. Student training projects away the
unused teacher document rather than holding both long text columns.

The real frozen hybrid pool then completed in **36.360 seconds**, with native peak working
set **1.423 GiB** and committed memory **1.676 GiB** under the same 5 GiB cap. It contains
**3,528,804 pairs / 16,820 queries**, including **3,191,511 explicitly assumed unjudged rows**
and no queries without retrieval candidates. Its location is
`ESCI_DATA/artifacts/student/pools/B-hybrid-rrf-k200`; pool identity
`9e2ed0791bb9400a2e36c81dad62f4cec4433913931e1f0e7c15a245b2f47f14`, parquet SHA-256
`637fa0a3652a76136c223f2f7a0c64b29857becb86125b33a198eb2ff63dd4c2`.
The full build log is `artifacts/student/pools/B-hybrid-rrf-k200-build.log`. This is completed
data preparation, not completed pseudo-label scoring or student training.

The current augmented scorer is explicitly fp32. It has no TF32 switch. A potential TF32
optimization requires an actual paired profile first, then an explicit separately keyed
precision recipe and source freeze. No precision change was silently introduced.
The completed full-teacher dev probe found 304.93 versus 454.02 distinct pairs/second for
fp32 versus TF32, a 1.489x speedup on 200 queries/4,245 pairs (4,238 distinct inputs). Mean
nDCG changed by -0.00005955, maximum expected-gain difference was 0.00292555, and 30 queries
changed displayed order. The root kept the original FP32 pseudo-label policy despite that
speedup. These warm times include encoding/collation/transfers and exclude model/tokenizer load.

Each scored shard records wall seconds, pair count, within-shard distinct-input count and
truncation fraction in its fold progress. The completed target manifest aggregates actual
fold throughput. Cross-shard duplicates can recur; summed distinct counts are explicitly
labeled as such. Student progress/summary additionally record each resume session's start/end
step, pair count, setup/loop time and GPU peak allocated/reserved bytes. Telemetry is excluded
from the numerical recipe and does not alter checkpoint RNG/optimizer restoration.

## Export and deployment ablations

`student export --max-length 32|64|128` produces distinct immutable fp32/int8 exports. The
manifest preserves the trained model's 64-token provenance and labels a changed inference
length as a deployment ablation, not another fitted model. Position-embedding limits are
checked. `OnnxScorer` honors the manifest token cap and either returns raw scalar scores or
float64 expected gain for an explicitly declared four-class target ablation.
Canonical HF64/batch20 run names remain intact. ONNX run names always include length, query
chunk size and precision (`-onnx-l64-b20-fp32`, for example), with optional `--score-tag`.
`protocol-a-gate --batch-size 20 --score-tag selected` reads the same separately named fp32/int8
operating point. Tokenizer artifacts saved after training declare the trained 64-token cap.

The source model template is recorded in the export. Serving and trace collection consume
that exact template through the shared text layer; the root integration added the matching
template and K=10/20/50 bundle settings. No shared text implementation was changed here.

## Two separate quantization evaluations

`student protocol-a-gate` writes coverage-complete fp32/int8 dev candidate runs and performs
paired normalized-query-cluster TOST on full-list nDCG. This is the original primary
quantization endpoint and requires an explicit dimensionless nDCG margin.

`student trace` freezes the deployed engine's exact pre-cross-encoder IDs, query/doc text,
order and upstream scores. It calls `SearchEngine.rerank_candidates`; it does not independently
reimplement retrieval, fusion or LTR ordering. The contract pins bundle bytes, query scope,
operating point, student/serving/text/LTR/retrieval source hashes, Python and dependency
versions. Both cache reuse and trace load refuse a changed upstream implementation/runtime.
Pilot traces are explicitly marked; empty-retrieval queries remain in the evaluation population.

`student quantization-gate` scores each frozen query batch in its original order and entirety,
with fp32 and int8. Thus unjudged candidates affect the actual dynamic activation scales.
Its robust catalog comparison uses an explicit **raw DCG@10** margin, distinct from the
Protocol-A nDCG margin:

1. For each product compute `d_i = exposure_int8_i - exposure_fp32_i`, using the evaluator's
   tie-aware expected DCG on basis gains for the exact discounted exposure, including ties
   crossing the cutoff.
2. Known human grades contribute `known = sum(gain_i * d_i)`.
3. Unknown grades have one shared value per product across the two precisions. Sharp bounds
   are `lower = known + sum(min(d_i,0))` and `upper = known + sum(max(d_i,0))` over unknown items.
4. Paired cluster one-sided gates test mean(lower) > -margin and mean(upper) < margin. Both
   must pass; their intersection-union p-value is the larger one-sided p-value.

Optional all-zero/all-Exact endpoint nDCG TOST is labeled a **proxy**. It cannot establish
shared-unknown-label equivalence: swapping two unknown IDs leaves both endpoint metrics
unchanged even when the true DCG difference could be large. A regression explicitly catches
that example, plus a tie straddling K and the fully judged case where bounds collapse.

Every dev report is exploratory unless its exact margin/model/procedure was registered
prospectively. The compression budget must come from the eventual measured teacher gain;
the original numerical margin estimates are not silently treated as registered evidence.

## Executed CPU evidence

- One actual cached MiniLM-L6 label smoke used two real train queries and one optimizer step
  on CPU. It finished in 17.438 seconds including setup, lives in `L7/label-s3-smoke`, and is
  explicitly excluded from completed-model scoring/export. This is not a real-data full fit.
- Prepared teacher train tokens for 337,293 pairs / 16,820 queries at max length 320. Total
  time was 133.672 seconds (119 seconds tokenization), with truncation share
  `0.19655314518830808`. The cache `train-L320-f4a06a4332084060.npz` is shared by full/f0/f1;
  fold pair counts are 168,200 and 169,093. No model/CUDA was loaded for preparation.
- Built lexical staging pool `ESCI_DATA/artifacts/student/pools/B-bm25-k200` in 45.984 seconds:
  **3,476,081 pairs / 16,820 queries**, including **3,138,788 explicitly assumed unjudged rows**.
  All 85 empty lexical query pools remain through their judged pairs. Whole-query batches have
  median 209 pairs and maximum 321. This staging/fallback pool is not a hybrid result.
- Pool identity: `5a408408dda76351008dffa2882f5a86e5d0e66155e072a22506c80bfa431519`.
  Pool parquet SHA-256: `0e8710ca7e2046d4ce4f384e0f534d5bde38184e8af5400bf7a2f11c2c1069d6`.
- Actual cached baseline MiniLM-L6 length-32 and length-128 CPU exports each passed fp32 parity
  with max absolute raw-logit error `4.76837158203125e-06` across six synthetic probes.
  Corresponding int8/fp32 maximum raw-logit errors were `0.2105097770690918` and
  `0.13054418563842773`. Both retain `pretrained_baseline` provenance; neither is a student
  efficacy result. The earlier length-64 baseline remains available.
- A full 4,068-query K20 trace finished in 475.39 seconds before strengthened runtime identity
  was added. It is deliberately not reused. The checked `-v2` trace is collected separately.
- A real tiny CPU fold-checkpoint → augmented target → shuffled student-row alignment test
  passes. All five training objectives resume bit-identically, including dropout, optimizer,
  scheduler, RNG and batch position. Tiny fit → trained export → both complete candidate runs
  → Protocol-A TOST is also exercised end to end.
- After critical review fixes, global CPU tests passed: **1684 passed, 1 skipped, 152 deselected,
  6 xfailed, 20 expected ONNX exporter/tracing warnings in 152.00 seconds**. Full log:
  `C:\Users\researcher\AppData\Local\Temp\esci-student-full-reviewed-pytest.log`.
  Ruff passed. No CUDA jobs or sealed-label reads were started by this agent.

Frozen source SHA-256:

- `student.py`: `59877c7db4097c799074c2f04f5b533b4852951196fe45e92b7c99636a2a8132`
- `commands/student.py`: `1d0ff6cfa0ddff7e58500e16bbd439303ae36b79dcd14669e27a43c43b38453c`

## Execution sequence after GPU scheduling

1. Complete the full teacher, dev scores and gate versus the strongest L3. Complete f0/f1
   fits and their judged out-of-fold scores. The root schedules all GPU blocks.
2. Choose the final candidate source from dev evidence. Build its frozen train union with
   `student pool --candidate-run B-hybrid-rrf --out <pool>`; explicitly retain the lexical
   experiment name when using the available B-bm25 fallback.
3. Generate augmented out-of-fold targets with `student pool-score --pool <pool> --device cuda
   --max-minutes 8`, repeating only after PARTIAL and respecting foreign GPU refusals.
4. For each seed 1/2/3, run `student train --variant distilled --objective margin-mse --pool
   <pool> --experiment original-<source>-aug ...` and the matched `--variant label` command.
   Run the judged-only distilled control with no `--pool` and its own experiment name.
5. Execute the explicit target and field ablations, dev-score every fitted seed, report seed
   spread and choose the predeclared median-dev checkpoint for conditional deployment results.
6. Export the selected checkpoints, freeze actual serving traces at K=10/20/50, and run both
   the primary Protocol-A gate and the robust catalog-batch comparison with separate margins.
   Repeat export lengths 32/64/128 for the operating-point Pareto.

Augmented fp32 teacher scoring is a material remaining cost. The measured small dev profile
above is not a pool-throughput measurement: candidate lengths and within-shard deduplication
can differ. Actual first-shard and aggregate pool timings must drive the schedule. No completed
student matrix, distillation gain, trained-student quantization equivalence or held-out result
is claimed by this preparation record.

## Concrete commands and timing ledger

Each CUDA command below is one foreground block granted by the root's GPU schedule. Repeat
the same command after PARTIAL; stop on GPU UNAVAILABLE. These commands use the now-published
frozen hybrid pool and its own experiment identity. The earlier lexical staging pool is a
separate artifact and is not silently reused for this matrix.

```powershell
$studentDataRoot = if ($env:ESCI_DATA) { $env:ESCI_DATA } else { Join-Path $env:USERPROFILE "esci-data" }
$studentPoolPath = Join-Path $studentDataRoot "artifacts/student/pools/B-hybrid-rrf-k200"
$studentExperiment = "original-hybrid-aug"

# Full teacher, dev gate, and out-of-fold sources. These are seed-1 teacher recipes.
uv run esci teacher train --variant full --epochs 1 --max-minutes 4
uv run esci teacher score --variant full --splits dev --max-minutes 4
uv run esci teacher gate --out results/teacher-gate-dev.json
uv run esci teacher train --variant f0 --epochs 1 --max-minutes 4
uv run esci teacher train --variant f1 --epochs 1 --max-minutes 4
uv run esci teacher score --variant f0 --splits train,dev --max-minutes 4
uv run esci teacher score --variant f1 --splits train,dev --max-minutes 4

# All augmented rows get targets from their excluded-fold teacher.
uv run esci student pool --candidate-run B-hybrid-rrf --out "$studentPoolPath" --top-k 200 --query-shard-size 100 --max-minutes 8
uv run esci student pool-score --pool "$studentPoolPath" --device cuda --threads 2 --shard-size 512 --max-minutes 4

# Instantiate each of these three commands separately for seeds 1, 2 and 3.
uv run esci student train --variant distilled --seed 1 --objective margin-mse --pool "$studentPoolPath" --experiment "$studentExperiment" --epochs 1 --batch-size 32 --lr 2e-5 --device cuda --threads 2 --max-minutes 4
uv run esci student train --variant label --seed 1 --objective margin-mse --pool "$studentPoolPath" --experiment "$studentExperiment" --epochs 1 --batch-size 32 --lr 2e-5 --device cuda --threads 2 --max-minutes 4
uv run esci student train --variant distilled --seed 1 --objective margin-mse --experiment original-judged --epochs 1 --batch-size 32 --lr 2e-5 --device cuda --threads 2 --max-minutes 4

# Completed full fits only. Scoring/export are CPU and keep experiment identities separate.
uv run esci student score --variant distilled --seed 1 --experiment "$studentExperiment" --splits dev --max-minutes 8
$studentFinalPath = Join-Path $studentDataRoot "models/L7/distilled-s1-original-hybrid-aug/final"
$studentExportPath = Join-Path $studentDataRoot "models/L7/exports/original-hybrid-aug/distilled-s1-l64"
uv run esci student export --source "$studentFinalPath" --out "$studentExportPath" --trained-student --max-length 64 --threads 2
uv run esci student protocol-a-gate --variant distilled --seed 1 --experiment "$studentExperiment" --export-dir "$studentExportPath" --out results/student-int8-protocol-a.json --margin <FROZEN_NDCG_MARGIN> --B 10000 --max-minutes 8

# Freeze a bundle's exact K candidates. Omit --max-queries for full dev.
uv run esci student trace --bundle <FROZEN_BUNDLE_PATH> --out <NEW_TRACE_PATH> --max-minutes 8
uv run esci student quantization-gate --trace <NEW_TRACE_PATH> --export-dir "$studentExportPath" --out results/student-int8-catalog.json --raw-dcg-margin <FROZEN_RAW_DCG_MARGIN> --B 10000 --max-minutes 8
```

Run the target ablations on the same selected pool with `--variant label --objective
binary-bce|gain-mse|class-ce` and separate experiment names; use seeds 1/2/3 for each.
Run the two extra field arms with `--variant distilled --objective margin-mse --template
tbcb|tbcd`, the same pool/teacher targets, and separate experiment names. Together with the
default tbc arm, this is three field settings. The core three-arm matrix is 9 fits, the target
matrix adds 9 fits, and the two extra field settings add 6 fits: 24 fixed-epoch student fits
before any conditional smaller-backbone fallback. Inference length changes do not add fits.

Timing needed before extrapolating the remaining schedule:

- Record achieved teacher steps/s and setup/checkpoint time from its saved sessions; do not
  substitute the old 7-iterations/s estimate for the current measured blocks.
- Profile fp32/TF32 on fixed dev inputs after the full teacher finishes, then on excluded-fold
  augmented inputs before choosing a pseudo-label precision. Record warm collation/transfers/
  forward time, distinct pairs/s, numerical errors, tie-aware ranking changes and input hashes.
- Measure one full-recipe student block for augmented and judged-only pools: setup time,
  completed optimizer steps/pairs, elapsed lock time and peak GPU memory. Resume the same full
  recipe rather than treating a step-limited smoke as a completed fit.
- Record CPU export time separately from scoring, and serving HTTP latency separately from
  all offline quality jobs. Concurrent quality jobs are not an isolated two-vCPU latency result.

The completed full-teacher summary reports 10,541 optimizer steps, 1,502.5 loop seconds,
1,541.3 wall seconds and 7.016 steps/second across two resumed sessions. Its measured peak
allocated/reserved GPU memory was 8,354/10,200 MiB. This is a completed full-teacher fit;
the fold-target and student campaigns have separate completion records and remain separate
from these throughput measurements.

The strengthened full-dev K20 trace completed in **399.953 seconds**, with **80,503 candidates**
over **4,068 queries**, including **15 empty retrieval queries**. Its current source/runtime
identity at execution was `f474a22a449280e07a709c3cd472c8c9b847ef9501eff6ccb37d902fa838961a`;
parquet SHA-256 `5a0ee555effbf1747900f0de1467682c294bf1171f413b82270186ce78b2d247`.
It lives at `artifacts/student/serving-traces/8f8008334982e4e30731fad1-k20-dev-v2` under ESCI_DATA.

Pretrained baseline quality execution uses the byte-identical delivered CPU runner,
[`scripts/baseline_quality.py`](../../scripts/baseline_quality.py), with two threads per job,
resumable eight-minute blocks and separate length-32/64/128 results. Its explicit descriptive
margins are nDCG 0.0015 for fully judged Protocol A and raw DCG@10 0.01 for the coupled-unknown
catalog bound gate. These are exploratory numerical checks, not prospective compression
margins or evidence that a distilled model has been fitted. Reports are stored under
`ESCI_DATA/artifacts/student/baseline-quality/len{32,64,128}/` and are recorded only after all
scores for their stated population exist.

```powershell
$env:POLARS_MAX_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
uv run python scripts/baseline_quality.py --length 32 --mode both --max-minutes 8 --ndcg-margin 0.0015 --raw-dcg-margin 0.01 --B 10000
```

Repeat for lengths 64 and 128, and repeat an identical command after PARTIAL. `--mode A`
and `--mode B` can resume the two independent stages separately. The script copied from its
active temporary location preserves its bytes/hash, so existing scoring caches remain valid.
The v2 trace also archives its six pinned source files under `runtime-source/`; source hashes
remain inspectable after later hybrid-serving changes. Re-freezing a different upstream
pipeline creates a different experiment rather than relabeling these historical baseline data.
The historical B runner intentionally refuses a changed current runtime. Reproducing that
report requires its archived source files in an isolated checkout with the pinned dependency
versions; a new serving implementation must freeze a new trace and output path instead.

All six pretrained-baseline dev stages completed. Fully judged Protocol A includes 4,068
queries and 82,360 pairs per length. The exact catalog trace includes the same 4,068-query
population, 15 empty queries and 80,503 candidate pairs. TOST uses 10,000 normalized-query
bootstrap replicates, alpha 0.05 and the descriptive margins above. These per-length tests
are unadjusted exploratory comparisons, not a multiplicity-controlled confirmatory family.

| Inference tokens | A fp32 nDCG | A int8 nDCG | int8 minus fp32, 90% CI | A TOST p | Catalog shared-unknown mean raw-DCG delta bounds |
| --- | --- | --- | --- | --- | --- |
| 32 | 0.831501 | 0.831643 | +0.000142 [-0.000392, +0.000683] | 0.000100 | [-0.147881, +0.144748] |
| 64 | 0.832903 | 0.832099 | -0.000804 [-0.001350, -0.000277] | 0.016898 | [-0.157941, +0.155705] |
| 128 | 0.832857 | 0.832245 | -0.000611 [-0.001173, -0.000046] | 0.004200 | [-0.159001, +0.155779] |

All A tests pass descriptive equivalence at plus/minus 0.0015. Every catalog shared-unknown
intersection-union gate fails to establish equivalence at plus/minus 0.01 raw DCG@10
(combined p=1.0). Their one-sided confidence envelopes are respectively [-0.153313,
+0.150275], [-0.163449, +0.161190], and [-0.164518, +0.161293]. This is a lack of identification
under unknown relevance, not evidence that actual relevance fell by those worst-case amounts.
The all-zero/all-Exact nDCG endpoint proxies both pass at lengths 64/128; the length-32 upper
proxy fails. Endpoint proxy agreement cannot replace the shared-unknown comparison.

Reports are `protocol-a.json` and `serving-candidates.json` inside each length directory.
Their input scope, export/checkpoint identities, score cache identities and full TOST/bound
outputs are preserved. CPU stages ran on a shared desktop and sometimes concurrently, so
their elapsed times are not serving latency estimates. The root's chosen final operating point
must use its trained model's own frozen margins, quality evidence and actual served precision;
none of these baseline results supplies a catalog-wide int8 equivalence claim.

Final student source frozen for pool/target/fitting publication:
`7fd04221d2b6128b4811703f87e78c586c1da8d3c64fd6cd2abdc4d29b54350c` (`student.py`),
`3d4ba8b4e0560916ce0c86f2174953b5308279dc3ae539b36e458fdc9944407a`
(`commands/student.py`). The pool target recipe explicitly sets and records PyTorch float32
matmul precision `highest`; a regression starts with inherited `high` and verifies actual
fold scoring restores the required policy. No TF32 pseudo-label switch was added.

After this source freeze, the full CPU suite (`pytest -m 'not data and not gpu' -q`) passed
with **1,728 passed, 1 skipped, 152 deselected, 6 xfailed and 20 expected ONNX warnings in
101.40 seconds**, with Polars/OMP/MKL/OpenBLAS pools capped at two threads. Full output:
`C:\Users\researcher\AppData\Local\Temp\esci-student-frozen-final-pytest.log`. Ruff and the
actual tiny fold-scoring/export/resume regressions also pass. No CUDA work was run by this
student implementation worker; the parent owns GPU scheduling and full-model execution.

## Completed augmented targets, 2026-10-31

All3,528,804 augmented targets completed before08:33:41 UTC. The frozen reader independently
validated all16,820 training queries, exact pair keys, finite expected gains and both teacher
checkpoint/source contracts. The f0 teacher trained on8,357 normalized queries and scored the
other8,463; f1 used the reverse split. Both overlap counts are zero. The final432 score shards
contain1,775,010 and1,753,794 rows respectively. Target Parquet SHA256 is
`107847eeec998808ea665dc1b9f8898614ae51cb20cb48e5cc212e7f3194bc6e`.

The separate validation took6.49 seconds under a native6-GiB cap, peaking at2,463,703,040
committed bytes, with no training library imported or inference performed. The two recorded
teacher warm-call totals are5,746.91 and5,633.86 seconds; these exclude setup/serialization
and must not be added to the overlapping reservation wall time. Full proof and profiles are
in [the validation receipt](../../results/completion/augmented-target-validation.json).
The primary distilled matrix then started; fitting and quality evaluation remain separate.

The [supervision-weighting clarification](lab-student-weighting.md) states what the matched
label contrast identifies. It changes teacher/hard targets and relative unjudged pair weights
together; it cannot isolate either component's causal effect. No existing fit or policy was
changed by this interpretation note.
