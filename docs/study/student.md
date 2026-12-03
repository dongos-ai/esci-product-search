# Student distillation and CPU export

Agent-written (2026-10-28). Implementation and verification continued 2026-10-30.

The student architecture is `cross-encoder/ms-marco-MiniLM-L6-v2`, pinned to cached revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`. Training uses a scalar head, the shared `tbc`
title/brand/color document template, and longest-first pair truncation at 64 tokens. Every run
records the source weights, tokenizer, input texts, candidate identities, seed, batch order,
teacher artifacts and implementation digest. Seeds 1, 2 and 3 are separate selectable runs.

## What the objectives mean

Let `s_i` be a student logit for candidate `i`, and `t_i` the teacher's expected corrected gain:

`t_i = P(E) + 0.1 P(S) + 0.01 P(C)`.

The teacher's four logits are converted to this expected gain in float64 before use. For each
normalized query `q`, form two distributions over its candidates:

`p_i = softmax(t_i / T)`, `r_i = softmax(s_i / T)`.

The loss is:

`alpha * T² * mean_q sum_i p_i log(p_i / r_i) + (1-alpha) * BCEWithLogits(s, gain(label))`.

The default temperature is 2 and alpha is 0.7. Teacher tensors are detached. The `T²` factor
compensates for the temperature's effect on gradients. KL is computed within each query,
including when that query's rows are not contiguous. Applying a single softmax to a mixed
batch would accidentally teach the student to compare products belonging to unrelated queries.
One-candidate queries have zero KL, and still contribute label supervision.

The hard-label component uses fractional targets E=1, S=0.1, C=0.01, I=0. These are gain targets,
not a claim that a Substitute has a 10% chance of being Exact. The raw scalar logit is the
ranking score; scoring never applies a sigmoid, which could create avoidable ties.

The matched label twin uses exactly the same model initialization, seed, candidate/query pool,
batch order, token length, optimizer and schedule, with `alpha=0`. Missing teacher artifacts
raise an error for the distilled arm. Choosing `--variant label` is the explicit fallback.

The default `kl-bce` remains the explicit scalar temperature-KL plus gain-label-BCE recipe.
The original portfolio recipe is also implemented as `--objective margin-mse`: compare all
unordered within-query pairs with squared error between student and detached target margins.
Each recipe needs its own experiment identity; results from the two objectives must not be combined.
Expected-gain teacher targets span only [0,1], so their ranking distribution can be fairly flat
at temperature 2. Temperature and alpha need dev validation rather than assumptions of benefit.

The default path uses judged training pairs. `student pool` additionally freezes all judged
train pairs UNION a named retrieved top-200 run. Unjudged rows have explicitly assumed gain 0
and label weight 0.1; they are not human Irrelevant labels. The augmented distilled arm uses
excluded-fold teacher targets for every row. The matched label twin uses the same pool and
pair weights equal to the smaller row weight. The original three-arm comparison adds a
judged-only distilled control. See [the full campaign record](../fragments/lab-student-full.md)
for commands, provenance, target/field ablations and the distinction between implementation
and completed training evidence.

## Why the teacher is cross-fitted

Teacher `f0` trains on normalized-query fold 0 and scores only fold 1; `f1` does the reverse.
`teacher_targets` validates both final checkpoints and their saved logit parquet checksums.
For each half it recomputes folds using `runs.fold_of(query_norm)`, verifies exactly one row
per held-out candidate, rejects training-fold and unknown rows, and matches the training-query
digest against the fold's exact training set. `leakage.assert_cross_fitted` then proves that no
normalized query appears in both the scored and trained sets. Joining happens by
`(query_id, product_id)` and returns teacher scores in the student's original row order.

This catches a full-teacher score accidentally substituted for an out-of-fold score, swapped
fold files, stale weights, incomplete candidate coverage, duplicated rows and corrupted files.
It cannot prove that the pretrained source models never saw ESCI before this project.

## Resuming training and scoring

The deterministic sampler shuffles whole normalized-query groups. A query is never split across
training batches; a query larger than the soft batch-size cap is kept whole. When group sizes
differ, each query gets its own batch. The matched arms use the same sampler. Every pair is seen
once per epoch. This is conservative and reproducible; length-grouped multi-query packing is a
possible throughput improvement, not a measured benefit of this implementation.

AdamW uses learning rate 2e-5, weight decay 0.01, linear decay with 10% warmup, and gradient norm
clipping at 1. Checkpoints atomically store weights, optimizer, scheduler, RNG, next batch index
and loss history. A changed recipe, data, tokenizer, teacher, or implementation refuses resume.
CPU is the CLI default. CUDA is optional and protected by the project's shared `gpu.lock`.

Training and scoring accept `--max-minutes`; expiry produces `PARTIAL`. A training summary is
written only after every requested step finishes. `--smoke` limits run in a separate directory,
are labeled as smoke, and cannot be scored/exported as trained L7 results. Score shards carry
both an identity contract and individual checksums. A resumed score job reuses only intact,
matching shards, and writes a complete run only after every candidate has a score.
Training records each resume session's start/end step, setup/loop wall time, throughput and
GPU peak allocated/reserved bytes. These observations are outside the recipe fingerprint.
Pool scoring records warm per-shard wall time, row/distinct-input count and truncation share,
then aggregates measured fold throughput. Counts of distinct inputs are within-shard counts;
cross-shard duplicates can recur.

Protocol-A scoring accepts dev and test candidates. It never opens test labels. Producing
training features from these full-data students is deliberately rejected because that would
require another round of student cross-fitting.

## The export and serving contract

`export_model` runs entirely on CPU, with at most two threads. It exports fixed opset 17 with
dynamic batch and sequence axes, optimizes using ONNX Runtime's BERT transformer optimizer,
and creates per-channel dynamic QInt8 MatMul/Gemm weights. Attention fusion is disabled so
Q/K/V projection matrices remain visible to per-channel quantization. The source model stays
fp32. Fused custom operators can omit intermediate type metadata, so the quantizer's default
intermediate tensor type is explicitly FLOAT, matching the validated source precision.

For hosts without VNNI, use `--reduce-range`. This is a host choice and is recorded in the
manifest; the export does not pretend to detect every deployment CPU automatically.
Dynamic quantization uses runtime activation scales and needs no calibration dataset.

The exporter compares fp32 ORT outputs against PyTorch at absolute tolerance 1e-5 on synthetic
empty, padded, truncated, singleton and mixed-batch probes. It loads and runs the int8 graph and
records raw-logit differences, without asserting relevance equivalence. The graph inspector
requires connected int8 matrices and positive scales with exactly one value per output channel.
The final one-output classifier has a single output channel, so its scale has length one.

`manifest.json` records SHA-256 for every asset, source identity, tokenizer settings, provenance,
precision, opset, optimizer, reduce-range setting, parity probes and quantization smoke evidence.
Exports are immutable: a different source or recipe needs a new output directory. An unfinished
`.building` directory cannot load as a deployment artifact. Load-time validation rejects missing,
extra, corrupted or path-escaping files.

`OnnxScorer(export_dir, quantized=True, threads=2)` only imports `tokenizers` and ONNX Runtime.
`score_pairs(queries, docs, batch_size=20)` returns one raw scalar logit per pair, or float64
expected gain for a declared four-class target ablation, in input order.
Pass one query's candidate list per call and preserve product ordering/batch size in evaluation.
Different int8 batch composition can change scores because the activation scale is shared.
Default HF64/batch20 results retain their canonical names. Every ONNX score result includes
`-onnx-l{length}-b{batch}-{fp32|int8}`; `--score-tag` adds a safe optional suffix. Exported64
fp32 therefore cannot overwrite HF64. `protocol-a-gate` uses the same export length and batch
for both precisions, with the same optional tag. Length32/64/128 are deployment ablations;
the saved trained tokenizer and training provenance stay at 64.

An export of cached pretrained weights is labeled `pretrained_baseline`; a trained student
requires `--trained-student` and a verified completed training summary. Baseline export success
does not mean a distilled model exists, or that its quality/latency gates pass.

## Commands

```powershell
# Legacy/default KL+BCE recipe. Original MarginMSE matrix commands are linked above.
# Run each arm for seeds 1, 2 and 3; repeat identical budgeted commands until DONE.
uv run esci student train --variant distilled --seed 1 --device cuda --max-minutes 8
uv run esci student train --variant label --seed 1 --device cuda --max-minutes 8

# Export an actual completed model using the path printed by the training job.
uv run esci student export --source <model-directory>/final --out <new-export-directory> --trained-student

# Match deployment's one-query, K=20 batching when measuring quantization quality.
uv run esci student score --variant distilled --seed 1 --splits dev --export-dir <export-directory> --int8 --batch-size 20 --max-minutes 8

# Baseline demonstration only: this does not fit ESCI or create a distilled student.
uv run esci student export --source cross-encoder/ms-marco-MiniLM-L6-v2 --out <new-baseline-export-directory>
```

CUDA commands require a free shared GPU and permission from its current scheduling context.
None were run during this CPU-only completion.

## Evidence collected on 2026-10-30

- Synthetic CPU tests cover analytic loss values/gradients, frozen teacher gradients, per-query
  invariance, explicit label-only selection, complete grouping, fold provenance, candidate
  coverage, stale identities, corrupt score shards, budget expiry, per-channel scale shapes,
  real tiny-model export/parity, immutable assets, CLI validation, and smoke-model rejection.
- Interrupting a tiny six-layer CPU fit after its first checkpoint and resuming yielded weights
  bit-identical to an uninterrupted fit, with dropout enabled. This is a resume test, not ESCI
  model training evidence.
- The cached pretrained MiniLM-L6 baseline was really exported at
  `ESCI_DATA/models/L7/baseline-minilm-l6-onnx`. fp32 PyTorch/ORT max absolute logit error was
  `4.76837158203125e-06` across six synthetic probes. The int8 graph had 38 quantized weight
  matrices and 37 vector-valued channel scales (the scalar head has one channel).
- On the same probes, maximum int8/fp32 raw-logit difference was `0.17176198959350586`.
  This is a numerical smoke result; dev gates are reported separately in the full campaign record.
- A fresh-process scorer produced finite int8 scores while neither torch nor transformers
  appeared in `sys.modules`.

One two-query, one-step real-data CPU smoke exists separately from full fits. Full student
training, three-seed comparison, distillation non-inferiority, sealed evaluation and named-host
latency remain unestablished by this record. Pretrained baseline dev int8 comparisons at
length32/64/128 are complete: descriptive fully judged TOST passes, while the coupled-unknown
catalog raw-DCG bound cannot establish equivalence. Those are not trained-student results.

## Explain-back questions

1. Why does KL over a whole mixed batch define the wrong learning problem?
2. Why detach the teacher, and why multiply KL by temperature squared?
3. How does normalized-query hashing prevent the same query ID alias from leaking folds?
4. What exactly must match before a checkpoint or score shard can be reused?
5. Why are the raw-logit parity test and the dev ranking-quality test different gates?
6. What changes when one candidate changes the shared activation scale in an int8 batch?
7. Which evidence demonstrates resumability, and which evidence would demonstrate that the
   teacher's training cost improves relevance?
