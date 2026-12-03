# Train-A retriever add-on: preparation and safeguards

Agent-written (2026-10-30). The original dense-alone lower bound fails BM25 on dev even though
the prospectively agreed hybrid-versus-BM25 point-bound rule passes. The full add-on remains in
scope. No fine-tuned quality gain or completed GPU fit is claimed here.

The fixed three-arm design is in-batch only, plus human-I, then plus eligible zero-shot dense
ranks101â€“500. Each retains all72,678 Exact-positive pairs from8,357 train-A queries. Known E/S
and their duplicate components cannot become negatives. The mined margin is
`negative <= positive - abs(positive)*0.05`; at most two explicit negatives are chosen per
positive. Actual unjudged and human-C mined inputs are marked contrastive assumptions.

An actual-data schedule preflight refused the first preparation before any fit: query14457
had a human-I product and an E product both rendering to `Becoming.` under the encoder's tbc
input, despite differing under richer catalog fields. The fix unions existing catalog groups
with exact cleaned tbc input groups, without labels. The superseded `train-a-v1` artifacts remain
as diagnostic evidence and must not be used for training.

The intermediate string-corrected artifact is `ESCI_DATA/artifacts/retriever-finetuned/train-a-v2-input-safe`.
Its identity is `d70e0876ff3007c2aef972250a518403141cffd12c6f8b97be6178c5170320ef`.
Preparation completed in120.4343274 seconds using CPU2 under a native5GiB commit cap;
peak working set was1.902GiB and peak commit2.495GiB. The three matched arms have:

| Arm | Positive examples | 0 explicit negatives | 1 | 2 |
|---|---:|---:|---:|---:|
| in-batch | 72,678 | 72,678 | 0 | 0 |
| plus human-I | 72,678 | 30,555 | 9,704 | 32,419 |
| plus mined | 72,678 | 14,648 | 5,242 | 52,788 |

A subsequent pinned-tokenizer preflight checked all131,971 known train-A E/S pairs against
123,408 selected negative tuples from both explicit arms, covering154,536 products and153,995
unique strings. It found26 colliding tuples across two query/negative pairs: `FLOW` versus
`Flow` in a Logitech mouse title, and `TENA` versus `Tena` in a brand. String equality alone
therefore cannot justify an inference-input safety claim. This probe took13.8006684 seconds
and is retained as `train-a-v2-input-safe/token-identity-probe.json`. No model was fitted.

The final preparation uses actual pinned token IDs, including special tokens and max512
truncation, unioned with the catalog components, in `train-a-v3-token-safe`. Its identity is
`83e65a53510d9238d61e522f861ffddb45edd47366d390b43e62ad283d041fb6`.
It finished in195.2163829 seconds with peak working set1.947GiB and commit2.536GiB under a5GiB
native cap. V1 and V2 preparation artifacts remain as superseded diagnostics. All72,678 Exact
positives and8,357 train-A queries are retained, and explicit-negative counts match the table
above because eligible alternates replaced excluded aliases.

The final exhaustive probe checked123,408 selected negative tuples against131,971 known train-A
E/S pairs, grouped by normalized query, over154,532 products and153,991 unique strings. It found
**zero token-ID collisions** in18.6103239 seconds. The reproducible CPU-only driver, complete
JSON and stdout are retained under the dense artifacts and final preparation directory.

Final shared positive schedules have1138/1137/1143 batches for seeds1/2/3 respectively, in each
arm:10,254 optimizer steps across all nine full fits. Every schedule covers every positive
exactly once. Seed1 has1135 full64-row batches and residual sizes3/4/31; seed2 has1135 full
batches plus3/35; seed3 has1135 full batches plus five singletons,2/4/27. Residuals are retained,
and their ordering/membership are identical across arms. Checksums are in `batch-schedules.json`.

All arms share each seed's positive-batch schedule, built using the union of their negative
safety constraints. The actual installed CachedMNRL loss supports B anchors, B positives and
N actual explicit negatives even when N differs from B; a real tiny backpropagation test checks
finite nonzero gradients. There are no filler empty negatives or dropped positives.

The manual AdamW loop avoids new datasets/accelerate dependencies. It atomically checkpoints
weights, optimizer, scheduler, Python/NumPy/Torch RNG and the positive-batch cursor. The bounded
resume test compares final losses and weights bit-for-bit with an uninterrupted fit. Profiles
cannot be exported as full checkpoints. The initial recipe is one epoch, batch64, cached
mini-batch16, learning rate2e-5, weight decay0.01, warmup10%, max length512, and seeds1/2/3.

The final-source real mined-arm CPU smoke completed one optimizer step with loss
2.185612916946411. The step took13.6076912 seconds and the whole process24.9904865 seconds;
peak working set2.040GiB and commit2.769GiB stayed under its5GiB cap. It lives in a separate
`cpu-smoke-mined-s1-token-safe-final` profile namespace and cannot be exported as a full fit.
An injected loss failure also proves model offload occurs before leaving the resource guard.
The learned-index publisher now binds `encoder-source.json` to the actual completed graph ID.

GPU profiling and all nine full fits await an orchestrator-granted shared GPU lease. CPU timing
has not been substituted for a GPU estimate. After fitting, the selected checkpoint needs its own
full-catalog embeddings, graph, exact ANN calibration, dev bounds, train-B LambdaMART and
fixed-student distribution-shift assessment. V1 weights, graph, runs and pool remain frozen.

Once the orchestrator grants a GPU window, the timing-only command is:

```powershell
.venv/Scripts/python.exe -m esci_search.cli retriever train --arm mined --seed 1 --device cuda --profile-steps 10 --max-minutes 3 --batch-size 64 --mini-batch-size 16 --epochs 1 --learning-rate 2e-5
```

For each of arms `in-batch`, `labeled-i`, `mined` and seeds1/2/3, run the same command without
`--profile-steps 10` and with `--max-minutes 8`. Repeat a `PARTIAL` fit only within a newly granted
GPU block. Foreign/preflight refusal stops the attempt. `export`, `embed` and CPU `index`
subcommands retain separate checkpoint namespaces and verify actual model/tokenizer bytes.

Before the first CUDA fit, the nine-fit procedure was registered in
`results/retriever_prospective_selection.json` (identity
`50db943a2dc2d00a1dc5df5a74e1be623f457e3300e61c7583e2dc0049f18fd8`).
The record binds the final preparation, all three shared positive schedules, actual source
hashes, token-identity probe, fixed hyperparameters, same256-query ANN calibration and unchanged
v1 fusion. Arm selection uses learned dense retrieval three-seed mean clustered DCG lower, with1e-12 ties broken by
mean upper then fixed arm order. The chosen seed is the middle `(clustered lower,seed)`.
Every seed and descriptive same-sign/2SE evidence will be retained, with the selection caveat.
The current full trainer source is
`e1e1570182a0bcabdaddc599a4810bcaaccb1f279ef76fae4a7d66ea02a0ddee`; the
training algorithm fingerprint is
`f6df09b8ae025f4c06d46b43bf0d23aee8456155b450b4804deb2bc13091675e`.

The separate CPU evaluation path is now implemented in `retriever_evaluation.py` and
`esci retriever-eval calibrate|retrieve|fuse|report|select`. Synthetic tests exercise a real
local384d BERT/CLS/Normalize encoder, catalog embeddings, HNSW/exact calibration, central
Protocol B run publication, frozen fusion and paired plain/clustered dev bounds. They also
check the nine-fit rule, median seed, token-safe preparation's nested shard layout, source
and recipe rejection, failed ANN recall gates, empty queries and consistently self-rehashed
report corruption. Final selection recomputes metrics and requires10000-draw reports.

A bounded readiness diagnostic checked all actual current final-preparation shards and
catalog bytes in2.0937586 seconds, with peak commit534,786,048 bytes under a3GiB cap. It used
synthetic completion metadata only to reach those input guards; no full fit or model was
created or labeled complete. Real fine-tuned training/quality results remain pending the
shared GPU queue. The study guide documents the exact separate run and ranker-pairing schema.
