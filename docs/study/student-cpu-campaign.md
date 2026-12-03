# Scoring and exporting the fixed student campaign

This is an execution plan during the source freeze. It does not change the student trainer,
scorer, campaign runner or prospective selection records. Only completed full-fit summaries
are eligible; diagnostics, smoke fits and partial checkpoints are excluded. Root grants CPU
windows and owns GPU scheduling. The initial plan was read-only; the subsequently authorized
first CPU scoring block is recorded below. No export job has been run for this guide.

Current scheduling decision: CPU campaign scoring is paused after that pilot. Root has chosen
a uniform GPU-FP32 authoritative scoring policy for the full campaign (local commit993c161),
before any complete original student dev result. The CPU commands below document the existing
frozen CLI and pilot; they are not a plan to mix CPU/GPU scores or resume CPU scoring now.

## Canonical runs: all 24 fits, both splits

Use the existing CPU-only scorer. There is **no** `student score --device cuda` option.
`--splits dev,test` produces dev scores plus label-free test scores; it does not evaluate test
metrics or open test judgments. There are 82,360 dev pairs/4,068 queries and 181,701 test
pairs/8,956 queries: 6,337,464 scored pairs across all 24 fits, before deployment ablations.

Run these eight arms for each seed 1, 2 and 3:

| CLI variant | Experiment | Meaning |
|---|---|---|
| label | original-hybrid-aug | Matched augmented MarginMSE label control |
| distilled | original-hybrid-aug | Primary augmented cross-fit MarginMSE student |
| distilled | original-judged | Judged-only distillation control |
| label | original-hybrid-binary-bce | Binary target ablation |
| label | original-hybrid-gain-mse | Scalar gain target ablation |
| label | original-hybrid-class-ce | Four-class target ablation |
| distilled | original-hybrid-tbcb | Bullets field ablation |
| distilled | original-hybrid-tbcd | Description field ablation |

From the repository root, substitute exactly one table row/seed per granted block:

```powershell
$env:POLARS_MAX_THREADS='2'
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='2'
$env:TOKENIZERS_PARALLELISM='false'
.venv/Scripts/python.exe -m esci_search.cli student score --variant label --seed 1 --experiment original-hybrid-aug --splits dev,test --batch-size 20 --threads 2 --max-minutes 8
```

The scorer reads the saved recipe's field template and trained cap64; do not add a template,
objective or device flag. Canonical names are `L7-distilled-s{S}-{experiment}` and
`L7-label-twin-s{S}-{experiment}`. Models live at
`ESCI_DATA/models/L7/{variant}-s{S}-{experiment}/final`, with the completed summary in its parent.
Run files are `ESCI_DATA/runs/A/{dev|test}/{system}.parquet` plus JSON sidecars. Query caches
are `ESCI_DATA/artifacts/student/scores/{system}-{split}/q*/`.

Exit zero can mean **PARTIAL**. Preserve stdout/stderr and its final DONE/PARTIAL marker,
then repeat the identical bounded command to resume. Publish/recognize a run only after DONE
and checked canonical run/sidecar bytes and full A coverage. Stop on a refusal or error. A
partial fit is not made scoreable by creating a directory or renaming a checkpoint.

For the first timing block, root specified a native 3-GiB commit cap and affinity logical
CPUs8–11 (excluding14/15), with two numeric threads. Existing `loadtest.cap_memory(3)`,
`loadtest.pin([8,9,10,11])`, `loadtest.thread_environment(2)` and `loadtest.memory_usage()` can
wrap `cli.main([...])` in the same process, before importing heavyweight model libraries.
Record the cap/affinity readback, argv, whole-process wall/CPU, peak commit/working set and
the count of newly completed query-cache rows. A cap failure stops the pilot; do not silently
raise the cap or retry. All templates currently hydrate catalog text before joining candidates,
so first-tbc memory evidence must not be presented as measured tbcb/tbcd memory evidence.

The first real label-s1 block ran 2026-10-31 04:43:10–04:51:11UTC and exited0/PARTIAL. It
completed 51,671 previously unscored dev pairs/2,509 queries in480.610s wall/934.844s process
CPU:107.511 pairs/wall-second, including scorer import/model/input/checksum setup. Test scoring
had not started and no complete canonical dev run was published. Peak native commit was
2,208,903,168bytes(2.057GiB), peak working set1,586,745,344bytes(1.478GiB), under the enforced
3-GiB cap; affinity readback was8–11 and all numeric pools2. Exact argv, resources, runtime
versions, before/after cache census and invocation text are saved under
`results/completion/student-cpu-profiles/label-s1-first.{json,log}` and
`label-s1-first-invocation.txt`.

At that measured tbc rate alone, the remaining30,689 dev pairs would take about4.76min, one
181,701-pair test split28.17min, and all24 dev/test sets about5.11/11.27 wall-hours respectively.
These are conditional extrapolations, not measurements of other fits/templates. Resume setup,
cache verification, template length and final serialization add costs. Warm-cache replays are
not forward-pass throughput. Root receives the first block's measurements before scheduling
continuations or automatic scoring of other fits.

## Dev analysis and seed policy

Evaluate only dev runs while choosing models/configurations. For one bounded report block:

```powershell
.venv/Scripts/python.exe -m esci_search.cli ladder --split dev --B 10000 --max-minutes 8 --no-negation
```

This reports all available dev runs, so identify canonical student runs explicitly and exclude
old smoke/legacy recipes from campaign claims. `--no-negation` avoids the separate catalog
violation audit during a small resource window; the final report must retain that evidence.
Repeat on PARTIAL. Per-run bootstrap caches preserve completed work.

The primary augmented distilled tbc/64 checkpoint uses median-dev seed S, sorting the three
unrounded corrected-linear full-list nDCGs by `(value, seed)` and taking the middle. F1.6 uses
the matched label arm at the **same S**. Report the label arm's own median separately; it is
not substituted for that control. All three seeds remain available for sign/seed-SE procedure
analysis and descriptive final-family results. A dev-selected label fallback, if authorized by
the operating policy, uses its own actual checkpoint/seed and records the reason.

List all 24 completed A/test run names in the preregistration builder's `descriptive_runs`
under family1 before its single read, as well as every other reference needed for the ladder.
Their existence is label-free evidence, not evaluated test performance. Primary hypotheses
remain exactly8+2, with the separate four-test slice family.

## Immutable deployment exports and matched precision scores

After the canonical dev seed/model choice, export that completed fit separately at each
deployment cap32/64/128. Export always uses CPU; each immutable directory holds FP32 and
per-channel dynamic-int8 graphs, tokenizer, checksums and parity evidence. These are inference
ablations of a cap64-trained model, not separately trained cap32/cap128 models.

```powershell
$fit = 'C:/Users/researcher/esci-data/models/L7/distilled-s1-original-hybrid-aug'
.venv/Scripts/python.exe -m esci_search.cli student export --source "$fit/final" --out "$fit/onnx-l32" --trained-student --max-length 32 --threads 2
.venv/Scripts/python.exe -m esci_search.cli student export --source "$fit/final" --out "$fit/onnx-l64" --trained-student --max-length 64 --threads 2
.venv/Scripts/python.exe -m esci_search.cli student export --source "$fit/final" --out "$fit/onnx-l128" --trained-student --max-length 128 --threads 2
```

Replace the example seed/model with the actual selected checkpoint; a label fallback uses its
label directory. Export has no cooperative `--max-minutes` argument, so root must grant a
separate measured CPU window. Never label an old pretrained export as a newly trained model.

Score each selected export with **both** precisions at the **same** per-query batch cap.
For example, at cap32/K10:

```powershell
.venv/Scripts/python.exe -m esci_search.cli student score --variant distilled --seed 1 --experiment original-hybrid-aug --splits dev --export-dir "$fit/onnx-l32" --batch-size 10 --threads 2 --max-minutes 8
.venv/Scripts/python.exe -m esci_search.cli student score --variant distilled --seed 1 --experiment original-hybrid-aug --splits dev --export-dir "$fit/onnx-l32" --batch-size 10 --int8 --threads 2 --max-minutes 8
```

Names include `-onnx-l32-b10-fp32` or `-onnx-l32-b10-int8`; canonical HF64 runs are preserved.
The served A run must be exactly one member of its compression pair. Do not compare HF64
against an int8 cap32 export and call it quantization alone.

Actual catalog quantization gates use full dev engine traces for each LTR-present/deleted
upstream. Derive K10/20/50 prefixes via `esci trace-prefix derive`, then score each selected
K batch afresh with `esci trace-prefix gate`. Do not slice K50 predictions to represent K10.
Use root's approved independent **plain raw-DCG** budget and descriptive proxy budget from
`results/operating_point_prospective_policy.json`; A's dimensionless nDCG margin is different.
The actual fixed grid has36 points (two upstreams ×3K ×3caps ×2precisions). Detailed selection,
fallback and latency rules belong to that prospectively recorded policy, not to this guide.

## CPU versus a later GPU scoring block

The frozen current scorer is CPU-only. CPU profiling is the immediately available path; a
later GPU scorer would require a separately reviewed implementation after the source freeze,
not an unsupported flag or hidden device change. Keep eval/eager FP32, highest matmul precision,
TF32 disabled and autocast/BF16 disabled. Preserve per-query product-ID order, batch20,
longest-first truncation, the saved template/cap and `student.ranking_scores` (including the
four-class expected-gain ablation). Validate real complete-query CPU/GPU parity and near-tie
ranks before choosing the authoritative backend. Device/backend/source-aware cache namespaces
are required: current CPU cache identities must never silently contain GPU scores. Final
FP32/int8 compression comparisons remain matched CPU ONNX at the chosen operating point.
