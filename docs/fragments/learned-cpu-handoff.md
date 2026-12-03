# CPU handoff after the nine learned catalog embeddings

This is an execution checklist, not evidence that the jobs ran. The exact nine model
directories and command arguments are expanded in
`results/completion/learned-cpu-handoff.json`. Do not edit frozen source or either
prospective record. Do not rebuild or overwrite the zero-shot graph, runs or fusion grid.

The required order is: for each of the nine completed full fits, verify embeddings,
build HNSW, calibrate ANN on the registered256 dev texts, retrieve dev, apply fixed fusion,
and report dev. Then select the registered arm/median seed across all nine reports. Only
that checkpoint needs subsequent train/test candidate runs. None of these operations
opens test judgments.

## Resource window

Run one large CPU job at a time. Current student training has about9GiB private commit
and only4–6GiB host RAM free; that is not an ANN-build/calibration window. Plan a native
12GiB commit cap and at least14GiB physical RAM available before HNSW or calibration.
This is a conservative planning allowance, not a measured learned-index peak. HNSW and
the temporary exact FlatIP copy coexist, with transient vector-capacity allocations.
Use an8GiB cap and at least10GiB available for retrieval/report/selection. Fusion is
lighter but should remain serialized with the other catalog jobs.

Construction explicitly uses at most8 offline threads; query encoding, search and parity
use2. The original full-catalog graph took378.8s with8 construction threads, giving a
same-size nine-graph reference of56.82min. Learned timings and efSearch are unmeasured;
do not treat this as an SLA or a total pipeline forecast. Calibration, report and select
currently have no time-budget argument or internal resume. Give them an uninterrupted
CPU window. Index, retrieve and fuse accept8-minute cooperative budgets and resume from
their checked parts.

Each final graph is about2.20GB and fp32 vectors are1.87GB. Nine graph/vector pairs are
about34.08GiB before models, query packages, optimizer checkpoints, runs and temporary
journal copies. One construction can temporarily retain an additional graph-sized file.

## Exact existing CLI

Run from the repository in PowerShell. This wrapper only invokes existing CLI code and
the existing native Windows memory limiter; it does not create or edit a script.

```powershell
$esciPython = (Resolve-Path -LiteralPath '.venv/Scripts/python.exe').Path
$env:POLARS_MAX_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:RAYON_NUM_THREADS = '2'
$cpuLauncher = @'
import sys
from esci_search import loadtest
loadtest.cap_memory(int(sys.argv[1]))
from esci_search.cli import main
raise SystemExit(main(sys.argv[2:]))
'@
function Invoke-EsciCpu {
    param([int]$GiB, [string[]]$EsciArgs)
    & $esciPython -c $cpuLauncher $GiB @EsciArgs
    if ($LASTEXITCODE -ne 0) { throw "ESCI worker refused/failed: $LASTEXITCODE" }
}
```

For each arm `in-batch`, `labeled-i`, `mined` and seed1/2/3, substitute the registered
training directory. The example below is one of nine. Complete and verify each step
before advancing; exit0 alone is insufficient because `jobs.report` returns0 for PARTIAL.

```powershell
$trainingDir = 'C:/Users/researcher/esci-data/models/retriever-finetuned/mined-s1'
Invoke-EsciCpu -GiB 12 -EsciArgs @('retriever','index',$trainingDir,'--offline-threads','8','--ef-search','500','--max-minutes','8')
# Repeat this exact index invocation only when PARTIAL; require the completed graph below.
Invoke-EsciCpu -GiB 12 -EsciArgs @('retriever-eval','calibrate',$trainingDir)
Invoke-EsciCpu -GiB 8 -EsciArgs @('retriever-eval','retrieve',$trainingDir,'--splits','dev','--max-minutes','8')
Invoke-EsciCpu -GiB 8 -EsciArgs @('retriever-eval','fuse',$trainingDir,'--splits','dev','--max-minutes','8')
Invoke-EsciCpu -GiB 8 -EsciArgs @('retriever-eval','report',$trainingDir,'--B','10000')
```

The GPU controller creates embeddings; these commands do not launch CUDA. Do not use
the base `hybrid calibrate/retrieve` commands for a learned graph: their defaults are the
base encoder and base run names. The separate `retriever-eval` commands supply the actual
learned contract and checkpoint namespaces.

## Artifact checks before advancing

Derive the exact learned directory with
`retriever_finetune.trained_dense_directory(trainingDir)`, not by guessing its hash.
The directory is
`ESCI_DATA/artifacts/dense/trained-{arm}-s{seed}-{checkpoint_identity[:16]}`.

1. **Full fit and embedding readiness:** `retriever_evaluation.fit_context(trainingDir)`
   must succeed. Then `retrieval_dense._validate_embedding_manifest(directory,
   expected_encoder=retriever_finetune.encoder_contract_from_package(trainingDir/'query-encoder'))`
   must succeed. It verifies actual shard checksums,384d shapes, ordered product mapping,
   complete row coverage and the learned model/tokenizer contract. `embeddings.json`
   must have `complete:true` and1,215,854 rows. A profile is never eligible.
2. **Graph:** `manifest.json` and `index.faiss` must exist. `DenseIndex.load(directory,
   threads=2,expected_encoder=contract)` must succeed, with1,215,854 documents.
   `encoder-source.json.index_id` must equal the actual manifest graph ID; its source
   identity and query-package identity must match the exported local package. The index
   recipe remains HNSW32/IP, efConstruction200, initial efSearch500, build_threads8.
   `index-progress.json` alone is not a completed graph. The64-vector construction
   self-probe is not the text-query recall gate.
3. **Calibration:** `ann-calibration.json` must have the same graph and fit context,
   256 queries, k500, threads2, original query-row digest
   `980007a3fd7691f2b9bb3250e7f75162a57022bca5b8abd7d86c802be636acb4`
   and `recall_gate_passed:true`. `check_calibration(record,index_id,load_prospective())`
   must return the smallest passing value from500/750/1000/1500/2000 at recall>=.95.
   `_calibrated_context(trainingDir,load_prospective())` also rechecks source, package,
   graph bytes and fit binding. If all values fail, stop: the retained best-failing record
   is diagnostic, not readiness. Do not change the grid, queries or target silently.
4. **Runs:** expect both
   `runs/B/dev/B-trained-dense-{arm}-s{seed}-{checkpoint16}.parquet` and
   `runs/B/dev/B-trained-hybrid-{arm}-s{seed}-{checkpoint16}.parquet`, each with its central
   `.json` sidecar. Verify actual SHA against the sidecar, the full calibrated fit,
   query-row digest, query_count4068, and recorded empty-query count. Ranks must be1..n
   per returned query and depth at most500. The hybrid config must contain matching
   `fit`, `paired_dense_index_id`, `paired_fusion_params`, `clusters_sha256`, and
   `lexical_template:tbcb`. Pairing uses dense template `tbc`, weights1/.5, RRF60,
   deduplication enabled and that graph's calibrated efSearch. The map remains SHA
   `e8338232fbac9caf8e5ca6b635d705f86cfa98a54e6b1459324245f0005ba83b`.
5. **Dev evidence:** expect `directory/dev-report.json`, with dense and hybrid sections,
   n_queries4068, B10000, plain/clustered lower and upper DCG, E-pool recall@200/500 and
   paired normalized-query CIs versus all three frozen baselines. Require
   `report_fit(trainingDir,B=10000,verify_existing=True)` to succeed. This recomputes
   metrics, not just a self-reported hash. Preserve every seed; do not use test labels.

## Nine-fit choice and selected checkpoint runs

After all45 model-stage checks above succeed:

```powershell
Invoke-EsciCpu -GiB 8 -EsciArgs @('retriever-eval','select','--output','results/retriever_finetuned_selection.json')
```

The default invocation requires all nine registered model directories and checks current
artifacts and recomputed metrics. Require nine distinct arm/seed entries, the registered
plan identity, valid selection identity and both dev bounds for every seed. Selection uses
learned **dense** three-seed mean clustered DCG lower;1e-12 ties use mean upper then fixed
arm order. The chosen seed is the middle `(clustered lower,seed)` within the selected arm.
The file retains all seed/procedure summaries and the descriptive selection caveat.

Take `selected_arm` and `selected_seed` from that file. Use the matching entry's
`training_directory`; do not hand-select another checkpoint after reading results.

```powershell
$trainingDir = '<the selected entry training_directory>'
Invoke-EsciCpu -GiB 8 -EsciArgs @('retriever-eval','retrieve',$trainingDir,'--splits','train,dev,test','--max-minutes','8')
Invoke-EsciCpu -GiB 8 -EsciArgs @('retriever-eval','fuse',$trainingDir,'--splits','train,dev,test','--max-minutes','8')
```

Repeat only PARTIAL calls until central run/sidecar pairs exist for each split. They must
retain exactly the chosen checkpoint, graph, calibration and frozen fusion. Expected
query populations are train16,820/dev4,068/test8,956, including explicit no-result counts.
The existing `B-bm25` train/dev/test sources are reused; do not rerun fusion tuning.

The chosen learned hybrid train source then goes to the separate `train-b-ltr` pool
builder: all human fold1 pairs union learned top200, with explicit assumed gain0/weight.1.
Its model must bind the exact graph/fusion/map. Keep the v1 student fixed and measure the
candidate-distribution shift. Neither both-bound agreement nor E-pool recall establishes
unknown true-gain ordering; ESCI's incomplete pool favors trained retrieval by construction.
