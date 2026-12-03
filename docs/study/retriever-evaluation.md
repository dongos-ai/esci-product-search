# Learned retrieval evaluation

`retriever_evaluation.py` keeps train-A learned retrieval separate from the zero-shot
catalog graph, saved runs, student pool and frozen ten-trial fusion choice. All query
encoding and ANN evaluation here run on CPU with two threads. There is no test-label
reader in this module.

The prospective JSON is pinned by its original identity. A completed fit must match its
arm, seed, final token-safe preparation, source algorithm, optimizer recipe and shared
positive schedule. The validator checks actual model, preparation-shard and current
catalog bytes without loading a model or materializing the training data. A profile or
partial fit cannot pass. The registration names the current campaign's exact directories;
a different campaign or registration must be explicit.

After a full fit has its own full-catalog embeddings and HNSW graph, run:

```powershell
.venv/Scripts/python.exe -m esci_search.cli retriever-eval calibrate C:/Users/researcher/esci-data/models/retriever-finetuned/mined-s1
.venv/Scripts/python.exe -m esci_search.cli retriever-eval retrieve C:/Users/researcher/esci-data/models/retriever-finetuned/mined-s1 --splits dev --max-minutes 8
.venv/Scripts/python.exe -m esci_search.cli retriever-eval fuse C:/Users/researcher/esci-data/models/retriever-finetuned/mined-s1 --splits dev --max-minutes 8
.venv/Scripts/python.exe -m esci_search.cli retriever-eval report C:/Users/researcher/esci-data/models/retriever-finetuned/mined-s1 --B 10000
```

Calibration reloads the original256 dev text queries by their explicit IDs and checks
their original row digest. For each learned graph, it chooses the smallest registered
efSearch whose sampled recall is at least.95 against exact search on that graph's stored
fp32 vectors. If none passes, the diagnostic record is retained and readiness is refused.
The best failing value is never accepted as a calibrated graph. This probe does not use
judgments, and its warm ANN timing excludes the encoder, HTTP and queueing.

Runs are named `B-trained-dense-{arm}-s{seed}-{checkpoint16}` and
`B-trained-hybrid-{arm}-s{seed}-{checkpoint16}`. Retrieval encodes bounded query batches;
fusion consumes bounded rank blocks. Both publish through `runs.write_run`, retain empty
query counts and verify checksummed resumable parts. Frozen fusion uses weights1/.5,
RRF60 and the same catalog duplicate map. Only the separately calibrated efSearch varies
by graph. Judgments never decide which catalog duplicate survives.

The hybrid sidecar binds `config.fit`, `paired_dense_index_id`, `paired_fusion_params`
and `clusters_sha256`. The pairing's `template` means dense document template `tbc`;
`lexical_template` separately records `tbcb`. A subsequent train-B LambdaMART must bind
this exact graph and fusion recipe. It must not reuse the full-train zero-shot ranker.

The dev report uses the shared evaluator for plain and clustered DCG@10 lower/upper
bounds and E-pool recall@200/500. It includes paired normalized-query bootstrap comparisons
with BM25, zero-shot dense and frozen zero-shot fusion, preserving all dev queries. The
lower endpoint gives unknown items gain0; the upper gives them the Exact gain. Agreement
of these endpoints does not prove an ordering for unknown true gains. ESCI pool recall
is incomplete and favors trained retrievers by construction.

After all nine full fits have dev reports with10000 bootstrap draws, run
`esci retriever-eval select`. Selection verifies the artifact closure and recomputes dev
metrics before using them, rejecting even consistently self-rehashed report corruption.
It chooses the arm by three-seed mean **learned dense** clustered lower bound, breaking
1e-12 ties by mean upper then the registered arm order. The selected seed is the middle
of `(clustered lower,seed)`. Every seed and descriptive same-sign/2SE procedure contrast
is retained. These dev-selected results are not confirmatory evidence.

Only the selected checkpoint needs subsequent train/test candidate runs. Use the same
`retrieve` and `fuse` commands with `--splits train,dev,test`; this still reads no test
labels. The new train-B ranker consumes the selected top200 pool unioned with all human
train-B judgments. The fixed v1 student then requires a candidate-distribution-shift check.
