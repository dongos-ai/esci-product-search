# Exact serving-path run files

Agent-written. `serving-run` produces label-free Protocol-B scores using the immutable bundle's
actual one-query serving path. It never loads relevance labels or sealing APIs. Evaluation is
a separate step. Test candidates supply query text and IDs only.
The query reader pushes its dev role filter and candidate-column projection into the Parquet
scan before materialization; it does not use the older eager dev candidate helper.

```powershell
uv run esci serving-run --bundle <bundle-path> --split dev --system B-final-serving --max-minutes 8
uv run esci serving-run --bundle <bundle-path> --split test --system B-final-serving --max-minutes 8
```

Repeat the identical command after `PARTIAL`. A completed full-population run is published to
the canonical `runs/B/{split}/{system}.parquet` and its JSON sidecar. The sidecar lists the full
query population, including legitimate zero-candidate queries whose records have zero rows.
There is no fabricated product or score for an empty query.

The writer calls `engine.rank_for_evaluation(query)` once per query. With a CE, it stores the
entire reranked head K, including ties crossing rank 10; it does not append LTR scores from a
different score space. Without a CE, it stores the full fused pool. It does not recreate
retrieval/fusion/LTR order or use separately precomputed batch query embeddings.

Each query has a tiny numeric Parquet file and timing/fallback JSON under
`artifacts/serving-runs/{split}/{system}`. Hashing and parsing use the same captured byte
buffers. The contract binds bundle assets/settings, all prepared candidate bytes and query
IDs/text, installed runtime versions (including PyArrow), and current serving, retrieval,
text, dense-query, LTR, student runtime and writer source. Any changed identity refuses cache
reuse; use a new system name for a different recipe. Complete replay checks every query and
the published output without loading the engine. A process-released system lock prevents
concurrent writers, and a checked pending-publication record permits recovery after an
interruption between Parquet and sidecar publication.

An exploratory pilot is uniformly sampled with seed 0 and stays under artifacts:

```powershell
uv run esci serving-run --bundle <bundle-path> --split dev --system B-final-serving-pilot --max-queries 16 --max-minutes 8
```

Pilots cannot write canonical runs or use test queries. Per-query stage wall times and whole
query process CPU times include the first query, but exclude engine loading, asset checks and
cache I/O. Thread pools are capped at two; CPU affinity is observed rather than changed.
These are shared offline process measurements, with no HTTP, isolation or SLA claim.

The source-pinned real-bundle smoke at its execution used bundle `2fce892909b2979795aa3cea` and a uniform
16-query seed-0 dev pilot: `artifacts/serving-runs/pilots/B-serving-2fce-pilot-v2/`.
It produced 320 full-head rows with no empty queries or fallbacks, in 30.291 seconds including
startup/checks. Native peak working set was 5.94 GiB and peak commit 6.64 GiB under an enforced
8 GiB Windows process cap. The engine process exited before other catalog-scoring workers
resumed. Manifest-checked replay then completed in 5.526 seconds with engine loading disabled
and peak commit about 0.25 GiB. Logs are `artifacts/serving-runs/2fce-pilot-v2.log` and
`2fce-pilot-v2-replay.json`.

That pilot is implementation evidence using a pretrained-baseline CE bundle, not a completed
student experiment or a held-out relevance result. An earlier v1 pilot was preserved under
its historical source hashes; after a dense-source formatting/contract change, reuse correctly
refused. The current v2 scored Parquet is byte-identical to v1, while its source identity is
distinct. No pilot was written to the canonical run directories.
The v2 `runtime-source/` directory archives all 12 pinned source files and their checked
manifest. After the final producer/input fixes, the complete CPU test suite passed with
1,789 passed, 1 skipped, 152 deselected, 6 xfailed and 20 expected ONNX warnings in
125.72 seconds. The full log is `C:\Users\researcher\AppData\Local\Temp\esci-serving-runs-complete-pytest.log`.
