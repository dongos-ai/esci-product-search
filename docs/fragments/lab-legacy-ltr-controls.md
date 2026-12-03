# Matched judged-only LTR controls

`esci legacy-ltr-score` applies the original corrected LTR models through their frozen
`build_features` and `Ranker.predict` interfaces. It constructs features in bounded query
shards, preserving every Protocol-A candidate, rather than building a whole-population Python
token dictionary. It does not change `ltr.py`, `text.py`, any fitted model or the shared feature
signature.

```powershell
.venv\Scripts\python.exe -m esci_search.cli legacy-ltr-score --split test --variant lexical --seeds 1,2,3 --query-shard-size 50 --max-minutes 7 --memory-gib 3
.venv\Scripts\python.exe -m esci_search.cli legacy-ltr-score --split test --variant noneg --seeds 1,2,3 --query-shard-size 50 --max-minutes 7 --memory-gib 3
.venv\Scripts\python.exe -m esci_search.cli legacy-ltr-score --split test --variant cosine --seeds 3 --query-shard-size 50 --max-minutes 7 --memory-gib 3
```

The test campaign reads the label-free prepared candidate file and the cleaned catalog. The
optional cosine variant requires both already registered zero-shot L2 score files and refuses
to generate missing sources. It never opens test judgments. Model bytes and captured manifest
metadata must agree with the already loaded booster; the cache contract pins those artifacts,
candidate/catalog/cosine bytes, runtime versions, the frozen feature signature and the new
scorer source. Prediction shards are parsed from the same bytes that were checksummed.
Input/model hashes are checked again before `runs.write_run` verifies exact A coverage.
Repeat an identical PARTIAL command to resume verified shards. One writer per cache directory
is required. The command enforces two numeric threads and a Windows process commit cap; it
does not pin CPU affinity or establish a serving latency result.

For the matched negation analysis, the prospectively selected corrected lexical seed1 is
compared with **the same seed1** without negation. The other matched seeds are robustness
checks. Choosing each arm's separate best/median seed would change the contrast. Cosine seed3
is the previously selected median of that separate feature family. Scoring these runs does
not authorize a new test-label read; all later test comparisons must use the frozen ledgered
family procedure.

Seven small regression tests check native feature/prediction parity for all three variants,
complete candidate coverage, label-read refusal, bounded resume reuse, corrupt-shard and
missing-cosine refusal, and model replacement between load and provenance capture.

The optional dev mode projects candidate columns without labels during prediction. The
unchanged shared A/dev coverage validator physically decodes the shared train/dev table;
its metadata discloses that distinction. The requested A/test campaign has a separate
label-free candidate file, so that validator does not decode test labels.

The real test campaign is complete for all seven runs: lexical seeds1/2/3, matched noneg
seeds1/2/3, and cosine seed3 using the two existing registered zero-shot L2 inputs. Every
run contains **181,701 pairs across 8,956 queries**. Each command completed under its enforced
3 GiB process commit cap with two numeric threads. No test judgments were decoded and no
test ranking metrics were computed here. `results/legacy_ltr_test_scores.json` records the
run/model/manifest hashes and successful post-score checks of current candidate, catalog,
scorer, cosine and all **1,260 cached prediction-shard** hashes. All frozen original source
and model files remain unchanged.
