# Architecture and working rules

Every module follows this contract. Read it before adding code; change it only on purpose.

## Provenance

Everything added after the week-1 scaffold (commit `a1dbb6f`) was written by AI agents on DONG,
starting 2026-10-28, at the owner's request. The plan's "hand-write the core" rule was waived
for this build. To make up for that, each core module gets a study guide under `docs/study/`:
the derivation, the design choices, and the questions an interviewer will drill on. Mark every
new module's docstring `Agent-written (2026-10-28).`

## Machine

- **DONG:** Windows 11, AMD Ryzen 7 9800X3D (8 cores / 16 threads, Zen 5, AVX-512 + VNNI),
  31 GB RAM, RTX 5070 Ti 16 GB (sm_120). Torch is the CUDA 13.0 Windows build.
  WSL2 Ubuntu is installed and shared with another project; Docker/Podman were unavailable
  at the 2026-10-31 deployment check. Current measurements use the named Windows host.
- The repo path contains a space and an apostrophe (`dong's projects`). Quote paths in shell
  commands, and run everything through `uv run` from the repo root.

## Layout

`ESCI_DATA` (default `~/esci-data`) holds everything large; nothing in it is committed.

| Path | Contents |
|---|---|
| `raw/` | The official files and `manifest.json` |
| `prepared/` | `us_train_dev.parquet` (`role` = train/dev), `us_test_candidates.parquet` (no labels), `us_products.parquet` |
| `sealed/` | `us_test_qrels.parquet`. Only `sealing.open_test_qrels` reads it |
| `artifacts/` | Rebuildable derived data: catalog text tables, bm25s indexes, embeddings, FAISS indexes, feature tables, caches |
| `runs/` | Run files (below) |
| `models/` | Checkpoints and ONNX exports |
| `bundles/` | Serving bundles, `{catalog_snapshot}/{encoder_sha}/{build_id}/` |

In the repo:

| Path | Contents |
|---|---|
| `src/esci_search/` | Library code |
| `src/esci_search/commands/` | One CLI command module per feature, auto-registered (below) |
| `tests/` | pytest. Default tests are fast and synthetic; `-m data` needs the ESCI files; `-m gpu` needs CUDA |
| `results/` | Committed small outputs: JSON and markdown tables, plots, `runs_manifest.json` |
| `docs/` | Lab notes, `study/` guides, design doc, error analysis |
| `prereg/`, `ledger/` | Pre-registration and the test-access ledger |

`esci_search.config` exposes every path; never hard-code one.

## Splits

- **train:** `role == "train"`, 16,820 queries. Everything is fit here.
- **dev:** `role == "dev"`, 4,068 queries. All tuning, model selection, error analysis and slices.
- **test:** 8,956 queries, labels sealed. Read only through the ledger.
- **Cross-fitting:** where a model's score on a *train* query feeds another model (LTR feature,
  distillation pseudo-label), it comes from a model that did not train on that query. The two
  folds are `esci_search.runs.fold_of(query_norm)`, a salted hash of the normalized query.
- **Frozen** means the checkpoint validated on dev. Nothing is refit on train + dev, except the
  README-recipe anchor (L4 anchor), which reproduces a published number as a declared exception.

## Run files

A run file is one system's scores for one split. Every metric is computed from run files.

- **Location:** `ESCI_DATA/runs/{protocol}/{split}/{system}.parquet`, plus a sidecar `{system}.json`.
- **Protocol A** (judged candidates): columns `query_id` (Int64), `product_id` (String),
  `score` (Float64). Exactly one row per judged candidate of the split, no more, no fewer.
- **Protocol B** (full-catalog retrieval): the same columns plus `rank` (Int32, 1-based), top K
  (default 500) over all 1,215,854 US products.
- **Scores** are raw logits or raw scores, higher is better. Never sigmoids: they saturate and
  manufacture ties, and every metric is tie-aware.
- **Writing:** only through `esci_search.runs.write_run`, which validates coverage, dtypes, NaN,
  infinities and duplicates, then writes the sidecar (system, protocol, split, rung, description,
  config, seed, model ids, git head, UTC time, row and query counts, sha256).
- **Manifest:** `results/runs_manifest.json` is rebuilt from the sidecars by `esci runs manifest`
  (one writer, at the end of a phase). Test run-file hashes are committed there before any
  family read: that commit is the "commit" half of commit-reveal.

### System names

`{rung}-{name}[-s{seed}][-{variant}]`, lowercase, for example `L1-bm25-tuned`,
`L3-msmarco-minilm-l6`, `L4-readme-s2`, `L6-teacher`, `L7-distilled-s1`, `L7-distilled-s1-int8`.

## Metrics and statistics

- `evaluator.py` is the only implementation of every ranking metric. The default gain table is
  `linear_corrected` (E 1, S 0.1, C 0.01, I 0). The headline metrics are full-list nDCG, the
  Irrelevant@4 rate and Exact-precision@4; nDCG@10 and DCG@10 are reported beside them.
- Every metric is tie-aware.
- `stats.py` is the only implementation of the bootstrap, Holm, MDD and TOST/NI. Unless stated:
  paired bootstrap over queries, clustered by normalized query, B = 10,000, seed 0.

## Test sealing

- Never open `sealed/` directly, and never compute per-query test metrics outside a ledgered read.
- The allowed purposes are the declared exceptions in `sealing.py` and `family1` / `family2`.
- A family read prints only the pre-registered aggregates. Its per-query outputs go to
  `ESCI_DATA/sealed/` and stay there until family 2 is read.

## GPU and long jobs

- Every CUDA job runs inside `with esci_search.gpu.lock("job name"):`. One CUDA process at a time
  across the whole PC. The lock is a file lock for this project's own processes plus the shared
  ledger `GPU_LEDGER.md` in the workspace root, which the GRPO session in WSL also follows. If the
  ledger shows another session's hold, the lock refuses at once: stop and report it, never wait in
  a loop. The orchestrator schedules GPU blocks around the other session.
- Any command that can take more than 8 minutes takes `--max-minutes` and is resumable. Scoring
  jobs write shards and skip finished ones; training resumes from Hugging Face checkpoints
  (`esci_search.jobs.TimeBudgetCallback`). On budget expiry the command prints `PARTIAL` and
  exits 0; when everything is finished it prints `DONE`. Callers run it in the foreground with a
  10-minute tool timeout, and repeat until `DONE`.
- Use bf16 autocast on CUDA for transformer training and bulk scoring. Use fp32 for anything that
  is compared at 1e-5 (parity checks, the int8 TOST).

## CPU threads

Offline jobs may use all 16 threads. The serving and latency path sets every thread pool
explicitly (ONNX Runtime intra-op, OMP/MKL, FAISS, LightGBM). The proxy host is 2 logical CPUs
(the two SMT threads of one physical core), and that proxy is labeled as such in every table.

## Code conventions

- Python 3.12 with `from __future__ import annotations` and type hints; polars for tables, numpy
  for math. Match the scaffold's style: short module docstrings that say why, plain names.
- Import torch, transformers, sentence-transformers, faiss, lightgbm and onnxruntime inside the
  functions that need them, so `esci --help` stays fast and test collection stays cheap.
- **CLI:** add `src/esci_search/commands/<name>.py` exposing `register(subparsers)`, which adds a
  parser and sets `func=handler` via `set_defaults`. The handler takes `args` and returns an exit
  code. `cli.py` discovers command modules automatically; do not edit it.
- **Tests:** `tests/test_<module>.py`. Synthetic fixtures by default; mark tests that need the
  ESCI files `@pytest.mark.data` and CUDA tests `@pytest.mark.gpu`.
- Seeds: `{1, 2, 3}` for every procedure-level claim; seed 0 for bootstraps and sampling.

## Working rules for parallel agents

- Touch only the files your task owns. Shared files (`README.md`, `docs/lab-notes.md`, `cli.py`,
  `pyproject.toml`, `uv.lock`) are edited by the orchestrator. Put README material in
  `docs/fragments/<topic>.md` and lab-note entries in `docs/fragments/lab-<topic>.md`.
- Do not commit; the orchestrator commits per module.
- If a dependency is missing, say so in your result instead of editing `pyproject.toml`.
- Report numbers exactly as computed, with n, the split and the gain table. Never round a gate
  into a pass.
