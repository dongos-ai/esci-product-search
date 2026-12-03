## 2026-10-28: L2 zero-shot bi-encoders (agent-run, DONG)

### Setup

- **Machine:** DONG, RTX 5070 Ti 16 GB (driver 616.92). The GPU was shared, through `gpu.lock`, with other agents' jobs.
- **Software:** Python 3.12.14, torch 2.14.1+cu130, transformers 5.21.0, sentence-transformers 6.2.0, polars 2.1.0, numpy 2.5.4.
- **Code:** `src/esci_search/zeroshot.py` and `src/esci_search/commands/zeroshot.py`, uncommitted when the runs were made. The sidecars record `git_head` f343f94, which predates this code.
- **Recipe:** query + raw `product_title`, scored by the cosine of fp32 embeddings, in float64. One embedding per distinct token-id sequence; no TF32. Details are in `docs/study/zeroshot.md`.

**Pinned models** (Hugging Face commit sha):

| Model | Revision | Commit date and title |
|---|---|---|
| `sentence-transformers/all-MiniLM-L12-v2` | `a50ef00143b4d5391434df20ae11632588ac25be` | 2026-03-31, "docs: fix typos in documentation (#22)". Weights uploaded 2021-08-30 |
| `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | 2024-02-22, "onnx support (#9)" |

**Commands.** Each ended with `DONE`:

```bash
uv run esci zeroshot biencoders --model minilm-l12 --splits train,dev,test --max-minutes 9
uv run esci zeroshot biencoders --model bge-small --splits train,dev,test --max-minutes 9
```

- **Whole-command wall time:** MiniLM 221 s, bge-small 186 s, model load included.
- **Encoding rate:** 4,200–5,500 title inputs/s in fp32.
- **Tokenization:** 8–40 s per split of CPU time, to key the inputs.

### Run files

`ESCI_DATA/runs/A/{split}/`:

| System | Split | Rows | Queries | sha256 |
|---|---|---|---|---|
| L2-minilm-l12-zs | train | 337,293 | 16,820 | `dba52cfd5f106cafb316dc3693cf19870d9329f06c616258b91dd663de0c499d` |
| L2-minilm-l12-zs | dev | 82,360 | 4,068 | `faee30091bd8fdf3061b87878182f0f1133597d8a1fd23715418a215aface055` |
| L2-minilm-l12-zs | test | 181,701 | 8,956 | `7262aa6dbabde38162393bf6137e9474f63440ccc95ffeac709a3feb2fbe95ef` |
| L2-bge-small-zs | train | 337,293 | 16,820 | `64c43806ef4fd43b0b51b6b9b2a9e783323a7d43d7f82481d2b55fdbe2b60617` |
| L2-bge-small-zs | dev | 82,360 | 4,068 | `f7e9c10285f66de69f356470fd7b33c1e3687841a9b68bfd7b3d9172727aa6d2` |
| L2-bge-small-zs | test | 181,701 | 8,956 | `b0b0b3152523e544960bd01fa87b220d5bbf5cbb0f6ed9f950bc4989afeb8053` |

No test labels were read. The sidecars were rewritten by the reviewed code (see "Review fixes"); the parquet bytes, and so the hashes above, are unchanged.

- **Anchor read.** The test file for `L2-minilm-l12-zs` is ready for the declared-exception anchor read (`anchor:all-MiniLM-L12-v2-zero-shot`). SQID reports 0.8292 on the US test with corrected gains. The gate is the plan's week-2 criterion, 0.8292 within ±0.002. A miss gets written up, but unlike L4 that doesn't replace a pass: the week-6 checkpoint needs this anchor to pass before any add-on. The read evaluates this file only.
- **bge-small's test file** holds scores only. Its test number is read only if a pre-registered family names it. bge-small-en-v1.5 was released 2023-09-12, after ESCI and its test labels went public in 2022. No source of its English training data is named: the model card and the C-Pack paper say only that about 200M English text pairs were built like C-MTP and released with it (BAAI-MTP), and neither describes the English fine-tuning data. We have not checked any of it for ESCI, so test exposure can't be ruled out, and any test claim labels it "possibly test-contaminated" (plan §2.3). Its sidecars say so too.

### Sanity check, no evaluator

The check is the within-query Spearman between score and gain (E 1, S 0.1, C 0.01, I 0), with average ranks, then the mean over queries. Every train and dev query has at least two distinct labels and at least one Exact, so all queries count.

| | dev mean ρ (se) | dev median | dev share ρ > 0 | train mean ρ (se) |
|---|---|---|---|---|
| random scores (seed 0) | -0.0004 | 0.000 | 49.4% | n/a |
| L2-minilm-l12-zs | 0.2173 (0.0049) | 0.2420 | 75.1% | 0.2223 (0.0024) |
| L2-bge-small-zs | 0.2442 (0.0048) | 0.2769 | 77.8% | 0.2503 (0.0024) |
| oracle (gain order) | 0.7979 | 0.8402 | 100% | n/a |

- n = 4,068 dev and 16,820 train queries.
- **Paired, bge minus MiniLM:** +0.0269 on dev (naive SE 0.0031, unclustered) and +0.0280 on train (0.0016).
- **Negations slice (334 dev queries):** 0.124 (MiniLM) and 0.162 (bge), against 0.225 and 0.249 on "other" (3,266 queries).
- This is not nDCG.

### Ties and numerics

- **Within-query exact ties:** 1,056 groups on train, 262 on dev, 652 on test, the same for both models. Every one is between identical model inputs: tied groups with different model inputs number 0 on every split.
- **Reduced-precision storage on dev** would add artificial ties:

  | Stored as | MiniLM: dev queries with ≥1 tie | bge-small: dev queries with ≥1 tie |
  |---|---|---|
  | float64 (as written) | 5.1% | 5.1% |
  | float16 | 25.6% | 42.8% |
  | bfloat16 | 73.1% | 93.4% |

  Even float32 storage would merge one pair per model.
- **Change during the session.** The first MiniLM files deduplicated on raw strings. One train query then had a tie between token-identical titles broken by 2.6e-13: fp32 batch-composition noise. Deduplicating on token ids changed scores by at most 2.5e-7, and within-query order in exactly that 1 of 16,820 train queries (0 on dev and test).
- **Determinism:** a forced rewrite of all six files, every embedding freshly encoded, gave byte-identical parquets (see "Review fixes").

### Incidents

- **`runs.write_run` crashed** on polars 2.1 (`Expr.sum_horizontal`). The orchestrator fixed it in `runs.py`; the embedding cache made the rerun cheap.
- **One run was killed from outside** (exit 137) during train encoding, right before another agent's `esci l4 train` job started. Nothing was written. The next run completed.
- **A lock wait.** One `gpu.lock` acquire waited 304 s for another job.
- **Lock refusals now exit 3.** With the shared GPU ledger rule, a refusal prints `GPU UNAVAILABLE` and exits 3, never `PARTIAL`, so a repeat-until-DONE loop stops.

### Review fixes (2026-10-28, agent-run)

A review of l2-biencoders raised five issues. Each was reproduced, then fixed:

- **The study guide's anchor section was too loose (major).** It suggested a ±0.003 window, which belongs to the L0 random check. It also invited post-read diagnosis on test and a recipe change, and treated bge's test number as free. It now states the plan's gate (±0.002). The read evaluates `test/L2-minilm-l12-zs` only. A miss is diagnosed on dev and train, never by changing the recipe. bge's test number needs a pre-registered family.
- **The shard-cache key ignored the encoder settings.** The first MiniLM train and test files had taken their query embeddings from shards an earlier scratch job wrote. That was harmless: the same strings and batches, and the rewrite below reproduced the files byte for byte. A synthetic reproduction showed the risk: a job resumed at batch size 128 reused shards encoded at 256 without notice. Shards are now salted with a sha256 of the recipe, the model facts (library versions, attention kernel, matmul precision, `max_seq_length`), the device and the batch size. Sidecars record the salt and count the shards that came from the cache.
- **`--force` redid finished splits on every repeat.** The reproduction rewrote train twice when a forced job was repeated after `PARTIAL`. A forced job now records the splits it has rewritten in `artifacts/zeroshot/{model}@{rev}/force.json`. Repeating the same command continues it, and `DONE` deletes the file.
- **bge-small's contamination status was overstated.** The guide's "zero-shot to the best of our knowledge" is now "possibly test-contaminated", for the reasons above. The sidecar description is now built from the spec: it names bge's query instruction and states each model's test exposure.
- **The real-tokenizer test was opt-in.** It now runs under `-m data` for both models, skipping only if the pinned model isn't in the local HF cache. It pins the truncation boundary exactly: 126 content tokens for MiniLM, 502 after bge's 8-token instruction.

**Rewrite.** All six run files were rewritten with the fixed code:

```bash
uv run esci zeroshot biencoders --model minilm-l12 --splits train,dev,test --max-minutes 8 --force
uv run esci zeroshot biencoders --model bge-small --splits train,dev,test --max-minutes 8 --force
```

- **MiniLM:** `DONE` in 273 s, 81 s of it waiting for the GPU lock.
- **bge-small:** `PARTIAL` after 499 s (357 s of lock wait), having rewritten train and dev. The same command then continued the forced job and rewrote only test: `DONE` in 95 s, 38 s of it lock wait.
- **Result:** every shard was freshly encoded (0 from the cache), and all six parquets are byte-identical to the first pass (same sha256). The sidecars now carry the spec-built description, test exposure, device name, cache salt and shard counts.
- **Tests:** in `tests/test_zeroshot.py`, the 13 synthetic tests pass (`-m "not data"`), and so do the 3 under `-m data`. A plain `pytest` runs all 16, because nothing deselects `data`. `tests/test_l2_biencoders_review.py` gives 14 passed under `-m data`.

### Second review pass (2026-10-28, agent-run)

The same five issues were assigned again after the usage-limit stop, so each fix was rechecked against the code under review:
- **Replay.** A copy of the reviewed `zeroshot.py` was run against the current one on a synthetic ESCI tree with a fake model (no GPU, no real data). Results for the reviewed code:
  - A job stopped at batch size 256 and resumed at 128 reused 2 of its 4 shards, and its sidecar said 128.
  - The same happened across a TF32 switch, and the sidecar said `high`.
  - A forced rewrite whose budget allowed one split per call rewrote train five times and never printed `DONE`.

  The current code re-encoded every shard in both resumes, and the sidecar recorded 0 shards from the cache. It finished the forced rewrite in three calls: train, then dev, then test. (Resumed under the same settings, it does reuse the shards and counts them; a default test covers that.)
- **The real-tokenizer test has teeth.** Four broken input keys each fail it, for the model they apply to: one key per string, no truncation, truncation one token early, and a key that drops bge's instruction.
- **Run files.** All six sidecars match the current code: recipe, spec-built description, test exposure, cache salt recomputed from the recorded settings, and 0 cached shards. The parquet hashes are the ones above, so nothing needed a rerun. No `force.json` is left.
- **Two corrections to the guide and this note.**
  - The first fix said a 0.8292 miss is written up and the work continues, "as the plan does for L4". The plan treats the two differently. Its week-6 checkpoint lets only L4 be written up instead of passing, so a 0.8292 miss stops the add-ons.
  - bge's English training data was called "undisclosed". The paper and the model card do say it was released (BAAI-MTP); they just name no source and don't describe the fine-tuning data. The verdict, possibly test-contaminated, is unchanged. The code's short form, and so the sidecars, still read "undisclosed (about 200M pairs, no datasets named)". Rewording it would leave the three bge sidecars stale until a GPU rewrite, with no change in the verdict, and the GPU is held by another session.
