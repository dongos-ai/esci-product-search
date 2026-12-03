## 2026-10-28: L4, the ESCI README recipe re-run (agent-run, DONG)

### Setup

- **Machine:** DONG, RTX 5070 Ti 16 GB (driver 616.92). The GPU was shared with other agents' jobs through `gpu.lock`; two calls waited for it (174 s and 61 s) and one scoring call gave up after 2 min (`GPU busy`, PARTIAL) and was rerun.
- **Software:** Python 3.12, torch 2.14.1+cu130, transformers 5.21.0, sentence-transformers 6.2.0, polars 2.1.0, numpy 2.5.4. `datasets` and `accelerate` are not installed, which rules out 6.2's Trainer-based `CrossEncoder.fit`.
- **Code:** `src/esci_search/finetune_l4.py`, `src/esci_search/commands/l4.py`, `tests/test_finetune_l4.py`, uncommitted when the runs were made. The sidecars record `git_head` f343f94, which predates this code. `finetune_l4.py` was edited at 14:27, after the last model (full-s3, 14:12) and the last run file (14:17), and again by the review fix (below). No summary or sidecar from these runs carries a code hash. The review tests show the edits did not change what the runs depend on (see "Review fixes").
- **Source:** `amazon-science/esci-data` `ranking/train.py` and `ranking/launch-experiments-task1.sh` (both last changed 2022-08-05), sentence-transformers 2.1.0 `CrossEncoder.fit` defaults. Details and every deviation: `docs/study/l4.md`.
- **Model:** `cross-encoder/ms-marco-MiniLM-L12-v2` at `7b0235231ca2674cb8ca8f022859a6eba2b1c968`. The README's id `cross-encoder/ms-marco-MiniLM-L-12-v2` redirects to the same repo and sha. `pytorch_model.bin` has had LFS sha256 `207bb14d184b7728b7c2a68c685678aab636ae301a46f99fe05e5ffdae89e4d8` since 2021-08-05; we load its `model.safetensors` conversion (`1ed84b90…`, added 2024-12-12).
- **Recipe:** one logit, identity activation, MSE on gains E 1 / S 0.1 / C 0.01 / I 0, (query, raw title) stripped, max_length 512, 1 epoch, batch 32 shuffled with drop_last, WarmupLinear 5,000 steps to lr 7e-6. Optimizer: transformers-4.x AdamW (eps 1e-6 on the uncorrected √v, weight decay 0.01 off for bias and LayerNorm), reproduced with fused torch AdamW and a per-step eps. Clip norm 1.0. fp32 throughout, no AMP, no TF32. Last-step weights.

### Decisions to review

1. **Holdout = 400 queries, not 200.** train.py's argparse default is 200, but `launch-experiments-task1.sh`, which the README gives as the way to reproduce its number, passes `--n_dev_queries 400` for `us`. The 400 are drawn by an exact numpy port of `train_test_split(ids, test_size=400/20888, random_state=42)` over ascending query_id (the examples file's first-appearance order); it matches sklearn item for item. Split by our roles: 336 train, 64 dev. The 200-query set would be the first 200 of the same 400. Switching to 200 means retraining all six: move each model directory away first (`train` now refuses a finished directory whose fingerprint differs), then retrain and rescore with `--force`.
2. **One holdout for both variants.** carve drops the 336 holdout queries in role=train, so its training set equals the full anchor's minus the dev-role queries. The cost is a comparator handicap: carve trains on 16,484 of the 16,820 role=train queries, 2.0% fewer than L7 will. It leans toward family 1's non-inferiority claim, so the prereg and README must disclose it (text under "Review fixes"). `--n-holdout 0` (carve only) removes it; retraining is the orchestrator's call.
3. **fp32 rather than TF32 for training.** Fused AdamW made fp32 fast enough: 32.8 it/s steady state, against 23.4 with foreach and 46.0 with TF32 + fused.
4. **The anchor's only target to pre-register is SQID's 0.8562** (8,956-query US test, corrected gains), with the paper's EN 0.857 (public test) as context. The README's 0.83 is not a US number: its pipeline pools us, es and jp predictions (bi-encoders for es and jp) in one `trec_eval` call with swapped S/C gains. At the anchor read, the anchor's own corrected-minus-swapped gap is reported as the measured US swap effect; it is not compared with 0.83. This replaces the earlier "expect about 0.8562 corrected and 0.83 swapped".

### Commands

Each ended with `DONE`:

```bash
uv run esci l4 train --variant carve --seed {1,2,3} --max-minutes 8.5   # carve-s1 needed two calls
uv run esci l4 score --variant carve --seed {1,2,3}                     # dev + test
uv run esci l4 train --variant full --seed {1,2,3} --max-minutes 8      # (8.5 for s1)
uv run esci l4 score --variant full --seed {1,2,3}                      # test only
```

Smoke and checks before the real runs:
- **Smoke:** `--smoke`, 1,000 queries, 300 steps. No errors. 12.3 it/s cold with foreach AdamW, 30.6 with fused.
- **Resume, same seed, uninterrupted vs stopped and resumed:**
  - stopped at step 1: per-step losses within 7.6e-6;
  - stopped at step 478 of 800: within 3.8e-6 before the stop and 1.2e-5 after;
  - same final loss to five decimals.
- **Scoring parity on 5,000 dev pairs:** equal to sentence-transformers 6.2 `CrossEncoder.predict` (max |Δ| 0.0); within 2.4e-7 of `inference.py`-style file-order batches.
- **Tokenizer parity:** today's `tokenizer.json` against a 2022-style `BertWordPieceTokenizer(vocab.txt, lowercase=True)` on all 511,949 distinct queries and judged titles: 0 mismatches. Both lowercase and strip accents (`strip_accents` None follows `lowercase`; `Café NIÑO` becomes `cafe nino`), as the 2021 `tokenizer_config.json` did. `str.strip()` changes no token ids. The longest pair is at most 272 tokens, so max_length 512 never truncates.

### Training

| Run | Queries | Pairs | Steps | it/s | Loop | Setup + loop | Final train loss (last 1,000 steps) | Epoch mean loss |
|---|---|---|---|---|---|---|---|---|
| carve-s1 | 16,484 | 330,503 | 10,328 | 29.9 | 345 s | 606 s (includes ≥174 s lock wait; 2 sessions) | 0.18270 | 1.952 |
| carve-s2 | 16,484 | 330,503 | 10,328 | 28.5 | 363 s | 377 s | 0.18278 | 1.965 |
| carve-s3 | 16,484 | 330,503 | 10,328 | 37.8 | 274 s | 296 s | 0.18220 | 1.961 |
| full-s1 | 20,488 | 411,531 | 12,860 | 37.5 | 343 s | 356 s | 0.18189 | 1.631 |
| full-s2 | 20,488 | 411,531 | 12,860 | 33.2 | 388 s | 403 s | 0.18075 | 1.614 |
| full-s3 | 20,488 | 411,531 | 12,860 | 35.9 | 359 s | 378 s (plus 60.5 s lock wait) | 0.18109 | 1.633 |

- **Loss starts high.** The first 500 steps average about 34: the base model's MS MARCO logits run from −11.3 to 10.3 on these pairs. By steps 1,001–2,000 the mean is 0.24.
- **Floor for comparison:** the gain variance is 0.2170. Predicting the mean everywhere gives MSE 0.217, so the final 0.181–0.183 explains about 16% of the pointwise variance.
- **Gradient clipping at 1.0:** median gradient norm about 230 over the first 100 steps and 1.6–1.7 over the last 1,000, where 91–94% of steps clip.
- **Memory:** peak allocated GPU memory about 2.4 GB.

### Run files

`ESCI_DATA/runs/A/{split}/`, written through `runs.write_run` (exact coverage, Float64 fp32-logit scores):

| System | Split | Rung | Rows | Queries | sha256 |
|---|---|---|---|---|---|
| L4-readme-s1 | dev | L4 | 82,360 | 4,068 | `173d02f6ee821c31cd171477c86a38f82a086bcd012b6c81620f64a47ce2ee5b` |
| L4-readme-s2 | dev | L4 | 82,360 | 4,068 | `4b2594d604967c2b0d17fb24a72caeef3b6a7e5686bbbb43f6772afe70d08eb6` |
| L4-readme-s3 | dev | L4 | 82,360 | 4,068 | `50c32ac4f822398d99d52c3154c3f755c14d82cbe063dca12cd422e17154eb21` |
| L4-readme-s1 | test | L4 | 181,701 | 8,956 | `5a0d3f3dff7df2baf833d4a0b5bd68c9d3572a9e4a19fb62c681a78f3cbdb09b` |
| L4-readme-s2 | test | L4 | 181,701 | 8,956 | `f21d1107997bf7a0a5ac8f2a46638b6143ab29f360d1e601b157945b160ec7ed` |
| L4-readme-s3 | test | L4 | 181,701 | 8,956 | `96ee96eec0098ea8813616c8689899266e8f96f0796bd0b4be6e5a8262390458` |
| L4-readme-full-s1 | test | L4-anchor | 181,701 | 8,956 | `fdc808c1bb54f52a382779cad88963ccd9b3e055cac8c4ee36b6e38b6fe9efef` |
| L4-readme-full-s2 | test | L4-anchor | 181,701 | 8,956 | `ca93843e22c13fcbc83769daeeee500562fec7f86a780b94c1ed8d36edf29aa9` |
| L4-readme-full-s3 | test | L4-anchor | 181,701 | 8,956 | `f9f43373a8e731a3aa1fc060733c8fa46d0a9fcba04548100277f390d3e6c80b` |

- **No test labels were read.**
- **The full-variant sidecars** carry `declared_exception: anchor:readme-recipe-L4`. The anchor read expects about 0.8562 with corrected gains (SQID, US test). SQID's value is a single unseeded run, so the three seeds give the spread to judge it against. The swapped-gain value is reported as the measured US swap effect, about 0.019 if test behaves like dev; it has no published US target (decision 4).
- **There are no dev files for the full variant.** It trained on the dev queries; `esci l4 score --variant full --splits dev` is refused.

### Sanity check, no evaluator

The check is the dev mean within-query Spearman(score, gain), gains E 1 / S 0.1 / C 0.01 / I 0, with average ranks. All 4,068 dev queries count (none undefined).

| System | Dev mean ρ |
|---|---|
| L4-readme-s1 | 0.2764 |
| L4-readme-s2 | 0.2767 |
| L4-readme-s3 | 0.2746 |
| Base model, not fine-tuned (context only, no run file) | 0.2031 |

- **Seeds agree closely.** On dev, the mean within-query Spearman between seeds is 0.9475–0.9508; the global Pearson is 0.989–0.991.
- **Ties are real.** Each dev file has 262–263 within-query tied groups, about 600 of 82,360 rows. For s1, 262 of 263 groups are token-identical inputs; on test, 652 of 653. Identical inputs always score identically.

### Dev nDCG and the US swap effect

Computed during the review fix with `evaluator.evaluate_frame` (full-list nDCG, tie-aware, dev, n = 4,068 queries, none with IDCG 0). An independent re-implementation agrees per query within 8e-16.

| System | Corrected gains (E 1, S 0.1, C 0.01, I 0) | Swapped gains (S 0.01, C 0.1) | Swap effect |
|---|---|---|---|
| L4-readme-s1 | 0.851410 | 0.832205 | 0.019206 |
| L4-readme-s2 | 0.851594 | 0.832251 | 0.019344 |
| L4-readme-s3 | 0.851404 | 0.832279 | 0.019125 |

- **The S/C swap alone is worth 0.019 on US dev,** not the 0.026 (0.8562 − 0.83) that the plan attributes to it. That gap also contains the README's three-locale pooling.
- **s1 and s3 differ by 6e-6** in corrected dev nDCG, so the median-dev seed on this metric (s1: s3 < s1 < s2) is close to a coin flip. The prereg fixes which metric picks it.

### Review fixes (2026-10-28)

The adversarial review raised seven issues; none needs a rerun.

1. **README 0.83 pools three locales (major).** Confirmed from the official scripts: `launch-predictions-task1.sh` runs `inference.py` for us, es and jp; `prepare_trec_eval_files.py` concatenates the three prediction files and writes qrels for every `small_version == 1` test row with no locale filter; one `trec_eval` call scores the pool. The dev measurement above reproduces the reviewer's numbers to four decimals. Fixed in the study guide (sections 1, 3, 5, 8, 9) and decision 4. The plan's "moves Amazon's own baseline by 0.026" needs correcting by its owner.
2. **Finished models and run files were reused without checks.** Reproduced: `esci l4 train --variant carve --seed 1 --n-holdout 200` printed "already trained" and DONE. Now `train` recomputes the fingerprint first and refuses (exit 2) when a finished directory's differs; `score` refuses when `final/model.safetensors` differs from the summary's `final_weights_sha256`, or when an existing run file's sidecar names another checkpoint (or has no sidecar); `--force` rescores. On the six real directories: same config gives DONE, `--n-holdout 200` and `--tf32` are refused, and `score` keeps all nine run files. The strict xfail is now a passing test, with new tests next to it.
3. **Code edited after the runs, no code hash.** From now on `train_summary.json`, each session record and each sidecar carry `code_sha256` (sha256 of `finetune_l4.py` and `commands/l4.py`); sidecars also carry `train_fingerprint`. The fingerprint's key set is unchanged, so the six finished models still match. Equivalence of the edited code, rechecked after the fix: all six stored fingerprints equal a recomputation from the current code, and an fp32 CPU recompute of 128 sampled pairs per run file (9 files) matches the stored scores within 1.13e-6.
4. **The holdout-order test read the prepared table.** `data.prepare` builds that table with a polars left join that does not promise row order, so the test could pass vacuously. It now reads the raw examples file (non-label columns only) and also checks that the US Task-1 train rows are non-decreasing in query_id.
5. **Carve trains on 2.0% fewer role=train queries than L7.** Confirmed: 336 of 16,820 (1.998%). Disclosed in decision 2, the study guide, and the carve note in DEVIATIONS (recorded in future summaries and sidecars). Added `--n-holdout 0` (carve only): 16,820 queries, 337,293 pairs, 10,540 steps. Text for the prereg and README: "The L4 comparator (carve) drops the README's 400-query holdout, 336 of which are role=train queries, so it trains on 16,484 of the 16,820 role=train queries: 2.0% fewer than L7. The holdout only fed a checkpoint the README never used. This handicap favors the non-inferiority claim."
6. **10 dev queries match carve training queries once spaces are ignored.** Confirmed (0 by query_id, 0 by `query_norm`, 10 of 4,068 with spaces removed; the same 10 against all of role=train). No L4 change. For the leakage audit: report the space-insensitive overlap, and consider a dev slice without these 10 queries.
7. **The study guide said the tokenizer does no accent stripping.** It does: `strip_accents` None follows `lowercase`. Reworded; the 2021 `tokenizer_config.json` (revision 97f7dcb) has the same settings, so the 0-mismatch parity result stands.

### Open items

- Pick the median-dev seed for family 1 by the pre-registered dev metric (orchestrator). On full-list corrected nDCG it is s1, by 6e-6 over s3.
- Decide whether to retrain the carve comparator with `--n-holdout 0` (about 20 GPU-minutes for three seeds, plus rescoring with `--force` and a manifest rebuild), or keep it and disclose the 2.0% handicap.
- Drop "expect about 0.8562 corrected and 0.83 swapped" from the orchestrator's decision list. Correct the plan's 0.026 swap claim wherever it appears: the L4 row of the ladder (2.3), the résumé bullet ("moves Amazon's own baseline by 0.026, about 10× my minimum detectable difference"), analysis row 10, the interview script, and the week-3 gate "your own corrected−swapped gap ≈0.026 (±0.005)". A correct US pipeline gives about 0.019 (dev above), so that gate would fail with nothing wrong; restate it as "report the anchor's own gap" before the anchor read, and recompute the MDD multiple.
- The smoke directories `ESCI_DATA/models/L4/smoke-*` (5 × ~130 MB) are scratch and can be deleted.
