# The four-class teacher

Agent-written (2026-10-30). This explains `teacher.py`; it does not assert that its empirical
campaign or gates have finished. Training/scoring status lives in checkpoint summaries and
run files, not in this guide.

## Model, labels and score

The pinned source is `Alibaba-NLP/gte-reranker-modernbert-base` at revision
`f7481e6055501a30fb19d090657df9ec1f79ab2c`. Its scalar classifier is replaced by a fresh
four-output head in the fixed order **E, S, C, I**. The pretrained encoder and intermediate
reranking head remain. The loader verifies that only the classifier weight/bias were
reinitialized; unexpected missing or mismatched weights are errors.

Training minimizes cross-entropy on the human ESCI class. Ranking uses

`score = P(E) + 0.1 P(S) + 0.01 P(C)`.

This is expected corrected relevance gain under the model's class probabilities. It is not a
purchase probability or an estimate of conversion. A Substitute has gain 0.1 because that is
the declared evaluation scale, not because its purchase chance is 10%.

Scoring retains all four fp32 logits. Softmax and the weighted sum use float64: fp32 can round
a confident Exact probability to exactly one, manufacturing ties between different products.
Float64 delays that saturation; it does not eliminate all ties or fix errors in the logits.
Token-identical inputs are deduplicated and receive identical cached logits deliberately.

## Text and training recipe

Inputs are the raw query and shared `tbcb` title/brand/color/bullets text. The current token
cap is 320, with longest-first pair truncation and right padding. Length-grouped sampling
shuffles the pairs, sorts within seeded megabatches, and pads each batch to its own longest
pair. Every training pair is still seen once per epoch, including the final short batch.

The default recipe is one epoch, batch 32, AdamW learning rate 2e-5, matrix weight decay 0.01,
no decay on one-dimensional normalization/bias parameters, gradient norm clipping at 1, and
linear decay after `ceil(0.06 * steps)` warmup steps. The source config has no dropout.
Training uses bf16 autocast over fp32 master weights. The configured teacher seed is 1;
the current CLI does not claim three teacher training seeds. The three-seed student arms are
separate experiments, and a teacher checkpoint comparison is conditional on its fitted seed.

The 320-token cap is a recipe choice, not a universal optimal length. Throughput, truncation
and dev quality should be measured before making a quality/latency claim about that choice.

## Full teacher and the two folds

The names refer to the fold used for fitting:

| Model | Fits | Train pseudo-labels it may produce |
|---|---|---|
| `full` | All role=train queries | None; in-sample targets are prohibited |
| `f0` | Train queries with normalized-query fold 0 | Only fold 1 queries |
| `f1` | Train queries with normalized-query fold 1 | Only fold 0 queries |

`runs.fold_of(query_norm)` uses a salted hash. Identical normalized strings share a fold even
if query IDs differ. Every half's recorded training-query digest must match its actual fold.
The train logit halves must cover all judged train candidates exactly once, and
`leakage.assert_cross_fitted` proves no normalized query is both fitted and scored by a model.

The full teacher is used for dev/test candidate scoring. Dev drives model choices; this module
never opens test labels. Producing test candidate scores does not authorize reading test qrels.
The pretrained model's complete training data are undisclosed, so possible benchmark exposure
must remain in any eventual test claim.

## Augmented student targets

The original student experiment uses human-judged train pairs union retrieved top-200 pairs.
`student pool-score` uses **f0/f1, never full**, including for every unjudged product. Teacher
documents use `tbcb`, while student documents can use the shorter declared field template.

The augmented-target writer and reader bind pool hashes, checkpoint hashes, teacher training
fingerprints and max lengths, teacher code and student scoring code. They recompute the current
contract before reuse and recheck the held-out-fold mapping. Unjudged teacher targets are not
converted into human ESCI labels. The label twin's assumed gain-zero/weight-0.1 policy is a
different, explicitly recorded assumption.

The student command guide and current preparation evidence are in
[`lab-student-full.md`](../fragments/lab-student-full.md).

## Checkpoints, budgets and precision

CUDA work takes the shared machine GPU lock. A foreign reservation causes a refusal; it is
not bypassed or repeatedly polled. Long jobs accept `--max-minutes`. A checkpoint atomically
stores model, optimizer, scheduler, RNG, next batch index and history. Resume rejects a
different configuration, data, ordering or source fingerprint. `PARTIAL` means resume remains;
`DONE` means the specific requested job finished, not that all research claims are established.
Smoke fits live separately and do not count as full trained models.

Scoring caches distinct input logits in resumable shards keyed by weights, tokenizer/text,
token cap, arithmetic settings and runtime identity. Completed outputs contain checkpoint and
parquet/run hashes. Corrupt or foreign caches are refused.

The default score path uses fp32 tensor operations without autocast. The existing teacher CLI
has an explicit `--tf32` scoring option and records it. TF32 changes matmul arithmetic even
though tensors remain fp32. Before choosing it for millions of pseudo-labels, measure paired
fp32/TF32 logit and expected-gain errors, within-query ranking/metric changes and warm throughput
on fixed inputs. Float64 probability arithmetic cannot undo a TF32 approximation upstream.
The frozen augmented student scorer currently has no TF32 switch; adding one requires a
separately keyed recipe, rather than reusing fp32 targets silently.

## The dev gate

`teacher gate` selects the highest-full-nDCG available L3 zero-shot cross-encoder run, unless
the caller supplies comparators. It requires a positive lower 95% paired normalized-query
cluster-bootstrap bound on teacher minus comparator full-list nDCG (10,000 draws, seed 0).
Irrelevant@4, Exact-P@4 and nDCG@10 changes are reported beside that primary gate. If no L3
exists, the command labels its fallback comparison explicitly; that is not a substitute for
the strongest-L3 comparison. New zero-shot field/length variants also belong in this inventory.

A failed gate is a result to publish. Export success, a lower training loss, throughput or
correct cross-fitting do not prove teacher relevance gain, student retained gain or deployment
readiness. Dev was reused for selection, so its gate is a development decision; held-out claims
still require the prospective comparison and sealing process.

## Explain-back questions

1. Why does a four-class classifier need an expected-gain score rather than class argmax?
2. Why can confident Exact products tie after fp32 softmax, and what does float64 change?
3. Which fold does `f0` score, and why is a full teacher invalid for train pseudo-labels?
4. How can two different query IDs still leak unless folds use normalized query strings?
5. What must a resume checkpoint restore besides weights?
6. Why does matching the strongest zero-shot baseline matter more than beating BM25 here?
7. How would you distinguish dtype fp32 from strict fp32 matmul arithmetic?
8. Which evidence would justify the teacher's additional GPU cost, and which evidence only
   shows that the implementation executes correctly?
