# The train-A bi-encoder experiment

Agent-written (2026-10-30). This is an add-on to the frozen zero-shot catalog retriever.
It does not replace that baseline or justify a performance claim before evaluation.

Every normalized query is assigned by `runs.fold_of`. Only fold0 of role=train supplies
retriever positives, negatives or mining queries. A subsequent learned-retriever LambdaMART
must train on fold1. That separation prevents retriever training queries from supplying
optimistically fitted retrieval candidates to its downstream ranker. A fixed v1 student may
still experience a new candidate distribution; its shift must be measured explicitly.

All three arms retain the same Exact-positive pairs. The first has only in-batch negatives.
The second adds human-I documents. The third selects up to two documents from the union of
human-I and zero-shot dense ranks101 through500. Unjudged mined documents, and mined human-C
documents, remain explicitly marked contrastive assumptions. They are never relabeled human-I.
Substitutes and Exacts cannot become explicit negatives, including their content aliases.

A mined candidate must satisfy `negative_cosine <= positive_cosine - abs(positive_cosine)*0.05`.
The absolute value matters for negative cosine scores. This margin applies to mined candidates;
human-I documents carry an actual irrelevant judgment. Eligible candidates are chosen by descending
cosine, then product ID, with at most one document per duplicate component and two per positive.

Duplicate components combine the catalog's richer-text groups with actual `tbc` tokenizer-input
identity: the pinned uncased tokenizer, special tokens and truncation at512. Raw cleaned string
equality is insufficient. An actual full selected-negative probe found26 remaining collisions
across two query/negative pairs because casing changed the strings without changing token IDs.
Separate products titled "Becoming" can also differ in bullets while producing identical
encoder inputs. Such pairs cannot supply contrastive negatives. Hashing scans8192 products at
a time and never consults labels. Synthetic fixtures may use the explicitly separate string-only
path; real preparation always supplies the verified tokenizer.

The batch sampler subclasses the installed `NoDuplicatesBatchSampler` and adds mutual
known-E/S component exclusion: no document in one row may be a known Exact or Substitute
for another query in the batch. A shared schedule considers the union of each positive's
possible negatives across all three arms. Thus each seed uses exactly the same positive
batch membership in every arm. Conflicting rows wait for another batch; no positive is
silently dropped or repeated. Small residual batches are retained and must be reported.

The actual installed `CachedMultipleNegativesRankingLoss` computes a contrastive softmax
over matched positive documents and other available documents. Gradient caching separates
the embedding pass from the gradient pass, bounding activations by the mini-batch size.
An optimizer batch has B anchors and B positives; actual explicit negatives are flattened
into N additional documents. N can differ from B. A tiny real backpropagation test proves
this installed implementation supports that shape. Empty filler strings never stand in for
missing negatives. The manual optimizer avoids additional HF datasets/accelerate dependencies.

The fixed initial recipe is one epoch, AdamW learning rate2e-5, weight decay0.01, warmup10%,
batch64, cached mini-batch16, maximum length512 and seeds1/2/3. CUDA uses bf16 autocast around
both the loss and its backward hook, since the hook recomputes forwards. CPU smoke runs use
fp32. A separate profile is not a full fit and cannot be exported as one. GPU time forecasts
require measured warm optimizer steps, not a theoretical FLOP estimate.

Each bounded stop writes an atomic checkpoint with weights, optimizer, scheduler, RNG states
and the completed positive-batch cursor. The metadata then commits the checkpoint checksum.
Resume verifies the actual shard digests, data, model, recipe and schedule identities first. A test stops between
optimizer steps and verifies bitwise-identical final weights and identical losses versus
an uninterrupted CPU run. There is no attempt to resume midway through CachedMNRL's loss.

Completed checkpoints preserve actual tokenizer files and package only registered local
Transformer/CLS/Normalize modules. The learned index key includes an explicit encoder contract
binding model and tokenizer bytes. Default base-encoder loading refuses learned indexes.
Re-embedding, HNSW construction, exact ANN calibration and dev evaluation all use separate
checkpoint namespaces. The zero-shot graph and ten-trial fusion choice remain intact.

The prospective procedure is frozen in `results/retriever_prospective_selection.json`
before any CUDA fit or fine-tuned dev results. It has exactly nine quality fits: three
negative arms times seeds1/2/3. The endpoint is learned dense retrieval; fixed-v1 fusion is
reported separately. Select the arm with the largest three-seed mean clustered
DCG@10 lower bound. Means within1e-12 of the largest are tied; among those, maximize mean
upper bound and then use the fixed order in-batch, labeled-i, mined. Within the selected
arm, sort seeds by `(clustered lower bound, seed)` and choose the middle seed. Report all
nine results, and label same-sign/2SE procedure evidence as descriptive and selection
affected. There is no additional quality grid. Each learned graph uses the same256
text-only dev queries and chooses the smallest registered efSearch with sampled exact
recall at least.95. Frozen v1 fusion weights1/.5, RRF60 and catalog deduplication remain fixed.

Questions to explain: why can a human-I document still be a bad negative after truncation?
Why must a known Substitute be protected from other rows' in-batch negatives? Why does a
different batch schedule confound a negative-arm comparison? What does a contrastive assumption
say about a product's human relevance? Why must an improved pool-recall result retain the
"favored by construction" caveat on ESCI's incomplete judgment pool?

API semantics follow the installed implementation and the official
[CachedMNRL documentation](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html),
[sampler documentation](https://www.sbert.net/docs/package_reference/base/sampler.html) and
[hard-negative margin documentation](https://www.sbert.net/docs/package_reference/util/hard_negatives.html).
