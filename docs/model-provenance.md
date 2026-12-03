# External model provenance

Local training/test isolation does not establish that a public starting checkpoint never
saw ESCI. This distinction also applies to students that learn from that checkpoint.

The [BGE-small v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5)
describes contrastive training on large-scale pairs and links external training resources.
The available card does not establish an audited exclusion of ESCI. The feature registry's
earlier assertion that its training data contained no ESCI was unsupported and has been
removed. The local experiment is zero-shot with respect to this repository's training;
external pretraining exposure remains unverified.

The [BGE reranker v2-m3 model card](https://huggingface.co/BAAI/bge-reranker-v2-m3)
links multilingual training mixtures, but its shared instructions describe several reranker
variants. Those instructions do not prove the exact v2-m3 checkpoint's ESCI exclusion.
Treat its strong comparison as potentially contaminated rather than certifying a clean
external benchmark. Neither a high score nor a null result can resolve this provenance.

The teacher starts from [GTE reranker ModernBERT](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base).
This project has not audited that starting checkpoint's upstream data to establish ESCI
exclusion either. Its gate compares a fine-tuned teacher with the strongest of the recorded
zero-shot references, which use other starting architectures and weights. The difference
does not isolate the causal effect of fine-tuning. The matched student contrast separately
compares the specified supervision recipes: teacher targets with uniform pair weights versus
human/assumed-zero targets with reduced unjudged pair weights. It does not isolate those two
changes from each other; see the [weighting clarification](fragments/lab-student-weighting.md).

Sources checked 2026-10-30. Exact local revisions, tokenizer files and weight hashes remain
recorded in each model/run manifest. No starting checkpoint was changed by this clarification.
