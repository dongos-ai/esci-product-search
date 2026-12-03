# Explain the project honestly

Start with the shopping failure: a hard attribute or exclusion query surfaces incompatible products. Explain that human relevance grades are proxies for shopper outcomes, not conversion data.

Draw catalog→lexical and dense retrieval→fusion→Train-B LambdaMART→cross-encoder. All three teachers, 24 student fits and nine learned retrievers completed. The learned retriever embeds 1,215,854 products. The fixed rule selected mined seed 2, the Train-B median rule selected ranker seed 3, and the immutable v2 bundle uses the length-128 FP32 scorer at K20. Its label-free serving heads cover 4,068 dev and 8,956 test queries. [Student receipt](../results/completion/final-receipts/student_evaluation.json) · [Retriever receipt](../results/completion/final-receipts/retriever_evaluation.json) · [Serving receipt](../results/completion/final-receipts/final_serving_runs.json)

Show tuned BM25 before ML. On dev it scores .8318 full-list nDCG. Compare the generated LTR/reference/ablation rows and their intervals. Explain why a stronger reranker still loses if retrieval drops the relevant product, then show catalog pool recall and DCG bounds.

Explain the held-out protocol before the results. Both families consumed one registered label read after the joint registration froze the runs and decisions. On 8,956 test queries, the FP32 operating-point student increased judged-list nDCG from .83653 to .86666 and reduced Irrelevant@4 from .25093 to .20552, an 18.1% relative reduction. The canonical CUDA student-versus-label-twin contrast gained +.01841 nDCG. Its matched recipe changes supervision and unjudged-pair weighting together. [Family 1](../results/confirmatory/family1.md)

Keep the failures in the explanation. The chosen v1 operating point failed its development quality screen. Held-out teacher noninferiority also failed, with student-minus-teacher nDCG −.01512 against margin .004884. The student retained 66.6% of the teacher's gain over BM25. The registered int8-versus-FP32 operating-point comparison passed equivalence within ±.001221, with difference −.000327. Equivalence applies to that checkpoint, metric and scoring configuration. [Operating grid](../results/operating_point_selection.json) · [Family 1 aggregate](../results/confirmatory/family1.json)

Explain catalog evidence separately. Learned dense retrieval improved lower DCG@10 by +.05633 over base dense, with upper-endpoint change +.05864. The full v2 pipeline improved the lower endpoint by +.15047 over BM25, with upper change +.14574. The formal Holm tests use the lower endpoints. Unknown catalog grades keep true gains partially identified. [Family 2](../results/confirmatory/family2.md)

Report local capacity with rejections. On the final Windows sweep, 1/2/5 offered QPS yielded 837/685/502 successes per 1,000 and successful-response p95 of 303/316/292 ms. The remaining responses were 429. The same bundle passed a functional Linux smoke in WSL2. Docker, paid cloud deployment and Hugging Face Hub publication remain unrun. Public starting-checkpoint exposure to ESCI remains unresolved. Credit dataset/model authors, the gain-swap analysis and AI-written implementation. [Final HTTP](../results/loadtest/20261117T163737Z-348f71.json) · [Linux checks](../results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json) · [Model provenance](model-provenance.md)

The earlier fused-pool LambdaMART recipe scored below the judged-only model on candidate nDCG. Against RRF its catalog lower bound fell and upper bound rose. Explain the resulting uncertainty about the true catalog ordering. The v1 grid preserves its stage-removal comparisons. The final v2 funnel records an offline stage diagnostic, including products added by the parallel lexical branch between dense 500 and fusion 200. Train-B 50 to the actual cross-encoder head 20 adds zero products. [Final dev funnel](../results/funnel/dev.md)

Eight questions to derive rather than memorize:

1. Why do substitute/complement gains affect the answer, and why must ties be integrated correctly?
2. Why can random candidate-only nDCG be high while catalog recall remains modest?
3. What does query-cluster bootstrapping estimate that three training seeds do not?
4. What can an unjudged catalog item mean? Why report bounds rather than label it irrelevant?
5. Which features leak labels/sampling decisions, and when must teacher/ranker scores be out of fold?
6. Which ablation earns each stage's milliseconds? When would you remove LTR or the cross-encoder?
7. Why must an encoder change trigger re-embedding and ANN recalibration? How does the bundle reject mismatched components?
8. What logs, bias corrections, online experiment and guardrails would be necessary to claim improved purchases?

The [student checkpoint walkthrough](fragments/student-dev-checkpoint-explanation.md) follows the actual dev receipt, its teacher-retention interval and fixed fallback rule. Use it to explain the matched-control contrast, query versus seed uncertainty, and the token-budget limits of the field ablations.

The [power record](../results/power.json) contains frozen development-based MDD and margin calculations. Explain its variance assumptions and family size when discussing detectability. Query uncertainty stays conditional on the frozen fits.

Derivations are in `docs/study/`. Reproduce the decisions you intend to defend. Agent-written, updated 2026-11-17.
