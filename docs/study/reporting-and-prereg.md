# Reporting and prospective registration

Development scores choose models and expose mistakes. They do not provide an untouched estimate of the chosen model's gain: selecting among several configurations tends to select favorable noise. Report the number of configurations tried, seed variation and development-to-test shrinkage.

The unit of paired analysis is a query. Normalized query strings define resampling clusters, so two spellings represented by the same normalized string do not pretend to be independent evidence. A query bootstrap describes uncertainty conditional on a trained checkpoint. It does not replace three training seeds. The reported held-out checkpoint is the median-development seed, selected before labels are read.

`esci eval --B 10000` recomputes checksum-verified development evidence. `esci ladder` includes the gain-table sensitivity ladder. `esci power` measures development proxy SDs, expected test MDDs and minimum resolvable margins. MDD is a planning quantity, not a rule that declares effects real or equivalent. A small difference with a wide interval establishes neither.

The original compression budget is measured on development data: `delta_total = .1 * (teacher - tuned_BM25)`, `delta_distill = .75 * delta_total`, and `delta_int8 = .25 * delta_total`. A nonpositive teacher gain cannot produce a positive margin under this rule. Report that failure; do not replace it silently with an invented tolerance. Any alternative comparison must be specified prospectively.

## The actual family contract

`prereg/prereg.yaml` uses JSON syntax, which is valid YAML1.2. Its frozen schema names both families, their alpha, every run's protocol and SHA256, comparison IDs, metric, direction, hypothesis and any positive NI/TOST margin. It also pins bootstrap replicates/seed, primary query IDs, the query-population digest and all analysis-code hashes. The power table and model-selection evidence belong in the registration before the first read. The legacy power command's generated YAML block is planning output, not a substitute for this complete schema.

Both families use one joint prospective registration. Finish model selection and test scoring without test judgments, freeze the registration, run all checks, then commit the project. The guard requires a clean Git tree and a committed registration. There is no historical preregistration claim: the actual commit and timestamps reveal when the freeze occurred.

`esci confirmatory family1` first validates exact run bytes, coverage, query population, analysis code, comparison semantics and bootstrap resolution. A per-family file lock prevents concurrent openings. Immediately before access, sealing checks the hashes of the same parsed registration and run snapshots. A replacement or corruption fails before consuming the read.

The label read appends its purpose, commit, registration and run hashes to `ledger/access_ledger.jsonl` before returning labels. Per-query metrics are quarantined under `ESCI_DATA/sealed/family_metrics/`; only aggregate tables leave that directory. A retry uses the checked quarantine and never opens labels again. An incomplete first opening requires diagnosis, not an automatic second read.

Commit the first family's ledger and aggregate outputs before running family2. The joint registration remains byte-identical. Holm-adjusted p-values control each family's declared error rate; conservative simultaneous intervals are printed alongside them. Two families at alpha.05 each give a union-bound error ceiling.10, not.05. Secondary descriptive metrics must not acquire significance language after inspection.

## Three distinct uncertainty questions

- A paired query-cluster interval asks whether these frozen checkpoints differ across the sampled query population.
- A three-seed summary asks whether the training procedure gives a consistent effect; inspect all signs and the mean relative to seed SE.
- Catalog DCG bounds describe missing judgments. More bootstrap replicates cannot identify unknown product grades.

ProtocolA's judged lists support ordinary corrected-gain nDCG comparisons. ProtocolB's full-catalog search reports pool recall, judged fraction and lower/upper rawDCG. For quantization on the same candidates, use shared-unknown difference bounds: each unjudged product has one unknown grade in both rankings. Separate endpoint nDCG tests alone cannot establish equivalence under every assignment of unknown labels.

Authorship: assistant-written study guide. The owner should be able to explain why a clean commit, one label read, query clusters and training seeds solve different problems.
