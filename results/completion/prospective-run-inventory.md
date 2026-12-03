# Prospective role and descriptive-run inventory

This is a metadata snapshot for the final freeze, not a preregistration or an instruction to
read a final family. It creates no model choice, statistical comparison or test metric.
The companion JSON records the exact SHA256 of101 small source/metadata files. No run
Parquet was decoded or hashed, no model was loaded, and no labels were opened. A sidecar's
declared run SHA is explicitly distinguished from a verified byte checksum.

The inventory contains all16 roles, all24 expected canonical CUDA-FP32 student dev/test
descriptors,55 existing L0–L6/catalog reference descriptors and23 currently paired descriptive
extras beyond the concrete fixed roles. At this snapshot only three student final summaries
report complete; no canonical CUDA-FP32 student dev/test pair is present. This does not verify
finished model weights. All nine learned quality-fit metadata files remain absent; the
separate10-step profile reports `profile-complete` and is excluded from quality fits.

Future primary seed S, matched label seed, served checkpoint, inference cap/K/precision,
compression pair and final pipeline remain unset. A descriptor naming seed1/2/3 simply
identifies that concrete run; it does not choose the future representative seed. All24
canonical student pairs should be frozen exactly once within Family1 across final roles plus
descriptive extras, subtracting only exact same-family role duplicates after actual selection.
Deduplication is family-aware: `B/B-hybrid-rrf` fills the `fused` role only in Family1 and is
also an explicit Family2 descriptive fixed-v1 reference. A qualified run can therefore need
freezing in both families. The JSON records each role's formal family membership. Full source, coverage
and matched-provenance validation by the existing builder is still required.

The trial accounts are deliberately separate:

| Evidence level | Recorded count | Meaning |
|---|---:|---|
| Protocol A BM25 |27,360 distinct /28,800 raw | Judged-list configuration grid |
| Protocol B BM25 |8 actual entries | Separate full-catalog tuning objective |
| Best-L3 teacher gate |9 compared dev runs | Three base runs plus six pretrained export diagnostics |
| Canonical L4 |1 recipe ×3 seeds | Existing median seed2; historical head/full-train variants separate |
| Frozen v1 RRF |10 actual configurations | Fusion tuning, not a deployment timing sweep |
| Students |8 recipes ×3 seeds =24 planned fits | Matched arms and seed variation;3 final summaries currently present |
| Learned retriever |3 arms ×3 seeds =9 planned quality fits | Profile is excluded; no quality-fit metadata yet |
| Operating grid |36 pipeline cells /18 distinct A conditions | Same selected trained weights; no actual grid receipts inspected |

These counts must not be added into a single independent-trial total. They differ in
population, endpoint and level, and often share weights or references. Concrete descriptive
entries usually have one fixed-run trial; broader search and seed context remain in the
grouped accounts. Future served/compression/final-pipeline builder trial counts remain null
until actual attempts and semantic review are available.

The JSON marks incomplete historical pairs, including cosine seeds1/2, six pretrained
L3 export diagnostics, fold teachers, test-only full-train L4 anchors and individual RRF
tuning trials. A present dev file alone never makes a final test reference ready. Refresh
this inventory after campaign completion; do not replace null selections with guesses.
