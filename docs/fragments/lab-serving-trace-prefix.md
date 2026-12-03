# Exact dev serving-trace prefixes

The new `esci trace-prefix derive|gate` commands reuse one frozen, explicit maximum-K full-dev
engine trace to evaluate exact smaller pre-CE heads. Candidate order, IDs, documents and
upstream scores must match the parent prefix. Short lists and empty queries retain the same
complete query population. Self-consistently rehashing a child after altering its rows does
not bypass the comparison with the pinned parent. The existing frozen trace reader also
validates every prefix before evaluation.

The wrapper calls the existing quantization gate on actual selected-size query batches.
It independently snapshots both trace bytes and every manifest-listed export asset, using
a short directory name backed by a full trace/export identity proof. This prevents a refused
or PARTIAL run from leaving scores of changed original inputs reusable under an old cache
identity. Exports sharing graph hashes but differing in tokenizer or score recipe remain
separate. Captured/copy hashes, frozen runtime sources and the raw prepared train/dev source
SHA are checked on both PARTIAL and DONE. Only the existing dev gate decodes judgments.

The implementation and independent reviewer each ran the 29 focused synthetic tests, with
Ruff clean. Fixtures include batch-sensitive fake scorers, consistent child corruption,
source changes, cache restoration, export changes on both completion paths, wrong-template
refusal and protected output paths. They use tiny fake binary assets and no real model,
engine, CUDA or judgment read. `student.py` remains frozen at
`7fd04221d2b6128b4811703f87e78c586c1da8d3c64fd6cd2abdc4d29b54350c`.

The real selected-student K10/20/50 x length32/64/128 x FP32/int8 grid is still a separate
empirical step requiring the approved CPU window and a fresh compatible maximum-K trace.
No operating-point quality, latency or equivalence result follows from these plumbing
tests. Commands, source contracts and interpretation are documented in
`docs/study/serving-trace-prefix.md`.
