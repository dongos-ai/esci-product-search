# Student and export implementation, 2026-10-30

Agent-written. Added `student.py`, `commands/student.py`, synthetic tests and a study guide.
This is the initial implementation checkpoint. The later [full campaign record](lab-student-full.md)
supersedes its scope and execution status; its measurements below retain their original context.
The implementation supports MiniLM-L6, tbc fields, 64-token inputs, seeds 1/2/3, train-only
fits, cross-fitted teacher artifact validation, deterministic whole-query sampling, explicit
label-only twin selection, resumable budgeted fitting/scoring, and immutable fp32/dynamic
per-channel QInt8 ONNX exports. The runtime scorer imports tokenizers and ORT without torch.

The implemented KD objective is temperature KL over each query's candidate distribution plus
corrected fractional-label BCE. This deliberately differs from the original MarginMSE recipe.
Both arms currently use identical judged train candidates; augmented unjudged training remains
unrun and is not represented as a separate completed arm.

An actual cached pretrained MiniLM-L6 model was exported on CPU with two threads at
`ESCI_DATA/models/L7/baseline-minilm-l6-onnx`. Its manifest explicitly says `pretrained_baseline`.
fp32 ORT/PyTorch parity max absolute error: `4.76837158203125e-06`, six synthetic probes.
Int8/fp32 max absolute raw-logit difference on those probes: `0.17176198959350586`.
The graph contains 38 int8 weight matrices, 37 vector channel scales, and 26 dynamic activation
quantization nodes. Int8 model SHA-256:
`ad76cda1e8ca77015cdc62ee160a757768fbf207d37406bfbacc7c92c169f3d0`.

A fresh-process int8 runtime test returned finite scores for three synthetic candidates and
confirmed that torch and transformers were not imported. A tiny six-layer synthetic CPU fit
with dropout was interrupted after its first checkpoint; resumed weights were bit-identical
to uninterrupted training. These validate engineering paths, not relevance or speed claims.

Final CPU-only project verification: `pytest -m 'not data and not gpu' -q` exited 0 with
**1626 passed, 1 skipped, 152 deselected, 6 xfailed, 4 warnings in 106.38 seconds**. Polars,
OMP, MKL and OpenBLAS pools were capped at two threads. Full output was saved to
`C:\Users\researcher\AppData\Local\Temp\esci-student-final-pytest.log`. The four warnings concern
PyTorch's legacy ONNX exporter/deprecation and traced masking/indexing; actual dynamic-length
parity probes passed. Ruff passed for both student modules and their test file.

Review caught a parity metadata validation gap: NaN and negative errors could pass an ordinary
upper-bound comparison. Validation now requires a finite, nonnegative numeric error no greater
than 1e-5; regressions reject NaN, infinity, negatives, strings, null, booleans, lists and objects.

At this initial checkpoint, no GPU jobs, sealed-label reads, real-data student training, three-seed efficacy comparison,
augmented distillation, int8 TOST, student/teacher non-inferiority or cloud latency measurements
were run for this subsystem.
