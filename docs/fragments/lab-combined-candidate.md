# Combined candidate verification

AI-agent implementation and verification, 2026-10-31. This is a software milestone; the
remaining empirical campaign is still required.

The combined source in `C:/Users/researcher/.codex/worktrees/esci-release-check` passed **2,273
CPU tests**, with one skipped absent-registration check, 152 data/GPU tests excluded, six
expected parser-limit failures and 24 warnings. The passing run took 293.27 seconds. It used
a native 6-GiB process commit cap, numeric pools of two, affinity8–11 and hidden CUDA; peak
process commit was 4,803,047,424 bytes. All171 captured source/test/configuration files stayed
byte-identical during the run. Ruff passed for `src`, `tests` and `scripts`.

The first attempt used a 4-GiB cap and omitted the isolated source path from subprocess
`PYTHONPATH`. One catalog-sized synthetic evaluation exhausted that cap, while two child
processes imported the older original checkout. Those three failures and the corrected
three-test rerun are preserved alongside the passing full run. No product source change was
needed to correct the runner setup.

The candidate includes the canonical GPU-FP32 scorer, checked local ONNX query runtime,
learned-retrieval cache validation, deterministic checkpoint selector, CPU retriever follow-up
controller, fixed36-cell operating grid and final report adapters. The power command now uses
the actual fixed two-comparison second family; historical three-comparison planning numbers
remain distinguishable.

The operating-grid review reproduced and closed stale cross-length A-cache acceptance and a
missing mandatory private-export source guard. Its final focused suite passed105 tests; an
independent reviewer passed six critical regressions. Actual grid inference and timing still
require the selected trained checkpoint. Future model and deployment choices remain unset.

At the verification checkpoint the original GPU controller was still running. All94 of its
captured source/policy files matched their queued bytes; no candidate source was integrated
into that process. Integration waits for its reservation to end, followed by fair GPU turns
for the other queued projects. The next controller launch excludes CPUs14/15 and preserves
the existing reservation, source and checkpoint guards.

An additional required-input guard then rejected an unset checkpoint-receipt digest instead
of treating it as an internal unpinned capture. Nine new negative cases verify refusal before
receipt access. The final combined candidate passed **2,282 CPU tests** in308.80 seconds, with
the same skip/exclusion/expected-failure counts and unchanged171 captured source files during
that run. Peak commit was4,785,893,376 bytes under the native6-GiB cap. The seven-line guard
does not change training, metrics, margins or model selection; independent review closed it.

Exact latest receipts, source hashes and retained earlier failures are linked from
[`results/completion/isolated-candidate-verification-v2.json`](../../results/completion/isolated-candidate-verification-v2.json).
These tests do not establish completed training, model quality, final serving capacity,
held-out comparison results, a Docker build or cloud deployment.
