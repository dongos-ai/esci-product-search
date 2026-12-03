# 2026-10-31: actual base ONNX runtime and pre-CE inputs

Agent-run on DONG. These are implementation and input-readiness measurements, separate
from trained-student quality, the serving operating-point grid and final test families.

The base BGE query package was exported on CPU from the original checked local HF
package. Actual64-query dev parity passed at fixed atol/rtol1e-5, with maximum component
error `1.7881393432617188e-7`. The same registered256-query ANN probe retained the original
smallest passing efSearch750: recall@500 `0.9538515624999999`. No fusion setting changed.
The first ANN wrapper stopped on a misplaced aggregate-file path; its failed receipt is
retained separately from the successful unchanged-probe retry.

The query package ID is
`558ef82c2982b028ed5e2a9145832d95d73373ec4b643e94251ee486cd7db118`.
Reports and the paired-vector proof are `results/query_onnx_base_parity.json`,
`results/query_onnx_base_parity.vectors.npz` and `results/query_onnx_base_ann.json`.

Diagnostic bundle `63077ac36c18261bd53fa691` contains the full base catalog, historical
lexical LTR and pretrained MiniLM cross-encoder. It loaded without training-library
imports and passed actual Windows HTTP release checks, including intended dense failure
fallback and cross-encoder failure/recovery. Only four scenario requests were measured,
plus validation and warm-up requests. `minimum_replay_protocol_met` is false: this is
not capacity, final-model latency or SLA evidence. The full HTTP campaign is still required
for the final selected bundle. See `results/completion/query-onnx-diagnostic-http.json`.

An isolated Linux environment installed exactly the40 reviewed runtime wheels offline.
Network-isolated imports and the same64-query vector comparison passed. A separate actual
Linux diagnostic served health and three searches under a kernel two-CPU quota,
two-logical-CPU affinity,12-GiB memory maximum, read-only bundle mount and private loopback
network. Its original shutdown recorder failed to publish final process instrumentation;
that receipt remains explicitly incomplete. The composed lifecycle/pre-stop recording fix
passed a model-free real FastAPI/uvicorn shutdown test. It still needs use on the final
selected model. No Docker image, cloud instance, billing or production SLA was measured.

Two CE-free upstream bundles are ready for the fixed grid: fused-pool LTR median seed2
(`24dab9acec858ac1cda1eba0`) and LTR removed (`35ce775aee6cb696d0a10cdd`). Each actual
pre-CE trace contains all4,068 dev queries and203,400 ordered top50 pairs. Exact selected
K10/20/50 prefixes contain40,680/81,360/203,400 pairs per branch. Later cells must prove
exact non-CE settings/asset identity and TBC template equality before reusing these traces.
No CE predictions were truncated from K50 to claim another batch size.

Parent builds peaked at7,192,363,008 bytes of private commit under a10-GiB Windows cap.
LTR/no-LTR trace generation took310.986/85.765 seconds on a broad offline affinity mask
with two numeric threads. Those wall times are not two-CPU latency measurements.
The six-prefix validation used a3-GiB cap and peaked at619,122,688 bytes of private commit.
See `results/completion/v1-pre-ce-parents.json`, `v1-pre-ce-prefixes.json`, their exact
execution wrappers and per-invocation receipts. The legacy dev candidate helper can
decode unused dev label columns; no relevance metric or test judgment was used here.

The query/serving candidates and their tests remain isolated while the original GPU
controller's94-file source closure is frozen. Integration and the final CPU suite follow
the controller's natural reservation release. No source change was injected into that run.
