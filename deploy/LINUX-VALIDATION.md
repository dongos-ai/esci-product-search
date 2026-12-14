# Isolated Linux runtime validation

The reviewed 40 wheels installed offline into the existing WSL Ubuntu virtual environment
`/home/researcher/.cache/esci-search/deploy-validation-20261031`. Installation used only local
archives, exact hashes, binary wheels and `--no-deps`; `pip check` passes. The installed set
is exactly those 40 packages plus the inspected distro pip 24.0. Torch, Transformers and
sentence-transformers are absent. No global Python environment, system package, service,
driver, kernel setting or container engine was changed.

The import and numeric checks ran with the existing `unshare --user --map-root-user --net`
command. The private network namespace exposed only loopback and no IPv4 route; a Python
audit hook additionally refused socket connect, name resolution and sendto calls. All 39
top-level import paths succeeded, including the native FAISS, LightGBM, hf-xet, PyArrow,
tokenizer and ONNX Runtime libraries. Polars also loaded its separate native runtime
distribution. No socket attempt was observed. Hub offline mode was enabled, Xet use was
disabled, and OpenTelemetry returned NoOp tracer and meter providers with no SDK/exporter
loaded. This is an isolated startup check, not a claim about arbitrary application calls.

The actual base query encoder package
`558ef82c2982b028ed5e2a9145832d95d73373ec4b643e94251ee486cd7db118` ran with
CPUExecutionProvider. The exact 64 development query IDs, order and text digest were
reconstructed from the previously hashed prepared source using only role/query columns.
The saved Windows vector proof was checked against its SHA256 before comparison. No
relevance labels or held-out test data were decoded.

| Comparison | Maximum absolute error | Fixed tolerance | Result |
|---|---:|---|---|
| Linux ONNX versus saved Windows Sentence Transformer | 1.7881393432617188e-7 | atol 1e-5, rtol 1e-5 | Pass |
| Linux ONNX versus saved Windows ONNX | 0.0 | atol 1e-5, rtol 1e-5 | Pass |

No training framework was installed or invoked to produce these Linux vectors. The
comparison applies to these 64 base-model query vectors; it does not establish learned
encoder parity, ranking relevance, ANN recall or end-to-end serving equivalence.

The host was DONG, Ryzen 7 9800X3D, Linux 6.18.54.1 WSL2, glibc 2.39, Python 3.12.3.
Processes were pinned to logical CPUs 4 and 5, numeric/Rayon thread limits were two, and
the address-space limit was 4 GiB. Imports peaked at 186,772 KiB RSS; the query check took
3.07 seconds and peaked at 640,968 KiB RSS. These are validation resource observations,
not latency benchmarks. WSL's cgroup `cpu.max` remained `max 100000`, so the container
preflight would refuse this environment as a two-CPU quota deployment.

`LINUX-VALIDATION.json` records aggregate results and SHA256 hashes of the reports, exact
executed runners and vector proof under `validation/`. Runner snapshots use `.py.txt`
extensions so they remain review data and are not imported automatically. The original
download-only gate remains in `PACKAGE-REVIEW.md` and `PACKAGE-REVIEW.json`.

The Docker image has not been pulled or built; no container, full bundle, HTTP service,
load test, public site or paid resource ran. A compatible existing container engine and
the final immutable bundle are still needed to validate the pinned Bookworm image,
cgroup/affinity/read-only preflight, health/busy behavior and actual serving load.

## Final-selected supplemental validation, 2026-11-17

The base-model observations above record the 2026-10-31 validation. The final learned
bundle `8b8a2e35563449f890e547da` passed the supplemental functional smoke in attempt
`esci_final_smoke_20261117T171520Z_acb497cd`. The harness verified the complete immutable
bundle and approved source closure, then called `load_engine` once. ONNX query and
cross-encoder sessions used CPUExecutionProvider, two intra-op threads and one inter-op
thread. The reviewed 40-package environment retained its training-framework exclusions.
[Final proof and raw-artifact hashes](../results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json).

The owned rootless unit enforced `cpu.max=200000 100000`, affinity 4/5,
`memory.max=12884901888`, zero swap and a 128-task limit. It used a read-only bundle
mount and private user, mount, network and cgroup namespaces with only loopback. Before
load, Windows reported 17,810,423,808 available physical bytes and WSL reported
15,540,772,864 available bytes, each exceeding the 14 GiB gate. The cgroup peaked at
5,979,664,384 bytes with zero OOM events. Health/search, deliberate dense/scorer faults,
one actual busy 429 and ASGI shutdown passed. The unit unloaded, its cgroup disappeared,
and ancestor limits stayed unchanged.

Attempts `esci_final_smoke_20261117T170733Z_e12178b5` and
`esci_final_smoke_20261117T170836Z_12bade00` retained their failed receipts and loaded no
models. Their host/guest wall-clock skew triggered the old freshness guard. The reviewed
harness repair binds a fresh guest nonce through the exact readiness digest and measures
ten-second freshness with each platform's monotonic clock. Nine synthetic tests passed
before the successful rerun. Windows answered readiness in 16 ms, and the guest reached
the load check in 1.599 s. Frozen runtime, dependency and bundle hashes stayed unchanged.
The public snapshot includes the [final smoke-test receipt](../results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json). The local harness is private.

The same final bundle completed a separate local Windows HTTP load test. WSL evidence
covers functionality and enforced resource/isolation checks. Docker build/pull, container
execution, cloud deployment and hosted Hugging Face serving remain unrun.
[Windows HTTP report](../results/loadtest/20261117T163737Z-348f71.json).
