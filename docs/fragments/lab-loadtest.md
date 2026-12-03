# 2026-10-30: constrained localhost HTTP release campaign (agent-run)

The baseline bundle is `8f8008334982e4e30731fad1`. This measures the named **DONG Windows
desktop proxy**, not a cloud deployment or a paid hosting bill. A new trained bundle requires
its own measurement row; observations from different bundles/source versions are never merged.

## Enforced resources and source identity

`loadtest.py` launches one owned Uvicorn process bound only to `127.0.0.1`, with no access log.
Windows `GetLogicalProcessorInformationEx(RelationProcessorCore)` returns the physical-core
SMT relationships. On DONG the pairs are `[0,1], [2,3], ..., [14,15]`. The server is pinned to
**logical CPUs 14 and 15, the two SMT threads of one physical core**; affinity is read back at
startup and after every measurement scenario. The client is separately pinned to CPUs 0 and 1.

A Windows Job Object enforces and verifies a **16 GiB process commit-memory limit**. It is
not a Linux cgroup or a guarantee about exclusive physical RAM. OMP, MKL, OpenBLAS, NumExpr,
Polars, Numba and tokenizer thread settings are set before child imports; loaded BLAS/OpenMP
pools are limited to two and inspected. The worker records actual CPU features, versions,
thread pools, process CPU time, working set, peak working set and private/peak commit.
This constrains the worker; Windows and other processes can still contend for the same core,
memory bandwidth, page cache and storage.

The high-resolution timing clock is Windows QueryPerformanceCounter. Native verification found
100 ns reported resolution; Python 3.12's separate monotonic clock uses 15.625 ms
GetTickCount64 on this host, so it is deliberately not used for arrival/timing measurements.

Baseline source hash for `serving.py`:
`7756928262dccf58c4cfefb1e26555366ca78598fdc336859499fb117a662c1a`.
Parent and loaded worker source hashes matched. Source snapshots of serving, loadtest, LTR,
text and lexical retrieval are retained under the raw job's `source-snapshot/` directory.
The worker keeps those already-loaded modules even if later development updates the checkout.
Resuming with changed source/data/settings is refused; a new experiment needs a new job.

## Protocol and raw evidence

```bash
uv run esci loadtest --bundle ~/esci-data/bundles/8f8008334982e4e30731fad1 \
  --requests 1000 --qps 1,2,5 --closed-requests 100 --max-minutes 40 --bootstrap 1000
```

The `~` above denotes the user's data directory; pass an expanded Windows path when invoking
through a shell that does not expand it. The CLI also accepts `--resume <raw-job-directory>`.

Full baseline job:
`ESCI_DATA/artifacts/loadtest/20261031T002609Z-387258` (UTC directory date; local start is
October 30). Its compact report is written to `results/loadtest/20261031T002609Z-387258.json`.
Raw per-request JSONL and scenario CPU/memory resource records remain outside git. They contain
query indices, outcomes, component wall times, HTTP latency, arrival-to-response latency and
scheduler lag, but no query text or returned product text.

The replay shuffles the dev query population with fixed seed 0. Scenarios are:

- 20 warm-up queries, excluded from measured scenarios;
- closed loops at concurrency 1, 2 and 5, 100 offered requests each;
- open-loop Poisson arrivals at 1, 2 and 5 QPS, 1,000 offered requests each.

Poisson schedules are generated before responses arrive. HTTP rejects, timeouts, malformed
responses and client-overflow drops remain explicit outcomes instead of delaying future
arrivals or disappearing from counts. The raw schedule index is the resumable unit. A normal
time-budget stop drains submitted requests, preserves completed indices, and returns PARTIAL;
resuming cannot quietly count the same request index twice. Corrupt/duplicate raw evidence
is refused. Completed scenarios are reused without adding repeated CPU/wall costs. The later
resume hardening also verifies the checkpoint's raw/resource byte hashes and exact per-run
request/resource accounting before starting a new worker. A crash without a committed resource
checkpoint is refused because its CPU cost cannot be reconstructed safely.

For each scenario the report separates successful-response p50/p95/p99 from all-response
latency and the success/rejection/transport-error counts. A fast HTTP 429 cannot establish an
SLA. It also reports arrival-to-response latency so client scheduling delays remain visible.
The service uses immediate admission rejection when its single search slot is occupied;
HTTP dispatch/network/serialization overhead and queueing are not independently identified.

Component times are **server wall times**: lexical retrieval, hydration, feature generation,
LTR inference/sort and total. Actual CPU consumption is the whole server process CPU delta
over a scenario, including rejection/HTTP overhead. Per-stage CPU utilization is not inferred
from wall time. The compact report includes actual CPU-ms per offered/successful request and
reserved-two-logical-CPU-ms per offered request. Percentile uncertainty uses a circular moving
block bootstrap within process-run segments, block length floor(sqrt(n)), B=1,000, seed 0.
These are approximate time-series intervals, not proof of an unchanged latency distribution.

Process cold startup is launch-to-first-ready HTTP health response. First-search HTTP latency
is recorded separately, before validation/warm-up. The OS filesystem page-cache state is
uncontrolled, so this is a process-cold measurement, not a cold-disk claim. The complete sweep
is a roughly half-hour measurement on one calendar day, not a 24-hour soak test.

## Release checks and completed baseline results

The actual loopback smoke and full campaign checked empty/blank/HTML-empty queries, wrong
types, boolean/out-of-range K, unexpected fields, OOV empty results, injected dense failure
with lexical fallback, and injected scorer failure followed by successful recovery. Faults
are injected into the loaded engine only during the preflight, then restored before warm-up.
They demonstrate controlled paths, not an observed component outage. The temporary diagnostic,
fault and shutdown routes exist only in the owned loopback harness worker.

Full-run process startup was **13,927.11 ms**, first query **179.11 ms**. Closed-loop results:
concurrency 1: **100/100 successes**; concurrency 2: **29/100**; concurrency 5: **10/100**.
The remaining responses were HTTP 429 admission rejects. All three Poisson scenarios completed
their 1,000 requests. No measured scenario had a transport error, malformed successful response,
or unplanned fallback. The 1/2/5 QPS scenarios returned 3/4/3 valid empty-result responses;
those requests remain successful and their available stage times remain included.

| Offered Poisson QPS | Successful / offered | HTTP 429 | Successful QPS | Success p95 ms [95% CI] | Success p99 ms [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 1 | 919 / 1,000 | 81 | 0.886 | 235.49 [209.48, 284.51] | 373.69 [349.84, 410.84] |
| 2 | 847 / 1,000 | 153 | 1.693 | 235.62 [200.06, 262.97] | 345.02 [330.15, 357.35] |
| 5 | 693 / 1,000 | 307 | 3.387 | 215.24 [188.46, 247.26] | 329.31 [284.67, 427.96] |

The p95/p99 values condition on admission. Their lower values at higher offered load do not
show that the service became faster: the admitted query subset changes when other arrivals
are rejected. Arrival-to-response p95 was 244.10/237.50/228.16 ms at 1/2/5 QPS. This operating
point rejects 8.1% even at 1 QPS, so successful-response latency alone cannot support an
availability or end-to-end service claim.

| Offered QPS | Actual CPU ms / offered | Actual CPU ms / success | Reserved 2-CPU ms / offered |
|---:|---:|---:|---:|
| 1 | 109.06 | 118.68 | 2,073.99 |
| 2 | 106.08 | 125.24 | 1,000.69 |
| 5 | 86.31 | 124.55 | 409.16 |

The 5 QPS stage table illustrates the dominant cost. These component values are server wall
times, with complete percentile CIs retained in the compact JSON. Empty lexical results have
no hydration/features/LTR work, so component sample counts differ legitimately.

| Stage | n | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| Lexical | 693 | 4.18 | 10.24 | 15.09 |
| Hydration | 690 | 0.59 | 1.45 | 3.05 |
| Features | 690 | 65.84 | 201.38 | 313.74 |
| LTR inference/sort | 690 | 1.43 | 5.67 | 10.62 |
| Server total | 693 | 73.50 | 212.44 | 319.29 |

Across all six measured scenarios, wall time summed to 1,760.56 s and actual worker CPU time
to 313.80 s. Peak working set was **3,331,444,736 bytes (3.10 GiB)**; peak private commit was
**3,382,153,216 bytes (3.15 GiB)**, below the enforced 16 GiB cap. The baseline has no dense/ANN
component, so ANN graph memory is **not applicable** for this row. A later dense bundle needs
its own graph-artifact and resident-memory measurements.

The compact report includes byte-hashed raw request and per-scenario resource evidence. Its
resource segments were copied into the compact JSON after completion; that enrichment records
the newer harness SHA separately. It changes no request timings or measurement source hash.
The frozen baseline source snapshot remains the executed version. Resume validation and
compact-resource fields were added after its worker exited and require a fresh job under the
new harness source identity.

Synthetic and real loopback contract verification: **17 loadtest + serving tests passed**
(3.28 s), with test process affinity restricted to CPUs 0/1; Ruff passed. Tests cover Windows topology parsing, verified sibling selection,
deterministic Poisson arrivals, actual socket HTTP scheduling, indexed resume, logging privacy,
expired-budget behavior, corrupt/duplicate/edited evidence, matching resource accounting and rejection-separated summaries. Native
Windows tests independently exercised affinity readback, Job memory-cap readback and process
memory counters. No GPU was used and this agent opened no real test family.

## Pricing and interpretation

For a separately priced two-vCPU host at H dollars/hour, a fully reserved scenario would cost
`H * wall_seconds / offered * 1_000_000 / 3600` dollars per million offered requests, before
other cloud charges. Actual CPU-busy cost and reserved-host cost differ with utilization.
No value for H is invented for DONG, and no cloud bill or cloud SLA follows from these local
measurements. Negative throughput/latency outcomes still complete the experiment honestly.

## Research closure audit

The fixed-anchor ledger now records three declared-exception accesses, all passing their
published tolerances. Those accesses do not replace prospective final-family reads.

The remaining final-family sequence is concrete:

1. Finish immutable train/dev/test retrieval and model score artifacts, including the actual
   serving candidate distribution, matched teacher/student controls and quantization batching.
2. Complete the seeded **150 dev losses + 50 wins** audit against the frozen strong reference.
   Each case needs product/query evidence, cause tags and analyst notes. An assistant analyst
   is explicitly identified; suspected label noise is not relabeled ground truth. Stratified
   cause counts are not population error rates.
3. Compute dev proxy SDs/MDDs and teacher-derived NI/TOST margins after the applicable teacher
   and baseline exist. Freeze the operating-point/median-seed rule, branches, exact primary
   query population/clustering and source/run hashes prospectively. A missing model is not a
   valid stand-in for a registered comparison.
4. Validate all non-label failure conditions before access, commit the registration/source/run
   manifest locally, and satisfy the clean-tree guard. Do not backdate the freeze. Do not
   publish externally or incur paid hosting merely to make a local result look deployed.
5. Perform one ledgered read per actual final family. Keep per-query metrics quarantined;
   publish aggregates, Holm results, simultaneous intervals, realized MDDs, seed limitations and
   dev-to-test shrinkage. A checked quarantine can resume aggregation without reopening labels.

The independent review found and reproduced preread/bootstrap/source and quarantine-provenance
gaps using only synthetic temporary data; the orchestrator implemented the corresponding
pre-access guards and locking. Follow-up reviews confirmed exact current-registration SHA
equality on quarantine resume, a joint family freeze, and the same parsed registration-byte
hash checked again at the ledger boundary. This agent manually annotated the exact 50 v2 win cases in
`results/error_analysis/reviews/ltr-150-199.json`, including the replacement for one numerical
roundoff tie. Those records are assistant analyst evidence, not independent human review.
This agent did not execute any real final family.
