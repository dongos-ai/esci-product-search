# Local compute attribution

## Final learned bundle measurement

The November 17 run measured bundle `8b8a2e35563449f890e547da` on the same DONG host, using SMT siblings 14/15, two numeric threads and a 16 GiB process commit limit. The worker completed 3,300 offered requests across six scenarios. At 1, 2 and 5 offered Poisson QPS, it accepted 837, 685 and 502 of 1,000 requests. The other requests received HTTP 429. Successful-response p95 was 302.77, 315.65 and 292.05 ms. Whole-process CPU time per successful request was 417.38, 461.63 and 394.86 ms, including admission and HTTP overhead. [Final HTTP record](../results/loadtest/20261117T163737Z-348f71.json)

Across the six scenarios, the worker consumed 912.98 CPU seconds over 1,768.46 summed wall seconds. The process-cold startup took 10.02 seconds, including a 9.05-second engine load. The cost generator verified the raw request and resource hashes for both the final campaign and the historical baseline. The resulting resource table keeps their bundle identities separate. [Current accounting](../results/cost_attribution.md)

The closed ESCI ledger contains 23.8218 reported reservation wall-hours at its native precision. One 6.4918-hour interrupted reservation includes an explicitly recorded stale hold. Active GPU time for that interval is unknown. Electricity, hardware amortization and dollar prices remain unmeasured. The final Linux evidence covers functional startup, HTTP and teardown under the recorded cgroup limits. [Linux verification](../results/completion/final-linux-smoke-v2-8b8a2e35563449f890e547da.json)

## Historical baseline methods

This is a source-derived accounting snapshot for the **DONG Windows desktop**, using the
completed baseline bundle `8f8008334982e4e30731fad1` HTTP campaign. The machine-readable record
is [results/cost_attribution.json](../results/cost_attribution.json); it pins the input report,
GPU-ledger snapshot, bundle manifest and instrumentation by SHA-256. It contains resource
quantities and unset monetary prices. No paid cloud service was used by this benchmark.
Existing local hardware, electricity and time still have costs; a zero-dollar project-cost
claim would be unsupported.

Refresh the JSON and its [generated evidence table](../results/cost_attribution.md) with the
offline, standard-library generator:

```powershell
.venv\Scripts\python.exe scripts/cost_attribution.py
```

For a later completed bundle campaign, pass both immutable reports using repeated
`--load-report` options. The generator checks raw-request/resource hashes and count/CPU/wall
accounting, refuses duplicate campaign jobs, and snapshots only closed ESCI GPU-ledger rows.
Overlapping or incomparable multi-row GPU intervals are refused rather than double-counted;
the overlap check uses the native ledger timestamp precision.
It updates no benchmark evidence, source run or ledger. The generated table is the current
snapshot; the fixed serving table below describes the baseline named above.

## Serving resource quantities

The worker ran on logical CPUs **14/15**, verified SMT siblings of **one physical core**, with
numeric thread pools limited to two and a verified 16 GiB Windows process commit cap. This is
not an assurance of exclusive cores, RAM, filesystem cache or a comparable cloud processor.
The load generator used a different SMT pair. Full methods and per-stage wall-time evidence
are in [the load-test note](fragments/lab-loadtest.md).

| Offered Poisson QPS | Success / offered | HTTP 429 | Success p95 / p99 ms | CPU ms / successful request | CPU-hours / million successes | Host-hours / million successes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 919 / 1,000 | 8.1% | 235.49 / 373.69 | 118.68 | 32.97 | 313.44 |
| 2 | 847 / 1,000 | 15.3% | 235.62 / 345.02 | 125.24 | 34.79 | 164.09 |
| 5 | 693 / 1,000 | 30.7% | 215.24 / 329.31 | 124.55 | 34.60 | 82.00 |

CPU time is the measured whole-process CPU delta, summed over threads; it includes search,
HTTP handling and rejection overhead. It is not per-stage CPU attribution. Component timings
are wall times, so assigning their fractions to CPU cost would be unjustified. Host-hours
count the scenario's entire elapsed wall time, including idle time and requests rejected by
admission control. Reserved logical-CPU-hours are twice host-hours for this configuration.
The machine-readable record also gives all three units per **offered** million requests, so
rejections cannot disappear from the denominator.

The 1,000-request figures are scaled unit rates, not a measured million-request run. The
changing admitted query subset prevents interpreting lower success-conditioned latency at
higher offered QPS as a speed improvement. The observed 8.1% rejection rate at 1 QPS precludes
using the successful-response latency by itself as an availability or service-level claim.

Across closed concurrency 1/2/5 and the three open-loop scenarios, 3,300 requests were offered,
2,598 succeeded and 702 received HTTP 429. Scenario wall time summed to **1,760.56 s** and
worker CPU time to **313.80 s**. Startup, fault preflight, warm-up, client CPU, Python interval
calculation and other project operations are outside that CPU total. Process-cold launch was
13.93 s; startup CPU and cold-disk state were not measured. No GPU was used by the HTTP worker.

Peak working set was **3.10 GiB** and peak private commit **3.15 GiB**. Immutable baseline
assets total **925,356,804 bytes**, excluding the manifest, raw experiment evidence and source.
The baseline has no ANN component, so graph memory is not applicable. A future dense/student
bundle requires its own graph-size, resident-memory and HTTP measurements.

## GPU and training evidence

The shared GPU ledger describes the RTX 5070 Ti 16 GB. Its current closed ESCI job/block
wall-hour total and individual rows are in the generated evidence table, refreshed by the
script rather than manually inferred from active jobs. These are ledger-reported elapsed intervals, rounded to
0.01 h, not sampled GPU utilization-hours or energy. The active dense-embedding hold, queued
work, other projects and stale reservations are excluded. An unclosed or unlogged interval
is not assigned an invented duration. This is therefore a partial historical ledger total,
not the entire project's GPU bill or proof of finished training.

Nine completed non-smoke L4 checkpoint summaries separately record **3,588.6 s** of operation
wall time. Their paths, source hashes, setup/loop totals, available lock wait and last-session
allocated VRAM peaks are preserved in the JSON. These operations overlap the GPU blocks;
**do not add them to the ledger total**. Allocator peak memory is also different from total
device VRAM use. CPU preparation/evaluation, failed or aborted work, and other unlogged
operations remain incomplete in this accounting.

The ledger instrumentation measures an elapsed context interval; its timer can include
waiting for the project's file lock, setup and CPU work inside the GPU context. This supports
an occupancy report with that limitation, not a kernel-busy GPU-hours claim. Summaries and
ledger records are retained at their native precision.

## Monetary interpretation

No wall-plug energy, electricity tariff, hardware amortization, storage price or cloud host
rate was supplied or measured. Dollar cost, kWh and a cloud bill are consequently `null` in
the JSON. The explicit `paid_cloud_used_by_this_benchmark=false` records the benchmark's
scope; it does not set local operating cost to zero.

For an independently specified host price **H dollars per host-hour**, multiply a measured
host-hours-per-million column by H. For example, the 5 QPS local operating point corresponds
to `82.00 × H` per million successful requests, before additional charges. H is deliberately
unset. This algebra does not transfer the DONG throughput or rejection rate to a cloud SKU;
the actual priced host must be benchmarked before quoting deployed cost or an SLA. The same
rule applies to a separately specified GPU rate and prospectively measured exclusive GPU
occupancy. Hardware purchase price and the GPU's name alone do not establish an hourly rate.
