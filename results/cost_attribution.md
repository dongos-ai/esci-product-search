# Measured local compute attribution

Snapshot: 2026-11-17T17:09:42.774211+00:00

DONG measured local components; not exhaustive project cost or a cloud bill. Dollar prices and energy are unmeasured.

## DONG: bundle 8f8008334982e4e30731fad1

| Scenario | Success / offered | HTTP429 | Success p95 / p99 ms | CPU ms / success | CPU-h / million successes | Host-h / million successes |
|---|---:|---:|---:|---:|---:|---:|
| closed-c1 | 100/100 | 0.0% | 257.20 / 372.39 | 90.62 | 25.17 | 40.75 |
| closed-c2 | 29/100 | 71.0% | 147.19 / 307.37 | 84.59 | 23.50 | 28.49 |
| closed-c5 | 10/100 | 90.0% | 206.63 / 215.34 | 82.81 | 23.00 | 27.74 |
| poisson-1qps | 919/1000 | 8.1% | 235.49 / 373.69 | 118.68 | 32.97 | 313.44 |
| poisson-2qps | 847/1000 | 15.3% | 235.62 / 345.02 | 125.24 | 34.79 | 164.09 |
| poisson-5qps | 693/1000 | 30.7% | 215.24 / 329.31 | 124.55 | 34.60 | 82.00 |

Measured scenario CPU 313.80s; summed scenario wall 1760.56s. Startup/preflight/warmup/client CPU are excluded. Success-conditioned latency and rejection rates must be interpreted together.

## DONG: bundle 8b8a2e35563449f890e547da

| Scenario | Success / offered | HTTP429 | Success p95 / p99 ms | CPU ms / success | CPU-h / million successes | Host-h / million successes |
|---|---:|---:|---:|---:|---:|---:|
| closed-c1 | 100/100 | 0.0% | 297.46 / 349.84 | 449.22 | 124.78 | 66.98 |
| closed-c2 | 9/100 | 91.0% | 287.33 / 297.69 | 388.89 | 108.02 | 58.15 |
| closed-c5 | 2/100 | 98.0% | 227.38 / 228.40 | 390.62 | 108.51 | 58.11 |
| poisson-1qps | 837/1000 | 16.3% | 302.77 / 345.56 | 417.38 | 115.94 | 344.18 |
| poisson-2qps | 685/1000 | 31.5% | 315.65 / 365.34 | 461.63 | 128.23 | 202.95 |
| poisson-5qps | 502/1000 | 49.8% | 292.05 / 347.86 | 394.86 | 109.68 | 113.15 |

Measured scenario CPU 912.98s; summed scenario wall 1768.46s. Startup/preflight/warmup/client CPU are excluded. Success-conditioned latency and rejection rates must be interpreted together.

## Closed GPU ledger

ESCI reported closed job/block wall-hours: **23.82**. These are not GPU utilization-hours or energy.

| Start text | End text | Job | Reported wall-hours |
|---|---|---|---:|
| 2026-10-28 13:00 | 2026-10-28 14:17 | GPU block 0: L2 zero-shot bi-encoder scoring + 6 MiniLM-L12 fine-tunes (L4); hold released late (17:24) after a usage-limit stop | 1.28 |
| 2026-10-30 20:49 | 2026-10-30 20:53 | L6 teacher train full | 0.06 |
| 2026-10-30 20:57 | 2026-10-30 21:04 | dense BGE embedding | 0.12 |
| 2026-10-30 21:05 | 2026-10-30 21:07 | L3 crossencoders minilm-l12 [dev,test] | 0.03 |
| 2026-10-30 21:08 | 2026-10-30 21:29 | L6 teacher train full | 0.36 |
| 2026-10-30 21:30 | 2026-10-30 21:31 | L6 dev FP32 versus TF32 numerical/throughput probe | 0.02 |
| 2026-10-30 21:32 | 2026-10-30 21:40 | L3 crossencoders bge-m3 [dev,test] | 0.13 |
| 2026-10-30 21:43 | 2026-10-30 21:54 | L6 teacher train f0 | 0.19 |
| 2026-10-30 21:55 | 2026-10-30 22:06 | L6 teacher train f1 | 0.18 |
| 2026-10-30 23:01 | 2026-10-30 23:37 | full/fold teacher score reservation (cooperative-budget wall time) | 0.60 |
| 2026-10-31 00:25 | 2026-10-31 06:25 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 6.00 |
| 2026-10-31 07:06 | 2026-10-31 09:06 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 2.00 |
| 2026-10-31 11:50 | 2026-10-31 18:20 | interrupted research reservation; host reboot observed 2026-10-31 17:15:49 EDT; no owned worker at release; 6.4918 hours is reserved wall time including stale hold, actual active GPU time unknown; original checkpoints/logs retained | 6.49 |
| 2026-10-31 18:45 | 2026-10-31 19:29 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.74 |
| 2026-10-31 21:54 | 2026-10-31 21:59 | one fixed in-batch-s1 retriever attempt; native10 host observation reservation (cooperative-budget wall time) | 0.09 |
| 2026-11-01 15:01 | 2026-11-01 15:06 | one original in-batch-s2 capacity assessment; native6 SOLO reservation (cooperative-budget wall time) | 0.08 |
| 2026-11-01 15:09 | 2026-11-01 16:36 | original19 retriever subset; native6 SOLO reservation (cooperative-budget wall time) | 1.45 |
| 2026-11-01 16:47 | 2026-11-01 17:16 | original19 retriever subset; native6 SOLO reservation (cooperative-budget wall time) | 0.47 |
| 2026-11-16 21:07 | 2026-11-16 21:15 | one original first-TBCB field attempt; separate native16 resource observation reservation (cooperative-budget wall time) | 0.13 |
| 2026-11-16 21:26 | 2026-11-16 21:34 | one original TBCB S1 step-5000 resume; native17 resource observation reservation (cooperative-budget wall time) | 0.13 |
| 2026-11-16 22:18 | 2026-11-16 22:48 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.50 |
| 2026-11-17 02:57 | 2026-11-17 03:02 | one original TBCB S2 step-10200 resume; native18 observation reservation (cooperative-budget wall time) | 0.08 |
| 2026-11-17 03:18 | 2026-11-17 03:18 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.01 |
| 2026-11-17 03:23 | 2026-11-17 03:23 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.01 |
| 2026-11-17 03:29 | 2026-11-17 03:35 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.10 |
| 2026-11-17 03:37 | 2026-11-17 03:49 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.19 |
| 2026-11-17 03:51 | 2026-11-17 04:00 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.15 |
| 2026-11-17 04:02 | 2026-11-17 04:05 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.05 |
| 2026-11-17 04:56 | 2026-11-17 05:05 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.15 |
| 2026-11-17 05:16 | 2026-11-17 05:31 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.25 |
| 2026-11-17 05:33 | 2026-11-17 05:36 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.05 |
| 2026-11-17 05:37 | 2026-11-17 06:07 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.50 |
| 2026-11-17 06:08 | 2026-11-17 06:16 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.13 |
| 2026-11-17 06:21 | 2026-11-17 06:36 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.25 |
| 2026-11-17 06:38 | 2026-11-17 07:27 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.81 |
| 2026-11-17 07:27 | 2026-11-17 07:30 | fixed student/retriever research campaign; serial bounded workers reservation (cooperative-budget wall time) | 0.04 |

Active holds, queued jobs, foreign work and unlogged/stale reservations contribute no inferred duration.

Completed non-smoke L4 operation wall-time summaries sum to 3588.6s. Training-summary operation wall times overlap ledger blocks; never add these totals together. Concurrent campaign wall times also are not disjoint host occupancy.

## Monetary scope

Local dollar cost, cloud bill, electricity kWh/tariff and hardware amortization are unmeasured, represented by null in the JSON. No paid cloud service was used by these localhost benchmarks; existing hardware is not financially free.

If an independently specified host price is H dollars/hour, multiply the host-hours-per-million column by H. H remains unset. Benchmark the actual priced host before transferring local performance or claiming a deployed SLA.

Source bytes, raw-resource hashes, native memory counters and generator identity are pinned in the adjacent JSON.
