# Full train-pool student token audit

All three templates cover exactly 3,528,804 candidate-pair rows from the same frozen train pool. This uses the pinned local MiniLM-L6 fast tokenizer with cap64/longest-first; no model weights, CUDA or test judgments were used.

| Template | Mean pair tokens | Max pair | Mean document tokens | Max document | Truncated at64 | Capped IDs changed vs TBC |
|---|---:|---:|---:|---:|---:|---:|
| tbc | 45.7224 | 249 | 37.6385 | 240 | 9.7779% | 0.0000% |
| tbcb | 192.6826 | 1623 | 184.5987 | 1610 | 82.0751% | 77.2044% |
| tbcd | 152.5563 | 2109 | 144.4725 | 2090 | 54.6075% | 47.6265% |

Pair lengths include query and special tokens; document lengths exclude them. Values are candidate-pair weighted, not unique-product or equal-query averages. Input-ID differences are not model-quality evidence or a measurement of training memory. ModernBERT teacher tokens are outside this audit.

Verified all 5,172 JSON checkpoints plus1,724 TBC capped-ID Parquet hashes, schemas and row counts; each template has1,724 contiguous batches ending at3,528,804, with matching row-key hashes and exact recomputed counter totals.

Peak process commit across recorded blocks: 3,220,819,968bytes (2.999622GiB). The cap was3GiB initially, then explicitly authorized4GiB from block14 after a measured near-limit peak; scientific recipe unchanged. Owned blocks7–21 used affinity8–11/two numeric threads and passed their physical-RAM launch gates.

Sum of script-reported audit-body wall time: 2982.842s. Owned wrapper wall sum: 1741.643s; owned process CPU: 2923.156s. Wrapper/audit durations overlap and must not be added. Historical wrapper/CPU totals are unavailable; waits and concurrent GPU work are separate.

No percentiles or cap32/cap128 truncation rates were recorded by the frozen script.

Recipe identity: c9a30626529b9c9a4aac338fb04157d7e9cfb2feb70c0ac7841c45e5cf4782c2
Audit source SHA256: f0ec8807b1e588a4306bb1761ab1a07d0c059044100e6c54a8f36debe9d28018
Pool SHA256: 637fa0a3652a76136c223f2f7a0c64b29857becb86125b33a198eb2ff63dd4c2
Catalog SHA256: 46e9eaa244fc9427b99e63b028da52a922c5fc65dbdef287b0dec382467de206

Exact source/tokenizer hashes, resources, block logs and the full checkpoint-hash manifest are recorded in results/student_token_audit.json. Reproduction and scope: docs/study/student-token-audit.md.
