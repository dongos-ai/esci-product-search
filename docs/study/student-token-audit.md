# Student field-token audit

The frozen `scripts/audit_student_tokens.py` audits the actual train-pool strings with the
pinned local MiniLM-L6 fast tokenizer. It loads no model weights, launches no CUDA job and
projects no label or teacher-score column. It checks all3,528,804 candidate-pair rows separately
for `tbc`, `tbcb` and `tbcd`, rendering one catalog template at a time. Counts are pair-weighted,
not counts over unique products or an average giving each query equal weight.

```powershell
.venv/Scripts/python.exe scripts/audit_student_tokens.py --max-minutes 2
```

Use a root-approved CPU window, two numeric/Rayon threads and affinity logical8–11 (excluding
14/15). The caller must check at least5GiB available physical RAM immediately before each
block. The script enforces a native3-GiB process-commit cap. Stop on source, recipe, allocation
or cap failure; do not silently raise limits. Clean PARTIAL blocks may resume the same recipe.
Resource holds requested by root take precedence over automatic resumption.

During the actual description-phase audit, block11 reached3,220,819,968bytes of native commit,
only405,504bytes below3GiB. Root then explicitly authorized a bounded4-GiB operational cap
with a fresh7-GiB available-physical-RAM gate. From block14 the caller imports the unchanged
absolute script through `importlib.util.spec_from_file_location`, repeats CLI-main's catalog,
pool and pinned local6-layer/tokenizer-revision checks, and invokes its public `audit()` with
the same batch2048/max64/templates and `jobs.Budget(2)`. Numerical/Rayon pools stay2 and
`TOKENIZERS_PARALLELISM=true`, matching main. No source, monkeypatch or recipe-header edit is
involved; recipe identity remains `c9a30626529b9c9a4aac338fb04157d7e9cfb2feb70c0ac7841c45e5cf4782c2`.
The exact authorized wrapper is archived in
`results/completion/token-audit-4gib-wrapper-invocation.txt`; each invocation has its own log,
before-call resource record and final telemetry. This measured, authorized change is not a
license to raise limits after an error or to bypass a resource-window hold.

The default cache is
`ESCI_DATA/artifacts/student/token-audit/minilm-l6-max64/`. Its `recipe.json` binds the pool
Parquet/manifest, cleaned catalog, tokenizer assets, implementation hashes and library versions.
Each2,048-row checkpoint binds the row-key digest and exact offsets. TBC also stores checked
cap64 input-ID Parquet batches, which the two extended templates compare against in the same
row order. Source hashes are checked before and after every invocation. `summary.json` is
explicitly partial until **each** template covers the entire pool.

The outputs measure uncapped pair/document token means and maxima, the fraction of full pairs
longer than64 tokens, and the fraction whose capped input IDs differ from TBC. Pair lengths
include query and special tokens; document lengths exclude both. Capping uses actual
`longest_first`, without padding. This is input-ID evidence, not a measurement of training
memory, model efficacy or teacher behavior; the ModernBERT teacher uses a different tokenizer.
The frozen script does not store percentiles or cap32/cap128 truncation rates, so none should
be inferred from its cap64 counters.

The historical ownership transfer is preserved in
`results/completion/student-token-audit-paused.json`. Verified block logs, invocation resources,
row counts and hashes are consolidated in
`results/completion/student-token-audit-progress.json`; a partial template's mean must not be
reported as a whole-pool estimate. Reported audit durations exclude some startup work and
overlap wrapper durations, so do not add the two timing scopes. No relevance metrics or final
test judgments are needed for this audit.

The completed run is verified in `results/student_token_audit.json`, with a readable table in
`results/student_token_audit.md`. All three templates cover3,528,804 rows;5,172 JSON checkpoint
identities/ranges/key alignments and1,724 baseline input-ID Parquet hashes/row counts were
checked against the final complete summary and current source snapshots. The report preserves
the original3-GiB blocks and authorized4-GiB blocks with their separate timing/resource scopes.
