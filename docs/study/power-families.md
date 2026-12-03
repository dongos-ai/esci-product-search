# Current and historical power families

AI-agent correction, 2026-10-31. No empirical power command, held-out family read or model
job was run for this change.

The current joint preregistration fixes Family 1 at eight comparisons, Family 2 at exactly
two comparisons (F2.1 learned dense versus base dense; F2.2 final pipeline versus BM25), and
the secondary slice family at four comparisons. TREC is omitted from both fixed families.
`scripts/prepare_preregistration.py` already implements that procedure and is unchanged.

The older generic power command retained a three-comparison Family 2 with optional TREC
F2.3. Its m=3 calculations describe that historical planning family. Current generic defaults,
emitted comparisons, console/Markdown tables and generated power blocks now use m=2. The
Family 2 two-sided planning multiplier is approximately3.0830; explicit m=3 calls remain
supported at approximately3.2356. The statistical formulas in `stats.py` are unchanged.

Historical JSON/Markdown artifacts keep their original numbers, dates and family sizes.
Rendering an old m=3 JSON report uses its recorded m=3 values and marks it as a historical
planning snapshot. The final page shows each comparison's recorded family size, the source
generation date for historical reports, and the current fixed two-comparison scope. It does
not rewrite old m=3 numbers as m=2 results or present optional F2.3 as a current comparison.

If an earlier power artifact is present when a new dev power report is generated, retain its
exact JSON/Markdown bytes and source revision under a dated archive path before replacing
the current `results/power.json`/`.md`. No such files existed in the original checkout at this
inspection, and no historical result file was created, changed or deleted by this task.

`reporting.py` contributes to both reporting cache hashes and
`confirmatory.analysis_identity()`. Integrate this correction before preparing/committing the
new joint registration. Historical registrations require their archived source bytes for
reproduction; a new source identity must not be substituted into an old registration.
The original running checkout stays frozen until root integrates the reviewed candidate.

Verification uses synthetic dev frames and the actual pure preregistration family builder.
The regressions cover current default multipliers, exact F2.1/F2.2 rows, m=2 Markdown/console/
generated blocks, historical m=3 rendering, and historical/current aggregate-page labels.
Real-data-marked tests are excluded. The committed-registration check now expects the actual
joint JSON schema and fixed two-row Family 2; it remains skipped until that file is present.

Root independently reviewed the implementation and found no blocker. This is a code/report
consistency correction; it supplies no new empirical power estimate or held-out conclusion.
