# Final power aggregate: copy frozen values, run no statistics

This is a future, data-only publication handoff. **Do not publish `results/power.json` until
the committed joint registration, both actual public family reports, and their checked
registration summary exist.** This document was prepared without reading those actual
registration/family inputs, running the snippet, opening labels, or computing statistics.

The existing family renderer already displays primary comparisons' frozen development
SD/MDD and realized test SD/MDD. However, an absent `results/power.json` still prints
“Power and resolvable margins are pending” and fails the page's `all(inputs)` completion
prerequisite. The existing power table also displays minimum resolvable NI/TOST margins,
which the family table does not display. Populate that existing aggregate from the final
frozen rows instead of running generic `esci power`, whose historical A proxies/B-TBD rows
do not represent the final matched comparisons.

Publication resolves this presentation/file prerequisite only. All other completion receipts
remain required. Negative NI/TOST/superiority outcomes remain negative; this adapter makes
no decision, changes no margin, and supplies no evidence of a catalog or latency win.

## Inputs and checks before publication

- Root has verified the actual joint registration commit contains the exact registered
  bytes and that the final summary describes that commit and its 16 roles.
- Pin the exact raw SHA256 of `prereg/prereg.yaml` (the builder writes JSON, also valid
  YAML), `results/final_registration_summary.json`, and both
  `results/confirmatory/family1.json` / `family2.json`. Use reviewed literal hashes, not
  nulls or values computed and silently accepted as expected hashes during publication.
- Both public reports' `registration_sha256` must equal the raw registration SHA and the
  summary's `prereg_sha256`. Their `qrels_sha256` values must match each other and the
  independently checked SHA from the ledgered family-read provenance. Do not open or hash
  the qrels file for this adapter. These checks verify provenance, not new results.
- The fixed sets are F1.1–F1.8 (`m=8`), F2.1–F2.2 (`m=2`), and S1–S4 (`m=4`). No F2.3,
  descriptive extra, seed replicate, or sensitivity endpoint becomes another power row.
- Each public row must preserve its corresponding registered actual pair, endpoint, test,
  margin, direction, `development_difference`, and complete `development_power` object.
  Reject missing/duplicate rows or mismatches. Require the actual frozen MDD/minimum-margin
  map key `m8`, `m2`, or `m4`; do not substitute another family's key.
- Keep the registered development `n_dev`, `n_dev_excluded`, `n_dev_clusters`, and planned
  `n_test` exactly. Do not replace `n_test` with 8,956, a report's realized `n`, or a primary
  population count reconstructed later. Slice rows keep their own registered counts.
- The frozen builder uses `query_norm` clusters for paired SD and cluster-credited Protocol
  B values. Preserve its recorded B unit; plain-product sensitivity is separate.
- Refuse an existing `results/power.json`. If a historical planning file exists by then,
  preserve it under a reviewed dated artifact path before a separately authorized new
  publication. Do not silently replace it or rewrite its original evidence.

The source locations for the 14 rows are:

| Output family / m | Registration block | Matching public block |
| --- | --- | --- |
| `family1` / 8 | `families.family1.comparisons` | family1 `comparisons` |
| `family2` / 2 | `families.family2.comparisons` | family2 `comparisons` |
| `slices` / 4 | `families.family1.secondary_slices.comparisons` | family1 `secondary_slice_comparisons` |

For each row `r`, let `p = r.development_power`, `m` be its block size, and `key = 'm'+m`:

| Output field | Exact mapping |
| --- | --- |
| `family`, `m` | The fixed block above |
| `id`, `a`, `b`, `metric`, `test`, `margin`, `higher_is_better` | Copy registered fields |
| `status` | `Frozen registered actual development pair; projected test detectability; query_norm clusters` (append the recorded B unit for B pairs) |
| `sd_d` | `p.sd_d` |
| `mdd_holm` | `p.mdd[key]` |
| `smallest_margin_holm` | `p.ni_margin_min[key]` only for `test == 'noninferiority'`; `p.tost_margin_min[key]` only for `test == 'tost'`; otherwise explicit null |
| `n_dev`, `n_dev_excluded`, `n_dev_clusters`, `n_test` | Copy the corresponding `p` fields |
| `development_difference`, `development_power` | Copy unchanged, including every frozen power-map value |

Retain all three frozen power maps inside `development_power`, even when the flat
`smallest_margin_holm` is inapplicable. Its null means “not an NI/TOST row”, not zero.
The existing page consumes `families` and flat `comparisons`; the additional provenance
keys below are retained in its hashed aggregate snapshot. The page's “development proxy”
caption refers to projecting development SD to the planned test size. The status above
clarifies that the final model pairs are actual registered pairs rather than historical
substitute-model proxies. Realized SD/MDD stay in the original public family tables; they
are descriptive detectability, not post-hoc power or a new hypothesis test.

## Standard-library publication snippet — future use only

Replace every uppercase placeholder with a reviewed actual path/hash/commit. The placeholders
deliberately fail validation. This snippet copies existing numbers; it imports no project,
statistics, array, model, or evaluation module. It must be reviewed against the actual inputs
before execution. Do not run a family command, registration builder, `esci power`, or tests
as part of this publication.

```python
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

ROOT = Path("C:/ABSOLUTE/esci-search").resolve()
PINS = {
    "prereg/prereg.yaml": "ACTUAL_COMMITTED_REGISTRATION_SHA256",
    "results/final_registration_summary.json": "ACTUAL_FINAL_SUMMARY_SHA256",
    "results/confirmatory/family1.json": "ACTUAL_PUBLIC_FAMILY1_SHA256",
    "results/confirmatory/family2.json": "ACTUAL_PUBLIC_FAMILY2_SHA256",
}
EXPECTED_QRELS_SHA256 = "ACTUAL_CHECKED_LEDGERED_QRELS_SHA256"
EXPECTED_JOINT_COMMIT = "ACTUAL_CHECKED_JOINT_REGISTRATION_COMMIT"

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def invalid_constant(value):
    raise ValueError("Nonfinite JSON value: " + value)

require(all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
            for v in (*PINS.values(), EXPECTED_QRELS_SHA256)), "Exact SHA pins required")
require(re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", EXPECTED_JOINT_COMMIT),
        "Exact reviewed joint commit required")
captured, documents = {}, {}
for relative, expected in PINS.items():
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT), "Source escaped the repository")
    require(path.stat().st_size <= 8 * 1024**2, "Small metadata inputs only")
    raw = path.read_bytes()
    require(sha(raw) == expected, "Source SHA mismatch: " + relative)
    captured[relative] = raw
    documents[relative] = json.loads(raw, parse_constant=invalid_constant)

spec = documents["prereg/prereg.yaml"]
summary = documents["results/final_registration_summary.json"]
f1 = documents["results/confirmatory/family1.json"]
f2 = documents["results/confirmatory/family2.json"]
registration_sha = PINS["prereg/prereg.yaml"]
require(spec["phase"] == "frozen" and spec["gain_table"] == "linear_corrected",
        "Frozen corrected-linear registration required")
require(summary["format"] == "esci-registration-summary-v1"
        and summary["prereg_sha256"] == registration_sha
        and summary["joint_registration_git_commit"] == EXPECTED_JOINT_COMMIT
        and summary["roles"] == spec["roles"] and len(summary["roles"]) == 16,
        "Summary/committed registration mismatch")
for name, report in (("family1", f1), ("family2", f2)):
    require(report["family"] == name
            and report["registration_sha256"] == registration_sha
            and report["qrels_sha256"] == EXPECTED_QRELS_SHA256
            and report["gain_table"] == spec["gain_table"],
            "Public family/registration/qrels provenance mismatch")
require(spec["catalog_cluster_credit"] is True
        and f1["catalog_primary_unit"] == f2["catalog_primary_unit"]
        == "content cluster credited once", "Catalog primary unit mismatch")

blocks = (
    ("family1", "F1.", 8, spec["families"]["family1"], f1["comparisons"]),
    ("family2", "F2.", 2, spec["families"]["family2"], f2["comparisons"]),
    ("slices", "S", 4, spec["families"]["family1"]["secondary_slices"],
     f1["secondary_slice_comparisons"]),
)
rows, families = [], {}
copied_fields = ("id", "a", "b", "metric", "test", "margin", "higher_is_better",
                 "development_difference", "development_power")
for family, prefix, m, block, public in blocks:
    required_ids = {prefix + str(i) for i in range(1, m + 1)}
    registered = block["comparisons"]
    require(len(registered) == len(public) == m
            and {r["id"] for r in registered} == required_ids
            and {r["id"] for r in public} == required_ids, "Fixed comparison set mismatch")
    families[family] = {"m": m, "alpha": block["alpha"]}
    observed = {r["id"]: r for r in public}
    key = "m" + str(m)
    for r in registered:
        require(all(observed[r["id"]][k] == r[k] for k in copied_fields),
                "Public row changed its frozen pair/power: " + r["id"])
        p = r["development_power"]
        require(all(set(p[k]) == {key} for k in ("mdd", "ni_margin_min", "tost_margin_min")),
                "Wrong frozen family-size power key")
        smallest = (p["ni_margin_min"][key] if r["test"] == "noninferiority"
                    else p["tost_margin_min"][key] if r["test"] == "tost" else None)
        status = ("Frozen registered actual development pair; projected test detectability; "
                  "query_norm clusters")
        if r["a"].startswith("B/"):
            status += "; " + spec["development"]["b_unit"]
        rows.append({
            **{k: r[k] for k in copied_fields}, "family": family, "m": m,
            "status": status, "sd_d": p["sd_d"], "mdd_holm": p["mdd"][key],
            "smallest_margin_holm": smallest,
            **{k: p[k] for k in ("n_dev", "n_dev_excluded", "n_dev_clusters", "n_test")},
        })
require(len(rows) == 14, "Exactly 14 registered rows required")
result = {
    "kind": "frozen joint-registration development power",
    "sd_source": "frozen registered development actual pairs",
    "gain_table": spec["gain_table"], "query_cluster_unit": "query_norm",
    "catalog_unit": spec["development"]["b_unit"],
    "registration_sha256": registration_sha, "qrels_sha256": EXPECTED_QRELS_SHA256,
    "joint_registration_git_commit": EXPECTED_JOINT_COMMIT,
    "families": families, "comparisons": rows, "source_hashes": PINS,
    "scope": "Copied frozen development power only; no new statistics, labels, margins or decisions",
}
output = ROOT / "results/power.json"
require(not output.exists(), "Preserve any existing power artifact; refusing overwrite")
raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
output.parent.mkdir(parents=True, exist_ok=True)
part = output.with_name(output.name + "." + uuid.uuid4().hex + ".part")
try:
    part.write_bytes(raw)
    for relative, original in captured.items():
        require((ROOT / relative).read_bytes() == original, "Source changed before publication")
    os.link(part, output)  # Atomic create; concurrent/existing output refuses.
finally:
    part.unlink(missing_ok=True)
print({"output": str(output), "sha256": sha(raw), "rows": len(rows)})
```

After the actual authorized publication, retain the output SHA and the four exact input
hashes with the execution receipt. Rebuild the report through its existing aggregate-only
path and check that all 14 rows appear, F2 stays `m=2`, no F2.3 or B-TBD proxy is introduced,
and primary family tables still show their original realized SD/MDD. This is publication QA,
not permission to rerun statistics or reopen held-out data. No `power.json` was produced while
preparing this handoff; the snippet has only been checked for Python syntax.
