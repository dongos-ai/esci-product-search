"""Publish the 14 frozen development power rows after both ledgered family reads.

Usage from the original checkout:
    python -B -I -S results/completion/publish_final_power.py \
        --registration-sha256 SHA --summary-sha256 SHA \
        --family1-sha256 SHA --family2-sha256 SHA \
        --joint-commit COMMIT --qrels-sha256 SHA

Supply the independently reviewed raw hashes and ledgered qrels identity.
The inputs, ledger and output paths are fixed relative to this checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRATION = "prereg/prereg.yaml"
SUMMARY = "results/final_registration_summary.json"
FAMILY1 = "results/confirmatory/family1.json"
FAMILY2 = "results/confirmatory/family2.json"
LEDGER = "ledger/access_ledger.jsonl"
OUTPUT = "results/power.json"
METADATA_LIMIT = 8 * 1024**2
ROW_FIELDS = (
    "id", "a", "b", "metric", "test", "margin", "higher_is_better",
    "development_difference", "development_power",
)
COUNTS = ("n_dev", "n_dev_excluded", "n_dev_clusters", "n_test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_small(root, relative):
    path = (root / relative).resolve(strict=True)
    require(path.is_relative_to(root), f"Metadata path escaped the repository: {relative}")
    with path.open("rb") as stream:
        raw = stream.read(METADATA_LIMIT + 1)
    require(len(raw) <= METADATA_LIMIT, f"Metadata exceeds 8 MiB: {relative}")
    return raw


def parse_json(raw):
    def unique(pairs):
        document = {}
        for key, value in pairs:
            require(key not in document, f"Duplicate JSON key: {key}")
            document[key] = value
        return document

    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def verify_commit(root, commit, registration):
    command = ["git", "--no-replace-objects", "cat-file"]
    object_type = subprocess.check_output([*command, "-t", commit], cwd=root, timeout=10)
    require(object_type.strip() == b"commit", "Joint registration identity must be a commit")
    committed = subprocess.check_output(
        [*command, "blob", f"{commit}:{REGISTRATION}"], cwd=root, timeout=10
    )
    require(committed == registration, "Joint commit contains different registration bytes")


def verify_read(ledger, report, name, registration_sha, qrels_sha):
    entries = [row for row in ledger if row.get("purpose") == name]
    require(len(entries) == 1, f"Expected one ledgered read for {name}")
    entry = entries[0]
    require(
        entry["kind"] == "family_read"
        and entry["git_dirty"] is False
        and entry["prereg_sha256"] == report["registration_sha256"] == registration_sha
        and entry["qrels_sha256"] == report["qrels_sha256"] == qrels_sha
        and re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", entry["git_head"])
        and entry["git_head"] == report["git_head_at_read"]
        and report["family"] == name
        and report["gain_table"] == "linear_corrected",
        f"Public report and ledger disagree for {name}",
    )


def frozen_rows(spec, f1, f2):
    require(f2["secondary_slice_comparisons"] == [], "Family2 contains unexpected secondary rows")
    blocks = (
        ("family1", "F1.", 8, spec["families"]["family1"], f1["comparisons"]),
        ("family2", "F2.", 2, spec["families"]["family2"], f2["comparisons"]),
        (
            "slices", "S", 4,
            spec["families"]["family1"]["secondary_slices"], f1["secondary_slice_comparisons"],
        ),
    )
    rows, families = [], {}
    for family, prefix, size, block, public in blocks:
        expected_ids = {f"{prefix}{i}" for i in range(1, size + 1)}
        registered = block["comparisons"]
        observations = {row["id"]: row for row in public}
        require(
            len(registered) == len(public) == size
            and {row["id"] for row in registered} == set(observations) == expected_ids,
            f"Fixed comparison membership differs for {family}",
        )
        families[family] = {"m": size, "alpha": block["alpha"]}
        key = f"m{size}"
        for row in registered:
            observed = observations[row["id"]]
            # compare_frames merges the Decision fields. stats.tost emits "equivalence".
            expected = {field: row[field] for field in ROW_FIELDS}
            public_fields = {field: observed[field] for field in ROW_FIELDS}
            if row["id"] == "F1.7" and row["test"] == "tost" and observed["test"] == "equivalence":
                public_fields["test"] = "tost"
            require(public_fields == expected, f"Public row changed frozen values: {row['id']}")
            power = row["development_power"]
            require(
                all(set(power[name]) == {key} for name in ("mdd", "ni_margin_min", "tost_margin_min")),
                f"Wrong frozen family-size power key: {row['id']}",
            )
            margin_map = {"noninferiority": "ni_margin_min", "tost": "tost_margin_min"}
            margin = power[margin_map[row["test"]]][key] if row["test"] in margin_map else None
            status = "Frozen registered development pair. Projected test detectability using query_norm clusters."
            if row["a"].startswith("B/"):
                status += " " + spec["development"]["b_unit"]
            rows.append({
                **expected, "family": family, "m": size, "status": status,
                "sd_d": power["sd_d"], "mdd_holm": power["mdd"][key],
                "smallest_margin_holm": margin, **{field: power[field] for field in COUNTS},
            })
    return families, rows


def publish(root, pins, commit, qrels_sha):
    require(
        set(pins) == {REGISTRATION, SUMMARY, FAMILY1, FAMILY2}
        and all(re.fullmatch("[0-9a-f]{64}", value) for value in (*pins.values(), qrels_sha)),
        "Four exact input SHA256 pins and a reviewed ledgered qrels SHA256 are required",
    )
    require(re.fullmatch("[0-9a-f]{40}|[0-9a-f]{64}", commit), "Exact joint commit required")
    output = root / OUTPUT
    require(output.parent.resolve(strict=True).is_relative_to(root), "Output escaped the repository")
    require(not output.exists() and not output.is_symlink(), "Preserve the existing power artifact")
    captured = {}
    for relative, expected in pins.items():
        raw = read_small(root, relative)
        require(sha(raw) == expected, f"Source SHA256 differs: {relative}")
        captured[relative] = raw
    spec, summary, f1, f2 = (parse_json(captured[name]) for name in (REGISTRATION, SUMMARY, FAMILY1, FAMILY2))
    verify_commit(root, commit, captured[REGISTRATION])
    require(
        spec["schema_version"] == 1 and spec["phase"] == "frozen"
        and spec["gain_table"] == "linear_corrected"
        and spec["catalog_cluster_credit"] is True
        and f1["catalog_primary_unit"] == f2["catalog_primary_unit"] == "content cluster credited once",
        "Frozen corrected-linear registration with catalog cluster credit required",
    )
    require(
        summary["format"] == "esci-registration-summary-v1"
        and summary["prereg_sha256"] == pins[REGISTRATION]
        and summary["joint_registration_git_commit"] == commit
        and summary["roles"] == spec["roles"] and len(summary["roles"]) == 16
        and all(summary[key] == spec["selection"][key] for key in ("selected_seeds", "dev_trial_counts")),
        "Summary and committed registration disagree",
    )
    captured[LEDGER] = read_small(root, LEDGER)
    ledger = [parse_json(line) for line in captured[LEDGER].splitlines() if line.strip()]
    verify_read(ledger, f1, "family1", pins[REGISTRATION], qrels_sha)
    verify_read(ledger, f2, "family2", pins[REGISTRATION], qrels_sha)
    families, rows = frozen_rows(spec, f1, f2)
    result = {
        "kind": "frozen joint-registration development power",
        "sd_source": "frozen registered development actual pairs",
        "gain_table": spec["gain_table"], "query_cluster_unit": "query_norm",
        "catalog_unit": spec["development"]["b_unit"], "registration_sha256": pins[REGISTRATION],
        "qrels_sha256": qrels_sha, "joint_registration_git_commit": commit,
        "families": families, "comparisons": rows, "source_hashes": pins,
        "ledger": {"path": LEDGER, "sha256": sha(captured[LEDGER])},
        "scope": "Copied frozen development power with the registered margins and query populations.",
    }
    raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    part = output.with_name(f"{output.name}.{uuid.uuid4().hex}.part")
    stream = part.open("xb")
    try:
        with stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        for relative, original in captured.items():
            require(
                read_small(root, relative) == original,
                f"Source changed before publication: {relative}",
            )
        os.link(part, output)
    finally:
        part.unlink()
    return {"output": str(output), "sha256": sha(raw), "rows": len(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration-sha256", required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--family1-sha256", required=True)
    parser.add_argument("--family2-sha256", required=True)
    parser.add_argument("--joint-commit", required=True)
    parser.add_argument("--qrels-sha256", required=True)
    args = parser.parse_args()
    pins = {
        REGISTRATION: args.registration_sha256, SUMMARY: args.summary_sha256,
        FAMILY1: args.family1_sha256, FAMILY2: args.family2_sha256,
    }
    print(json.dumps(publish(ROOT, pins, args.joint_commit, args.qrels_sha256)))


if __name__ == "__main__":
    main()
