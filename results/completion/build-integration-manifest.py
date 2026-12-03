"""Describe exact reviewed candidate files; never install them into a running checkout."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = Path("C:/Users/researcher/.codex/worktrees/esci-release-check")
RECEIPT = "results/completion/isolated-cpu-verification/20261031T092414Z-420/receipt.json"
RECEIPT_SHA = "2e941975b0f821569b7e77ef1ace063601b40d43fa88a6f6bcd9fc7606bab7d5"
QUEUED = "results/completion/research-blocks/20261031T042350Z-48064/queued-sources.json"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    if sha(ROOT / RECEIPT) != RECEIPT_SHA:
        raise ValueError("verified test receipt changed")
    receipt = json.loads((ROOT / RECEIPT).read_bytes())
    if receipt["exit_code"] != 0 or not receipt["source_bytes_unchanged"]:
        raise ValueError("passing byte-stable CPU suite is required")
    records = {}

    def add(relative, category, expected=None):
        source = (CANDIDATE / relative).resolve()
        if not source.is_relative_to(CANDIDATE.resolve()) or not source.is_file():
            raise ValueError("candidate file escaped the reviewed checkout")
        checksum = sha(source)
        if expected is not None and checksum != expected:
            raise ValueError("candidate differs from its reviewed/tested bytes: " + relative)
        records[relative] = {"sha256": checksum, "category": category}

    for relative, checksum in receipt["source_hashes"].items():
        add(relative, "tested_code_or_configuration", checksum)
    for relative in (
        "docs/study/final-results-adapters.md", "docs/study/operating-grid.md",
        "docs/study/power-families.md", "docs/study/query-onnx.md",
        "docs/study/retriever-cpu-controller.md", "docs/study/student-checkpoint-selection.md",
        "docs/superpowers/plans/2026-10-31-operating-grid.md",
    ):
        add(relative, "reviewed_new_guide")
    for relative in (".dockerignore", "Dockerfile"):
        add(relative, "reviewed_deployment_recipe")
    for path in sorted((CANDIDATE / "deploy").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
            add(path.relative_to(CANDIDATE).as_posix(), "reviewed_deployment_source_or_evidence")
    add(
        "results/operating_point_comparison_clarification.json", "prospective_clarification",
        "ffaca64e879269a70ffc27ca8eb07427f7573da39eeac146e8b8c1877dcfdeb4",
    )
    queued = json.loads((ROOT / QUEUED).read_bytes())
    if any(sha(ROOT / relative) != checksum for relative, checksum in queued.items()):
        raise ValueError("the original queued source closure changed")
    report = {
        "format": "esci-reviewed-integration-files-v1",
        "status": "prepared_only_not_applied", "generated_utc": datetime.now(UTC).isoformat(),
        "candidate_root": str(CANDIDATE), "original_root": str(ROOT),
        "test_receipt": RECEIPT, "test_receipt_sha256": RECEIPT_SHA,
        "file_count": len(records), "files": dict(sorted(records.items())),
        "original_queue_snapshot": {"path": QUEUED, "sha256": sha(ROOT / QUEUED),
                                    "source_count": len(queued), "current_bytes_match": True},
        "apply_preconditions": [
            "Original controller and all its children exited and reservation released normally",
            "Recheck the complete original queued source closure and every candidate checksum",
            "Preserve original README, existing docs, ledger, reports and evolving result artifacts",
            "Copy only listed reviewed files, verify exact bytes and pinned trainer/text/LTR identities",
            "Verify the integrated checkout before capturing the next source closure",
        ],
        "scope": "Source integration inventory only; no model, GPU, held-label read or original source edit",
        "manifest_builder_sha256": sha(Path(__file__)),
    }
    report["supersedes"] = "results/completion/reviewed-integration-manifest.json"
    output = ROOT / "results/completion/reviewed-integration-manifest-v2.json"
    if output.exists():
        raise ValueError("integration inventory already exists; preserve it before a revised plan")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "files": len(records), "original_frozen_sources": len(queued), "output": str(output)}))


if __name__ == "__main__":
    main()
