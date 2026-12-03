"""Pin ready grid inputs while keeping all future selection/export hashes explicitly unset."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("C:/Users/researcher/esci-data")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    references = {}
    for role, protocol, system in (
        ("teacher", "A", "L6-teacher"),
        ("l4", "A", "L4-readme-s2"),
        ("bm25_b", "B", "B-bm25"),
    ):
        run = DATA / "runs" / protocol / "dev" / (system + ".parquet")
        sidecar = run.with_suffix(".json")
        meta = json.loads(sidecar.read_bytes())
        checksum = sha(run)
        if (
            meta.get("system") != system or meta.get("protocol") != protocol
            or meta.get("split") != "dev" or meta.get("sha256") != checksum
        ):
            raise ValueError("fixed development reference differs: " + role)
        references[role] = {"system": system, "sha256": checksum, "sidecar_sha256": sha(sidecar)}
    parents = ROOT / "results/completion/v1-pre-ce-parents.json"
    prefixes = ROOT / "results/completion/v1-pre-ce-prefixes.json"
    request = {
        "format": "esci-grid-assembly-request-v1", "runtime_repo": str(ROOT),
        "data_root": str(DATA), "python": str(ROOT / ".venv/Scripts/python.exe"),
        "selection": {"path": str(ROOT / "results/student_checkpoint_selection.json"), "sha256": None},
        "parents": {"path": str(parents), "sha256": sha(parents)},
        "prefixes": {"path": str(prefixes), "sha256": sha(prefixes)},
        "exports": {
            str(length): {"path": str(DATA / "models/serving-student-v1" / f"l{length}"),
                          "manifest_sha256": None}
            for length in (32, 64, 128)
        },
        "references": references, "bundle_output": str(DATA / "bundles"),
        "gate_output": str(DATA / "artifacts/operating-grid/v1/paired-gates"),
    }
    report = {
        "format": "esci-grid-assembly-request-draft-v1", "status": "incomplete_not_executable",
        "generated_utc": datetime.now(UTC).isoformat(), "request": request,
        "pending_fields": ["request.selection.sha256", *[
            f"request.exports.{length}.manifest_sha256" for length in (32, 64, 128)
        ]],
        "prerequisites": [
            "Reviewed code integrated after the original reservation ends",
            "Actual canonical GPU parity and all six primary/control dev/test score pairs checked",
            "Actual immutable selected-checkpoint receipt produced by the fixed rule",
            "All three actual trained paired exports complete and their raw manifest hashes captured",
            "Publish a new fully filled request; this outer draft format is rejected by the assembly helper",
        ],
        "scope": "Metadata and fixed dev score byte hashes only; no Parquet decoding, model inference, model choice or test-label read",
        "preparation_source_sha256": sha(Path(__file__)),
    }
    output = ROOT / "results/completion/grid-assembly-request-draft.json"
    if output.exists():
        raise ValueError("draft already exists; retain it before preparing a separately named revision")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(output), "pending_fields": report["pending_fields"]}))


if __name__ == "__main__":
    main()
