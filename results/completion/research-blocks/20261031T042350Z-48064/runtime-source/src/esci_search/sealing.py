"""Sealed access to the ESCI test labels.

Every read of sealed/us_test_qrels.parquet goes through open_test_qrels(), which appends a line
to the access ledger before returning anything. Agent-scaffolded plumbing; the rules it enforces
come from the plan, and you defend them (see README, "Test sealing").
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

from esci_search import config

# Reads that select nothing: reproducing published anchors, and describing the dataset.
DECLARED_EXCEPTIONS = frozenset(
    {
        "anchor:closed-form-random",
        "anchor:all-MiniLM-L12-v2-zero-shot",
        "anchor:readme-recipe-L4",
        "stats:test-label-mix",
    }
)
FAMILIES = frozenset({"family1", "family2"})


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ledger_entries() -> list[dict]:
    path = config.ledger_path()
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _check_family_read_allowed(purpose: str) -> None:
    prereg = config.prereg_path()
    if not prereg.exists():
        raise PermissionError(f"{prereg} does not exist: commit the pre-registration first")
    if _git("rev-parse", "HEAD") is None:
        raise PermissionError("not a git repository: a family read must point at a commit")
    if _git("status", "--porcelain"):
        raise PermissionError("working tree is dirty: commit everything before a family read")
    relative = prereg.relative_to(config.REPO_ROOT).as_posix()
    if not _git("ls-files", "--error-unmatch", relative):
        raise PermissionError(f"{relative} is not committed")
    if any(entry["purpose"] == purpose for entry in ledger_entries()):
        raise PermissionError(f"{purpose} was already read: one read per family (see the ledger)")


def open_test_qrels(
    purpose: str,
    run_files: tuple[Path, ...] = (),
    note: str = "",
    expected_run_hashes: dict[str, str] | None = None,
    expected_prereg_sha256: str | None = None,
    expected_auxiliary_hashes: dict[str, str] | None = None,
):
    """Serialize all authorized reads at the shared ledger/snapshot boundary."""
    if purpose not in DECLARED_EXCEPTIONS | FAMILIES:
        raise PermissionError(
            f"{purpose!r} is neither a declared exception nor a pre-registered family. "
            "Develop on dev; the test set is read only for family1 and family2."
        )
    from filelock import FileLock

    ledger = config.ledger_path()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ledger) + ".lock", timeout=30):
        return _open_test_qrels_locked(
            purpose,
            run_files,
            note,
            expected_run_hashes,
            expected_prereg_sha256,
            expected_auxiliary_hashes,
        )


def _open_test_qrels_locked(
    purpose,
    run_files,
    note,
    expected_run_hashes,
    expected_prereg_sha256,
    expected_auxiliary_hashes,
):
    """Log the read, then return the US test labels as a polars DataFrame.

    purpose: one of DECLARED_EXCEPTIONS, or "family1" / "family2" for the pre-registered reads.
    run_files: the frozen run files being scored; their sha256 goes into the ledger.
    """
    if purpose in DECLARED_EXCEPTIONS:
        kind = "declared_exception"
    elif purpose in FAMILIES:
        kind = "family_read"
        _check_family_read_allowed(purpose)
    else:
        raise PermissionError(
            f"{purpose!r} is neither a declared exception nor a pre-registered family. "
            "Develop on dev; the test set is read only for family1 and family2."
        )

    head = _git("rev-parse", "HEAD")
    prereg = config.prereg_path()
    observed_hashes = {str(p): _sha256(Path(p)) for p in run_files}
    if expected_run_hashes is not None and observed_hashes != expected_run_hashes:
        raise ValueError("run files changed between frozen snapshot validation and ledger access")
    prereg_sha = _sha256(prereg) if prereg.exists() else None
    if expected_prereg_sha256 is not None and prereg_sha != expected_prereg_sha256:
        raise ValueError(
            "registration changed between parsed snapshot validation and ledger access"
        )
    auxiliary = {path: _sha256(Path(path)) for path in (expected_auxiliary_hashes or {})}
    if expected_auxiliary_hashes is not None and auxiliary != expected_auxiliary_hashes:
        raise ValueError(
            "auxiliary inputs changed between prospective validation and ledger access"
        )
    # Hash and parse the same immutable byte buffer. No label values leave this boundary
    # before the ledger append, and both final families must use the same label snapshot.
    qrels_bytes = (config.sealed_dir() / "us_test_qrels.parquet").read_bytes()
    qrels_sha = hashlib.sha256(qrels_bytes).hexdigest()
    if kind == "family_read" and any(
        row.get("qrels_sha256") != qrels_sha
        for row in ledger_entries()
        if row["purpose"] in FAMILIES
    ):
        raise ValueError("test labels changed between confirmatory family reads")
    entry = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": purpose,
        "kind": kind,
        "git_head": head,
        "git_dirty": bool(_git("status", "--porcelain")) if head else None,
        "prereg_sha256": prereg_sha,
        "run_files": observed_hashes,
        "auxiliary_input_files": auxiliary,
        "qrels_sha256": qrels_sha,
        "note": note,
    }
    ledger = config.ledger_path()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    import polars as pl

    return pl.read_parquet(io.BytesIO(qrels_bytes))
