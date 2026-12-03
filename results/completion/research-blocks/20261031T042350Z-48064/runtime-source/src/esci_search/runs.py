"""Run files: one system's scores for one split, the unit every metric is computed from.

Agent-written (2026-10-28). The format is fixed in docs/architecture.md. write_run() is the only
way to create one, so every run file in the project has passed the same checks.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from esci_search import config

PROTOCOLS = ("A", "B")
SPLITS = ("train", "dev", "test")
FOLD_SALT = "esci-fold-v1"


def run_path(protocol: str, split: str, system: str) -> Path:
    if protocol not in PROTOCOLS or split not in SPLITS:
        raise ValueError(f"unknown protocol/split {protocol!r}/{split!r}")
    return config.runs_dir() / protocol / split / f"{system}.parquet"


def fold_of(query_norm: str, folds: int = 2) -> int:
    """Cross-fitting fold of a normalized query; identical strings share a fold."""
    digest = hashlib.sha256(f"{FOLD_SALT}\x00{query_norm}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % folds


def candidates(split: str):
    """Judged (query_id, product_id, query, query_norm, source) for a split, without labels."""
    import polars as pl

    cols = ["query_id", "query", "query_norm", "product_id", "source"]
    if split == "test":
        return pl.read_parquet(config.prepared_dir() / "us_test_candidates.parquet", columns=cols)
    return (
        pl.read_parquet(config.prepared_dir() / "us_train_dev.parquet")
        .filter(pl.col("role") == split)
        .select(cols)
    )


def labels(split: str):
    """(query_id, product_id, esci_label) for train or dev. Test labels only via sealing."""
    import polars as pl

    if split == "test":
        raise PermissionError("test labels are sealed: use sealing.open_test_qrels")
    return (
        pl.read_parquet(config.prepared_dir() / "us_train_dev.parquet")
        .filter(pl.col("role") == split)
        .select("query_id", "product_id", "esci_label")
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=config.REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _validate(frame, protocol: str, split: str) -> None:
    import polars as pl

    need = ["query_id", "product_id", "score"] + (["rank"] if protocol == "B" else [])
    missing = [c for c in need if c not in frame.columns]
    if missing:
        raise ValueError(f"run is missing columns {missing}")
    if frame.select(pl.sum_horizontal(pl.col(need).null_count())).item():
        raise ValueError("run has nulls")
    if not frame["score"].is_finite().all():
        raise ValueError("run has NaN or infinite scores")
    if frame.select(pl.struct("query_id", "product_id").is_duplicated().any()).item():
        raise ValueError("run has duplicate (query_id, product_id) rows")
    if protocol == "A":
        judged = candidates(split).select("query_id", "product_id")
        extra = frame.join(judged, on=["query_id", "product_id"], how="anti").height
        absent = judged.join(frame, on=["query_id", "product_id"], how="anti").height
        if extra or absent:
            raise ValueError(
                f"Protocol A run must score exactly the judged {split} candidates: "
                f"{extra} unjudged rows, {absent} judged rows missing"
            )


def write_run(frame, *, protocol: str, split: str, system: str, meta: dict | None = None) -> Path:
    """Validate, sort and write a run file and its sidecar. Returns the parquet path."""
    import polars as pl

    _validate(frame, protocol, split)
    cols = {"query_id": pl.Int64, "product_id": pl.String, "score": pl.Float64}
    if protocol == "B":
        cols["rank"] = pl.Int32
    frame = frame.select([pl.col(c).cast(t) for c, t in cols.items()]).sort("query_id", "product_id")

    path = run_path(protocol, split, system)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    frame.write_parquet(tmp, compression="zstd")
    tmp.replace(path)

    sidecar = {
        "system": system,
        "protocol": protocol,
        "split": split,
        "n_rows": frame.height,
        "n_queries": frame["query_id"].n_unique(),
        "sha256": _sha256(path),
        "git_head": _git_head(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": "agent-written",
        **(meta or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return path


def read_run(protocol: str, split: str, system: str):
    import polars as pl

    return pl.read_parquet(run_path(protocol, split, system))


def run_exists(protocol: str, split: str, system: str) -> bool:
    return run_path(protocol, split, system).exists()


def as_dict(frame) -> dict[str, dict[str, float]]:
    """{query_id: {product_id: score}} with string query ids, the evaluator's input shape."""
    out: dict[str, dict[str, float]] = {}
    for qid, pid, score in frame.select("query_id", "product_id", "score").iter_rows():
        out.setdefault(str(qid), {})[pid] = score
    return out


def list_runs() -> list[dict]:
    """Every sidecar under runs_dir(), sorted by protocol, split and system."""
    root = config.runs_dir()
    if not root.exists():
        return []
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob("*/*/*.json")]
    return sorted(entries, key=lambda e: (e["protocol"], e["split"], e["system"]))


def write_manifest() -> Path:
    """Rebuild results/runs_manifest.json from the sidecars (single writer, at phase end)."""
    entries = list_runs()
    manifest = {
        f"{e['protocol']}/{e['split']}/{e['system']}": {
            k: e.get(k) for k in ("sha256", "n_rows", "n_queries", "git_head", "created_utc", "rung")
        }
        for e in entries
    }
    path = config.results_dir() / "runs_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path
