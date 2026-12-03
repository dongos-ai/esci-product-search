"""Paths shared by every module.

Agent-scaffolded plumbing (see README, "Provenance"). Data lives outside the repo at a short
path, because Windows long paths are disabled on the laptop.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Root for downloaded and derived data. Override with the ESCI_DATA environment variable."""
    env = os.environ.get("ESCI_DATA")
    return Path(env).expanduser() if env else Path.home() / "esci-data"


def raw_dir() -> Path:
    """Untouched downloads plus manifest.json (URLs, sizes, sha256)."""
    return data_root() / "raw"


def prepared_dir() -> Path:
    """Derived US Task-1 tables. The test candidates here carry no labels."""
    return data_root() / "prepared"


def sealed_dir() -> Path:
    """Test labels only. Read them through esci_search.sealing, never directly."""
    return data_root() / "sealed"


def ledger_path() -> Path:
    """Append-only record of every test-label read; committed to git. ESCI_LEDGER overrides."""
    env = os.environ.get("ESCI_LEDGER")
    return Path(env).expanduser() if env else REPO_ROOT / "ledger" / "access_ledger.jsonl"


def prereg_path() -> Path:
    """Pre-registered comparisons (week 2). Must be committed before any family read."""
    return REPO_ROOT / "prereg" / "prereg.yaml"


def artifacts_dir() -> Path:
    """Rebuildable derived data: catalog tables, indexes, embeddings, feature tables."""
    return data_root() / "artifacts"


def runs_dir() -> Path:
    """Run files, one per (protocol, split, system). See docs/architecture.md."""
    return data_root() / "runs"


def models_dir() -> Path:
    """Checkpoints and ONNX exports."""
    return data_root() / "models"


def bundles_dir() -> Path:
    """Serving bundles: {catalog_snapshot}/{encoder_sha}/{build_id}."""
    return data_root() / "bundles"


def results_dir() -> Path:
    """Small committed outputs: tables, plots, the run manifest."""
    return REPO_ROOT / "results"


def gpu_lock_path() -> Path:
    """Machine-wide lock every CUDA job takes. GPU_LOCK overrides."""
    env = os.environ.get("GPU_LOCK")
    return Path(env).expanduser() if env else Path.home() / "runs" / ".gpu.lock"


def gpu_ledger_path() -> Path:
    """The GPU ledger shared with other Claude sessions on DONG (e.g. GRPO in WSL). GPU_LEDGER overrides.

    The file lock above only serializes Windows processes; WSL jobs can't see it, so every
    session also records its hold in this markdown ledger before touching the card.
    """
    env = os.environ.get("GPU_LEDGER")
    return Path(env).expanduser() if env else REPO_ROOT.parents[1] / "GPU_LEDGER.md"
