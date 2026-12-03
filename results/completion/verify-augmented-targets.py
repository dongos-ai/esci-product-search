"""Audit completed augmented targets through the frozen reader; never load a model."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "2"
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0, str(ROOT / "src"))

from esci_search import config, loadtest, student


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    pool = config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200"
    manifest = pool / "teacher-e1/targets.json"
    if not manifest.exists():
        print(json.dumps({"status": "pending", "reason": "final target manifest absent"}))
        return 3
    cap, affinity = loadtest.cap_memory(6), loadtest.pin([8, 9, 10, 11])
    source_paths = [
        Path(__file__), Path(student.__file__), Path(student.__file__).with_name("teacher.py"),
        pool / "pool.json", manifest,
    ]
    source_hashes = {str(path.resolve()): sha(path) for path in source_paths}
    started = time.perf_counter()
    pairs, pool_metadata = student.load_pool(
        pool, columns=["query_id", "product_id", "query_norm"]
    )
    values, metadata = student.augmented_targets(pool, pairs, epochs=1)
    import numpy as np

    if (
        pairs.height != 3_528_804
        or pairs["query_id"].n_unique() != 16_820
        or values.shape != (pairs.height,)
        or not np.isfinite(values).all()
        or float(values.min()) < -1e-7
        or float(values.max()) > 1 + 1e-7
        or sum(p["n_pairs"] for p in metadata["execution_profiles"].values()) != pairs.height
    ):
        raise ValueError("target audit lacks the entire fixed augmented training population")
    if any(sha(path) != checksum for path, checksum in source_hashes.items()):
        raise ValueError("target audit source or manifest changed during validation")
    report = {
        "format": "esci-augmented-target-validation-v1", "status": "complete",
        "generated_utc": datetime.now(UTC).isoformat(),
        "scope": "Frozen augmented-target reader validated full train-only pool, fold/checkpoint/source identities, finite targets and exact keys; no inference or test-label read",
        "pairs": pairs.height, "queries": pairs["query_id"].n_unique(),
        "minimum_expected_gain": float(values.min()), "maximum_expected_gain": float(values.max()),
        "pool_identity": pool_metadata["identity"], "pool_pairs_sha256": pool_metadata["pairs_sha256"],
        "target_identity": metadata["identity"], "target_parquet_sha256": metadata["target_sha256"],
        "cross_fit_proof": metadata["proof"], "teacher_fingerprints": metadata["teacher_fingerprints"],
        "execution_profiles": metadata["execution_profiles"], "source_hashes": source_hashes,
        "native_memory_limit": cap, "observed_affinity": affinity, "numeric_threads": 2,
        "wall_seconds": time.perf_counter() - started, "memory": loadtest.memory_usage(),
        "training_libraries_loaded": [n for n in ("torch", "transformers", "sentence_transformers") if n in sys.modules],
    }
    output = ROOT / "results/completion/augmented-target-validation.json"
    if output.exists():
        raise ValueError("audit receipt exists; preserve it and choose a separately named rerun")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("source_hashes", "execution_profiles")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
