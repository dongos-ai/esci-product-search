"""Run the combined candidate's CPU suite with native resource limits and byte receipts."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
for variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "2"
os.environ.update({
    "CUDA_VISIBLE_DEVICES": "", "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
})
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src") + (
    os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""
)

from esci_search import loadtest  # noqa: E402


def source_hashes():
    paths = [
        path
        for directory in ("src", "scripts", "tests")
        for path in (ROOT / directory).rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    paths += [ROOT / name for name in ("pyproject.toml", "uv.lock", "ruff.toml")]
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def main():
    limits = loadtest.cap_memory(6)
    cpus = loadtest.pin([8, 9, 10, 11])
    before = source_hashes()
    started = time.perf_counter()
    import pytest

    directory = ROOT / "results/completion/isolated-cpu-verification" / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + str(os.getpid())
    )
    directory.mkdir(parents=True, exist_ok=False)
    output = directory / "pytest.log"
    pytest_arguments = ["-q", "-m", "not data and not gpu", *sys.argv[1:]]
    with output.open("w", encoding="utf-8") as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            code = int(pytest.main(pytest_arguments))
    after = source_hashes()
    receipt = {
        "format": "esci-isolated-cpu-verification-v1",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generated_utc": datetime.now(UTC).isoformat(),
        "root": str(ROOT), "exit_code": code,
        "pytest_arguments": pytest_arguments,
        "pythonpath": os.environ["PYTHONPATH"],
        "wall_seconds": time.perf_counter() - started,
        "resource_limits": limits, "cpu_affinity": cpus,
        "numeric_threads": 2, "cuda_visible_devices": "",
        "memory": loadtest.memory_usage(), "source_hashes": before,
        "source_bytes_unchanged": before == after,
        "log_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "scope": "Isolated source CPU checks with captured arguments, including synthetic model roundtrips; no empirical completion claim",
    }
    (directory / "receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"directory": str(directory), **{
        key: value for key, value in receipt.items() if key != "source_hashes"
    }}))
    print(output.read_text(encoding="utf-8")[-1800:])
    return code if before == after else 4


if __name__ == "__main__":
    raise SystemExit(main())
