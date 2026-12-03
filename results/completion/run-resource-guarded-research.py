"""Launch the reviewed controller on CPUs0-13, leaving14/15 for serving measurements."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CONTROLLER_SHA256 = "71a2c6e02d110e9374a19a5a70f0aa28939e77d2fc464cd73df97fc582e062b3"
os.chdir(ROOT)
for variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "src"))
os.environ["PYTHONPATH"] = str(ROOT / "src")


def main():
    controller = ROOT / "scripts/run_research_block.py"
    if "--help" in sys.argv[1:]:
        runpy.run_path(str(controller), run_name="__main__")
        return
    if hashlib.sha256(controller.read_bytes()).hexdigest() != EXPECTED_CONTROLLER_SHA256:
        raise ValueError("reviewed optional-scoring controller is not integrated; no launch attempted")
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise ValueError("CUDA is explicitly hidden in this process; no research launch attempted")
    from esci_search import loadtest

    cap, cpus = loadtest.cap_memory(12), loadtest.pin(list(range(14)))
    if "--directory" in sys.argv:
        position = sys.argv.index("--directory")
        directory = Path(sys.argv[position + 1]).resolve()
    else:
        directory = ROOT / "results/completion/research-blocks" / (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + str(os.getpid())
        )
        sys.argv.extend(["--directory", str(directory)])
    if directory.exists():
        raise ValueError("use a new research output directory; previous attempts are immutable")
    directory.mkdir(parents=True)
    raw = Path(__file__).read_bytes()
    (directory / "resource-launcher.py").write_bytes(raw)
    report = {
        "format": "esci-research-launch-resources-v1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "launcher_sha256": hashlib.sha256(raw).hexdigest(),
        "controller_sha256": hashlib.sha256(controller.read_bytes()).hexdigest(),
        "native_process_memory_limit": cap, "cpu_affinity": cpus,
        "numeric_threads": 2, "argv": sys.argv[1:],
        "scope": "Native process commit limit inherited by controller children; CPUs14/15 excluded. Reservation/checkpoint/source guards remain the reviewed controller's responsibility.",
    }
    (directory / "launch-resources.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"resources": report, "directory": str(directory)}), flush=True)
    sys.argv[0] = str(controller)
    runpy.run_path(str(controller), run_name="__main__")


if __name__ == "__main__":
    main()
