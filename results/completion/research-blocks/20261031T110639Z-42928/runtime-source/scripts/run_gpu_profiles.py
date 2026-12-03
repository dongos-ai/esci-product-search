"""One queued reservation for actual retriever/student/pseudo-target throughput.

These are diagnostic blocks, not completion claims for the research fit matrix.
The label student resumes its full fixed recipe; the retriever uses a nondeployable profile.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_HELPER_BEFORE_IMPORT = Path(__file__).with_name("run_teacher_block.py").read_bytes()

from run_teacher_block import reservation

from esci_search import config, gpu


def source_paths():
    return [
        Path(__file__),
        Path(__file__).with_name("run_teacher_block.py"),
        *sorted((config.REPO_ROOT / "src").rglob("*.py")),
    ]


def check_sources(sources):
    current = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths()}
    if current != sources:
        raise RuntimeError("profile source closure changed; stop before another worker")


def tasks():
    common = [sys.executable, "-m", "esci_search.cli"]
    pool = str(config.artifacts_dir() / "student/pools/B-hybrid-rrf-k200")
    return [
        (
            "retriever-profile",
            common
            + [
                "retriever",
                "train",
                "--arm",
                "mined",
                "--seed",
                "1",
                "--device",
                "cuda",
                "--profile-steps",
                "10",
                "--batch-size",
                "64",
                "--mini-batch-size",
                "16",
                "--epochs",
                "1",
                "--learning-rate",
                "2e-5",
            ],
        ),
        (
            "student-label-full-recipe",
            common
            + [
                "student",
                "train",
                "--variant",
                "label",
                "--seed",
                "1",
                "--objective",
                "margin-mse",
                "--pool",
                pool,
                "--experiment",
                "original-hybrid-aug",
                "--epochs",
                "1",
                "--batch-size",
                "32",
                "--lr",
                "2e-5",
                "--device",
                "cuda",
                "--threads",
                "2",
            ],
        ),
        (
            "cross-fitted-pool-targets",
            common
            + [
                "student",
                "pool-score",
                "--pool",
                pool,
                "--device",
                "cuda",
                "--threads",
                "2",
                "--shard-size",
                "8192",
            ],
        ),
    ]


def main(wait_minutes=90):
    directory = (
        config.results_dir()
        / "completion/profiles"
        / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{os.getpid()}")
    )
    directory.mkdir(parents=True)
    captured = {str(p): p.read_bytes() for p in source_paths()}
    helper = str(Path(__file__).with_name("run_teacher_block.py"))
    if captured[helper] != _HELPER_BEFORE_IMPORT:
        raise RuntimeError("reservation helper changed during import")
    sources = {name: hashlib.sha256(raw).hexdigest() for name, raw in captured.items()}
    expected = {
        "retriever_finetune.py": "e1e1570182a0bcabdaddc599a4810bcaaccb1f279ef76fae4a7d66ea02a0ddee",
        "student.py": "7fd04221d2b6128b4811703f87e78c586c1da8d3c64fd6cd2abdc4d29b54350c",
    }
    for name, checksum in expected.items():
        if sources[str(config.REPO_ROOT / "src/esci_search" / name)] != checksum:
            raise RuntimeError(f"profile trainer differs from its approved source: {name}")
    for name, raw in captured.items():
        target = directory / "runtime-source" / Path(name).relative_to(config.REPO_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (directory / "queued-sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    deadline, previous = time.monotonic() + wait_minutes * 60, None
    while time.monotonic() < deadline:
        holder = gpu.ledger_holder()
        if holder != previous:
            print(f"[profiles queue] {holder}", flush=True)
            previous = holder
        if holder is not None and holder.lower() == "nobody":
            break
        time.sleep(5)
    else:
        print("No free reservation; no profile attempted", flush=True)
        return 4
    check_sources(sources)
    records = []
    with reservation(
        minutes=10, job="L7 and retriever throughput profiles; cross-fitted target checkpoint"
    ) as block_end:
        for name, argv in tasks():
            check_sources(sources)
            remaining = (block_end - time.monotonic()) / 60
            if remaining <= 0:
                return 1
            argv += ["--max-minutes", str(min(3, remaining))]
            started = time.perf_counter()
            log = directory / f"{name}.log"
            with log.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    argv, cwd=config.REPO_ROOT, stdout=output, stderr=subprocess.STDOUT, check=False
                )
            print(log.read_text(encoding="utf-8", errors="replace"), flush=True)
            records.append(
                {
                    "name": name,
                    "argv": argv,
                    "returncode": result.returncode,
                    "wall_seconds": time.perf_counter() - started,
                    "log": str(log),
                    "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                }
            )
            report = {
                "scope": "throughput probes; worker summaries alone determine full-fit completion",
                "source_hashes": sources,
                "measurements": records,
            }
            (directory / "profiles.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            if result.returncode:
                return result.returncode
            check_sources(sources)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=float, default=90)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(tasks(), indent=2))
    else:
        sys.exit(main(args.wait_minutes))
