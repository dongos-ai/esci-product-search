"""Wait for a free shared ledger, then complete teacher scores in one bounded reservation.

No CUDA job is attempted during a foreign hold. A worker refusal ends the block immediately.
The block uses the existing ledger contract and workers keep the machine-wide CUDA file lock.
"""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import time

from filelock import FileLock, Timeout

from esci_search import config, gpu


@contextlib.contextmanager
def reservation(*, minutes, job="teacher scoring block"):
    claim = (
        f"esci-search (Codex): {job}; start {gpu._now()}; cooperative budget {minutes:g} minutes"
    )
    with FileLock(str(config.gpu_lock_path()), timeout=0):
        holder = gpu.ledger_holder()
        if holder is None or holder.lower() != "nobody":
            raise RuntimeError("reservation changed before claim; no GPU job attempted")
        used = gpu.memory_used_mib()
        if used is None or used >= 6000:
            raise RuntimeError("GPU memory preflight is not clear; no GPU job attempted")
        gpu._set_holder(claim)
    started, start_label = time.monotonic(), gpu._now()
    try:
        yield started + minutes * 60
    finally:
        # Another ESCI worker may hold the machine file lock under this enclosing
        # reservation. Never advertise a free GPU until that worker has exited.
        with FileLock(str(config.gpu_lock_path()), timeout=1800):
            if gpu.ledger_holder() == claim:
                gpu._set_holder("nobody")
            gpu._log(
                start_label,
                gpu._now(),
                f"{job} reservation (cooperative-budget wall time)",
                (time.monotonic() - started) / 3600,
            )


def score_block(*, minutes):
    with reservation(minutes=minutes) as deadline:
        for variant, splits in (("full", "dev,test"), ("f0", "train,dev"), ("f1", "train,dev")):
            while time.monotonic() < deadline:
                block_minutes = min(16, (deadline - time.monotonic()) / 60)
                command = [
                    sys.executable,
                    "-m",
                    "esci_search.cli",
                    "teacher",
                    "score",
                    "--variant",
                    variant,
                    "--splits",
                    splits,
                    "--max-minutes",
                    str(block_minutes),
                ]
                log_path = (
                    config.results_dir() / "completion" / f"teacher-{variant}-score-block.log"
                )
                log_path.parent.mkdir(parents=True, exist_ok=True)
                last_status = None
                with log_path.open("a", encoding="utf-8") as output:
                    output.write(f"\nBLOCK {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
                    process = subprocess.Popen(
                        command,
                        cwd=config.REPO_ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    try:
                        for line in process.stdout:
                            output.write(line)
                            output.flush()
                            print(line, end="", flush=True)
                            if line.startswith(("DONE ", "PARTIAL ")):
                                last_status = line.split()[0]
                        code = process.wait()
                    finally:
                        if process.poll() is None:
                            # Keep the reservation until the active bounded worker exits.
                            process.wait()
                if code:
                    return code
                if last_status == "DONE":
                    break
                if last_status != "PARTIAL":
                    raise RuntimeError(
                        "teacher worker exited without a recognized completion state"
                    )
            else:
                return 1
        return 0


def main(wait_minutes=90, block_minutes=60):
    if wait_minutes <= 0 or not 0 < block_minutes <= 120:
        raise ValueError("positive wait and a block of at most120 minutes required")
    deadline, previous = time.monotonic() + wait_minutes * 60, None
    while time.monotonic() < deadline:
        holder = gpu.ledger_holder()
        if holder != previous:
            print(
                f"[queue] {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {holder}", flush=True
            )
            previous = holder
        if holder is not None and holder.lower() == "nobody":
            try:
                return score_block(minutes=block_minutes)
            except (RuntimeError, Timeout) as error:
                print(f"[queue] stopped: {error}", flush=True)
                return 3
        time.sleep(5)
    print("[queue] wait window elapsed; no GPU job attempted", flush=True)
    return 4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=float, default=90)
    parser.add_argument("--block-minutes", type=float, default=60)
    args = parser.parse_args()
    sys.exit(main(args.wait_minutes, args.block_minutes))
