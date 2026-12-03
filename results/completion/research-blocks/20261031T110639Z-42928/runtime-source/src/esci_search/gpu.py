"""The machine-wide GPU lock. Agent-written (2026-10-28).

One CUDA process at a time on the 16 GB card, across every session on DONG. Two mechanisms:
- a file lock, which serializes this project's own processes and agents;
- the shared markdown ledger (config.gpu_ledger_path()), which the GRPO session in WSL also
  follows. WSL processes can't see a Windows file lock, so the ledger is the cross-session
  contract: read "Held by", claim it if it says "nobody", clear it when done, and log the job.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager

from esci_search import config

LEDGER_TAG = "esci-search"
_HELD = re.compile(r"(## Held by)[ \t]*\n+(.*?)\n+(## )", re.DOTALL)


def memory_used_mib() -> int | None:
    """GPU memory in use right now according to nvidia-smi, or None if it can't be read."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return int(out.stdout.strip().splitlines()[0])


def ledger_holder() -> str | None:
    """The text under "## Held by" in the shared ledger, or None when there is no ledger."""
    path = config.gpu_ledger_path()
    if not path.exists():
        return None
    match = _HELD.search(path.read_text(encoding="utf-8"))
    return match.group(2).strip() if match else None


def _set_holder(text: str) -> None:
    path = config.gpu_ledger_path()
    content = path.read_text(encoding="utf-8")
    updated, n = _HELD.subn(lambda m: f"{m.group(1)}\n\n{text}\n\n{m.group(3)}", content, count=1)
    if n != 1:
        raise RuntimeError(f"can't find the 'Held by' section in {path}")
    path.write_text(updated, encoding="utf-8")


def _log(start: str, end: str, job: str, hours: float) -> None:
    path = config.gpu_ledger_path()
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"| {start} | {end} | {LEDGER_TAG} (Search session, Windows) | {job} | {hours:.2f} |\n")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M")


@contextmanager
def lock(
    job: str,
    wait_minutes: float = 30.0,
    max_foreign_mib: int = 6000,
    expected_minutes: float | None = None,
) -> Iterator[None]:
    """Hold the GPU for `job`.

    Waits up to wait_minutes for this project's other GPU processes. Refuses at once (and never
    waits) when the shared ledger shows another session's hold: the orchestrator schedules
    around it. If the ledger says "nobody", this job claims it and clears it on exit; if an
    esci-search block hold is already there, the job runs under it.

    The preflight also refuses when more than max_foreign_mib of GPU memory is already in use
    (the Windows desktop alone takes ~1.5-2 GB), because two CUDA contexts on one 16 GB card are
    how out-of-memory crashes start, and VRAM exhaustion under WSL2 can take Windows down.
    """
    from filelock import FileLock, Timeout

    path = config.gpu_lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    file_lock = FileLock(str(path))
    start = time.monotonic()
    try:
        file_lock.acquire(timeout=wait_minutes * 60)
    except Timeout:
        raise RuntimeError(f"GPU busy: {path} held for more than {wait_minutes} min") from None

    claimed, started = False, _now()
    try:
        holder = ledger_holder()
        if holder is not None and not holder.lower().startswith(LEDGER_TAG):
            if not holder.lower().startswith("nobody"):
                raise RuntimeError(
                    f"GPU held by another session per {config.gpu_ledger_path()}: {holder!r}. "
                    "Stop and report this; the orchestrator schedules GPU blocks around other sessions."
                )
            eta = (
                time.strftime("%H:%M", time.localtime(time.time() + expected_minutes * 60))
                if expected_minutes else "unknown (short esci-search job)"
            )
            _set_holder(f"{LEDGER_TAG} (Search session, Windows): {job}; start {started}; expected end {eta}")
            claimed = True
        used = memory_used_mib()
        if used is not None and used > max_foreign_mib:
            raise RuntimeError(f"GPU preflight: {used} MiB already in use by another process")
        waited = time.monotonic() - start
        print(f"[gpu] {job}: lock acquired after {waited:.0f}s, {used} MiB in use", flush=True)
        yield
    finally:
        if claimed:
            _set_holder("nobody")
            _log(started, _now(), job, (time.monotonic() - start) / 3600)
        file_lock.release()
