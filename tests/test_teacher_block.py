"""Synthetic reservation cleanup; no CUDA or actual shared ledger access."""

import importlib.util
import threading
from pathlib import Path

import pytest
from filelock import FileLock


@pytest.fixture
def block(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "teacher_block", Path(__file__).parents[1] / "scripts/run_teacher_block.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    state = {"holder": "nobody", "log": []}
    monkeypatch.setattr(module.config, "gpu_lock_path", lambda: tmp_path / "gpu.lock")
    monkeypatch.setattr(module.gpu, "ledger_holder", lambda: state["holder"])
    monkeypatch.setattr(module.gpu, "_set_holder", lambda holder: state.update(holder=holder))
    monkeypatch.setattr(module.gpu, "memory_used_mib", lambda: 1000)
    monkeypatch.setattr(module.gpu, "_log", lambda *args: state["log"].append(args))
    return module, state


def test_foreign_reservation_is_not_replaced(block):
    module, state = block
    state["holder"] = "another project"
    with pytest.raises(RuntimeError, match="changed"), module.reservation(minutes=1):
        pytest.fail("must not enter")
    assert state == {"holder": "another project", "log": []}


def test_exception_releases_own_reservation_and_logs_actual_wall(block):
    module, state = block
    with pytest.raises(ValueError, match="synthetic"), module.reservation(minutes=1):
        assert state["holder"].startswith("esci-search")
        raise ValueError("synthetic worker failure")
    assert state["holder"] == "nobody" and len(state["log"]) == 1


def test_cleanup_never_overwrites_another_holder(block):
    module, state = block
    with module.reservation(minutes=1):
        state["holder"] = "unexpected foreign replacement"
    assert state["holder"] == "unexpected foreign replacement"


def test_reused_reservation_records_its_actual_job(block):
    module, state = block
    with module.reservation(minutes=1, job="L7 and retriever throughput profiles"):
        assert "L7 and retriever" in state["holder"]
    assert "L7 and retriever" in state["log"][0][2]


def test_cleanup_waits_for_active_machine_worker_before_releasing_ledger(block):
    module, state = block
    reservation = module.reservation(minutes=1)
    reservation.__enter__()
    claim = state["holder"]
    started, finished = threading.Event(), threading.Event()
    errors = []

    def cleanup():
        started.set()
        try:
            reservation.__exit__(None, None, None)
        except Exception as error:  # noqa: BLE001 - relay any cleanup-thread failure to pytest
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=cleanup, daemon=True)
    try:
        # A separate ESCI worker can run under the block's ledger claim. Until that
        # worker releases the machine lock, cleanup must not advertise a free GPU.
        with FileLock(str(module.config.gpu_lock_path()), timeout=0):
            thread.start()
            assert started.wait(1)
            assert not finished.wait(0.25), "ledger released while a CUDA worker is active"
            assert state["holder"] == claim
            assert state["log"] == []
    finally:
        thread.join(timeout=2)
    assert not thread.is_alive() and not errors
    assert state["holder"] == "nobody" and len(state["log"]) == 1
