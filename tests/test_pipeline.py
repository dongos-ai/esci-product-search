"""Bounded reproduction never advances after partial work. Agent-written (2026-10-30)."""
from esci_search.pipeline import run_stages


def test_resume_runs_only_unfinished_stages(tmp_path):
    calls = []
    def first():
        calls.append("first")
        return True
    def second():
        calls.append("second")
        return calls.count("second") >= 2
    state = tmp_path / "state.json"
    stages = [("first", first, lambda: True), ("second", second)]
    assert not run_stages(stages, state, identity="one")
    assert calls == ["first", "second"]
    assert run_stages(stages, state, identity="one")
    assert calls == ["first", "second", "second"]


def test_changed_input_identity_restarts_stages(tmp_path):
    calls = []
    def stage():
        calls.append(1)
        return True
    state = tmp_path / "state.json"
    assert run_stages([("stage", stage)], state, identity="one")
    assert run_stages([("stage", stage)], state, identity="two")
    assert calls == [1, 1]


def test_deleted_outputs_are_recreated(tmp_path):
    artifact = tmp_path / "artifact"
    def stage():
        artifact.write_text("real output", encoding="utf-8")
        return True
    stages = [("stage", stage, artifact.is_file)]
    state = tmp_path / "state.json"
    assert run_stages(stages, state, identity="one")
    artifact.unlink()
    assert run_stages(stages, state, identity="one")
    assert artifact.read_text(encoding="utf-8") == "real output"
