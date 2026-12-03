"""The sealing rules refuse reads before touching any data."""

import pytest

from esci_search import sealing


def test_unknown_purpose_is_refused_and_not_logged(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    monkeypatch.setenv("ESCI_LEDGER", str(ledger))
    with pytest.raises(PermissionError):
        sealing.open_test_qrels("tuning-peek")
    assert not ledger.exists()


def test_family_read_needs_a_committed_prereg(tmp_path, monkeypatch):
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(sealing.config, "prereg_path", lambda: tmp_path / "missing.yaml")
    with pytest.raises(PermissionError):
        sealing.open_test_qrels("family1")


def test_read_binds_exact_label_bytes_and_rejects_changed_family_labels(tmp_path, monkeypatch):
    import hashlib

    import polars as pl

    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(sealing, "_check_family_read_allowed", lambda purpose: None)
    monkeypatch.setattr(sealing, "_git", lambda *args: "synthetic-commit")
    monkeypatch.setattr(sealing.config, "prereg_path", lambda: tmp_path / "missing.yaml")
    path = sealing.config.sealed_dir() / "us_test_qrels.parquet"
    path.parent.mkdir(parents=True)
    frame = pl.DataFrame({"query_id": [1], "product_id": ["p1"], "esci_label": ["E"]})
    frame.write_parquet(path)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sealing.open_test_qrels("family1").equals(frame)
    assert sealing.ledger_entries()[0]["qrels_sha256"] == expected
    frame.with_columns(esci_label=pl.lit("I")).write_parquet(path)
    with pytest.raises(ValueError, match="test labels changed"):
        sealing.open_test_qrels("family2")
    assert len(sealing.ledger_entries()) == 1


def test_concurrent_families_cannot_commit_different_label_snapshots(tmp_path, monkeypatch):
    """A paused empty-ledger snapshot must exclude a second family's changed-label read."""
    import threading

    import polars as pl

    monkeypatch.setenv("ESCI_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("ESCI_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.setattr(sealing, "_check_family_read_allowed", lambda purpose: None)
    monkeypatch.setattr(sealing, "_git", lambda *args: "synthetic-commit")
    monkeypatch.setattr(sealing.config, "prereg_path", lambda: tmp_path / "missing.yaml")
    path = sealing.config.sealed_dir() / "us_test_qrels.parquet"
    path.parent.mkdir(parents=True)
    frame = pl.DataFrame({"query_id": [1], "product_id": ["p1"], "esci_label": ["E"]})
    frame.write_parquet(path)
    original_entries = sealing.ledger_entries
    first_snapshot = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()
    second_lookup = threading.Event()
    results, errors = {}, {}

    def held_snapshot():
        observed = original_entries()
        if threading.current_thread().name == "synthetic-family1" and not first_snapshot.is_set():
            first_snapshot.set()
            if not release_first.wait(5):
                raise TimeoutError("test did not release its first synthetic snapshot")
        if threading.current_thread().name == "synthetic-family2":
            second_lookup.set()
        return observed

    monkeypatch.setattr(sealing, "ledger_entries", held_snapshot)

    def read(name):
        if name == "family2":
            second_started.set()
        try:
            results[name] = sealing.open_test_qrels(name)["esci_label"].to_list()
        except (ValueError, TimeoutError) as error:
            errors[name] = error

    first = threading.Thread(target=read, args=("family1",), name="synthetic-family1")
    second = threading.Thread(target=read, args=("family2",), name="synthetic-family2")
    first.start()
    try:
        assert first_snapshot.wait(5)
        frame.with_columns(esci_label=pl.lit("S")).write_parquet(path)
        second.start()
        assert second_started.wait(5)
        # Without mutual exclusion the second read reaches the empty ledger immediately.
        # With it, the first transaction must finish before the second ledger lookup.
        second_lookup.wait(1)
    finally:
        release_first.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert results == {"family1": ["E"]}
    assert isinstance(errors.get("family2"), ValueError)
    assert "test labels changed" in str(errors["family2"])
    entries = original_entries()
    assert len(entries) == 1 and entries[0]["purpose"] == "family1"
