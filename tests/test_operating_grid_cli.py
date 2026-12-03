"""Unexecuted command plans and CLI refusal, all synthetic/no models."""

import argparse
import json

import pytest

from esci_search import operating_grid as grid
from esci_search import operating_grid_evidence as evidence
from esci_search import student


@pytest.fixture
def input_manifest(tmp_path):
    cells = []
    for up, k, length, precision in sorted(grid.COORDINATES):
        bundle = tmp_path / "bundles" / f"{up}-{k}-{length}-{precision}"
        (bundle / "scorer").mkdir(parents=True)
        (bundle / "scorer/manifest.json").write_text(json.dumps({"max_length": length}))
        (bundle / "manifest.json").write_text(json.dumps({"settings": {"scorer": "scorer"}}))
        cell = {
            "upstream": up,
            "k": k,
            "length": length,
            "precision": precision,
            "bundle_id": "a" * 24,
            "checkpoint": "b" * 64,
            "bundle": str(bundle),
            "bundle_manifest_sha256": grid.sha((bundle / "manifest.json").read_bytes()),
            "export_manifest_sha256": grid.sha((bundle / "scorer/manifest.json").read_bytes()),
        }
        cell["cell_id"] = grid.cell_id(cell)
        system = student.score_system_name(
            "distilled",
            2,
            experiment="original-hybrid-aug",
            quantized=precision == "int8",
            export_metadata={"max_length": length},
            batch_size=k,
            score_tag=evidence.export_score_tag((bundle / "scorer/manifest.json").read_bytes()),
        )
        cell["a"] = {"system": system, "sha256": "c" * 64, "sidecar_sha256": "d" * 64}
        cell["quantization"] = {
            "trace": str(tmp_path / f"trace-{up}-{k}"),
            "parent_trace": str(tmp_path / f"parent-{up}"),
            "path": str(tmp_path / f"gate-{up}-{k}-{length}.json"),
            "sha256": "e" * 64,
        }
        cells.append(cell)
    manifest = {
        "format": "esci-operating-grid-inputs-v1",
        "checkpoint": {
            "variant": "distilled",
            "seed": 2,
            "experiment": "original-hybrid-aug",
            "training_fingerprint": "b" * 64,
            "reason": None,
        },
        "cells": cells,
    }
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_command_plan_is_only_argv_18_a_conditions_six_prefixes_and_fresh_k_batches(
    input_manifest, tmp_path
):
    path, _ = input_manifest
    result = evidence.command_plan(path, tmp_path / "out")
    assert not result["executed"] and len(result["commands"]) == 71
    stages = [c["stage"] for c in result["commands"]]
    assert len([s for s in stages if s.startswith("A ")]) == 9
    assert len([s for s in stages if s.startswith("actual maximum")]) == 2
    assert len([s for s in stages if s.startswith("exact selected")]) == 6
    assert len([s for s in stages if s.startswith("actual selected")]) == 18
    assert len([s for s in stages if s.startswith("actual fixed")]) == 36
    assert all("cuda" not in c["argv"] and "test" not in c["argv"] for c in result["commands"])
    assert {c["batch_size"] for c in result["commands"] if c["stage"].startswith("A ")} == {
        10,
        20,
        50,
    }


def test_input_manifest_refuses_cross_upstream_a_substitution_and_wrong_parent(input_manifest):
    path, manifest = input_manifest
    original = json.loads(json.dumps(manifest))
    manifest["cells"][-1]["a"]["sha256"] = "f" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="18 A"):
        evidence.load_manifest(path, grid.Snapshot())
    manifest = original
    manifest["cells"][-1]["quantization"]["parent_trace"] = "another-parent"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="parent|paired"):
        evidence.load_manifest(path, grid.Snapshot())


def test_cli_budget_refuses_before_resources_or_model_and_timeout_is_partial(
    tmp_path, monkeypatch, capsys
):
    from esci_search.commands import operating_grid as command

    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers()
    command.register(actions)
    args = parser.parse_args(
        [
            "operating-grid",
            "benchmark",
            "--manifest",
            "fake.json",
            "--out",
            str(tmp_path),
            "--cell-id",
            "fake",
            "--cpus",
            "14,15",
            "--max-minutes",
            "9",
        ]
    )
    monkeypatch.setattr(
        grid, "configure_resources", lambda *a: pytest.fail("invalid budget configured resources")
    )
    assert args.func(args) == 2 and "refused" in capsys.readouterr().out
    args.max_minutes = 8
    monkeypatch.setattr(grid, "configure_resources", lambda *a: None)
    monkeypatch.setattr(
        evidence,
        "benchmark_manifest",
        lambda *a, **k: (_ for _ in ()).throw(grid.BudgetExpired("bounded partial")),
    )
    assert args.func(args) == 0
    assert "PARTIAL" in capsys.readouterr().out


def test_lock_refusal_is_not_a_clean_budget_partial(tmp_path, monkeypatch, capsys):
    from filelock import Timeout

    from esci_search.commands import operating_grid as command

    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers()
    command.register(actions)
    args = parser.parse_args(
        [
            "operating-grid",
            "benchmark",
            "--manifest",
            "fake.json",
            "--out",
            str(tmp_path),
            "--cell-id",
            "fake",
            "--cpus",
            "14,15",
        ]
    )
    monkeypatch.setattr(grid, "configure_resources", lambda *a: None)
    monkeypatch.setattr(
        evidence,
        "benchmark_manifest",
        lambda *a, **k: (_ for _ in ()).throw(Timeout("writer.lock")),
    )
    assert args.func(args) == 2
    assert "refused" in capsys.readouterr().out
