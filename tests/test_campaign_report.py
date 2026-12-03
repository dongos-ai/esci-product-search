"""Campaign readiness is metadata/checksum-only and never counts profiles as fits."""

import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest


def module():
    scripts = Path(__file__).parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location(
        "campaign_report", scripts / "report_campaign_status.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def retriever_plan(tmp_path, monkeypatch):
    from esci_search import retriever_evaluation

    plan = {
        "identity": "a" * 64,
        "planned_fits": [
            {"arm": arm, "seed": seed, "model_directory": str(tmp_path / f"{arm}-{seed}")}
            for arm, seed in itertools.product(("in-batch", "labeled-i", "mined"), (1, 2, 3))
        ],
    }
    calls = []

    def checked(path, *, plan):
        calls.append(path)
        row = next(r for r in plan["planned_fits"] if Path(r["model_directory"]) == Path(path))
        return {
            "arm": row["arm"],
            "seed": row["seed"],
            "plan_identity": plan["identity"],
            "training_fingerprint": "b" * 64,
            "checkpoint_identity": "c" * 64,
        }

    monkeypatch.setattr(retriever_evaluation, "fit_context", checked)
    return plan, calls


def training(plan, index, metadata):
    directory = Path(plan["planned_fits"][index]["model_directory"])
    directory.mkdir()
    (directory / "training.json").write_text(json.dumps(metadata), encoding="utf-8")
    return directory


def test_status_counts_only_current_checked_complete_nonprofile_fits(retriever_plan):
    plan, calls = retriever_plan
    training(plan, 0, {"status": "complete", "recipe": {"profile_steps": None}})
    training(plan, 1, {"status": "profile-complete", "recipe": {"profile_steps": 10}})
    training(plan, 2, {"status": "partial", "recipe": {"profile_steps": None}})
    training(plan, 3, {"status": "complete", "smoke": True, "recipe": {}})
    result = module().retriever_records(plan=plan)
    assert result["planned"] == 9 and result["complete"] == 1 and result["partial"] == 1
    assert len(result["fits"]) == 9 and len(calls) == 1
    assert result["fits"][0]["checkpoint_identity"] == "c" * 64
    assert sum(r["status"] == "refused" for r in result["fits"]) == 2


def test_foreign_source_or_swapped_seed_never_becomes_complete(retriever_plan, monkeypatch):
    from esci_search import retriever_evaluation

    plan, _ = retriever_plan
    training(plan, 0, {"status": "complete", "recipe": {}})
    monkeypatch.setattr(
        retriever_evaluation, "fit_context", lambda *a, **k: {"arm": "in-batch", "seed": 2}
    )
    result = module().retriever_records(plan=plan)
    assert result["complete"] == 0 and result["fits"][0]["status"] == "invalid"

    def refuse(*args, **kwargs):
        raise ValueError("registered source changed")

    monkeypatch.setattr(retriever_evaluation, "fit_context", refuse)
    result = module().retriever_records(plan=plan)
    assert result["complete"] == 0 and "source changed" in result["fits"][0]["reason"]


def test_missing_registration_remains_backward_compatible_pending(tmp_path, monkeypatch):
    from esci_search import config

    monkeypatch.setattr(config, "results_dir", lambda: tmp_path)
    result = module().retriever_records()
    assert result["planned"] == 9 and result["complete"] == 0 and result["fits"] == []
