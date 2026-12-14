"""Final presentation consumes synthetic producer outputs, never real held-out data."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest
from test_results_page import module, write


@pytest.fixture
def family_report(tmp_path, monkeypatch):
    from test_confirmatory import frozen

    from esci_search import config, confirmatory, evaluator

    spec = frozen.__wrapped__(tmp_path, monkeypatch)
    family = spec["families"]["family1"]
    base = family["comparisons"][0]
    family["comparisons"] = [
        {
            **base,
            "id": "F1.1",
            "metric": "irrelevant@4",
            "test": "superiority",
            "higher_is_better": False,
        },
        {**base, "id": "F1.2", "test": "superiority", "development_difference": 0.02},
        {**base, "id": "F1.7"},
    ]
    family["secondary_slices"] = {
        "alpha": 0.05,
        "comparisons": [{**base, "id": "S1", "query_ids": list(range(10))}],
    }
    family["retained_gain"] = {
        "student": "A/L7-new",
        "teacher": "A/L7-new",
        "baseline": "A/L1-base",
        "metric": "ndcg",
    }
    spec["descriptive_gain_tables"] = list(evaluator.GAINS)
    config.prereg_path().write_text(json.dumps(spec), encoding="utf-8")
    return confirmatory.evaluate_family("family1")


def test_actual_synthetic_family_schema_keeps_negative_tests_and_sensitivity(family_report):
    markup = module().family_html(family_report)
    assert "F1.2" in markup and "Not established" in markup
    assert "Secondary slice family" in markup and "S1" in markup
    assert "simultaneous" in markup.lower() and "Holm" in markup
    assert "Retained teacher gain" in markup and "undefined" in markup
    assert "Dev-to-test" in markup and "-0.0200" in markup
    for table in family_report["gain_sensitivity_primary"]["A/L7-new"]:
        assert table in markup
    assert "query_norm" in markup and "frozen checkpoint" in markup
    assert "Realized SD_d" in markup and "Realized MDD" in markup
    assert f"<code>{family_report['registration_sha256']}</code>" in markup
    assert "30" in markup and "10" in markup


def test_f1_quality_rows_use_actual_export_roles_and_keep_canonical_twins_separate():
    report = {
        "family": "family1",
        "comparisons": [
            {"id": "F1.1", "a": "A/actual-served-int8", "b": "A/BM25"},
            {"id": "F1.3", "a": "A/teacher", "b": "A/best-L3"},
            {"id": "F1.5", "a": "A/actual-served-int8", "b": "A/README"},
            {"id": "F1.7", "a": "A/actual-served-int8", "b": "A/actual-export-fp32"},
        ],
        "aggregates_primary": {
            key: {"ndcg": score}
            for key, score in (
                ("A/actual-served-int8", 0.71),
                ("A/actual-export-fp32", 0.72),
                ("A/BM25", 0.60),
                ("A/teacher", 0.80),
                ("A/best-L3", 0.68),
                ("A/README", 0.66),
                ("A/L7-distilled-s1-original-hybrid-aug-cuda-fp32", 0.99),
            )
        },
    }
    rows = module().served_quality_rows(report)
    assert {row["system"] for row in rows} == set(report["aggregates_primary"]) - {
        "A/L7-distilled-s1-original-hybrid-aug-cuda-fp32"
    }
    served = next(row for row in rows if row["system"] == "A/actual-served-int8")
    assert "served" in served["title"].lower() and served["metrics"]["ndcg"] == 0.71


def test_completion_rejects_duplicate_fit_records_even_if_counts_claim_complete():
    from test_final_figures import measured_grid

    families = [
        {"comparisons": [{"id": f"F1.{i}"} for i in range(1, 9)]},
        {"comparisons": [{"id": "F2.1"}, {"id": "F2.2"}]},
    ]
    research = {
        key: {"planned": n, "complete": n, "fits": [{"status": "complete"}] * n}
        for key, n in (("teacher_fits", 3), ("student_fits", 24), ("retriever_fits", 9))
    }
    research["stages"] = [
        {"id": key, "status": "recorded"}
        for key in ("hybrid_retrieval", "augmented_ltr", "error_review", "teacher_quality_gate")
    ]
    assert not module()._study_complete(
        research,
        families,
        measured_grid(),
        {"status": "complete", "identity": {"bundle_id": "a" * 24}},
        [True],
    )


def test_complete_negative_campaign_uses_actual_final_branch_and_checked_stage_bytes(tmp_path):
    import hashlib
    import itertools

    from test_final_figures import measured_grid

    m = module()
    root = tmp_path / "repo"
    root.mkdir()
    research = {
        "teacher_fits": {
            "planned": 3,
            "complete": 3,
            "fits": [{"variant": v, "status": "complete"} for v in ("full", "f0", "f1")],
        },
        "student_fits": {
            "planned": 24,
            "complete": 24,
            "fits": [
                {
                    "variant": "distilled",
                    "experiment": f"recipe{i}",
                    "seed": s,
                    "status": "complete",
                }
                for i, s in itertools.product(range(8), (1, 2, 3))
            ],
        },
        "retriever_fits": {
            "planned": 9,
            "complete": 9,
            "fits": [
                {"arm": a, "seed": s, "status": "complete"}
                for a, s in itertools.product(("in-batch", "labeled-i", "mined"), (1, 2, 3))
            ],
        },
        "stages": [],
    }
    for key in m.REQUIRED_COMPLETION_STAGES:
        relative = f"results/proofs/{key}.json"
        child = f"results/proofs/{key}-checked.json"
        write(root, child, {"scope": "synthetic validator receipt; no actual model"})
        write(
            root,
            relative,
            {
                "status": "complete",
                "scope": "synthetic fixture",
                "prerequisites_passed": True,
                "source_hashes": {child: hashlib.sha256((root / child).read_bytes()).hexdigest()},
            },
        )
        research["stages"].append(
            {
                "id": key,
                "status": "recorded",
                "evidence": relative,
                "sha256": hashlib.sha256((root / relative).read_bytes()).hexdigest(),
            }
        )
    families = [
        {"comparisons": [{"id": f"F1.{i}"} for i in range(1, 9)]},
        {"comparisons": [{"id": "F2.1"}, {"id": "F2.2"}]},
    ]
    for family in families:
        family.update(registration_sha256="c" * 64, qrels_sha256="d" * 64)
    args = (
        research,
        families,
        measured_grid(),
        {"status": "complete", "identity": {"bundle_id": "b" * 24}},
        [True],
    )
    kwargs = {
        "final_bundle": {"bundle_id": "b" * 24},
        "registration": {"prereg_sha256": "c" * 64},
        "stage_root": root,
    }
    assert m._study_complete(*args, **kwargs)
    # The selected v1 grid bundle is a...; actual learned-v2 final bundle is b... .
    # A negative quality goal is a recorded result, not unfinished work.
    write(root, research["stages"][0]["evidence"], {"changed": True})
    assert not m._study_complete(*args, **kwargs)


def test_readiness_receipt_cannot_hide_failed_method_or_changed_small_json(tmp_path):
    import hashlib

    m, root = module(), tmp_path / "repo"
    root.mkdir()
    child, summary = "results/checked.json", "results/source-reproduction.json"
    write(root, child, {"scope": "synthetic source validation"})
    envelope = {
        "status": "complete",
        "scope": "synthetic bounded proof",
        "prerequisites_passed": False,
        "source_hashes": {child: hashlib.sha256((root / child).read_bytes()).hexdigest()},
    }
    write(root, summary, envelope)
    stage = {
        "status": "recorded",
        "evidence": summary,
        "sha256": hashlib.sha256((root / summary).read_bytes()).hexdigest(),
    }
    assert not m._receipt_ready(stage, root)
    envelope["prerequisites_passed"] = True
    write(root, summary, envelope)
    stage["sha256"] = hashlib.sha256((root / summary).read_bytes()).hexdigest()
    assert m._receipt_ready(stage, root)
    write(root, child, {"changed": True})
    assert not m._receipt_ready(stage, root)


def test_cuda_names_group_all_24_original_fits_without_mixing_exports():
    path = Path(__file__).parents[1] / "scripts/run_student_campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_specs", path)
    campaign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    from esci_search import student

    systems = {
        student.score_system_name(
            row["variant"], row["seed"], experiment=row["experiment"], score_tag="cuda-fp32"
        ): {"aggregates": {"ndcg": 0.7 + row["seed"] / 1000}}
        for row in campaign.specifications()
    }
    rows = module().a_rows({"systems": systems}, {}, {})
    assert len(rows) == 8 and sum(row["seeds"] for row in rows) == 24
    assert all(row["seeds"] == 3 and "CUDA FP32" in row["detail"] for row in rows)
    assert all("canonical" in row["detail"].lower() for row in rows)
    assert all(row["range"] == pytest.approx([0.701, 0.703]) for row in rows)


def test_scored_onnx_grid_exports_keep_single_run_identity_in_seed_table():
    systems = {
        f"L7-distilled-s{seed}-original-hybrid-aug-cuda-fp32": {
            "aggregates": {"ndcg": value}
        }
        for seed, value in ((1, 0.7), (2, 0.8), (3, 0.9))
    }
    exports = [
        f"L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-{precision}-operating-grid-xabc"
        for precision in ("fp32", "int8")
    ]
    systems.update({name: {"aggregates": {"ndcg": 0.6}} for name in exports})
    rows = module().a_rows({"systems": systems}, {}, {})
    canonical = [row for row in rows if "canonical" in row["detail"].lower()]
    assert len(canonical) == 1
    assert canonical[0]["seeds"] == 3 and canonical[0]["metrics"]["ndcg"] == pytest.approx(0.8)
    assert "CUDA FP32" in canonical[0]["detail"]
    for name in exports:
        recorded = next(row for row in rows if row["title"] == name)
        assert recorded["seeds"] == 1
        assert "CPU FP32" not in recorded["detail"]


def test_claimed_complete_campaign_without_real_stage_aggregates_stays_pending(tmp_path):
    root, output = tmp_path / "repo", tmp_path / "report"
    root.mkdir()
    write(
        root,
        "results/research_campaign.json",
        {
            "status": "complete",
            "teacher_fits": {"planned": 3, "complete": 3},
            "student_fits": {"planned": 24, "complete": 24},
        },
    )
    manifest = module().build_report(root, output, data_root=tmp_path / "absent")
    page = (output / "index.html").read_text(encoding="utf-8")
    assert "Research campaign in progress" in page and "Campaign evidence recorded" not in page
    assert "Confirmatory family 1 is pending" in page and "Operating-point grid is pending" in page
    assert manifest["study_complete"] is False


def test_full_page_snapshots_real_synthetic_family_output(family_report, tmp_path):
    root, output = tmp_path / "repo", tmp_path / "report"
    root.mkdir()
    write(root, "results/confirmatory/family1.json", family_report)
    write(
        root,
        "results/power.json",
        {
            "kind": "esci power",
            "sd_source": "dev",
            "comparisons": [
                {
                    "family": "family1",
                    "id": "F1.2",
                    "metric": "ndcg",
                    "status": "measured proxy",
                    "sd_d": 0.2,
                    "mdd_holm": 0.03,
                    "smallest_margin_holm": 0.04,
                    "m": 8,
                }
            ],
        },
    )
    manifest = module().build_report(root, output, data_root=tmp_path / "absent")
    page = (output / "index.html").read_text(encoding="utf-8")
    assert "F1.7" in page and "0.0300" in page and "Power and resolvable margins" in page
    assert "no held-out improvement is claimed" not in page.lower()
    assert "Confirmatory family 2 is pending" in page
    assert any(row["source"] == "results/confirmatory/family1.json" for row in manifest["sources"])
    assert list((output / "assets").glob("family1-*.svg"))
    assert '<div class="plot-scroll"><img' not in page
    assert 'class="plot-scroll" tabindex="0" role="region" aria-label="Family 1' in page


def test_old_optional_trec_power_is_labelled_historical_without_changing_numbers():
    report = {
        "kind": "esci power", "generated_utc": "2026-10-28T00:00:00Z",
        "families": {"family2": {"m": 3}},
        "comparisons": [{"family": "family2", "id": "F2.3", "metric": "trec_ndcg@10",
                         "status": "TBD: TREC is optional", "m": 3,
                         "sd_d": 0.2, "mdd_holm": 0.037}],
    }
    before = json.dumps(report, sort_keys=True)
    markup = module().power_html(report)
    assert "Historical planning snapshot" in markup and "2026-10-28" in markup
    assert "Family 2 is fixed at 2 comparisons" in markup
    assert "Recorded family m" in markup and "F2.3" in markup and "0.0370" in markup
    assert json.dumps(report, sort_keys=True) == before


def test_current_fixed_family_power_does_not_claim_an_optional_trec_comparison():
    report = {"families": {"family2": {"m": 2}}, "comparisons": [
        {"family": "family2", "id": "F2.1", "m": 2, "status": "TBD"},
        {"family": "family2", "id": "F2.2", "m": 2, "status": "TBD"},
    ]}
    markup = module().power_html(report)
    assert "Historical planning snapshot" not in markup and "F2.3" not in markup
    assert "Recorded family m" in markup and "Family 2 is fixed at 2 comparisons" in markup


def test_family_identity_mismatch_is_refused_instead_of_silently_published(family_report, tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    changed = copy.deepcopy(family_report)
    changed["family"] = "family2"
    write(root, "results/confirmatory/family1.json", changed)
    with pytest.raises(ValueError, match="family"):
        module().build_report(root, tmp_path / "report", data_root=tmp_path / "absent")


def test_final_http_uses_actual_final_branch_bundle_and_keeps_baseline_separate(tmp_path):
    root, output = tmp_path / "repo", tmp_path / "report"
    root.mkdir()
    write(
        root,
        "results/completion/status.json",
        {
            "final_http": {"evidence": "results/loadtest/final.json"},
            "final_bundle": {
                "bundle_id": "b" * 24,
                "path": "bundles/final",
                "branch": "learned-v2",
                "serving_system": "B/final",
            },
        },
    )
    write(
        root,
        "results/loadtest/final.json",
        {
            "status": "complete",
            "identity": {"bundle_id": "b" * 24},
            "scenarios": {},
        },
    )
    write(
        root,
        "results/final_registration_summary.json",
        {
            "format": "esci-registration-summary-v1",
            "prereg_sha256": "c" * 64,
            "roles": {"served": "A/actual-export"},
            "selected_seeds": {"served": 2},
            "dev_trial_counts": {"served": 36},
            "joint_registration_git_commit": "d" * 40,
        },
    )
    module().build_report(root, output, data_root=tmp_path / "absent")
    page = (output / "index.html").read_text(encoding="utf-8")
    assert "learned-v2" in page and "b" * 24 in page and "Final HTTP" in page
    assert "36" in page and "A/actual-export" in page and "Development trial counts" in page
    write(
        root,
        "results/loadtest/final.json",
        {"status": "complete", "identity": {"bundle_id": "e" * 24}},
    )
    with pytest.raises(ValueError, match="final.*bundle"):
        module().build_report(root, output, data_root=tmp_path / "absent")
