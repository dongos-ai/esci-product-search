"""Static report uses aggregate evidence, keeps uncertainty honest, and ships local fonts."""

import importlib.util
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest


def module():
    path = Path(__file__).parents[1] / "scripts" / "build_results_page.py"
    spec = importlib.util.spec_from_file_location("results_page", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def evidence(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    write(
        root,
        "results/completion/evaluation.json",
        {
            "split": "dev",
            "n_queries": 4068,
            "gain_table": "linear_corrected",
            "systems": {
                "L1-bm25-tuned": {
                    "aggregates": {"ndcg": 0.81234, "exact_p@4": 0.58, "irrelevant@4": 0.25}
                }
            },
        },
    )
    write(
        root,
        "results/research_campaign.json",
        {
            "status": "in_progress",
            "teacher_fits": {"planned": 3, "complete": 3},
            "student_fits": {"planned": 24, "complete": 0, "partial": 0},
            "confirmatory_families_read": [],
            "stages": [{"id": "teacher_quality_gate", "status": "pending"}],
        },
    )
    write(
        root,
        "results/completion/status.json",
        {"local_http_baseline": {"evidence": "results/loadtest/test.json"}},
    )
    write(
        root,
        "results/loadtest/test.json",
        {
            "status": "complete",
            "identity": {"bundle_id": "old-bundle"},
            "worker": {"host": "DONG", "affinity": [14, 15], "verified_smt_siblings": [14, 15]},
            "scenarios": {
                "poisson-2qps": {
                    "target_qps": 2,
                    "offered": 1000,
                    "successes": 700,
                    "statuses": {"200": 700, "429": 300},
                    "semantic_errors": 0,
                    "transport_errors": {},
                    "http_success": {"p95_ms": 234.567, "p99_ms": 345.6, "p95_ci95_ms": [210, 260]},
                }
            },
        },
    )
    return root


def test_report_uses_actual_aggregates_and_pairs_rejection_with_conditional_latency(
    evidence, tmp_path
):
    target = tmp_path / "report"
    manifest = module().build_report(evidence, target, data_root=tmp_path / "absent")
    html = (target / "index.html").read_text(encoding="utf-8")
    assert "0.8123" in html and "234.6" in html
    assert "700 / 1,000" in html and "300 / 1,000" in html
    assert "Conditional p95" in html and "HTTP 429" in html
    assert "Protocol A" in html and "Protocol B" in html
    assert "0 of 24" in html and "in progress" in html.lower()
    assert "one physical core" in html and "cloud SLA" in html
    assert manifest["sources"] and (target / "assets/evidence-index.json").is_file()


def test_missing_results_stay_explicit_and_never_become_zeroes(tmp_path):
    root, target = tmp_path / "empty", tmp_path / "report"
    root.mkdir()
    module().build_report(root, target, data_root=tmp_path / "absent")
    html = (target / "index.html").read_text(encoding="utf-8")
    assert "No completed HTTP aggregate" in html
    assert "No candidate-reranking aggregate" in html
    assert "Dollar cost is not measured" in html
    assert "0.0000" not in html and "Research campaign in progress" in html


def test_external_data_is_escaped_and_cannot_create_script_or_unsafe_link(evidence, tmp_path):
    write(
        evidence,
        "results/research_campaign.json",
        {
            "status": "in_progress",
            "stages": [
                {
                    "id": '<script>alert("bad")</script>',
                    "status": "pending",
                    "evidence": "javascript:alert(1)",
                }
            ],
        },
    )
    target = tmp_path / "report"
    module().build_report(evidence, target, data_root=tmp_path / "absent")
    html = (target / "index.html").read_text(encoding="utf-8")
    assert "<script" not in html.lower() and 'href="javascript:' not in html
    assert "&lt;script&gt;" in html


@pytest.mark.parametrize(
    ("published", "override", "directory"),
    [(True, None, "report-local"), (False, None, "report"), (True, "preview", "preview")],
)
def test_cli_keeps_published_evidence_separate(
    evidence, tmp_path, monkeypatch, capsys, published, override, directory
):
    published_dir = evidence / "report"
    if published:
        published_dir.mkdir()
        (published_dir / "SHA256SUMS").write_text("manifest", encoding="utf-8")
        (published_dir / "index.html").write_bytes(b"archived evidence")
    argv = ["build_results_page.py", "--root", str(evidence), "--data-root", str(tmp_path / "absent")]
    if override:
        argv.extend(["--out", str(evidence / override)])
    monkeypatch.setattr(sys, "argv", argv)
    module().main()
    output = Path(json.loads(capsys.readouterr().out)["output"])
    assert output == evidence / directory
    page = (output / "index.html").read_text(encoding="utf-8")
    assert "--out report-local" in page
    assert 'as="font"' not in page  # File URLs reject cross-origin font preloads.
    assert 'href="assets/report.css"' in page
    if published:
        assert (published_dir / "index.html").read_bytes() == b"archived evidence"
        assert {entry.name for entry in published_dir.iterdir()} == {"index.html", "SHA256SUMS"}


def test_fonts_are_self_hosted_and_preserve_entire_embedded_license(evidence, tmp_path):
    from fontTools.ttLib import TTFont

    target = tmp_path / "report"
    module().build_report(evidence, target, data_root=tmp_path / "absent")
    license_text = (target / "assets/FONT-LICENSE.txt").read_text(encoding="utf-8")
    for name in ("DejaVuSans.woff", "DejaVuSans-Bold.woff"):
        font = TTFont(target / "assets" / name)
        for record in font["name"].names:
            if record.nameID in (0, 13):
                assert record.toUnicode() in license_text
    css = (target / "assets/report.css").read_text()
    assert "DejaVuSans.woff" in css and "https://" not in css


def test_page_has_accessible_static_navigation_and_no_search_or_tracking(evidence, tmp_path):
    target = tmp_path / "report"
    module().build_report(evidence, target, data_root=tmp_path / "absent")

    class Scan(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags = []
            self.ids = set()
            self.refs = []

        def handle_starttag(self, tag, attrs):
            self.tags.append(tag)
            a = dict(attrs)
            if "id" in a:
                self.ids.add(a["id"])
            if a.get("href", "").startswith("#"):
                self.refs.append(a["href"][1:])

    scan = Scan()
    scan.feed((target / "index.html").read_text(encoding="utf-8"))
    assert scan.tags.count("h1") == 1 and "main" in scan.tags and "nav" in scan.tags
    assert set(scan.refs) <= scan.ids and "caption" in scan.tags
    assert not {"script", "input", "iframe", "form"} & set(scan.tags)


def test_snapshot_hash_matches_the_exact_copied_aggregate(evidence, tmp_path):
    import hashlib

    target = tmp_path / "report"
    m = module().build_report(evidence, target, data_root=tmp_path / "absent")
    for source in m["sources"]:
        data = (target / source["snapshot"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == source["sha256"]


def test_generator_rejects_nonfinite_metrics_instead_of_publishing_them(evidence, tmp_path):
    write(
        evidence,
        "results/completion/evaluation.json",
        {"systems": {"L1-bm25-tuned": {"aggregates": {"ndcg": float("nan")}}}},
    )
    with pytest.raises(ValueError, match="finite|NaN"):
        module().build_report(evidence, tmp_path / "report", data_root=tmp_path / "absent")


def test_regeneration_removes_only_stale_generated_evidence_and_hashes_page(evidence, tmp_path):
    import hashlib

    target = tmp_path / "report"
    old = module().build_report(evidence, target, data_root=tmp_path / "absent")
    old_source = next(s for s in old["sources"] if s["source"].endswith("evaluation.json"))
    notes = target / "assets/evidence/user-notes.json"
    notes.write_text("user owned")
    write(evidence, "results/completion/evaluation.json", {"systems": {}})
    new = module().build_report(evidence, target, data_root=tmp_path / "absent")
    assert not (target / old_source["snapshot"]).exists() and notes.read_text() == "user owned"
    for name, digest in new["assets"].items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == digest


def test_ladder_templates_teacher_gate_and_seed_mean_captions(evidence, tmp_path):
    write(
        evidence,
        "results/l3_dev_full.json",
        {
            "systems": {
                "L3-msmarco-minilm-l6": {"ndcg": 0.8329},
                "L3-msmarco-minilm-l12": {"ndcg": 0.8310},
            }
        },
    )
    write(
        evidence,
        "results/teacher-gate-dev.json",
        {
            "system": "L6-teacher",
            "teacher": {"ndcg": 0.880682, "exact_p@4": 0.672108, "irrelevant@4": 0.198272},
            "gate_pass_all": True,
            "comparisons": [
                {
                    "baseline": "L3-bge-reranker-v2-m3",
                    "ndcg": {
                        "diff": 0.02491035,
                        "baseline": 0.8557718,
                        "ci95": [0.0213724, 0.0285131],
                    },
                }
            ],
        },
    )
    write(
        evidence,
        "results/augmented_ltr_dev.json",
        {
            "rows": [{"metrics": {"ndcg": 0.8266}}],
            "catalog_dev": {
                "output_k": 50,
                "rows": [
                    {"metrics": {"dcg@10_lower": 1.0, "dcg@10_upper": 4.1, "judged@10": 0.28}}
                ],
            },
        },
    )
    target = tmp_path / "report"
    module().build_report(evidence, target, data_root=tmp_path / "absent")
    page = (target / "index.html").read_text(encoding="utf-8")
    assert "Zero-shot MiniLM-L12" in page and "0.8310" in page
    assert (
        "Title, brand and color; max128" in page and "Public cross-encoder; raw titles" not in page
    )
    assert page.count("Multi-seed point values are means") == 2
    assert "Four-class teacher" in page and "0.8807" in page
    assert "0.0249" in page and "0.0214" in page and "0.0285" in page
