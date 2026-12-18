"""The offline example should work from another directory without any installed packages."""

import subprocess
import sys
from pathlib import Path


def test_ranking_demo_uses_the_public_results_without_dependencies(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "ranking_demo.py"
    result = subprocess.run(
        [sys.executable, "-IS", str(script)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    lines = result.stdout.splitlines()
    assert [line.split()[-1] for line in lines[1:4]] == ["100%", "50%", "0%"]
    assert "8,956 held-out queries" in result.stdout
    assert "25.09% -> 20.55%" in result.stdout
    assert "0.83653 -> 0.86666" in result.stdout
    assert "-4.54 pp, 18.1% relative reduction" in result.stdout
    assert "Teacher nDCG 0.88179. Student retained 66.6%" in result.stdout
    assert "A leads under both shared assumptions" in result.stdout
    assert "BM25 28.35% 0.95851 4.02014 41" in " ".join(result.stdout.split())
    assert "v2 28.55% 1.10898 4.16588 0" in " ".join(result.stdout.split())
    assert "Noninferiority test failed at margin 0.004884" in result.stdout


def test_rejects_internally_consistent_but_mismatched_comparisons():
    import json
    import runpy

    import pytest

    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "scripts/ranking_demo.py"))["check_comparisons"]
    source = (root / "results/confirmatory/family1.json").read_bytes()
    report = json.loads(source)
    report["comparisons"].reverse()
    assert check(report)[3] == pytest.approx(0.66584826)
    teacher = next(row for row in report["comparisons"] if row["id"] == "F1.4")
    teacher["mean_b"] -= 0.01
    teacher["diff"] += 0.01
    with pytest.raises(ValueError, match="F1.4"):
        check(report)

    report = json.loads(source)
    report["retained_gain"]["ratio"] = 1
    with pytest.raises(ValueError, match="retained gain"):
        check(report)
    report["comparisons"].append(report["comparisons"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        check(report)


def test_missing_labels_can_reverse_the_ranking():
    import runpy

    demo = Path(__file__).resolve().parents[1] / "scripts/ranking_demo.py"
    compare = runpy.run_path(str(demo))["unjudged_pair"]
    for label in ("I", "E"):
        a, b = compare(label, label)
        assert a > b
    a, b = compare("I", "E")
    assert a < b


def test_catalog_checks_both_endpoints_and_coverage():
    import json
    import runpy

    import pytest

    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "scripts/ranking_demo.py"))["check_catalog"]
    source = (root / "results/confirmatory/family2.json").read_bytes()
    for metric in ("dcg@10_lower", "dcg@10_upper", "judged@10", "n", "n_no_results"):
        report = json.loads(source)
        report["comparisons"].reverse()
        _, baseline = check(report)
        baseline[metric] += 1 if metric != "n_no_results" else -100
        with pytest.raises(ValueError):
            check(report)
    report = json.loads(source)
    row = next(row for row in report["comparisons"] if row["id"] == "F2.2")
    row["corroborating_results"]["dcg@10_upper"]["diff"] += 0.01
    with pytest.raises(ValueError, match="dcg@10_upper"):
        check(report)
