"""Local accounting keeps successful-request denominators and GPU occupancy scopes honest."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "cost_attribution.py"
    assert path.exists(), "refreshable cost generator missing"
    spec = importlib.util.spec_from_file_location("cost_attribution", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def evidence(tmp_path):
    raw = tmp_path / "poisson-1qps.jsonl"
    raw.write_text("{}\n" * 10, encoding="utf-8")
    resources = [
        {
            "run_id": "one",
            "offered": 10,
            "cpu_seconds": 1.2,
            "wall_seconds": 5.0,
            "memory": {"peak_working_set_bytes": 100, "peak_commit_bytes": 200},
        }
    ]
    resource = tmp_path / "poisson-1qps-resources.json"
    resource.write_text(json.dumps(resources), encoding="utf-8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = {
        "status": "complete",
        "job": str(tmp_path),
        "identity": {"bundle_id": "fixture", "server_cpus": [14, 15]},
        "worker": {"host": "DONG", "processor": "fixture CPU"},
        "process_cold_start_ms": 50.0,
        "first_search_http_ms": 10.0,
        "scenarios": {
            "poisson-1qps": {
                "offered": 10,
                "successes": 8,
                "statuses": {"200": 8, "429": 2},
                "server_cpu_seconds": 1.2,
                "wall_seconds": 5.0,
                "successful_qps": 1.6,
                "http_success": {
                    "p95_ms": 20.0,
                    "p99_ms": 30.0,
                    "p95_ci95_ms": [10.0, 30.0],
                    "p99_ci95_ms": [20.0, 40.0],
                },
                "raw_sha256": sha(raw),
                "resources_sha256": sha(resource),
                "resources": resources,
            }
        },
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    ledger = tmp_path / "GPU_LEDGER.md"
    ledger.write_text(
        "## Held by\n\nesci-search: active (not a closed interval)\n\n## Log\n"
        "| start | end | session | job | GPU-hours |\n|---|---|---|---|---|\n"
        "| a | b | esci-search (Windows) | closed fit | 1.50 |\n"
        "| a | b | another-project | foreign | 20.00 |\n",
        encoding="utf-8",
    )
    return path, ledger, tmp_path


def test_accounting_distinguishes_cpu_reserved_host_and_gpu_block_units(evidence):
    path, ledger, root = evidence
    report = module().build_accounting([path], ledger_path=ledger, data_root=root)
    scenario = report["serving_campaigns"][0]["scenarios"][0]
    assert scenario["cpu_ms_per_success"] == pytest.approx(150.0)
    assert scenario["cpu_hours_per_million_successful"] == pytest.approx(150 / 1000 * 1e6 / 3600)
    assert scenario["reserved_host_hours_per_million_successful"] == pytest.approx(
        5 / 8 * 1e6 / 3600
    )
    assert scenario["http429_fraction"] == 0.2
    assert report["gpu_ledger"]["closed_esci_reported_wall_hours"] == 1.5
    assert len(report["gpu_ledger"]["closed_esci_rows"]) == 1
    assert report["financial"]["measured_local_dollar_cost"] is None
    assert report["financial"]["electricity_kwh"] is None


def test_changed_resource_bytes_and_duplicate_campaigns_are_refused(evidence):
    path, ledger, root = evidence
    a = module()
    with pytest.raises(ValueError, match="duplicate"):
        a.build_accounting([path, path], ledger_path=ledger, data_root=root)
    resource = root / "poisson-1qps-resources.json"
    resource.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="resource.*hash"):
        a.build_accounting([path], ledger_path=ledger, data_root=root)


def test_refreshable_markdown_keeps_rejection_rates_and_unmeasured_prices(evidence):
    path, ledger, root = evidence
    a = module()
    rendered = a.render_markdown(a.build_accounting([path], ledger_path=ledger, data_root=root))
    assert "20.0%" in rendered and "8/10" in rendered
    assert "1.50" in rendered and "unmeasured" in rendered.lower()
    assert "not GPU utilization" in rendered


def test_overlapping_closed_gpu_blocks_are_not_double_counted(evidence):
    path, ledger, root = evidence
    ledger.write_text(
        "## Held by\n\nnobody\n\n## Log\n"
        "| 2026-10-30 10:00 | 2026-10-30 11:00 | esci-search | block | 1.00 |\n"
        "| 2026-10-30 10:30 | 2026-10-30 10:45 | esci-search | nested job | 0.25 |\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        module().build_accounting([path], ledger_path=ledger, data_root=root)
