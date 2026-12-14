"""Real loopback HTTP scheduling, resource topology and resumable evidence contracts."""

from __future__ import annotations

import importlib
import json
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def module():
    assert importlib.util.find_spec("esci_search.loadtest") is not None, "load harness missing"
    return importlib.import_module("esci_search.loadtest")


def test_process_memory_counters_match_the_host(monkeypatch):
    import sys

    if sys.platform == "win32":
        counters = module().memory_usage()
        assert counters["peak_working_set_bytes"] >= counters["working_set_bytes"] > 0
        return

    import resource
    from types import SimpleNamespace

    monkeypatch.setattr(resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=1234))
    expected = 1234 if sys.platform == "darwin" else 1234 * 1024
    assert module().memory_usage() == {"peak_rss_bytes": expected}


def test_topology_uses_verified_siblings_and_fails_when_pair_unavailable():
    load = module()
    records = []
    for mask in [3, 12, 48]:
        data = bytearray(48)
        struct.pack_into("<II", data, 0, 0, 48)
        struct.pack_into("<H", data, 30, 1)
        struct.pack_into("<QH", data, 32, mask, 0)
        records.append(data)
    cores = load.parse_windows_cores(b"".join(records))
    assert cores == [[0, 1], [2, 3], [4, 5]]
    assert load.choose_sibling_pair(cores, [0, 1, 2, 3]) == [2, 3]
    with pytest.raises(ValueError, match="sibling"):
        load.choose_sibling_pair(cores, [0, 2, 4])
    with pytest.raises(ValueError):
        load.parse_windows_cores(b"invalid")


def test_poisson_arrivals_are_reproducible_and_validate_rate():
    load = module()
    a = load.poisson_arrivals(1000, 2, seed=7)
    assert a == load.poisson_arrivals(1000, 2, seed=7)
    assert all(y > x for x, y in zip([0.0, *a[:-1]], a))
    assert 400 < a[-1] < 600
    for rate in [0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            load.poisson_arrivals(10, rate)


@pytest.mark.parametrize("dense_enabled,oov_fault", [(False, False), (True, False), (True, True)])
def test_http_release_probe_respects_lexical_vs_dense_oov_behavior(
    monkeypatch, dense_enabled, oov_fault
):
    load = module()
    faults = {"dense": False, "scorer": False}

    def request(port, method, path, payload):
        if path == "/__fault":
            faults[payload["component"]] = payload["enabled"]
            return {"status": 200, "body": {"ok": True}}
        query = payload.get("query")
        if (
            "extra" in payload
            or type(query) is not str
            or payload.get("k", 10) is True
            or payload.get("k", 10) > 10
            or not query
        ):
            return {"status": 422, "body": {}}
        if not query.strip() or query == "<b></b>":
            return {"status": 400, "body": {}}
        if faults["scorer"]:
            return {"status": 500, "body": {}}
        oov = query == "zzzxqvzzzxqvzzzxqv"
        return {
            "status": 200,
            "body": {
                "bundle_id": "tiny",
                "results": [{"product_id": "p"}] if dense_enabled or not oov else [],
                "timing_ms": {"total": 1.0},
                "fallbacks": ["intentional dense failure"]
                if faults["dense"] or (oov and oov_fault)
                else [],
            },
        }

    monkeypatch.setattr(load, "request_json", request)
    if oov_fault:
        with pytest.raises(RuntimeError, match="release checks failed"):
            load.validate_http(12345, "tiny", dense_enabled=dense_enabled)
        return
    report = load.validate_http(12345, "tiny", dense_enabled=dense_enabled)
    assert report["all_pass"]
    case = next(row for row in report["checks"] if row["case"].startswith("OOV_"))
    assert case["case"] == ("OOV_dense_results" if dense_enabled else "OOV_empty")


@pytest.fixture
def loopback():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = {"process_cpu_seconds": time.process_time(), "bundle_id": "tiny"}
            self.respond(200, body)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(data["query"])
            time.sleep(0.003)
            self.respond(
                200,
                {
                    "bundle_id": "tiny",
                    "results": [{"product_id": "p"}],
                    "timing_ms": {"lexical": 1.0, "ltr": 2.0, "total": 3.0},
                    "fallbacks": [],
                },
            )

        def respond(self, status, body):
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1], seen
    server.shutdown()
    thread.join()


def test_real_open_loop_http_resumes_indices_and_keeps_query_text_out_of_logs(loopback, tmp_path):
    load = module()
    port, seen = loopback
    raw = tmp_path / "raw.jsonl"
    done = load.run_open_loop(
        port,
        ["private query A", "private query B"],
        qps=500,
        count=12,
        seed=3,
        raw_path=raw,
        bundle_id="tiny",
        run_id="one",
        deadline=time.perf_counter() + 5,
    )
    assert done
    records = load.read_records(raw)
    assert sorted(r["index"] for r in records) == list(range(12))
    assert len(seen) == 12
    assert "private query" not in raw.read_text()
    assert all(r["status"] == 200 and r["timing_ms"]["ltr"] == 2.0 for r in records)
    assert all(r["scheduled_http_ms"] >= r["http_ms"] for r in records)
    assert load.run_open_loop(
        port,
        ["private query A"],
        qps=500,
        count=12,
        seed=3,
        raw_path=raw,
        bundle_id="tiny",
        run_id="two",
        deadline=time.perf_counter() + 5,
    )
    assert len(seen) == 12


def test_budget_does_not_manufacture_completed_requests(loopback, tmp_path):
    load = module()
    port, seen = loopback
    raw = tmp_path / "raw.jsonl"
    assert not load.run_open_loop(
        port,
        ["query"],
        qps=1,
        count=10,
        seed=0,
        raw_path=raw,
        bundle_id="tiny",
        run_id="expired",
        deadline=time.perf_counter() - 1,
    )
    assert load.read_records(raw) == [] and seen == []


def test_summary_separates_fast_rejections_and_reports_block_intervals():
    load = module()
    records = [
        {
            "index": i,
            "status": 200 if i < 8 else 429,
            "http_ms": 200.0 if i < 8 else 1.0,
            "scheduled_http_ms": 200.0 if i < 8 else 1.0,
            "timing_ms": {"lexical": 25.0, "total": 150.0} if i < 8 else {},
            "run_id": "a",
            "empty_results": False,
            "fallbacks": [],
        }
        for i in range(10)
    ]
    result = load.summarize(records, cpu_seconds=1.2, wall_seconds=5, bootstrap=99)
    assert result["successes"] == 8 and result["statuses"] == {"200": 8, "429": 2}
    assert result["http_success"]["p95_ms"] == 200.0
    assert result["stage"]["lexical"]["p99_ms"] == 25.0
    assert result["cpu_ms_per_success"] == pytest.approx(150)
    assert result["reserved_2cpu_ms_per_offered"] == pytest.approx(1000)
    assert result["http_success"]["p95_ci95_ms"] == [200.0, 200.0]


def test_corrupt_or_duplicate_raw_evidence_is_rejected(tmp_path):
    load = module()
    path = tmp_path / "bad.jsonl"
    path.write_text('{"index": 1}\n{"index": 1}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load.read_records(path)
    path.write_text('{"index": 1}\n{unfinished')
    with pytest.raises(ValueError, match="corrupt"):
        load.read_records(path)


def test_resume_checks_committed_raw_resource_hashes_and_accounting(tmp_path):
    load = module()
    definitions = [("closed-c1", "closed", 1, 2)]
    raw = tmp_path / "closed-c1.jsonl"
    resources = tmp_path / "closed-c1-resources.json"
    raw.write_text('{"index": 0, "run_id": "first"}\n', encoding="utf-8")
    segments = [{"run_id": "first", "offered": 1, "cpu_seconds": 0.2, "wall_seconds": 0.4}]
    load.write_json(resources, segments)
    checkpoint = {
        "scenarios": {
            "closed-c1": {
                "offered": 1,
                "raw_sha256": load.sha256(raw),
                "resources_sha256": load.sha256(resources),
            }
        }
    }
    load.write_json(tmp_path / "summary.json", checkpoint)
    load.validate_resume_evidence(tmp_path, definitions)
    original_raw, original_resources = raw.read_bytes(), resources.read_bytes()
    raw.write_text('{"index": 1, "run_id": "first"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="raw.*hash"):
        load.validate_resume_evidence(tmp_path, definitions)
    raw.write_bytes(original_raw)
    segments[0]["cpu_seconds"] = 200.0
    load.write_json(resources, segments)
    with pytest.raises(ValueError, match="resource.*hash"):
        load.validate_resume_evidence(tmp_path, definitions)
    resources.write_bytes(original_resources)
    segments[0]["offered"] = 2
    load.write_json(resources, segments)
    checkpoint["scenarios"]["closed-c1"]["resources_sha256"] = load.sha256(resources)
    load.write_json(tmp_path / "summary.json", checkpoint)
    with pytest.raises(ValueError, match="accounting"):
        load.validate_resume_evidence(tmp_path, definitions)
    (tmp_path / "summary.json").unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        load.validate_resume_evidence(tmp_path, definitions)


def test_resume_refuses_out_of_scope_or_uncommitted_scenario_rows(tmp_path):
    load = module()
    load.validate_resume_evidence(tmp_path, [("closed-c1", "closed", 1, 2)])
    raw = tmp_path / "closed-c1.jsonl"
    raw.write_text('{"index": 9, "run_id": "first"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="indices"):
        load.validate_resume_evidence(tmp_path, [("closed-c1", "closed", 1, 2)])
