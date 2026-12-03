"""Small CPU-only controller fixtures; no real model, catalog or label jobs."""

import copy
import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import pytest


def module():
    path = Path(__file__).parents[1] / "scripts/run_retriever_cpu_block.py"
    assert path.exists(), "bounded CPU learned-retriever controller is missing"
    spec = importlib.util.spec_from_file_location("retriever_cpu_block", path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = result
    spec.loader.exec_module(result)
    return result


def plan(tmp_path):
    return {
        "identity": "registered",
        "planned_fits": [
            {"arm": a, "seed": s, "model_directory": str(tmp_path / f"{a}-s{s}")}
            for a, s in itertools.product(("in-batch", "labeled-i", "mined"), (1, 2, 3))
        ],
    }


def test_source_archive_precedes_wait_and_refuses_drift_or_changed_policy(tmp_path):
    m = module()
    root = tmp_path / "repo"
    (root / "src/esci_search").mkdir(parents=True)
    source = root / "src/esci_search/trusted.py"
    source.write_bytes(b"VALUE = 1\r\n")
    policy = root / "policy.json"
    policy.write_bytes(b'{"identity":"registered"}\r\n')
    snapshot = m.capture_sources(
        root,
        tmp_path / "archive",
        policy,
        expected_policy_sha=hashlib.sha256(policy.read_bytes()).hexdigest(),
    )
    assert (
        tmp_path / "archive/runtime-source/src/esci_search/trusted.py"
    ).read_bytes() == source.read_bytes()
    m.check_sources(snapshot)
    source.write_bytes(b"VALUE = 2\r\n")
    with pytest.raises(RuntimeError, match="source"):
        m.check_sources(snapshot)
    with pytest.raises(RuntimeError, match="policy"):
        m.capture_sources(root, tmp_path / "different", policy, expected_policy_sha="0" * 64)


def test_missing_gpu_inputs_are_skipped_without_reaching_joint_selection(tmp_path):
    m, p = module(), plan(tmp_path)
    done = {f"{r['arm']}-s{r['seed']}:{stage}" for r in p["planned_fits"][:8] for stage in m.STAGES}
    eligible = {(r["arm"], r["seed"]) for r in p["planned_fits"][:8]}
    assert m.next_task(p, done, eligible) is None
    eligible.add(("mined", 3))
    task = m.next_task(p, done, eligible)
    assert task.stage == "index" and task.arm == "mined" and task.seed == 3
    done.update(f"mined-s3:{stage}" for stage in m.STAGES)
    assert m.next_task(p, done, eligible).stage == "select"


def checked_reports():
    from test_retriever_evaluation import entries

    from esci_search import retrieval_dense as dense

    out = []
    baseline = {mode: {"dcg@10_lower": 1.0, "dcg@10_upper": 4.0} for mode in ("plain", "clustered")}
    for entry in entries():
        fit = {
            "arm": entry["arm"],
            "seed": entry["seed"],
            "training_directory": f"{entry['arm']}-{entry['seed']}",
        }
        metrics = {
            "B": 10000,
            "n_queries": 4068,
            "query_sha256": "q",
            "qrels_sha256": "j",
            "gain_table": "linear_corrected",
            "plain": entry["plain"],
            "clustered": entry["clustered"],
            "baselines": {"zero-shot dense": baseline},
        }
        record = {
            "format": "esci-retriever-dev-report-v1",
            "split": "dev",
            "fit": fit,
            "plan_identity": "registered",
            "dense": metrics,
            "hybrid": metrics,
            "artifacts": {"actual.json": "a" * 64},
            "code_sha256": "code",
        }
        record["identity"] = dense._identity(record)
        raw = json.dumps(record).encode()
        out.append(
            {
                "raw": raw,
                "expected_fit": fit,
                "expected_artifacts": record["artifacts"],
                "verified_report_sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
    return out


def test_lightweight_selection_matches_existing_select_fits_arithmetic_exactly():
    from esci_search import retrieval_dense as dense
    from esci_search import retriever_evaluation as ev

    checked = checked_reports()
    got = module().selection_from_checked(checked, plan_identity="registered", code_sha256="code")
    expected_entries = []
    for row in checked:
        r = json.loads(row["raw"])
        expected_entries.append(
            {
                **r["fit"],
                "plain": r["dense"]["plain"],
                "clustered": r["dense"]["clustered"],
                "report_identity": r["identity"],
                "report_sha256": row["verified_report_sha256"],
            }
        )
    expected = ev.select_quality(
        expected_entries,
        plan_identity="registered",
        baseline=json.loads(checked[0]["raw"])["dense"]["baselines"]["zero-shot dense"],
    )
    expected["identity"] = dense._identity(expected)
    assert got == expected and got["selected_arm"] == "mined" and got["selected_seed"] == 2


@pytest.mark.parametrize(
    "change", ["missing", "receipt", "fit", "population", "B", "artifacts", "code"]
)
def test_selection_refuses_partial_or_rehashed_foreign_evidence(change):
    from esci_search import retrieval_dense as dense

    rows = copy.deepcopy(checked_reports())
    if change == "missing":
        rows.pop()
    else:
        value = json.loads(rows[0]["raw"])
        if change == "receipt":
            value["dense"]["clustered"]["dcg@10_lower"] = 99
        elif change == "fit":
            value["fit"]["seed"] = 3
        elif change == "population":
            value["dense"]["query_sha256"] = "wrong"
        elif change == "B":
            value["dense"]["B"] = 100
        elif change == "artifacts":
            value["artifacts"] = {}
        else:
            value["code_sha256"] = "wrong"
        value["identity"] = dense._identity({k: v for k, v in value.items() if k != "identity"})
        rows[0]["raw"] = json.dumps(value).encode()
        if change != "receipt":
            rows[0]["verified_report_sha256"] = hashlib.sha256(rows[0]["raw"]).hexdigest()
    with pytest.raises(ValueError):
        module().selection_from_checked(rows, plan_identity="registered", code_sha256="code")


def test_worker_environment_and_resource_rules_never_allow_cuda_or_measurement_cores():
    m = module()
    env = m.cpu_environment({"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "20"})
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["OMP_NUM_THREADS"] == "2"
    assert env["TOKENIZERS_PARALLELISM"] == "false" and env["HF_HUB_OFFLINE"] == "1"
    assert m.resources("index")["affinity"] == list(range(8))
    assert m.resources("calibrate")["affinity"] == [6, 7]
    with pytest.raises(ValueError):
        m.resources("train-cuda")


def test_cooperative_overrun_is_diagnostic_and_cannot_be_silently_done():
    m = module()
    assert m.outcome(True, elapsed=90, minutes=8) == "complete"
    assert m.outcome(False, elapsed=90, minutes=8) == "partial"
    assert m.outcome(True, elapsed=600, minutes=8) == "needs_granularity"


def test_receipt_checks_exact_source_and_artifact_bytes_and_forbids_sealed_reads(tmp_path):
    m = module()
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    policy = root / "policy.json"
    policy.write_text('{"identity":"registered"}')
    snapshot = m.capture_sources(
        root,
        tmp_path / "campaign",
        policy,
        expected_policy_sha=hashlib.sha256(policy.read_bytes()).hexdigest(),
    )
    asset = root / "report.json"
    asset.write_text('{"verified":true}')
    task = m.Task("verify", "in-batch", 1, str(root))
    receipt = m.save_receipt(
        tmp_path / "campaign",
        task,
        snapshot,
        {str(asset): m.sha(asset)},
        {str(asset): m.sha(asset)},
        {"arm": "in-batch", "seed": 1},
    )
    assert m.check_receipt(receipt, task, snapshot, allowed_roots=[root])["task"] == task.key
    asset.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="checksum"):
        m.check_receipt(receipt, task, snapshot, allowed_roots=[root])
    fake = json.loads(receipt.read_bytes())
    fake["inputs"] = {str(root / "sealed/us_test_qrels.parquet"): "a" * 64}
    fake["identity"] = m.digest({k: v for k, v in fake.items() if k != "identity"})
    receipt.write_text(json.dumps(fake))
    with pytest.raises(ValueError, match="sealed|unsafe"):
        m.check_receipt(receipt, task, snapshot, allowed_roots=[root])


def test_no_cli_exit_zero_can_replace_an_actual_stage_receipt(tmp_path, monkeypatch):
    m, p = module(), plan(tmp_path)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "eligible_entries", lambda *_: {("in-batch", 1)})
    monkeypatch.setattr(m, "done_keys", lambda *_: set())
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    with pytest.raises(RuntimeError, match="receipt"):
        m.run_block(p, {"identity": "source"}, tmp_path, runner=lambda *_: {"status": "complete"})


def test_partial_worker_resumes_same_stage_and_memory_gate_never_launches(tmp_path, monkeypatch):
    m, p = module(), plan(tmp_path)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "eligible_entries", lambda *_: {("in-batch", 1)})
    monkeypatch.setattr(m, "done_keys", lambda *_: set())
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    calls = []

    def partial(task, *args):
        calls.append(task.key)
        return {"status": "partial"}

    assert m.run_block(p, {"identity": "source"}, tmp_path, runner=partial)["status"] == "partial"
    assert m.run_block(p, {"identity": "source"}, tmp_path, runner=partial)["status"] == "partial"
    assert calls == ["in-batch-s1:index"] * 2
    monkeypatch.setattr(m, "available_gib", lambda: 1)
    assert (
        m.run_block(p, {"identity": "source"}, tmp_path, runner=partial)["status"]
        == "waiting_memory"
    )
    assert len(calls) == 2


@pytest.mark.parametrize("mutate", [False, True, "output"])
def test_verify_worker_enforces_resources_first_and_captures_inputs_before_math(
    tmp_path, monkeypatch, mutate
):
    from types import SimpleNamespace

    from esci_search import loadtest

    m, p, events = module(), plan(tmp_path), []
    dense_dir = tmp_path / "dense"
    dense_dir.mkdir()
    for name in (
        "index.faiss",
        "ids.parquet",
        "encoder-source.json",
        "ann-calibration.json",
        "baseline.json",
    ):
        (dense_dir / name).write_bytes(b"verified source")
    manifest = {"index": {"file": "index.faiss"}, "product_ids": {"file": "ids.parquet"}}
    (dense_dir / "manifest.json").write_text(json.dumps(manifest))
    fit = {"arm": "in-batch", "seed": 1}

    def recompute(*args, **kwargs):
        assert kwargs == {"B": 10000, "verify_existing": True}
        events.append("recompute")
        if mutate is True:
            (dense_dir / "baseline.json").write_bytes(b"changed while computing")
        (dense_dir / "dev-report.json").write_text('{"synthetic":true}')

    ev = SimpleNamespace(
        load_prospective=lambda *_: p,
        _calibrated_context=lambda *a: (dense_dir, fit),
        _report_artifacts=lambda *a: {
            str(dense_dir / "baseline.json"): m.sha(dense_dir / "baseline.json")
        },
        system_names=lambda *_: {},
        report_fit=recompute,
    )
    api = SimpleNamespace(ev=ev, dense=SimpleNamespace(_check_file=lambda d, r: d / r["file"]))
    monkeypatch.setattr(
        loadtest, "cap_memory", lambda n: events.append("cap") or {"enforced": True}
    )
    monkeypatch.setattr(loadtest, "pin", lambda cpus: events.append("pin") or cpus)
    monkeypatch.setattr(loadtest, "memory_usage", dict)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    monkeypatch.setattr(m, "POLICY_ID", "registered")
    monkeypatch.setattr(m, "_api", lambda: events.append("api") or api)
    monkeypatch.setattr(m, "_binding", lambda *a: (dense_dir, fit, {}))
    monkeypatch.setattr(m, "validate_worker_snapshot", lambda *_: None)
    if mutate == "output":
        original_sha = m.sha

        def race(path):
            if Path(path).name == "baseline.json" and "recompute" in events:
                (dense_dir / "dev-report.json").write_text('{"changed after capture":true}')
            return original_sha(path)

        monkeypatch.setattr(m, "sha", race)
    task = m.Task("verify", "in-batch", 1, p["planned_fits"][0]["model_directory"])
    snapshot = {"identity": "source", "policy": "unused"}
    if mutate:
        with pytest.raises(ValueError, match="bytes changed"):
            m.worker(task, snapshot, tmp_path, minutes=8)
        assert not m.receipt_path(tmp_path, task).exists()
    else:
        assert m.worker(task, snapshot, tmp_path, minutes=8)["status"] == "complete"
        assert m.receipt_path(tmp_path, task).exists()
    assert events[:3] == ["cap", "pin", "api"]


def test_overrun_diagnostic_is_not_a_readiness_shortcut(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    (tmp_path / "needs-granularity.json").write_text(
        '{"status":"complete","source_identity":"source"}'
    )
    with pytest.raises(ValueError, match="diagnostic"):
        m.run_block(plan(tmp_path), {"identity": "source"}, tmp_path)


def test_refusal_persists_without_automatically_retrying_failed_ann_or_corruption(
    tmp_path, monkeypatch
):
    m, p = module(), plan(tmp_path)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "eligible_entries", lambda *_: {("in-batch", 1)})
    monkeypatch.setattr(m, "done_keys", lambda *_: set())
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    calls = []

    def refuse(*args):
        calls.append(True)
        raise RuntimeError("ANN recall gate did not pass")

    with pytest.raises(RuntimeError, match="ANN"):
        m.run_block(p, {"identity": "source"}, tmp_path, runner=refuse)
    result = m.run_block(p, {"identity": "source"}, tmp_path, runner=refuse)
    assert result["status"] == "refused" and len(calls) == 1


def test_direct_worker_cannot_claim_another_repository_or_policy_snapshot(tmp_path):
    from esci_search import config

    m = module()
    with pytest.raises(RuntimeError, match="repository"):
        m.validate_worker_snapshot({"root": str(tmp_path), "files": {}})
    snapshot = {
        "root": str(config.REPO_ROOT),
        "files": {
            "scripts/run_retriever_cpu_block.py": hashlib.sha256(m._LOADED_SOURCE).hexdigest(),
            m.POLICY: "0" * 64,
        },
    }
    with pytest.raises(RuntimeError, match="policy"):
        m.validate_worker_snapshot(snapshot)


def test_ram_drop_between_parent_gate_and_worker_remains_retryable(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from esci_search import loadtest

    m, p = module(), plan(tmp_path)
    monkeypatch.setattr(loadtest, "cap_memory", lambda *_: {"enforced": True})
    monkeypatch.setattr(loadtest, "pin", lambda cpus: cpus)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "validate_worker_snapshot", lambda *_: None)
    monkeypatch.setattr(
        m, "_api", lambda: SimpleNamespace(ev=SimpleNamespace(load_prospective=lambda *_: p))
    )
    monkeypatch.setattr(m, "POLICY_ID", "registered")
    monkeypatch.setattr(m, "available_gib", lambda: 1)
    task = m.Task("index", "in-batch", 1, p["planned_fits"][0]["model_directory"])
    result = m.worker(task, {"identity": "source", "policy": "unused"}, tmp_path)
    assert result["status"] == "waiting_memory" and result["task"] == task.key
    assert result["source_identity"] == "source"


def test_full_fixed_schedule_has60_stages_and_selected_candidate_work_only(tmp_path, monkeypatch):
    m, p = module(), plan(tmp_path)
    done, calls = set(), []
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(
        m, "eligible_entries", lambda *_: {(r["arm"], r["seed"]) for r in p["planned_fits"]}
    )
    monkeypatch.setattr(m, "done_keys", lambda *_: done.copy())
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    selected = next(r for r in p["planned_fits"] if r["arm"] == "mined" and r["seed"] == 2)
    monkeypatch.setattr(m, "selected_entry", lambda *_: selected)

    def execute(task, *args):
        calls.append(task)
        done.add(task.key)
        return {"status": "complete", "task": task.key}

    report = m.run_block(p, {"identity": "source"}, tmp_path, max_children=64, runner=execute)
    assert report["status"] == "complete" and len(calls) == 60
    assert calls[54].stage == "select" and all(t.stage == "verify" for t in calls[:54][5::6])
    assert {t.stage for t in calls[55:]} == set(m.FINAL_STAGES)
    assert all(t.arm == "mined" and t.seed == 2 for t in calls[55:])


def test_source_drift_while_waiting_stops_before_any_cpu_child(tmp_path, monkeypatch):
    m, root = module(), tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    source = root / "src/a.py"
    source.write_bytes(b"before")
    policy = root / "policy.json"
    policy.write_bytes(b'{"identity":"registered"}')
    snapshot = m.capture_sources(
        root,
        tmp_path / "campaign",
        policy,
        expected_policy_sha=hashlib.sha256(policy.read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(m, "eligible_entries", lambda *_: {("in-batch", 1)})
    monkeypatch.setattr(m, "done_keys", lambda *_: set())
    monkeypatch.setattr(m, "available_gib", lambda: 1)
    monkeypatch.setattr(m.time, "sleep", lambda *_: source.write_bytes(b"after"))
    with pytest.raises(RuntimeError, match="source"):
        m.run_block(
            plan(tmp_path),
            snapshot,
            tmp_path / "campaign",
            wait_minutes=1,
            runner=lambda *_: pytest.fail("launched after queued-source drift"),
        )


def test_run_digest_is_bound_to_same_verified_run_and_sidecar_buffers(tmp_path, monkeypatch):
    from types import SimpleNamespace

    m = module()
    path = tmp_path / "run.parquet"
    old = b"numeric score=1"
    path.write_bytes(old)
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps({"sha256": hashlib.sha256(old).hexdigest()}))
    original_sidecar = sidecar.read_bytes()
    api = SimpleNamespace(
        ev=SimpleNamespace(system_names=lambda *_: {"dense": "fixed"}),
        runs=SimpleNamespace(run_path=lambda *_: path),
    )
    original_files = m._files

    def unchecked_reread(paths):
        path.write_bytes(b"numeric score=9")
        sidecar.write_text(json.dumps({"sha256": m.sha(path)}))
        return original_files(paths)

    monkeypatch.setattr(m, "_files", unchecked_reread)
    proof = m._run_outputs(api, {}, "retrieve")
    assert proof[str(path.resolve())] == hashlib.sha256(old).hexdigest()
    assert proof[str(sidecar.resolve())] == hashlib.sha256(original_sidecar).hexdigest()


def test_stat_preserving_mutation_is_rehashed_after_each_worker(tmp_path, monkeypatch):
    m, p = module(), plan(tmp_path)
    asset = tmp_path / "graph.bin"
    asset.write_bytes(b"A")
    before = asset.stat()
    real_stat = Path.stat

    def frozen_stat(self, *args, **kwargs):
        return (
            before
            if str(self.absolute()) == str(asset.absolute())
            else real_stat(self, *args, **kwargs)
        )

    monkeypatch.setattr(Path, "stat", frozen_stat)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "eligible_entries", lambda *_: {("in-batch", 1)})
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    monkeypatch.setattr(m, "_required_receipt_paths", lambda *_: ({str(asset)}, {str(asset)}))
    snapshot = {"identity": "source", "root": str(tmp_path)}
    original_hash = m.sha(asset)
    index = m.Task("index", "in-batch", 1, p["planned_fits"][0]["model_directory"])
    m.save_receipt(
        tmp_path, index, snapshot, {str(asset): original_hash}, {str(asset): original_hash}, {}
    )

    def execute(task, *args):
        assert task.stage == "calibrate"
        m.save_receipt(
            tmp_path, task, snapshot, {str(asset): original_hash}, {str(asset): original_hash}, {}
        )
        asset.write_bytes(
            b"B"
        )  # Same size; mocked metadata models Windows creationtime/restoredmtime.
        return {"status": "complete"}

    with pytest.raises(ValueError, match="checksum"):
        m.run_block(p, snapshot, tmp_path, runner=execute)


def test_parent_pins_before_source_or_artifact_hashing(tmp_path, monkeypatch):
    from esci_search import config, loadtest

    m, events = module(), []
    policy = tmp_path / "policy.json"
    value = plan(tmp_path)
    value["identity"] = m.POLICY_ID
    policy.write_text(json.dumps(value))
    monkeypatch.setattr(loadtest, "pin", lambda cpus: events.append(("pin", cpus)) or cpus)
    monkeypatch.setattr(config, "artifacts_dir", lambda: tmp_path / "artifacts")
    monkeypatch.setattr(
        m,
        "capture_sources",
        lambda *a, **k: events.append(("capture", None)) or {"policy": str(policy)},
    )
    monkeypatch.setattr(m, "run_block", lambda *a, **k: {"status": "waiting_inputs"})
    assert m.main(["--directory", str(tmp_path / "campaign")]) == 1
    assert events[0] == ("pin", [6, 7]) and events[1][0] == "capture"


def test_candidate_worker_refuses_changed_unlabelled_test_query_source(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from esci_search import loadtest

    m, p = module(), plan(tmp_path)
    dense_dir, prepared = tmp_path / "dense", tmp_path / "prepared"
    dense_dir.mkdir()
    prepared.mkdir()
    query_source = prepared / "us_test_candidates.parquet"
    query_source.write_bytes(b"original unlabelled population")
    for name in ("index.faiss", "ids.parquet", "encoder-source.json", "ann-calibration.json"):
        (dense_dir / name).write_bytes(b"verified")
    (dense_dir / "manifest.json").write_text(
        json.dumps({"index": {"file": "index.faiss"}, "product_ids": {"file": "ids.parquet"}})
    )
    output = tmp_path / "candidate.parquet"
    fit = {"arm": "in-batch", "seed": 1}

    def retrieve(*args, **kwargs):
        output.write_bytes(b"candidate scores")
        output.with_suffix(".json").write_text(json.dumps({"sha256": m.sha(output)}))
        query_source.write_bytes(b"changed unlabelled population")
        return True

    ev = SimpleNamespace(
        load_prospective=lambda *_: p,
        _calibrated_context=lambda *a: (dense_dir, fit),
        system_names=lambda *_: {"dense": "fixed"},
        retrieve_fit=retrieve,
    )
    api = SimpleNamespace(
        ev=ev,
        dense=SimpleNamespace(_check_file=lambda d, r: d / r["file"]),
        config=SimpleNamespace(prepared_dir=lambda: prepared),
        runs=SimpleNamespace(run_path=lambda *_: output),
    )
    monkeypatch.setattr(loadtest, "cap_memory", lambda *_: {"enforced": True})
    monkeypatch.setattr(loadtest, "pin", lambda cpus: cpus)
    monkeypatch.setattr(loadtest, "memory_usage", dict)
    monkeypatch.setattr(m, "check_sources", lambda *_: None)
    monkeypatch.setattr(m, "validate_worker_snapshot", lambda *_: None)
    monkeypatch.setattr(m, "available_gib", lambda: 20)
    monkeypatch.setattr(m, "POLICY_ID", "registered")
    monkeypatch.setattr(m, "_api", lambda: api)
    monkeypatch.setattr(m, "_binding", lambda *a: (dense_dir, fit, {}))
    task = m.Task("retrieve-test", "in-batch", 1, p["planned_fits"][0]["model_directory"])
    with pytest.raises(ValueError, match="input bytes changed"):
        m.worker(task, {"identity": "source", "policy": "unused"}, tmp_path)
    assert not m.receipt_path(tmp_path, task).exists()


def test_candidate_receipt_replay_rehashes_queries_and_cannot_omit_required_dependency(
    tmp_path, monkeypatch
):
    from esci_search import config

    m = module()
    data = tmp_path / "data"
    monkeypatch.setattr(config, "data_root", lambda: data)
    training = data / "models/in-batch-s1"
    package = training / "query-encoder"
    dense_dir = config.artifacts_dir() / "dense" / ("trained-in-batch-s1-" + "a" * 16)
    for folder in (training / "model", package / "model", dense_dir, config.prepared_dir()):
        folder.mkdir(parents=True, exist_ok=True)
    (training / "model/weights.safetensors").write_bytes(b"metadata-only model stub")
    (training / "training.json").write_text(
        json.dumps(
            {"checkpoint_identity": "a" * 64, "model_files": {"weights.safetensors": "unused"}}
        )
    )
    (package / "model/tokenizer.json").write_bytes(b"metadata-only tokenizer stub")
    (package / "manifest.json").write_text(
        json.dumps({"files": {"model/tokenizer.json": "unused"}})
    )
    (dense_dir / "ids.parquet").write_bytes(b"product map")
    (dense_dir / "part.npy").write_bytes(b"vectors")
    (dense_dir / "embeddings.json").write_text(
        json.dumps({"product_ids": {"file": "ids.parquet"}, "shards": [{"file": "part.npy"}]})
    )
    query = config.prepared_dir() / "us_test_candidates.parquet"
    query.write_bytes(b"original unlabelled input")
    output = config.runs_dir() / "B/test" / ("B-trained-dense-in-batch-s1-" + "a" * 16 + ".parquet")
    output.parent.mkdir(parents=True)
    output.write_bytes(b"candidate scores")
    output.with_suffix(".json").write_text("{}")
    task = m.Task("retrieve-test", "in-batch", 1, str(training))
    p = plan(tmp_path)
    monkeypatch.setattr(m, "_all_tasks", lambda *_: [task])
    inputs, outputs = m._required_receipt_paths(task, tmp_path)
    assert str(query.resolve()) in inputs
    snapshot = {"identity": "source", "root": str(tmp_path)}
    path = m.save_receipt(tmp_path, task, snapshot, m._files(inputs), m._files(outputs), {})
    assert task.key in m.done_keys(p, snapshot, tmp_path)
    query.write_bytes(b"changed unlabelled input")
    with pytest.raises(ValueError, match="checksum"):
        m.done_keys(p, snapshot, tmp_path)
    query.write_bytes(b"original unlabelled input")
    record = json.loads(path.read_bytes())
    record["inputs"].pop(str(query.resolve()))
    record["identity"] = m.digest({k: v for k, v in record.items() if k != "identity"})
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="required"):
        m.done_keys(p, snapshot, tmp_path)


def test_fusion_required_paths_pin_numeric_sources_sidecars_and_fixed_map(tmp_path):
    from types import SimpleNamespace

    m = module()
    config = SimpleNamespace(
        prepared_dir=lambda: tmp_path / "prepared",
        runs_dir=lambda: tmp_path / "runs",
        results_dir=lambda: tmp_path / "results",
        artifacts_dir=lambda: tmp_path / "artifacts",
    )
    paths = m.data_input_paths("fuse-test", config, "B-trained-dense-selected")
    assert set(paths) == {
        tmp_path / "prepared/us_test_candidates.parquet",
        tmp_path / "runs/B/test/B-bm25.parquet",
        tmp_path / "runs/B/test/B-bm25.json",
        tmp_path / "runs/B/test/B-trained-dense-selected.parquet",
        tmp_path / "runs/B/test/B-trained-dense-selected.json",
        tmp_path / "results/hybrid_full_dev.json",
        tmp_path / "artifacts/catalog/dup_clusters.parquet",
    }


def selection_campaign(tmp_path, monkeypatch):
    """Nine tiny metadata-only fits; numerical/model validators stay outside this test."""
    from types import SimpleNamespace

    from esci_search import config
    from esci_search import retriever_evaluation as ev

    m = module()
    monkeypatch.setattr(config, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(config, "results_dir", lambda: tmp_path / "results")
    p = plan(config.data_root() / "models")
    directory = tmp_path / "campaign"
    snapshot = {"identity": "source", "root": str(tmp_path)}
    contexts, artifacts = {}, {}
    baseline = config.runs_dir() / "B/dev/B-bm25.parquet"
    baseline.parent.mkdir(parents=True)
    baseline.write_bytes(b"fixed numeric baseline")
    code = tmp_path / "checked-evaluator.py"
    code.write_bytes(b"fixed evaluator source")
    api = SimpleNamespace(
        config=config,
        ev=SimpleNamespace(
            __file__=str(code),
            system_names=ev.system_names,
            _calibrated_context=lambda training, *_: contexts[str(training)],
            _report_artifacts=lambda training, *_: artifacts[str(training)],
        ),
        dense=SimpleNamespace(_json=lambda path, value: m.write(path, value)),
    )
    monkeypatch.setattr(m, "_api", lambda: api)
    for entry, sample in zip(p["planned_fits"], checked_reports(), strict=True):
        training = Path(entry["model_directory"])
        checkpoint = hashlib.sha256(str(training).encode()).hexdigest()
        package = training / "query-encoder"
        dense_dir = (
            config.artifacts_dir()
            / "dense"
            / (f"trained-{entry['arm']}-s{entry['seed']}-{checkpoint[:16]}")
        )
        for folder in (training / "model", package / "model", dense_dir):
            folder.mkdir(parents=True)
        (training / "model/weights.safetensors").write_bytes(b"not a real model")
        (training / "training.json").write_text(
            json.dumps(
                {
                    "checkpoint_identity": checkpoint,
                    "model_files": {"weights.safetensors": "unused"},
                }
            )
        )
        (package / "model/tokenizer.json").write_bytes(b"not a real tokenizer")
        (package / "manifest.json").write_text(
            json.dumps(
                {
                    "files": {"model/tokenizer.json": "unused"},
                }
            )
        )
        for name in (
            "ids.parquet",
            "part.npy",
            "index.faiss",
            "ann-calibration.json",
            "encoder-source.json",
        ):
            (dense_dir / name).write_bytes(b"tiny checked fixture")
        (dense_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "index": {"file": "index.faiss"},
                    "product_ids": {"file": "ids.parquet"},
                }
            )
        )
        (dense_dir / "embeddings.json").write_text(
            json.dumps(
                {
                    "product_ids": {"file": "ids.parquet"},
                    "shards": [{"file": "part.npy"}],
                }
            )
        )
        fit = {
            **sample["expected_fit"],
            "training_directory": str(training.resolve()),
            "checkpoint_identity": checkpoint,
            "plan_identity": p["identity"],
        }
        contexts[str(training)] = (dense_dir, fit)
        artifacts[str(training)] = m._files(
            [
                baseline,
                code,
                training / "training.json",
                dense_dir / "manifest.json",
                dense_dir / "index.faiss",
                dense_dir / "ann-calibration.json",
            ]
        )
        record = json.loads(sample["raw"])
        record.update(fit=fit, artifacts=artifacts[str(training)], code_sha256=m.sha(code))
        record["identity"] = m.digest({k: v for k, v in record.items() if k != "identity"})
        report = dense_dir / "dev-report.json"
        report.write_text(json.dumps(record))
        for stage in ("report", "verify"):
            task = m.Task(stage, entry["arm"], entry["seed"], str(training))
            inputs, outputs = m._required_receipt_paths(task, directory, p)
            m.save_receipt(
                directory,
                task,
                snapshot,
                {**m._files(inputs), **artifacts[str(training)]},
                m._files(outputs),
                {},
            )
    inputs, outputs, context = m._select(p, snapshot, directory, api)
    m.save_receipt(directory, m.Task("select"), snapshot, inputs, outputs, context)
    return m, p, snapshot, directory, baseline


def rehash_receipt(m, path, edit):
    record = json.loads(path.read_bytes())
    edit(record)
    record["identity"] = m.digest({k: v for k, v in record.items() if k != "identity"})
    path.write_text(json.dumps(record))


def test_rehashed_selection_cannot_choose_another_registered_fit_on_resume(tmp_path, monkeypatch):
    from esci_search import config

    m, p, snapshot, directory, _ = selection_campaign(tmp_path, monkeypatch)
    assert "select" in m.done_keys(p, snapshot, directory)
    selected = config.results_dir() / "retriever_finetuned_selection.json"
    rehash_receipt(m, selected, lambda r: r.update(selected_arm="in-batch", selected_seed=1))

    def edited_proof(record):
        record["outputs"][str(selected.resolve())] = m.sha(selected)
        record["context"]["selection_identity"] = m.read(selected)["identity"]

    rehash_receipt(m, m.receipt_path(directory, m.Task("select")), edited_proof)
    with pytest.raises(ValueError, match="selection|choice"):
        m.done_keys(p, snapshot, directory)


@pytest.mark.parametrize("dependency", ["report", "verification"])
def test_selection_receipt_cannot_omit_any_checked_report_dependency(
    tmp_path, monkeypatch, dependency
):
    m, p, snapshot, directory, _ = selection_campaign(tmp_path, monkeypatch)
    verify = m.Task(
        "verify",
        arm=p["planned_fits"][0]["arm"], seed=1, training=p["planned_fits"][0]["model_directory"],
    )
    proof = m.read(m.receipt_path(directory, verify))
    omitted = (
        next(iter(proof["outputs"]))
        if dependency == "report"
        else str(m.receipt_path(directory, verify).resolve())
    )
    rehash_receipt(
        m, m.receipt_path(directory, m.Task("select")), lambda r: r["inputs"].pop(omitted)
    )
    with pytest.raises(ValueError, match="required|selection"):
        m.done_keys(p, snapshot, directory)


@pytest.mark.parametrize("stage", ["report", "verify"])
def test_report_receipt_requires_trusted_full_report_artifacts(tmp_path, monkeypatch, stage):
    m, p, snapshot, directory, baseline = selection_campaign(tmp_path, monkeypatch)
    entry = p["planned_fits"][0]
    task = m.Task(stage, entry["arm"], entry["seed"], entry["model_directory"])
    monkeypatch.setattr(m, "_all_tasks", lambda *_: [task])
    rehash_receipt(
        m, m.receipt_path(directory, task), lambda r: r["inputs"].pop(str(baseline.resolve()))
    )
    with pytest.raises(ValueError, match="required"):
        m.done_keys(p, snapshot, directory)


def test_selected_work_uses_captured_recomputed_choice_not_a_later_path_read(tmp_path, monkeypatch):
    from esci_search import config

    m, p, snapshot, directory, _ = selection_campaign(tmp_path, monkeypatch)
    checked = {}
    assert "select" in m.done_keys(p, snapshot, directory, checked)
    selected = config.results_dir() / "retriever_finetuned_selection.json"
    rehash_receipt(m, selected, lambda r: r.update(selected_arm="in-batch", selected_seed=1))
    chosen = m.selected_entry(p, checked)
    assert (chosen["arm"], chosen["seed"]) == ("mined", 2)
