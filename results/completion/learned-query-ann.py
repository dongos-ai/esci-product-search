"""Selected learned ONNX query ANN probe; default is read-only metadata preflight.

Only --execute may load the checked CPU query encoder/index. Never changes HF calibration.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import sys
import time
import types
import uuid
from datetime import UTC, datetime
from pathlib import Path

LOADED_SOURCE = Path(__file__).read_bytes()
UNPINNED = object()
FILE_PINS = ("source_closure", "selection", "parity", "frozen_sample", "query_source")
DIRECTORY_PINS = ("index", "reference_source", "onnx_package")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def exact_sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("an exact64 lowercase hex SHA256 is required")
    return value


def safe(path):
    path = Path(path).resolve()
    if "sealed" in {p.casefold() for p in path.parts} or path.name.casefold() == "us_test_qrels.parquet":
        raise ValueError("sealed input is forbidden")
    return path


def capture(path, hashes, expected=UNPINNED):
    if expected is not UNPINNED:
        exact_sha(expected)
    path = safe(path)
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError("small metadata/vector-proof capture only")
    raw = path.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if expected is not UNPINNED and checksum != expected:
        raise ValueError("input checksum differs: " + str(path))
    pin(hashes, path, checksum)
    return raw


def pin(hashes, path, checksum):
    path, checksum = str(safe(path)), exact_sha(checksum)
    if path in hashes and hashes[path] != checksum:
        raise ValueError("conflicting input checksum: " + path)
    hashes[path] = checksum


def read(path, hashes, expected=UNPINNED):
    def invalid(value):
        raise ValueError("nonfinite JSON: " + value)
    return json.loads(capture(path, hashes, expected), parse_constant=invalid)


def unchanged(state):
    state["controller"].check_sources(state["closure"])
    if any(sha(path) != expected for path, expected in state["hashes"].items()):
        raise ValueError("protected ANN input/source changed")


def validate_request(request):
    fields = {"format", "repo_root", "data_root", "training_directory", "wrapper_sha256", "out", *FILE_PINS, *DIRECTORY_PINS}
    if not isinstance(request, dict) or set(request) != fields or request["format"] != "esci-learned-query-ann-request-v1":
        raise ValueError("explicit learned ANN request schema required")
    exact_sha(request["wrapper_sha256"])
    for name in (*FILE_PINS, *DIRECTORY_PINS):
        key = "sha256" if name in FILE_PINS else "manifest_sha256"
        record = request[name]
        if not isinstance(record, dict) or set(record) != {"path", key}:
            raise ValueError("explicit path/checksum required: " + name)
        exact_sha(record[key])
    paths = [request[k] for k in ("repo_root", "data_root", "training_directory", "out")]
    paths.extend(request[k]["path"] for k in (*FILE_PINS, *DIRECTORY_PINS))
    if any(not isinstance(p, str) or not Path(p).is_absolute() for p in paths):
        raise ValueError("absolute local paths required")
    for path in paths:
        safe(path)
    repo, data, out = (Path(request[k]).resolve() for k in ("repo_root", "data_root", "out"))
    protected = [repo / "src", repo / "scripts", data / "models", Path(request["training_directory"]).resolve()]
    protected.extend(Path(request[k]["path"]).resolve() for k in DIRECTORY_PINS)
    inputs = {Path(request[k]["path"]).resolve() for k in FILE_PINS}
    if (out.suffix.lower() != ".json" or not out.is_relative_to(repo / "results") or out in inputs
        or out.exists() or any(out.is_relative_to(p) for p in protected)):
        raise ValueError("output must be a new separate results JSON, outside protected inputs")
    return request


def preflight(request, request_path, request_sha):
    """Read small metadata and checked CPU-controller sources only; no output or model import."""
    validate_request(request)
    state = {"hashes": {}}
    capture(request_path, state["hashes"], request_sha)
    if capture(__file__, state["hashes"], request["wrapper_sha256"]) != LOADED_SOURCE:
        raise ValueError("loaded wrapper source changed")
    repo = Path(request["repo_root"]).resolve()
    metadata = {name: read(request[name]["path"], state["hashes"], request[name]["sha256"])
                for name in FILE_PINS if name != "query_source"}
    metadata.update({name: read(Path(request[name]["path"]) / "manifest.json", state["hashes"], request[name]["manifest_sha256"])
                     for name in DIRECTORY_PINS})
    closure = metadata["source_closure"]
    if (Path(closure["root"]).resolve() != repo or Path(closure["policy"]).resolve() != Path(request["frozen_sample"]["path"]).resolve()
        or closure.get("identity") != digest({k: v for k, v in closure.items() if k != "identity"})):
        raise ValueError("use the exact completed CPU-controller source-closure.json")
    controller_path = repo / "scripts/run_retriever_cpu_block.py"
    raw = capture(controller_path, state["hashes"], closure["files"]["scripts/run_retriever_cpu_block.py"])
    controller = types.ModuleType("_learned_ann_cpu_controller")
    controller.__file__ = str(controller_path)
    sys.modules[controller.__name__] = controller
    # Execute only the externally pinned, closure-verified local controller bytes.
    exec(compile(raw, str(controller_path), "exec"), controller.__dict__)  # noqa: S102
    controller.check_sources(closure)
    if request["frozen_sample"]["sha256"] != controller.POLICY_SHA:
        raise ValueError("frozen256 policy bytes differ from the registered controller")
    plan, selection = metadata["frozen_sample"], metadata["selection"]
    if (plan.get("identity") != controller.POLICY_ID or len(plan["ann"]["query_ids"]) != 256
        or selection.get("format") != "esci-retriever-quality-selection-v1"
        or selection.get("plan_identity") != plan["identity"] or selection.get("trial_count") != 9
        or selection.get("identity") != digest({k: v for k, v in selection.items() if k != "identity"})):
        raise ValueError("exact frozen nine-fit dense selection and256-query sample required")
    rows = [r for r in selection["entries"] if (r["arm"], r["seed"]) == (selection["selected_arm"], selection["selected_seed"])]
    training = Path(request["training_directory"]).resolve()
    if (len(rows) != 1 or Path(rows[0]["training_directory"]).resolve() != training
        or metadata["index"].get("index_id") != rows[0]["dense_index_id"]
        or metadata["index"].get("key", {}).get("encoder_contract") is None
        or Path(request["reference_source"]["path"]).resolve() != training / "query-encoder"
        or request["query_source"]["sha256"] != plan["training_preparation"]["data_sources"]["train_dev_sha256"]
        or Path(request["query_source"]["path"]).resolve() != Path(request["data_root"]).resolve() / "prepared/us_train_dev.parquet"):
        raise ValueError("explicit learned fit/index/reference/query source differs from the chosen entry")
    state.update(controller=controller, closure=closure, metadata=metadata, selected=rows[0])
    unchanged(state)
    return state


def available_gib():
    if os.name != "nt":
        raise RuntimeError("native Windows resource guard required")
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in
                    ("total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]
    m = Memory()
    m.length = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise ctypes.WinError()
    return m.free / 1024**3


def configure_resources(repo):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "2"
    os.environ.update(CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.path.insert(0, str(Path(repo) / "src"))
    from esci_search import loadtest
    if Path(loadtest.__file__).resolve() != Path(repo).resolve() / "src/esci_search/loadtest.py":
        raise ValueError("resource helper imported from another source root")
    cap, affinity = loadtest.cap_memory(12), loadtest.pin(list(range(14)))
    if not cap.get("enforced") or affinity != list(range(14)):
        raise RuntimeError("native12GiB cap/CPU0-13 readback failed")
    return {"cap": cap, "affinity": affinity, "numeric_threads": 2}


def runtime_api(repo):
    import numpy as np
    import polars as pl

    from esci_search import (
        config,
        dense_query,
        loadtest,
        query_onnx,
        retrieval_dense,
        retriever_evaluation,
        serving,
    )
    modules = (config, dense_query, loadtest, query_onnx, retrieval_dense, retriever_evaluation, serving)
    for module in modules:
        if Path(module.__file__).resolve() != Path(repo).resolve() / "src/esci_search" / (module.__name__.split(".")[-1] + ".py"):
            raise ValueError("numeric API imported from another source root")
    return types.SimpleNamespace(np=np, pl=pl, config=config, package=dense_query, loadtest=loadtest,
        query=query_onnx, dense=retrieval_dense, ev=retriever_evaluation, serving=serving)


def checked_parity(request, state, api, queries, parent, package):
    """The existing parity cache checks, using its original comparison helper; no new inference."""
    saved = state["metadata"]["parity"]
    contract = saved["contract"]
    provenance = contract["query_provenance"]
    ids = provenance["query_ids"]
    lookup = dict(queries.iter_rows())
    if (saved.get("queries") not in (64, 128, 256) or len(ids) != saved["queries"] or len(set(ids)) != len(ids)
        or any(type(qid) is not int or qid not in lookup for qid in ids)
        or Path(provenance["path"]).resolve() != Path(request["query_source"]["path"]).resolve()
        or provenance.get("sha256") != request["query_source"]["sha256"] or provenance.get("split") != "dev"
        or provenance.get("projection") != ["query_id", "query"] or provenance.get("population") != queries.height
        or contract.get("source_package_identity") != parent["identity"] or contract.get("onnx_package_identity") != package["identity"]
        or contract.get("threads") != 2 or contract.get("code_sha256") != sha(api.query.__file__)
        or contract.get("queries_sha256") != api.query._digest([lookup[qid] for qid in ids])):
        raise ValueError("prior numeric parity source/package/query contract differs")
    report_path = Path(request["parity"]["path"])
    proof_path = report_path.with_name(report_path.name + ".vectors.npz")
    if saved.get("vector_proof", {}).get("file") != proof_path.name:
        raise ValueError("parity proof filename differs")
    raw = capture(proof_path, state["hashes"], saved["vector_proof"]["sha256"])
    with api.np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        if set(arrays.files) != {"actual", "reference"} or len(arrays.files) != 2:
            raise ValueError("parity proof arrays differ")
        actual, reference = arrays["actual"], arrays["reference"]
    if actual.dtype != api.np.float32 or reference.dtype != api.np.float32 or actual.shape != (len(ids), 384):
        raise ValueError("parity proof precision/population differs")
    comparison = api.query._comparison(actual, reference)
    if comparison["passed"] is not True or any(saved.get(k) != v for k, v in comparison.items()):
        raise ValueError("prior parity report is failed or differs from its actual vector proof")


def publish(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".part")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        os.link(temporary, path)  # Atomic new output; never replace HF calibration or an earlier result.
    finally:
        temporary.unlink(missing_ok=True)


def execute(request, state):
    resources = configure_resources(request["repo_root"])
    if available_gib() < 14:
        return {"status": "postponed_before_load", "resources": resources}
    started = time.perf_counter()
    os.environ["ESCI_DATA"] = request["data_root"]
    api = runtime_api(request["repo_root"])
    unchanged(state)
    plan = api.ev.load_prospective(request["frozen_sample"]["path"])
    selection = state["metadata"]["selection"]
    computed = api.ev.select_quality(selection["entries"], plan_identity=plan["identity"])
    if any(selection[k] != computed[k] for k in ("selected_arm", "selected_seed", "arms")):
        raise ValueError("saved chosen model differs from the original nine-fit dense selection rule")
    directory, fit = api.ev._calibrated_context(request["training_directory"], plan)
    if Path(directory).resolve() != Path(request["index"]["path"]).resolve() or any(state["selected"].get(k) != v for k, v in fit.items()):
        raise ValueError("actual selected trained/index/calibration context changed")
    parent = api.package.validate_local_package(request["reference_source"]["path"])
    package = api.query.validate_package(request["onnx_package"]["path"], expected_source_identity=parent["source_identity"])
    source = read(Path(directory) / "encoder-source.json", state["hashes"])
    api.serving._query_source(package, source)
    if source.get("index_id") != fit["dense_index_id"] or package["source_package_identity"] != parent["identity"]:
        raise ValueError("learned index and exact original HF parent package differ")
    for root, metadata in ((Path(request["reference_source"]["path"]), parent), (Path(request["onnx_package"]["path"]), package)):
        for name, checksum in metadata["files"].items():
            pin(state["hashes"], root / name, checksum)
    manifest = state["metadata"]["index"]
    for record in (manifest["index"], manifest["product_ids"]):
        pin(state["hashes"], api.dense._check_file(directory, record), record["sha256"])
    capture(Path(directory) / "ann-calibration.json", state["hashes"], fit["calibration_sha256"])
    prepared = Path(request["query_source"]["path"])
    pin(state["hashes"], prepared, request["query_source"]["sha256"])
    if sha(prepared) != request["query_source"]["sha256"]:
        raise ValueError("prepared query source bytes changed")
    queries = (api.pl.scan_parquet(prepared).filter(api.pl.col("role") == "dev")
        .select("query_id", "query").unique().sort("query_id").collect(engine="streaming"))
    if queries.height != 4068 or queries["query_id"].n_unique() != queries.height or queries.null_count().sum_horizontal().item():
        raise ValueError("complete unambiguous projected dev query population required")
    probe = api.ev.calibration_queries(queries, plan)
    checked_parity(request, state, api, queries, parent, package)
    unchanged(state)
    fresh_ram = available_gib()
    if fresh_ram < 14:
        return {"status": "postponed_before_load", "resources": resources, "fresh_available_gib": fresh_ram}
    encoder = api.query.OnnxQueryEncoder(request["onnx_package"]["path"], threads=2, expected_source_identity=parent["source_identity"])
    index = api.dense.DenseIndex.load(directory, threads=2, expected_encoder=encoder.encoder_contract)
    if index.meta["index_id"] != fit["dense_index_id"] or encoder.encoder_contract is None:
        raise ValueError("actual loaded graph/query encoder is not the chosen learned pair")
    result = api.dense.calibrate_ann(index, probe, encoder=encoder, ef_values=plan["ann"]["ef_values"],
        k=plan["ann"]["k"], target_recall=plan["ann"]["minimum_mean_recall"])
    passing = [s["ef_search"] for s in result["settings"] if s["recall_at_k"] >= plan["ann"]["minimum_mean_recall"]]
    error = None
    try:
        api.ev.check_calibration(result, fit["dense_index_id"], plan)
    except ValueError as exc:
        error = str(exc)
    paired_recall = next(s["recall_at_k"] for s in result["settings"] if s["ef_search"] == fit["dense_ef_search"])
    minimum = min(passing) if passing else None
    options = encoder.model.get_session_options()
    pools = {"polars": api.pl.thread_pool_size(), "query_threads": encoder.threads,
        "ort_intra": options.intra_op_num_threads, "ort_inter": options.inter_op_num_threads,
        "providers": encoder.model.get_providers()}
    if pools != {"polars": 2, "query_threads": 2, "ort_intra": 2, "ort_inter": 1, "providers": ["CPUExecutionProvider"]}:
        raise ValueError("actual ONNX query thread/provider contract differs")
    unchanged(state)
    validate_request(request)
    result.update(format="esci-learned-query-ann-v1", status="complete" if error is None else "failed_ann_gate",
        ann_validation_error=error, minimum_passing_ef_search=minimum, fit=fit,
        paired_hf_ef_search=fit["dense_ef_search"], paired_hf_recall=paired_recall,
        ready_for_unchanged_pairing=error is None and minimum == fit["dense_ef_search"] and paired_recall >= plan["ann"]["minimum_mean_recall"],
        fusion_setting_changed=False, hf_calibration_overwritten=False, source_parent_ids_changed=False,
        onnx_package_identity=package["identity"], reference_package_identity=parent["identity"],
        query_ids=probe["query_id"].to_list(), prepared_candidates_sha256=request["query_source"]["sha256"],
        projection=["role", "query_id", "query"], labels_decoded=False, test_labels_read=False,
        source_closure_identity=state["closure"]["identity"], source_hashes=state["hashes"],
        resources=resources, available_before_large_load_gib=fresh_ram, threadpools=pools,
        memory=api.loadtest.memory_usage(), wall_seconds=time.perf_counter() - started,
        ended_utc=datetime.now(UTC).isoformat(), scope="numeric/ANN-only CPU probe; no quality selection, HTTP or SLA claim")
    publish(request["out"], result)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request", type=Path, required=True)
    p.add_argument("--request-sha256", required=True)
    p.add_argument("--execute", action="store_true")
    return p


def main():
    args = parser().parse_args()
    try:
        request = read(args.request, {}, exact_sha(args.request_sha256))
        state = preflight(request, args.request, args.request_sha256)
        result = execute(request, state) if args.execute else {"status": "metadata_checked_not_executed"}
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "refused", "error": repr(exc)}))
        return 2
    print(json.dumps({k: result.get(k) for k in ("status", "recall_gate_passed", "minimum_passing_ef_search", "ready_for_unchanged_pairing")}, allow_nan=False))
    return 3 if result["status"] == "postponed_before_load" else (1 if result["status"] == "failed_ann_gate" or result.get("recall_gate_passed") is False else 0)


def self_test():
    """Only stdlib, argument guards, tiny temporary metadata and mocked resource boundary."""
    import contextlib
    import copy
    import tempfile
    import unittest
    from unittest import mock

    class Contracts(unittest.TestCase):
        def setUp(self):
            self.directory = tempfile.TemporaryDirectory(prefix="esci-learned-ann-contract-")
            self.addCleanup(self.directory.cleanup)
            self.root = Path(self.directory.name).resolve()
            self.request = {
                "format": "esci-learned-query-ann-request-v1",
                "repo_root": str(self.root / "repo"), "data_root": str(self.root / "data"),
                "training_directory": str(self.root / "data/models/selected"),
                "wrapper_sha256": hashlib.sha256(LOADED_SOURCE).hexdigest(),
                "out": str(self.root / "repo/results/learned-onnx-ann.json"),
                **{name: {"path": str(self.root / (name + ".json")), "sha256": "a" * 64}
                   for name in FILE_PINS},
                **{name: {"path": str(self.root / name), "manifest_sha256": "a" * 64}
                   for name in DIRECTORY_PINS},
            }

        def test_default_arguments_do_not_execute(self):
            args = parser().parse_args(["--request", "request.json", "--request-sha256", "a" * 64])
            self.assertFalse(args.execute)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args([])

        def test_valid_argument_preflight_creates_nothing(self):
            before = list(self.root.rglob("*"))
            with mock.patch("builtins.open", side_effect=AssertionError("argument guard opened input")):
                validate_request(self.request)
            self.assertEqual(list(self.root.rglob("*")), before)

        def test_every_declared_pin_is_strict_before_input_reads(self):
            for name in (*FILE_PINS, *DIRECTORY_PINS):
                for bad in (None, True, "", "A" * 64, "g" * 64, "a" * 63, "a" * 65):
                    with self.subTest(name=name, bad=bad):
                        value = copy.deepcopy(self.request)
                        value[name]["sha256" if name in FILE_PINS else "manifest_sha256"] = bad
                        with self.assertRaises(ValueError):
                            validate_request(value)

        def test_output_never_overwrites_or_enters_source_inputs(self):
            for out in (self.root / "index/ann-calibration.json", self.root / "reference_source/x.json",
                        self.root / "repo/src/x.json", self.root / "repo/results/old.json"):
                value = {**self.request, "out": str(out)}
                if out.name == "old.json":
                    out.parent.mkdir(parents=True)
                    out.write_bytes(b"preserve")
                with self.subTest(out=out), self.assertRaises(ValueError):
                    validate_request(value)
                if out.name == "old.json":
                    self.assertEqual(out.read_bytes(), b"preserve")

        def test_low_memory_never_imports_runtime_or_writes_output(self):
            with mock.patch.dict(globals(), {
                "configure_resources": lambda *_: {"enforced": True},
                "available_gib": lambda: 13.99,
                "runtime_api": lambda *_: self.fail("numeric/model import below14GiB"),
            }):
                result = execute(self.request, {})
            self.assertEqual(result["status"], "postponed_before_load")
            self.assertFalse(Path(self.request["out"]).exists())

        def test_failed_validation_diagnostic_never_exits_success(self):
            with mock.patch.dict(globals(), {
                "read": lambda *_: self.request,
                "preflight": lambda *_: {},
                "execute": lambda *_: {"status": "failed_ann_gate", "recall_gate_passed": True},
            }), mock.patch.object(sys, "argv", [__file__, "--request", "request.json", "--request-sha256", "a" * 64, "--execute"]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(), 1)

        def test_resources_hide_cuda_and_verify_cap_and_affinity(self):
            fake = types.ModuleType("esci_search")
            helper = types.ModuleType("esci_search.loadtest")
            helper.__file__ = str(Path(self.request["repo_root"]) / "src/esci_search/loadtest.py")
            helper.cap_memory = mock.Mock(return_value={"enforced": True})
            helper.pin = mock.Mock(return_value=list(range(14)))
            fake.loadtest = helper
            modules = {"esci_search": fake, "esci_search.loadtest": helper}
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), mock.patch.object(sys, "path", list(sys.path)):
                result = configure_resources(self.request["repo_root"])
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(os.environ["POLARS_MAX_THREADS"], "2")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                helper.cap_memory.assert_called_once_with(12)
                helper.pin.assert_called_once_with(list(range(14)))
                self.assertEqual(result["affinity"], list(range(14)))
                helper.pin.return_value = [14, 15]
                with self.assertRaises(RuntimeError):
                    configure_resources(self.request["repo_root"])
                helper.pin.return_value = list(range(14))
                helper.cap_memory.return_value = {"enforced": False}
                with self.assertRaises(RuntimeError):
                    configure_resources(self.request["repo_root"])

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(self_test() if sys.argv[1:] == ["--self-test"] else main())
