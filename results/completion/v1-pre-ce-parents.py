"""Checked no-CE parents for the frozen36-point dev grid; no relevance evaluation."""
import argparse
import gc
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path("C:/Users/researcher/Downloads/dong's projects/dongs-projects/esci-search")
SOURCE = Path("C:/Users/researcher/.codex/worktrees/esci-onnx-query/src")
sys.path.insert(0, str(SOURCE))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="")
from esci_search import config, loadtest, serving, student

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=("build", "trace"))
parser.add_argument("--upstream", choices=("ltr", "no_ltr"))
args = parser.parse_args()
stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
execution = REPO / "results/completion/v1-pre-ce-executions" / f"{stamp}-{os.getpid()}.json"
execution.parent.mkdir(parents=True, exist_ok=True)
report_path = REPO / "results/completion/v1-pre-ce-parents.json"
sources = {
    name: serving.sha256(SOURCE / "esci_search" / name)
    for name in ("query_onnx.py", "serving.py", "student.py", "text.py", "ltr.py", "retrieval_lexical.py", "retrieval_dense.py", "dense_query.py")
}
assert sources["serving.py"] == "5a05bbd436a693e98e983d1b2e80564e530ea6b7be1520de8ce44d28b6c4b750"
assert sources["query_onnx.py"] == "9a635ad99f290b60825f2dc2756075ad90bd22eda3cb48ad0a353d737fd04f70"
cap, affinity = loadtest.cap_memory(10), loadtest.pin(list(range(14)))
prepared_sha = serving.sha256(config.prepared_dir() / "us_train_dev.parquet")
started = time.perf_counter()
record = {"stage":args.stage,"upstream":args.upstream,"started_utc":datetime.now(UTC).isoformat(),"cap":cap,"affinity":affinity,"numeric_threads":2,"sources_sha256":sources,"prepared_sha256":prepared_sha,"scope":"actual upstream-only dev parent bundles/traces; no CE model, relevance metrics, test labels or latency/SLA claim; legacy dev candidate helper may decode unused dev label columns"}
try:
    if args.stage == "build":
        assert not report_path.exists(), "immutable parent declaration exists; use trace stage"
        old = config.bundles_dir() / "2fce892909b2979795aa3cea"
        old_manifest = serving.verify_bundle(old)
        evidence_path = REPO / "results/augmented_ltr_dev.json"
        evidence = json.loads(evidence_path.read_bytes())
        median = sorted(evidence["rows"],key=lambda row:(row["metrics"]["ndcg"],row["seed"]))[1]["seed"]
        assert median == evidence["median_seed"] == 2
        ltr_model = config.models_dir() / "L5-fused/lexical-s2.txt"
        assert serving.sha256(ltr_model) == next(row["model_sha256"] for row in evidence["rows"] if row["seed"] == 2)
        fusion = REPO / "results/hybrid_full_dev.json"
        assert serving.sha256(fusion) == "5ab7b8e6910c7daea3d012285f15965604ab0371aa0abfcd038b87bee2acabae"
        parents = {}
        for upstream in ("ltr", "no_ltr"):
            bundle = serving.build_bundle(
                lexical=old / old_manifest["settings"]["lexical"],
                ltr_model=ltr_model if upstream == "ltr" else None,
                dense=old / old_manifest["settings"]["dense"], fusion=fusion,
                query_encoder=config.models_dir() / "query-encoder/bge-small-v1.5-onnx-fp32-v1",
                retrieve_k=500, fuse_k=200, rerank_k=50,
            )
            manifest = serving.verify_bundle(bundle)
            assert manifest["settings"]["template"] == "tbc" and "scorer" not in manifest["settings"]
            parents[upstream] = {"path":str(bundle),"bundle_id":manifest["bundle_id"],"manifest_sha256":serving.sha256(bundle / "manifest.json"),"trace_path":str(config.artifacts_dir() / "serving-traces/v1-onnx-base-k50-pre-ce" / upstream)}
            gc.collect()
        parent_report = {"format":"esci-v1-pre-ce-parent-declaration-v1","scope":record["scope"],"sources_sha256":sources,"parents":parents,"ltr_dev_evidence_sha256":serving.sha256(evidence_path),"ltr_median_seed":2,"selected_student":None,"created_utc":datetime.now(UTC).isoformat()}
        for name,digest in sources.items(): assert serving.sha256(SOURCE / "esci_search" / name) == digest
        assert serving.sha256(config.prepared_dir() / "us_train_dev.parquet") == prepared_sha
        loadtest.write_json(report_path,parent_report)
        record.update(status="complete",parents=parents)
    else:
        assert args.upstream is not None
        declaration_raw = report_path.read_bytes()
        declaration = json.loads(declaration_raw)
        assert declaration["sources_sha256"] == sources
        parent = declaration["parents"][args.upstream]
        bundle = Path(parent["path"])
        assert serving.sha256(bundle / "manifest.json") == parent["manifest_sha256"]
        assert serving.verify_bundle(bundle)["bundle_id"] == parent["bundle_id"]
        done = student.freeze_serving_trace(bundle, Path(parent["trace_path"]), k=50, max_minutes=8)
        assert report_path.read_bytes() == declaration_raw
        for name,digest in sources.items(): assert serving.sha256(SOURCE / "esci_search" / name) == digest
        assert serving.sha256(config.prepared_dir() / "us_train_dev.parquet") == prepared_sha
        assert serving.sha256(bundle / "manifest.json") == parent["manifest_sha256"]
        record.update(status="complete" if done else "partial",parent=parent)
        if done:
            frame,trace = student.load_serving_trace(parent["trace_path"])
            assert trace["contract"]["scope"] == "full-dev" and trace["contract"]["n_queries"] == 4068
            record.update(n_pairs=frame.height, n_queries=trace["contract"]["n_queries"],trace_identity=trace["identity"],trace_manifest_sha256=serving.sha256(Path(parent["trace_path"]) / "trace.json"),pairs_sha256=trace["pairs_sha256"])
    assert not any(name in sys.modules for name in ("torch", "transformers", "sentence_transformers"))
except BaseException as error:
    record.update(status="error",error=repr(error))
    raise
finally:
    record.update(wall_seconds=time.perf_counter()-started,memory=loadtest.memory_usage(),ended_utc=datetime.now(UTC).isoformat())
    loadtest.write_json(execution,record)
    print(json.dumps(record,indent=2),flush=True)
