"""Actual registered text-only ANN validation. Source tree remains frozen."""
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

REPO = Path("C:/Users/researcher/Downloads/dong's projects/dongs-projects/esci-search")
SOURCE = Path("C:/Users/researcher/.codex/worktrees/esci-onnx-query/src")
sys.path.insert(0, str(SOURCE))
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS", "RAYON_NUM_THREADS"):
    os.environ[name] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from esci_search import config, loadtest, retrieval_dense as dense
from esci_search.query_onnx import OnnxQueryEncoder

report_path = REPO / "results/completion/query-onnx-base-ann-retry-execution.json"
out = REPO / "results/query_onnx_base_ann.json"
policy_path = REPO / "results/retriever_prospective_selection.json"
policy_bytes = policy_path.read_bytes()
policy = json.loads(policy_bytes)
started = time.perf_counter()
record = {
    "started_utc": datetime.now(UTC).isoformat(),
    "scope": "same registered256 devquery text-only ANN/exact CPU validation, no labels/GPU/end-to-end SLA",
    "prior_attempt": "results/completion/query-onnx-base-ann-execution.json",
    "prior_failure": "wrapper tried to read original aggregate from isolated worktree; no ANN result was published",
    "cap": loadtest.cap_memory(12),
    "affinity": loadtest.pin(list(range(14))),
    "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
}
try:
    import polars as pl
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    before = dense._sha(prepared)
    queries = (
        pl.scan_parquet(prepared).filter(pl.col("role") == "dev")
        .select("query_id", "query").unique()
        .filter(pl.col("query_id").is_in(policy["ann"]["query_ids"]))
        .sort("query_id").collect()
    )
    assert queries["query_id"].to_list() == policy["ann"]["query_ids"]
    assert dense._identity(queries.rows()) == policy["ann"]["query_sha256"]
    index = dense.DenseIndex.load(threads=2)
    assert index.meta["index_id"] == "8daaf8d0c7e163ef23930ebc151246d83f894af083b4dd12b226731f6a7ab1b5"
    encoder = OnnxQueryEncoder(
        config.models_dir() / "query-encoder/bge-small-v1.5-onnx-fp32-v1", threads=2,
        expected_source_identity="20a7b633b071f69d406d1682b1800cdb80e8809f81a0df36005789a802d5021f",
    )
    result = dense.calibrate_ann(
        index, queries, encoder=encoder, ef_values=policy["ann"]["ef_values"],
        k=policy["ann"]["k"], target_recall=policy["ann"]["minimum_mean_recall"],
    )
    assert dense._sha(prepared) == before
    assert policy_path.read_bytes() == policy_bytes
    result.update(
        query_encoder_package_identity=encoder.metadata["identity"],
        prepared_candidates_sha256=before,
        prospective_selection_sha256=record["policy_sha256"],
        query_ids=queries["query_id"].to_list(),
        frozen_v1_ef_search=750,
        frozen_v1_recall=next(s["recall_at_k"] for s in result["settings"] if s["ef_search"] == 750),
        fusion_setting_changed=False,
        machine="shared DONG; numericthreads2, affinity logical0-13; ANN-only timing, no service SLA",
        runtime_source_sha256={name: dense._sha(SOURCE / "esci_search" / name) for name in ("query_onnx.py", "retrieval_dense.py", "dense_query.py")},
    )
    dense._json(out, result)
    record.update(status="complete", output=str(out), output_sha256=dense._sha(out), recall_gate_passed=result["recall_gate_passed"], selected_ef_search=result["selected_ef_search"], frozen_v1_recall=result["frozen_v1_recall"])
except BaseException as error:
    record.update(status="error", error=repr(error))
    raise
finally:
    record.update(wall_seconds=time.perf_counter()-started, memory=loadtest.memory_usage(), ended_utc=datetime.now(UTC).isoformat())
    dense._json(report_path, record)
    print(json.dumps(record, indent=2), flush=True)
