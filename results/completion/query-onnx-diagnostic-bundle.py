"""Build a diagnostic bundle with the verified CPU ONNX query runtime, no quality claim."""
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
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
from esci_search import config, loadtest, serving

output = REPO / "results/completion/query-onnx-diagnostic-bundle.json"
started = time.perf_counter()
old = config.bundles_dir() / "2fce892909b2979795aa3cea"
record = {
    "started_utc": datetime.now(UTC).isoformat(),
    "scope": "diagnostic immutable CPU bundle, historical lexical LTR and pretrained CE; not selected trained student, final v1/v2 or relevance evaluation",
    "historical_source_bundle": str(old),
    "cap": loadtest.cap_memory(12),
    "affinity": loadtest.pin(list(range(14))),
    "sources_sha256": {name: serving.sha256(SOURCE / "esci_search" / name) for name in ("query_onnx.py", "serving.py", "student.py", "ltr.py", "text.py", "retrieval_dense.py")},
}
try:
    parent = serving.verify_bundle(old)
    bundle = serving.build_bundle(
        lexical=old / parent["settings"]["lexical"],
        ltr_model=old / parent["settings"]["ltr"],
        scorer=old / parent["settings"]["scorer"],
        dense=old / parent["settings"]["dense"],
        fusion=old / parent["settings"]["fusion_selection"],
        query_encoder=config.models_dir() / "query-encoder/bge-small-v1.5-onnx-fp32-v1",
        quantized=False, retrieve_k=500, fuse_k=200, rerank_k=20,
    )
    manifest = serving.verify_bundle(bundle)
    for name, digest in record["sources_sha256"].items():
        assert serving.sha256(SOURCE / "esci_search" / name) == digest
    assert not any(name in sys.modules for name in ("torch", "transformers", "sentence_transformers"))
    record.update(status="complete", bundle_id=manifest["bundle_id"], path=str(bundle), manifest_sha256=serving.sha256(bundle / "manifest.json"), training_runtime_imported=False, bytes=sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()))
except BaseException as error:
    record.update(status="error", error=repr(error))
    raise
finally:
    record.update(wall_seconds=time.perf_counter()-started, memory=loadtest.memory_usage(), ended_utc=datetime.now(UTC).isoformat())
    output.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
