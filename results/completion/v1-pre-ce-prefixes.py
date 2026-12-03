"""Derive and validate all six exact K prefixes; models and labels are not used."""
import json
import os
import sys
import time
from pathlib import Path

REPO = Path("C:/Users/researcher/Downloads/dong's projects/dongs-projects/esci-search")
SOURCE = Path("C:/Users/researcher/.codex/worktrees/esci-onnx-query/src")
sys.path.insert(0,str(SOURCE))
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","POLARS_MAX_THREADS"):
    os.environ[name]="2"
os.environ["CUDA_VISIBLE_DEVICES"]=""
from esci_search import loadtest,serving,serving_trace_prefix as prefix

cap,affinity=loadtest.cap_memory(3),loadtest.pin([8,9,10,11])
started=time.perf_counter()
declaration_path=REPO / "results/completion/v1-pre-ce-parents.json"
declaration_raw=declaration_path.read_bytes()
declaration=json.loads(declaration_raw)
rows=[]
for upstream,parent in declaration["parents"].items():
    for k in (10,20,50):
        original=Path(parent["trace_path"])
        target=original.with_name(original.name+f"-k{k}")
        assert prefix.derive(original,target,k=k)
        frame,metadata=prefix.load(target)
        assert metadata["contract"]["scope"]=="full-dev" and metadata["contract"]["n_queries"]==4068
        assert metadata["contract"]["k_override"]==k and frame.height==4068*k
        rows.append({"upstream":upstream,"k":k,"path":str(target),"identity":metadata["identity"],"pairs_sha256":metadata["pairs_sha256"],"manifest_sha256":serving.sha256(target/"trace.json"),"n_pairs":frame.height,"n_queries":4068})
assert declaration_path.read_bytes()==declaration_raw
assert not any(name in sys.modules for name in ("torch","transformers","sentence_transformers"))
record={"format":"esci-v1-pre-ce-prefix-readiness-v1","status":"complete","scope":"six exact full-dev preCE prefixes only; no student scores, quality or latency measured","parents_sha256":serving.sha256(declaration_path),"prefix_source_sha256":serving.sha256(Path(prefix.__file__)),"wrapper_sha256":serving.sha256(Path(__file__)),"cap":cap,"affinity":affinity,"prefixes":rows,"wall_seconds":time.perf_counter()-started,"memory":loadtest.memory_usage()}
loadtest.write_json(REPO/"results/completion/v1-pre-ce-prefixes.json",record)
print(json.dumps(record,indent=2),flush=True)
