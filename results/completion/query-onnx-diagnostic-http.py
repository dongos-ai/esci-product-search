"""Small real HTTP release-validation smoke, explicitly below load-test protocol counts."""
import json
import os
import sys
from pathlib import Path

SOURCE = Path("C:/Users/researcher/.codex/worktrees/esci-onnx-query/src")
REPO = Path("C:/Users/researcher/Downloads/dong's projects/dongs-projects/esci-search")
sys.path.insert(0, str(SOURCE))
os.environ["PYTHONPATH"] = str(SOURCE)
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1", DO_NOT_TRACK="1", CUDA_VISIBLE_DEVICES="")
from esci_search import config, loadtest

report = loadtest.run(
    config.bundles_dir() / "63077ac36c18261bd53fa691",
    requests=1, closed_requests=1, qps=(1.0,), max_minutes=8, bootstrap=99,
    resume=config.artifacts_dir() / "loadtest/diagnostic-base-onnx-query-20261031",
)
assert report["status"] == "complete"
assert report["http_validation"]["all_pass"]
assert report["minimum_replay_protocol_met"] is False
assert report["worker"]["torch_loaded"] is False
report["diagnostic_scope"] = "Historical LTR/pretrained-CE base ONNX query bundle; real HTTP release checks and four smoke requests, not final trained model, capacity or SLA evidence"
loadtest.write_json(REPO / "results/completion/query-onnx-diagnostic-http.json", report)
print(json.dumps({"status":report["status"],"http_validation":report["http_validation"],"minimum_replay_protocol_met":report["minimum_replay_protocol_met"]},indent=2),flush=True)
