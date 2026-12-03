"""CPU-only descriptive pretrained L6 precision gates; no source or test-label changes."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, evaluator, jobs, runs, stats, student, teacher


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, choices=(32,64,128), required=True)
    parser.add_argument("--mode", choices=("A","B","both"), default="both")
    parser.add_argument("--max-minutes", type=float, default=8)
    parser.add_argument("--ndcg-margin", type=float, default=.0015)
    parser.add_argument("--raw-dcg-margin", type=float, default=.01)
    parser.add_argument("--B", type=int, default=10000)
    args = parser.parse_args()
    budget = jobs.Budget(args.max_minutes)
    start = time.monotonic()
    suffix = "" if args.length == 64 else f"-len{args.length}"
    exported = config.models_dir()/"L7"/f"baseline-minilm-l6-onnx{suffix}"
    out = config.artifacts_dir()/"student"/"baseline-quality"/f"len{args.length}"
    out.mkdir(parents=True, exist_ok=True)
    if args.mode in ("A","both"):
        frame = student.split_pairs("dev")
        labels = runs.labels("dev")
        clusters = frame.select("query_id","query_norm").unique().sort("query_id")["query_norm"].to_list()
        manifest = student.validate_export(exported)
        scorer = {p:student.OnnxScorer(exported,quantized=(p=="int8"),threads=2) for p in ("fp32","int8")}
        identity = student._digest({"export_files":manifest["files"],"max_length":args.length,
            "texts":teacher.texts_sha256(frame["query"].to_list(),frame["doc"].to_list()),
            "pairs":teacher.pairs_sha256(frame),"batching":"one query, product_id order, chunks20",
            "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        by_precision, values_by_precision = {}, {}
        for precision in ("fp32","int8"):
            tables, arrays = [], []
            for index, group in enumerate(frame.partition_by("query_id",maintain_order=True)):
                qid = int(group["query_id"][0])
                def compute(rows, group=group, engine=scorer[precision]):
                    assert len(rows)==group.height
                    return engine.score_pairs(group["query"].to_list(),group["doc"].to_list(),batch_size=20)
                done, values = student.cached_scores(out/"A-cache"/precision/str(qid),identity,
                    group.height,compute,shard_size=group.height,budget=budget)
                if not done:
                    print(f"PARTIAL A length={args.length} precision={precision} completed_queries={index}",flush=True)
                    return 0
                arrays.append(values)
                tables.append(group.select("query_id","product_id").with_columns(pl.Series("score",values,dtype=pl.Float64)))
                if (index+1)%500==0:
                    print(f"[baseline A] length={args.length} {precision} {index+1}/4068",flush=True)
            run = pl.concat(tables)
            name = f"L3-minilm-l6-tbc-l{args.length}-onnx-{precision}"
            runs.write_run(run,protocol="A",split="dev",system=name,meta={
                "rung":"L3","description":"Pretrained zero-shot MiniLM-L6; not a trained/distilled ESCI student",
                "config":{"template":"tbc","max_length":args.length,"precision":precision,
                    "batching":"one query, sorted product_id, chunks20","score_identity":identity,
                    "export_dir":str(exported),"export_provenance":manifest["provenance"]}})
            by_precision[precision] = evaluator.evaluate_frame(run,labels).sort("query_id")
            values_by_precision[precision] = np.concatenate(arrays)
        a,b=by_precision["int8"]["ndcg"].to_numpy(),by_precision["fp32"]["ndcg"].to_numpy()
        gate=stats.tost(a,b,args.ndcg_margin,clusters,B=args.B,seed=0)
        logit_delta=np.abs(values_by_precision["int8"]-values_by_precision["fp32"])
        report={"scope":"fully judged Protocol A dev; pretrained baseline only", "split":"dev",
            "gain_table":"linear_corrected","n_queries":len(a),"n_pairs":frame.height,
            "max_length":args.length,"model_provenance":manifest["provenance"],
            "margin":args.ndcg_margin,"margin_units":"full-list nDCG",
            "margin_status":"explicit descriptive choice, not prospective/final compression budget",
            "bootstrap_replicates":args.B,"gate":asdict(gate),
            "fp32":evaluator.aggregate(by_precision["fp32"]),"int8":evaluator.aggregate(by_precision["int8"]),
            "raw_logit_max_abs_delta":float(logit_delta.max()),"raw_logit_p99_abs_delta":float(np.quantile(logit_delta,.99)),
            "elapsed_s_this_invocation":time.monotonic()-start,"score_identity":identity}
        student._json(out/"protocol-a.json",report)
        print(json.dumps({"length":args.length,"A_report":str(out/"protocol-a.json"),
            "fp32_ndcg":float(b.mean()),"int8_ndcg":float(a.mean()),"gate":asdict(gate)},indent=2),flush=True)
    if args.mode in ("B","both"):
        trace=config.artifacts_dir()/"student"/"serving-traces"/"8f8008334982e4e30731fad1-k20-dev-v2"
        done=student.quantization_gate(trace,exported,out/"serving-candidates.json",
            raw_dcg_margin=args.raw_dcg_margin,margin=args.ndcg_margin,B=args.B,
            max_minutes=budget.remaining_s()/60,threads=2)
        if not done:
            print(f"PARTIAL B length={args.length}",flush=True)
            return 0
        report=json.loads((out/"serving-candidates.json").read_text())
        print(json.dumps({"length":args.length,"B_report":str(out/"serving-candidates.json"),
            "robust_catalog_gate":report["robust_catalog_gate"],
            "proxy_endpoints_equivalent":report["proxy_endpoints_equivalent"]},indent=2),flush=True)
    print(f"DONE baseline quality length={args.length} elapsed_s={time.monotonic()-start:.3f}",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
