"""Explicit development-only FP32/TF32 probe on a finished teacher, under the shared lock.

Run after teacher training. The report is numerical/throughput evidence, not a final quality gate.
It cannot change the teacher's production precision recipe by itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from esci_search import config, evaluator, gpu, runs, teacher


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("full", "f0", "f1"), default="full")
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if min(args.queries, args.repeats) < 1:
        p.error("positive queries and repeats required")
    frame = teacher.split_pairs("dev")
    qids = sorted(frame["query_id"].unique().to_list())
    chosen = np.random.default_rng(args.seed).choice(
        qids, size=min(args.queries, len(qids)), replace=False
    )
    frame = frame.filter(pl.col("query_id").is_in(chosen)).sort("query_id", "product_id")
    summary, _, weights = teacher.trained(args.variant)
    out = (
        config.artifacts_dir()
        / "teacher"
        / "precision-probes"
        / f"{args.variant}-{weights[:12]}-q{len(chosen)}-s{args.seed}"
    )
    out.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out / "inputs-dev.parquet", compression="zstd")
    report = {
        "split": "dev",
        "variant": args.variant,
        "checkpoint_sha256": weights,
        "teacher_fingerprint": summary["fingerprint"],
        "seed": args.seed,
        "n_queries": len(chosen),
        "n_pairs": frame.height,
        "inputs_sha256": runs._sha256(out / "inputs-dev.parquet"),
        "teacher_code_sha256": teacher.code_sha256(),
        "probe_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "precision_change_requires_new_explicit_recipe": True,
        "timing": {},
    }
    with gpu.lock(
        "L6 dev FP32 versus TF32 numerical/throughput probe", wait_minutes=0, expected_minutes=2
    ):
        import torch

        torch.set_num_threads(2)
        model, tokenizer = teacher.load_teacher(args.variant, device="cuda")
        enc = teacher.encode_pairs(
            tokenizer, frame["query"].to_list(), frame["doc"].to_list(), tokenizer.model_max_length
        )
        reps, inverse = teacher.distinct_inputs(enc, np.arange(len(enc)))
        logits = {}
        for precision in ("highest", "high"):
            torch.set_float32_matmul_precision(precision)
            teacher.forward_logits(model, enc, reps[: min(512, len(reps))], tokenizer.pad_token_id)
            timings = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                values = teacher.forward_logits(model, enc, reps, tokenizer.pad_token_id)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)
            logits[precision] = values[inverse]
            report["timing"][precision] = {
                "seconds": timings,
                "median_seconds": float(np.median(timings)),
                "distinct_pairs_per_second": len(reps) / float(np.median(timings)),
                "n_distinct_inputs": len(reps),
                "scope": "warm scoring including CPU collation and transfers; excludes tokenizer/model load; identical length-sorted batches",
            }
        torch.set_float32_matmul_precision("highest")
        report["device"] = torch.cuda.get_device_name()
        report["torch"] = torch.__version__
    fp32, tf32 = logits["highest"], logits["high"]
    score_a, score_b = teacher.expected_gain(fp32), teacher.expected_gain(tf32)
    diff = np.abs(fp32.astype(float) - tf32.astype(float))
    sd = np.abs(score_a - score_b)
    labels = runs.labels("dev").filter(pl.col("query_id").is_in(chosen))
    metrics = []
    for values in (score_a, score_b):
        run = frame.select("query_id", "product_id").with_columns(pl.Series("score", values))
        metrics.append(evaluator.evaluate_frame(run, labels))
    rank_changes = 0
    for group in frame.with_columns(pl.Series("a", score_a), pl.Series("b", score_b)).partition_by(
        "query_id"
    ):
        if (
            group.sort(["a", "product_id"], descending=[True, False])["product_id"].to_list()
            != group.sort(["b", "product_id"], descending=[True, False])["product_id"].to_list()
        ):
            rank_changes += 1
    report.update(
        max_abs_logit_delta=float(diff.max()),
        p99_abs_logit_delta=float(np.quantile(diff, 0.99)),
        max_abs_expected_gain_delta=float(sd.max()),
        p99_abs_expected_gain_delta=float(np.quantile(sd, 0.99)),
        queries_with_display_order_change=rank_changes,
        score_tie_pairs_fp32=sum(
            len(x) ** 2 - len(x)
            for group in frame.with_columns(pl.Series("score", score_a)).partition_by("query_id")
            for x in group.partition_by("score")
        )
        // 2,
        score_tie_pairs_tf32=sum(
            len(x) ** 2 - len(x)
            for group in frame.with_columns(pl.Series("score", score_b)).partition_by("query_id")
            for x in group.partition_by("score")
        )
        // 2,
        per_query_ndcg_delta_min=float((metrics[1]["ndcg"] - metrics[0]["ndcg"]).min()),
        per_query_ndcg_delta_max=float((metrics[1]["ndcg"] - metrics[0]["ndcg"]).max()),
        fp32=evaluator.aggregate(metrics[0]),
        tf32=evaluator.aggregate(metrics[1]),
        delta_ndcg=float(metrics[1]["ndcg"].mean() - metrics[0]["ndcg"].mean()),
        speedup=report["timing"]["highest"]["median_seconds"]
        / report["timing"]["high"]["median_seconds"],
    )
    np.savez_compressed(out / "logits.npz", fp32=fp32, tf32=tf32)
    report["logits_sha256"] = runs._sha256(out / "logits.npz")
    target = config.results_dir() / "teacher_precision_dev.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(target)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
