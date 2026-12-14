"""Exercise the real tie-aware evaluator and inspect the published ESCI aggregates offline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esci_search.evaluator import evaluate


def example() -> None:
    query = "red running shoes"
    labels = {
        "red trainers": "E",
        "orange trainers": "S",
        "red shoelaces": "C",
        "red running shoes": "E",
        "red coffee mug": "I",
    }
    print(f'Synthetic query: "{query}"')
    for name, mug_score in (("Mug in fourth", 2.5), ("Tie for fourth", 2), ("Mug in fifth", 1)):
        scores = {
            "red trainers": 5,
            "orange trainers": 3,
            "red shoelaces": 2,
            "red running shoes": 6,
            "red coffee mug": mug_score,
        }
        row = evaluate({query: scores}, {query: labels})[query]
        print(f"{name:16} nDCG {row['ndcg']:.5f}   Irrelevant@4 {row['irrelevant@4']:.0%}")


def show_results() -> None:
    report = json.loads((ROOT / "results/confirmatory/family1.json").read_text(encoding="utf-8"))
    comparisons = {row["id"]: row for row in report["comparisons"]}
    count = report["n_primary_queries"]
    print(f"\nPublished results on {count:,} held-out queries (tuned BM25 -> FP32 student)")
    for key, metric in (("F1.1", "irrelevant@4"), ("F1.2", "ndcg")):
        row = comparisons[key]
        baseline, student = row["mean_b"], row["mean_a"]
        if (
            row["metric"] != metric
            or row["n"] != count
            or not math.isclose(student - baseline, row["diff"], abs_tol=1e-12)
        ):
            raise ValueError(f"Inconsistent aggregate in {key}")
        if metric == "irrelevant@4":
            reduction = 1 - student / baseline
            print(
                f"Irrelevant@4  {baseline:.2%} -> {student:.2%}  ({reduction:.1%} relative reduction)"
            )
        else:
            print(f"nDCG          {baseline:.5f} -> {student:.5f}  ({row['diff']:+.5f})")


if __name__ == "__main__":
    example()
    show_results()
