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


def check_comparisons(report: dict) -> tuple[dict, dict, dict, float]:
    """Reconcile three registered comparisons with the independent per-system table."""
    rows = {row["id"]: row for row in report["comparisons"]}
    if len(rows) != len(report["comparisons"]):
        raise ValueError("Duplicate comparison ID")
    count = report["n_primary_queries"]
    systems = report["aggregates_primary"]
    retained = report["retained_gain"]
    student = retained["student"]
    baseline = retained["baseline"]
    teacher = retained["teacher"]

    def verify(key: str, metric: str, reference: str) -> dict:
        row = rows[key]
        if (
            (row["metric"], row["a"], row["b"]) != (metric, student, reference)
            or row["n"] != count
            or systems[student]["n"] != count
            or systems[reference]["n"] != count
            or not math.isclose(row["mean_a"], systems[student][metric], rel_tol=0, abs_tol=1e-12)
            or not math.isclose(row["mean_b"], systems[reference][metric], rel_tol=0, abs_tol=1e-12)
            or not math.isclose(
                row["mean_a"] - row["mean_b"], row["diff"], rel_tol=0, abs_tol=1e-12
            )
        ):
            raise ValueError(f"Inconsistent aggregate in {key}")
        return row

    top = verify("F1.1", "irrelevant@4", baseline)
    ranking = verify("F1.2", "ndcg", baseline)
    gap = verify("F1.4", "ndcg", teacher)
    teacher_gain = gap["mean_b"] - ranking["mean_b"]
    if teacher_gain <= 0 or top["mean_b"] <= 0:
        raise ValueError("Expected positive denominators for the published ratios")
    ratio = ranking["diff"] / teacher_gain
    if (
        retained["n"] != count
        or retained["metric"] != "ndcg"
        or not math.isclose(ratio, retained["ratio"], rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("Inconsistent retained gain")
    return top, ranking, gap, ratio


def show_results() -> None:
    report = json.loads((ROOT / "results/confirmatory/family1.json").read_text(encoding="utf-8"))
    top, ranking, gap, ratio = check_comparisons(report)
    print(f"\nPublished results on {top['n']:,} held-out queries (tuned BM25 -> FP32 student)")
    print(
        f"Irrelevant@4  {top['mean_b']:.2%} -> {top['mean_a']:.2%}  "
        f"({100 * top['diff']:+.2f} pp, {-top['diff'] / top['mean_b']:.1%} relative reduction)"
    )
    print(
        f"nDCG          {ranking['mean_b']:.5f} -> {ranking['mean_a']:.5f}  "
        f"({ranking['diff']:+.5f})"
    )
    print(
        f"\nTeacher nDCG {gap['mean_b']:.5f}. Student retained {ratio:.1%} of its gain over BM25."
    )
    decision = "passed" if gap["passed"] else "failed"
    print(
        f"Student minus teacher: {gap['diff']:+.5f}. "
        f"Noninferiority test {decision} at margin {gap['margin']:.6f}."
    )
    print("These comparisons use judged candidates. Catalog search has incomplete labels.")


if __name__ == "__main__":
    example()
    show_results()
