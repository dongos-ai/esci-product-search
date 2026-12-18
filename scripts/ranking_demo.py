"""Exercise the real tie-aware evaluator and inspect the published ESCI aggregates offline."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from esci_search.evaluator import GAINS, dcg, evaluate


def mug_examples():
    """Return scores from the same evaluator used in the study."""
    query = "red running shoes"
    labels = {
        "red trainers": "E",
        "orange trainers": "S",
        "red shoelaces": "C",
        "red running shoes": "E",
        "red coffee mug": "I",
    }
    for name, mug_score in (("Mug in fourth", 2.5), ("Tie for fourth", 2), ("Mug in fifth", 1)):
        scores = {
            "red trainers": 5,
            "orange trainers": 3,
            "red shoelaces": 2,
            "red running shoes": 6,
            "red coffee mug": mug_score,
        }
        row = evaluate({query: scores}, {query: labels})[query]
        yield name, row["ndcg"], row["irrelevant@4"]


def example() -> None:
    print('Synthetic query: "red running shoes"')
    for name, ndcg, irrelevant in mug_examples():
        print(f"{name:16} nDCG {ndcg:.5f}   Irrelevant@4 {irrelevant:.0%}")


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


def unjudged_pair(label_a: str, label_b: str) -> tuple[float, float]:
    """Two results per system, with a different unknown product in each list."""
    gain = GAINS["linear_corrected"]
    return dcg([gain["E"], gain[label_a]]), dcg([gain[label_b], gain["S"]])


def check_catalog(report: dict) -> tuple[dict, dict]:
    """Verify both F2.2 endpoints against the catalog system aggregates."""
    matches = [row for row in report["comparisons"] if row["id"] == "F2.2"]
    if len(matches) != 1 or report["gain_table"] != "linear_corrected":
        raise ValueError("Expected a single corrected-gain F2.2 comparison")
    row = matches[0]
    if (
        not row["a"].startswith("B/B-final-v2-")
        or row["b"] != "B/B-bm25"
        or row["metric"] != "dcg@10_lower"
    ):
        raise ValueError("Expected catalog v2 versus BM25")
    systems = report["aggregates_primary"]
    a, b = systems[row["a"]], systems[row["b"]]
    n = report["n_primary_queries"]
    for system in (a, b):
        if (
            n <= 0
            or system["n"] != n
            or not 0 <= system["judged@10"] <= 1
            or not 0 <= system["dcg@10_lower"] <= system["dcg@10_upper"] < math.inf
            or not 0 <= system["n_no_results"] <= n
        ):
            raise ValueError("Invalid catalog aggregate")
    for key, endpoint in (
        ("dcg@10_lower", row),
        ("dcg@10_upper", row["corroborating_results"]["dcg@10_upper"]),
    ):
        expected = (a[key], b[key], a[key] - b[key])
        observed = (endpoint["mean_a"], endpoint["mean_b"], endpoint["diff"])
        if endpoint["n"] != n or not all(
            math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
            for x, y in zip(expected, observed, strict=True)
        ):
            raise ValueError(f"Inconsistent F2.2 {key}")
    return a, b


def show_catalog() -> None:
    print("\nSynthetic catalogs: A = [exact, unknown A], B = [unknown B, substitute]")
    print("Unknown labels                    DCG@2 A   DCG@2 B")
    for name, x, y in (
        ("Both irrelevant", "I", "I"),
        ("Both exact", "E", "E"),
        ("A irrelevant, B exact", "I", "E"),
    ):
        a, b = unjudged_pair(x, y)
        print(f"{name:32}  {a:7.5f}   {b:7.5f}")
    print("A leads under both shared assumptions. B leads under the mixed labels.")

    report = json.loads((ROOT / "results/confirmatory/family2.json").read_bytes())
    v2, bm25 = check_catalog(report)
    print(f"\nFull catalog: {v2['n']:,} queries, content clusters credited once")
    print("System   Judged@10   DCG@10 low   DCG@10 high   Empty lists")
    for name, system in (("BM25", bm25), ("v2", v2)):
        print(
            f"{name:6}   {system['judged@10']:9.2%}   {system['dcg@10_lower']:10.5f}   "
            f"{system['dcg@10_upper']:11.5f}   {system['n_no_results']:11}"
        )
    print("Missing judgments leave the true ordering unresolved.")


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
    show_catalog()
