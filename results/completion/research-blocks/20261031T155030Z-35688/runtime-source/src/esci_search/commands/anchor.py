"""`esci anchor random --split dev|test`: closed-form random nDCG, the L0 rung and the week-1 gate.

Agent-written (2026-10-28). A uniformly random ordering of a query's judged candidates has
E[nDCG@k] = mean(gain) * sum over r <= min(k, n) of 1/log2(r + 1) / IDCG@k
(evaluator.expected_random_ndcg). Averaged over queries under all four gain tables, it tells you
which table a published number used: SQID's random 0.7483 on the US test should match
linear_corrected and no other table. That is the week-1 gate, and it checks the evaluator, the
gain table and the data preparation at once.

If two tables fall inside the tolerance the gate is DEFERRED, not passed: the plan leaves that
case to the week-3 L4 diagnostic.

The test read goes through sealing.open_test_qrels("anchor:closed-form-random"), a declared
exception: it selects nothing, so it costs no family read, but the ledger records it, with a
note naming every number it produces (the random nDCG and the random Irrelevant@4 and
Exact-precision@4). Only aggregates are printed and written; no per-query test number leaves
this function.
"""

from __future__ import annotations

import json
import math
import subprocess
import time

SQID_RANDOM_TEST = 0.7483  # SQID, US Task-1 test, 8,956 queries, corrected gains
GATE_TOLERANCE = 0.003
ANCHOR_KEY = "closed_form_random"
SEALED_PURPOSE = "anchor:closed-form-random"
# The ledger names every number the read produces. Random Exact-precision@4 is the mean
# per-query E-share (every list has 8+ candidates), so it is a label-mix aggregate too.
SEALED_NOTE = (
    "esci anchor random --split test: closed-form random nDCG and nDCG@10 under four gain "
    "tables, plus random Irrelevant@4 and Exact-precision@4 (= mean per-query E-share); "
    "aggregates only"
)


def register(subparsers) -> None:
    parser = subparsers.add_parser(
        "anchor", help="compute reference anchors into results/anchors.json"
    )
    actions = parser.add_subparsers(dest="anchor_action", required=True)
    random_parser = actions.add_parser(
        "random", help="mean closed-form random nDCG (full list and @10) under all four gain tables"
    )
    random_parser.add_argument(
        "--split",
        choices=("dev", "test"),
        required=True,
        help="dev, or test (a logged declared-exception read of the sealed labels)",
    )
    random_parser.set_defaults(func=_random)


def closed_form_random(qrels) -> dict:
    """Mean closed-form random nDCG per gain table, plus random Irrelevant@4 and Exact-precision@4.

    qrels: (query_id, product_id, esci_label). nDCG comes from the scalar closed form, query by
    query; an all-tied run through the bulk path must give the same per-query numbers (it is the
    same expectation), and the largest disagreement is reported. Irrelevant@4 and
    Exact-precision@4 depend on labels only, not on the gain table.
    """
    import polars as pl

    from esci_search import evaluator as ev

    per_query = qrels.group_by("query_id").agg(pl.col("esci_label")).sort("query_id")
    label_lists = per_query["esci_label"].to_list()
    n_queries = len(label_lists)
    tied = qrels.select("query_id", "product_id", pl.lit(0.0).alias("score"))

    result: dict = {"n_queries": n_queries, "n_judgments": qrels.height, "ndcg": {}, "ndcg@10": {}}
    worst = 0.0
    for name, table in ev.GAINS.items():
        full = [ev.expected_random_ndcg([table[x] for x in labels]) for labels in label_lists]
        at_10 = [
            ev.expected_random_ndcg([table[x] for x in labels], k=10) for labels in label_lists
        ]
        bulk = ev.evaluate_frame(tied, qrels, gains=table, cutoffs=(10,))
        for column, values in (("ndcg", full), ("ndcg@10", at_10)):
            worst = max(worst, max(abs(a - b) for a, b in zip(bulk[column].to_list(), values)))
        result["ndcg"][name] = math.fsum(full) / n_queries
        result["ndcg@10"][name] = math.fsum(at_10) / n_queries
    if worst > 1e-12:
        raise RuntimeError(f"closed form and all-tied bulk path disagree by {worst:.3g}")

    labels_only = ev.aggregate(ev.evaluate_frame(tied, qrels, cutoffs=(4,)))
    result["irrelevant@4"] = labels_only["irrelevant@4"]
    result["exact_p@4"] = labels_only["exact_p@4"]
    result["exact_p@4_excluded"] = labels_only["excluded"]["exact_p@4"]
    result["n_zero_idcg"] = labels_only["n_zero_idcg"]
    result["bulk_check_max_abs_diff"] = worst
    return result


def gate(
    ndcg_by_table: dict[str, float],
    target: float = SQID_RANDOM_TEST,
    tolerance: float = GATE_TOLERANCE,
) -> dict:
    """The week-1 gate: linear_corrected within +-tolerance of target AND strictly the closest.

    Unrounded values are compared, so a near-miss is a miss. Plan 2.8: "If two variants fall
    inside the tolerance, the week-3 L4 diagnostic decides." Then the gate neither passes nor
    fails: "pass" is None and "verdict" is DEFERRED. A linear_corrected outside the tolerance
    fails whatever the other tables do.
    """
    diffs = {name: abs(value - target) for name, value in ndcg_by_table.items()}
    ours = diffs["linear_corrected"]
    within = ours <= tolerance
    closest = all(ours < d for name, d in diffs.items() if name != "linear_corrected")
    n_within = sum(d <= tolerance for d in diffs.values())
    if not within:
        passed, verdict = False, "FAIL"
        reason = f"linear_corrected is {ours:.6f} from {target}, outside +-{tolerance}"
    elif n_within >= 2:
        passed, verdict = None, "DEFERRED"
        reason = (
            f"{n_within} gain tables fall inside +-{tolerance}: the week-3 L4 diagnostic decides"
        )
    else:  # the only table inside the tolerance, so strictly the closest
        passed, verdict = True, "PASS"
        reason = f"only linear_corrected falls inside +-{tolerance}"
    return {
        "target": target,
        "tolerance": tolerance,
        "abs_diff": diffs,
        "within_tolerance": within,
        "linear_corrected_is_closest": closest,
        "n_within_tolerance": n_within,
        "pass": passed,
        "verdict": verdict,
        "reason": reason,
    }


def _qrels(split: str):
    if split == "test":
        from esci_search import sealing

        return sealing.open_test_qrels(SEALED_PURPOSE, note=SEALED_NOTE)
    from esci_search import runs

    return runs.labels(split)


def _git_head() -> str | None:
    from esci_search import config

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=config.REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def write_anchor(key: str, split: str, entry: dict):
    """Merge one anchor into results/anchors.json without touching any other key.

    Read-modify-write under a machine-wide lock (other agents add anchors too), then an atomic
    replace, so a crash never leaves a torn file. Returns the path.
    """
    from filelock import FileLock

    from esci_search import config

    path = config.results_dir() / "anchors.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = config.gpu_lock_path().with_name(".anchors.lock")  # the machine's lock directory
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), timeout=120):
        anchors = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        anchors.setdefault(key, {})[split] = entry
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(anchors, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    return path


def _random(args) -> int:
    from esci_search import evaluator as ev

    qrels = _qrels(args.split)
    result = closed_form_random(qrels)
    entry = {
        "split": args.split,
        "definition": (
            "mean over queries of E[nDCG] for a uniformly random ordering of the judged "
            "candidates: mean(gain) * sum_{r<=min(k,n)} 1/log2(r+1) / IDCG@k, IDCG over all "
            "judged gains"
        ),
        **result,
        "computed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_head(),
        "provenance": "agent-run",
    }

    print(
        f"closed-form random, split={args.split}, n={result['n_queries']} queries, "
        f"{result['n_judgments']} judgments"
    )
    print(f"  {'gain table':18} {'nDCG (full)':>12} {'nDCG@10':>10} {'|full - 0.7483|':>16}")
    for name in ev.GAINS:
        full, at_10 = result["ndcg"][name], result["ndcg@10"][name]
        print(f"  {name:18} {full:12.6f} {at_10:10.6f} {abs(full - SQID_RANDOM_TEST):16.6f}")
    print(
        f"  label-only: Irrelevant@4 {result['irrelevant@4']:.6f}, Exact-precision@4 "
        f"{result['exact_p@4']:.6f} ({result['exact_p@4_excluded']} queries without a judged E "
        "excluded)"
    )
    print(
        f"  all-tied bulk path vs closed form: max |diff| {result['bulk_check_max_abs_diff']:.2e}"
    )

    if args.split == "test":
        verdict = gate(result["ndcg"])
        entry["gate"] = verdict
        print(
            f"  week-1 gate: linear_corrected {result['ndcg']['linear_corrected']:.6f} vs SQID "
            f"{SQID_RANDOM_TEST}: |diff| {verdict['abs_diff']['linear_corrected']:.6f} "
            f"(within +-{GATE_TOLERANCE}: {'yes' if verdict['within_tolerance'] else 'NO'}; "
            f"closest of the four: {'yes' if verdict['linear_corrected_is_closest'] else 'NO'}; "
            f"tables within: {verdict['n_within_tolerance']}) -> {verdict['verdict']} "
            f"({verdict['reason']})"
        )
    else:
        print(
            "  week-1 gate: not evaluated (0.7483 is a test-set number; run --split test for the "
            "gate)"
        )

    path = write_anchor(ANCHOR_KEY, args.split, entry)
    print(f"  wrote {path} [{ANCHOR_KEY}.{args.split}]")
    return 0
