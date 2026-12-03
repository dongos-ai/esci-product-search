"""Apply the frozen primary-student and conditional label-fallback rules on dev only.

Agent-written, 2026-10-31. This selects one checkpoint before deployment measurements;
completion of this receipt does not mean all24 fits, the grid or final families are done.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

POLICIES = {
    "results/student_prospective_selection.json": "90606f7e6cab3869b37ecf5c99ad8c128b935601d55935f04663cf6fbb0289a0",
    "results/operating_point_prospective_policy.json": "3611c8f5a665dc4dbf8103229494d304bc841d60132a8e415dd8fa5eaa7a6e03",
    "results/student_scoring_prospective_policy.json": "3f79a303a6960021e5f934c6e5584ce8237107a0200465d85630087676846282",
}


class MissingPrerequisite(RuntimeError):
    """A complete, parity-qualified primary/control score is not available yet."""


def choose_checkpoint(distilled, label, *, teacher_ni_passed):
    """Exact prospective value/seed middle; the matched twin always keeps primary S."""
    for values in (distilled, label):
        if set(values) != {1, 2, 3} or any(
            type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1
            for value in values.values()
        ):
            raise ValueError("three finite, unrounded full-list nDCG means are required")
    if type(teacher_ni_passed) is not bool:
        raise ValueError("the actual primary teacher-NI decision is required")
    primary = sorted(distilled, key=lambda seed: (distilled[seed], seed))[1]
    control_median = sorted(label, key=lambda seed: (label[seed], seed))[1]
    fallback = not teacher_ni_passed and label[control_median] > distilled[primary]
    return {
        "primary_seed": primary,
        "matched_control_seed": primary,
        "label_median_seed": control_median,
        "serving_variant": "label" if fallback else "distilled",
        "serving_seed": control_median if fallback else primary,
        "primary_teacher_ni_passed": teacher_ni_passed,
        "label_median_minus_primary_ndcg": label[control_median] - distilled[primary],
        "fallback_reason": (
            "The canonical primary distilled checkpoint failed the fixed teacher-NI dev screen; "
            "the label arm's own median-dev checkpoint has strictly higher full-list dev nDCG. "
            "The failed distillation goal remains reported, and F1.6 keeps the same-primary-seed twin."
        )
        if fallback
        else None,
    }


def _read_policy(snapshot, root, name, digest):
    raw = snapshot.capture(root / name)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"prospective policy bytes changed: {name}")
    return json.loads(raw)


def build_report():
    from dataclasses import asdict

    import polars as pl
    import run_research_block as controller
    from prepare_preregistration import Snapshot, _population, _verified_run

    from esci_search import config, evaluator, runs, stats, student, student_gpu_scores

    root, snapshot = config.REPO_ROOT, Snapshot()
    for path in controller.source_paths(include_student_scores=True):
        snapshot.pin(path)
    policies = {
        name: _read_policy(snapshot, root, name, digest) for name, digest in POLICIES.items()
    }
    operating = policies["results/operating_point_prospective_policy.json"]
    budget_path = root / "results/compression_budget_dev.json"
    budget_raw = snapshot.capture(budget_path)
    expected_budget = operating["inputs"]["results\\compression_budget_dev.json"]
    if hashlib.sha256(budget_raw).hexdigest() != expected_budget:
        raise ValueError("development compression budget differs from the fixed operating policy")
    budget = json.loads(budget_raw)
    prepared = config.prepared_dir() / "us_train_dev.parquet"
    raw = snapshot.capture(prepared)
    population = _population("dev", raw)
    qrels = (
        pl.scan_parquet(raw)
        .filter(pl.col("role") == "dev")
        .select("query_id", "product_id", "esci_label")
        .collect()
    )
    del raw
    expected_ids = population["query_id"].to_list()

    def evaluate(system):
        frame, sidecar, hashes = _verified_run("A/" + system, "dev", population, snapshot)
        values = evaluator.evaluate_frame(frame, qrels).sort("query_id")
        if values["query_id"].to_list() != expected_ids:
            raise ValueError("selection metrics must cover every dev query in the same order")
        return values, sidecar, hashes

    teacher, _, teacher_hashes = evaluate("L6-teacher")
    bm25, _, bm25_hashes = evaluate("L1-bm25-tuned")
    if (
        teacher_hashes["run_sha256"] != budget["teacher_run_sha256"]
        or bm25_hashes["run_sha256"] != budget["bm25_run_sha256"]
    ):
        raise ValueError("teacher/BM25 dev runs differ from the prospective margin anchors")
    gain = float(teacher["ndcg"].mean()) - float(bm25["ndcg"].mean())
    margin = operating["margins"]["protocol_A"]["delta_distill"]
    if not math.isclose(gain * 0.1 * 0.75, margin, rel_tol=0, abs_tol=1e-15):
        raise ValueError("fixed distillation margin does not match its original dev anchors")

    specs = [
        spec
        for spec in controller._campaign().specifications()
        if spec["experiment"] == "original-hybrid-aug"
    ]
    if {(s["variant"], s["seed"]) for s in specs} != {
        (variant, seed) for variant in ("distilled", "label") for seed in (1, 2, 3)
    } or len(specs) != 6:
        raise ValueError("primary/control selection must retain the exact fixed six full fits")
    means, per_query, sources = {"distilled": {}, "label": {}}, {}, {}
    for spec in specs:
        if not controller._student_scores_ready(spec):
            raise MissingPrerequisite(
                f"complete parity-qualified canonical dev/test scores needed: {spec['variant']} seed{spec['seed']}"
            )
        variant, seed = spec["variant"], spec["seed"]
        system = student.score_system_name(
            variant, seed, experiment="original-hybrid-aug", score_tag=student_gpu_scores.TAG
        )
        values, sidecar, hashes = evaluate(system)
        means[variant][seed] = float(values["ndcg"].mean())
        per_query[(variant, seed)] = values
        train_path = (
            student.model_dir(variant, seed, experiment="original-hybrid-aug")
            / "train_summary.json"
        )
        summary = json.loads(snapshot.capture(train_path))
        test_path = runs.run_path("A", "test", system)
        test_meta = json.loads(snapshot.capture(test_path.with_suffix(".json")))
        test_sha = snapshot.pin(test_path)
        if test_sha != test_meta.get("sha256"):
            raise ValueError("canonical test candidate score changed after readiness validation")
        sources[system] = {
            **hashes,
            "test_run_sha256": test_sha,
            "test_sidecar_sha256": snapshot.hashes[test_path.with_suffix(".json").resolve()],
            "training_summary_sha256": snapshot.hashes[train_path.resolve()],
            "training_fingerprint": sidecar["model_ids"]["training_fingerprint"],
            "checkpoint_sha256": sidecar["model_ids"]["checkpoint_sha256"],
            "recipe": summary["recipe"],
        }
    primary = sorted(means["distilled"], key=lambda seed: (means["distilled"][seed], seed))[1]
    ni = stats.noninferiority(
        per_query[("distilled", primary)]["ndcg"].to_numpy(),
        teacher["ndcg"].to_numpy(),
        margin,
        population["query_norm"].to_list(),
        0.05,
        B=10_000,
        seed=0,
    )
    choice = choose_checkpoint(means["distilled"], means["label"], teacher_ni_passed=ni.passed)
    for spec in specs:
        if not controller._student_scores_ready(spec):
            raise ValueError("selected primary/control score readiness changed during evaluation")
    snapshot.check()
    report = {
        "format": "esci-student-checkpoint-selection-v1",
        "status": "complete",
        "split": "dev",
        "scope": "primary augmented MarginMSE and matched label checkpoint choice only; no24-fit/grid/final-family completion claim",
        "gain_table": "linear_corrected",
        "n_queries": len(expected_ids),
        "canonical_backend": student_gpu_scores.BACKEND,
        "canonical_score_tag": student_gpu_scores.TAG,
        "policy_sha256": POLICIES,
        "seed_means": {
            variant: {str(seed): value for seed, value in values.items()}
            for variant, values in means.items()
        },
        "choice": choice,
        "primary_teacher_ni": asdict(ni),
        "selection_rule": "sort unrounded full-list dev nDCG then seed, take middle; label fallback needs failed primary NI and strictly higher own label median",
        "bootstrap_replicates": 10_000,
        "bootstrap_seed": 0,
        "margins": operating["margins"]["protocol_A"],
        "anchors": {"teacher": teacher_hashes, "bm25": bm25_hashes},
        "sources": sources,
        "source_hashes": {str(path): digest for path, digest in sorted(snapshot.hashes.items())},
        "test_labels_read": False,
        "test_candidate_scores_validated": True,
        "caveat": "reused development selection screen, conditional on these fitted checkpoints; no held-out or multiplicity-adjusted success claim",
    }
    report["identity"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return report


def publish(report, output):
    from filelock import FileLock

    from esci_search import config, runs

    output = Path(output).resolve()
    report = json.loads(json.dumps(report, allow_nan=False))
    identity = hashlib.sha256(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("identity", "generated_utc")},
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    if report.get("identity") != identity or "generated_utc" in report:
        raise ValueError("checkpoint selection identity differs from its source-bound report")
    paths = {Path(path).resolve(): digest for path, digest in report["source_hashes"].items()}
    if (
        output in paths
        or output.suffix.lower() != ".json"
        or any(
            output.is_relative_to(root.resolve())
            for root in (
                config.sealed_dir(),
                config.models_dir(),
                config.REPO_ROOT / "src",
                config.REPO_ROOT / "scripts",
            )
        )
    ):
        raise ValueError("selection output cannot replace an input or protected source/model")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        for path, expected in paths.items():
            if (
                path.is_relative_to(config.sealed_dir().resolve())
                or path.name == "us_test_qrels.parquet"
            ):
                raise ValueError("selection sources cannot open sealed labels")
            if runs._sha256(path) != expected:
                raise ValueError("checkpoint selection source changed before publication")
        if output.exists():
            existing = json.loads(output.read_bytes())
            if {k: v for k, v in existing.items() if k != "generated_utc"} != report:
                raise ValueError("immutable checkpoint selection differs; refusing overwrite")
            return existing
        published = {**report, "generated_utc": datetime.now(UTC).isoformat()}
        temporary = output.with_name(output.name + "." + uuid.uuid4().hex + ".part")
        temporary.write_text(json.dumps(published, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(output)
        return published


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[name] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from esci_search import config, loadtest

    cap, affinity = loadtest.cap_memory(4), loadtest.pin([8, 9, 10, 11])
    try:
        report = build_report()
    except MissingPrerequisite as error:
        print(
            json.dumps(
                {"status": "pending", "reason": str(error), "cap": cap, "affinity": affinity}
            )
        )
        return 3
    target = args.output or config.results_dir() / "student_checkpoint_selection.json"
    publish(report, target)
    print(
        json.dumps(
            {
                "status": "complete",
                "output": str(target),
                "choice": report["choice"],
                "cap": cap,
                "affinity": affinity,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
